//! # Manifold Gameplay (`manifold-gameplay`)
//!
//! Unreal-Engine-inspired code-and-data gameplay framework designed for LLMs to build complete 3D
//! Euclidean and Non-Euclidean games:
//! - [`CharacterController`]: Full 3D portal-aware character physics (gravity, jumping, coyote time,
//!   walk/sprint/crouch, flashlight, health, data-driven weapons ([`WeaponDef`]), prop throwing, raycast interaction).
//! - [`LevelManager`] & [`ManagedGame`]: Multi-level campaign playlists, checkpoints, persistent
//!   cross-level inventory/progress, live blueprint hot-reloading, and Audio Center sync.
//! - [`Actor`], [`DoorState`], [`Particle`], & Declarative [`EventRuleDef`] engine: Dynamic pushable
//!   and destructible physics props, explosive chain reactions, locked keycard doors with incremental
//!   light rebaking, portal-aware Stalker AI & Defense Turrets, and portal-crossing VFX particles.

#![forbid(unsafe_code)]

pub mod avatar;
mod backdrop;
pub mod damage;
pub mod flashlight;
pub mod level_manager;
mod nav;
pub mod npc;
mod players;
pub mod session_audio;
pub mod third_person;
pub mod view_distance;
pub mod view_model_attach;
pub mod weapon;

pub use avatar::{AvatarClips, AvatarState, PlayerAvatar};
pub use damage::HURT_FLASH_SECS;
pub use flashlight::FlashlightMode;
pub use level_manager::{
    CheckpointSnapshot, LevelDescriptor, LevelManager, LevelPlaylistEntry, LevelPlaylistManifest, LevelSource,
    ManagedGame, PersistentProgress, builtin_level_playlist_entries,
};
pub use npc::{
    ActiveNpcDialogue, NPC_BLOCKED_EVENT_SECS, NpcEntity, NpcStepContext, NpcStepOutcome, QuestEntry, QuestStatus,
    ShotSpec, aim_projectile_at_player,
};
pub use session_audio::{
    AMBIENT_HUM_INDOOR, AMBIENT_HUM_SKY, AmbientHum, AudioCommand, AudioEmitterDef, SessionAudio, SoundRegistration,
};
pub use third_person::{OWN_BODY_HIDE_DIST, PlayerView, THIRD_PERSON_AIM_RANGE, ThirdPersonRig, ViewMode};
pub use view_model_attach::ViewModelAttach;
pub use weapon::{
    CarriedWeapon, FireMode, MuzzleFlash, WeaponBlast, WeaponDef, WeaponProjectile, WeaponRecoil, WeaponSounds,
};

pub use manifold_assets::MeshTilt;
use manifold_assets::{AssetRegistry, MeshGpuFrame, MeshPlacement};
use manifold_core::consts::{BODY_H, BODY_H_CROUCH, BODY_R, EYE, EYE_CROUCH, decal, flag};
use manifold_core::gpu::{GpuCell, LightBake, pack_cell, pack_cells};
use manifold_core::march::{Surf, clear_line, march};
use manifold_core::motion::{Body, try_move};
pub use manifold_core::portal::GlueHandle;
use manifold_core::rng::{Rng, hash2};
use manifold_core::topo::{Unfolded, exit_edge, pass_sight, pass_walk, unfold, xf_of};
use manifold_core::validate::{can_walk, can_walk_past_props, walk_distances_to};
use manifold_core::view::{
    Camera, GameStatus, HudState, NO_OWNER, PostEffectsState, PostProfile, SoundAt, SoundCue, SoundKind, SpriteInst,
    hear, sprite_kind,
};
use manifold_core::view::{MAX_DECALS_PER_CELL, MAX_PLACED_DECALS, PlacedDecal, decal_surface_at};
pub use manifold_core::visuals::{EdgeVisuals, FrameTint};
use manifold_core::world::{
    ActorSpawnDef, CellId, DoorSpawnDef, DynamicLightDef, EdgeKind, EventRuleDef, Light, NpcDisposition, NpcRole,
    NpcSpawnDef, Pose, RuleAction, RuleCondition, StalkerTuning, World,
};
use manifold_light::{BakeConfig, bake, rebake_around};
pub use manifold_physics::BodyId;
use manifold_physics::PhysicsRayHit;
use manifold_physics::{
    CharacterMoveCmd, CharacterPhysics, ColliderShape, DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, PhysicsEvent,
    PhysicsWorld, Projectile, RigidBody, TriggerVolume, step_character_physics_ex,
};
use manifold_render::{DynamicLightInput, FlashlightState, RenderConfig, ShadingModel};
pub use manifold_ui::{UiAnchor, UiCustomElement, UiInteractPrompt};
use manifold_ui::{
    UiAssetStats, UiLevelItem, UiMinimapCell, UiMinimapDot, UiMinimapSnapshot, UiNpcSummary, UiQuestSummary,
    UiRenderContext, UiSettingsSnapshot,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
pub use view_distance::{VIEW_DISTANCE_MAX_CELLS, ViewDistances};

/// Device-independent per-frame player controls (from Keyboard/Mouse, Gamepad, or Playtest Script).
///
/// Buttons come in two kinds. A **press edge** is true only on the frame the button goes down
/// (`jump`, `fire`, `throw_prop`, `toggle_flashlight`, `toggle_view`, `interact`, `drop_marker`,
/// `abilities`, `reload`). A **held** state is true on every frame the button is down (`sprint`, `crouch`,
/// `fire_held`, `aim_held`, `jump_held`, `interact_held`, `abilities_held`). A press that reaches
/// the game sets both kinds of its button together (`jump` and `jump_held` on the first frame).
/// While a menu or dialogue has the input, the window passes `PlayerInput::default()` (all off).
/// A gamepad press that a menu or dialogue used (pad South closing the pause menu or ending a
/// conversation, also the default jump button) gives no edge, but the button reads as held from
/// the next frame the game gets input until it is released: a game that starts something on a
/// hold ("hold jump to boost") waits for the press edge first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayerInput {
    /// Walk axis, `-1..1`: positive forward, negative backward (keys and left stick summed and
    /// clamped).
    pub move_forward: f32,
    /// Strafe axis, `-1..1`: positive right, negative left.
    pub move_right: f32,
    /// Turn this frame, in radians: positive turns the view right (to screen right, also in
    /// mirrored charts, where the session flips the sign it applies to the yaw).
    pub look_yaw_delta: f32,
    /// Pitch change this frame, in radians: positive looks down, negative up (the window has
    /// already applied `invert_y`). The pitch is clamped to about ±83° in first person, to the
    /// rig's limits in third person ([`CharacterController::pitch_limits`]).
    pub look_pitch_delta: f32,
    /// Held: the sprint button is down.
    pub sprint: bool,
    /// Held: the crouch button is down.
    pub crouch: bool,
    /// Press edge: the jump button went down this frame. A game that wants "hold to boost" reads
    /// [`PlayerInput::jump_held`].
    #[serde(default)]
    pub jump: bool,
    /// Held: the jump button (Space, pad South by default) is down. The session ignores it; games
    /// read it in [`ManifoldGame::before_step`].
    #[serde(default)]
    pub jump_held: bool,
    /// Press edge: the fire button went down this frame (semi-automatic and burst weapons fire
    /// on it); [`PlayerInput::fire_held`] is its held state.
    #[serde(default)]
    pub fire: bool,
    /// Press edge: throw or drop the carried prop.
    #[serde(default)]
    pub throw_prop: bool,
    /// Press edge: toggle the flashlight.
    pub toggle_flashlight: bool,
    /// Press edge (true on the frame the button goes down, `V` / Pad R3 by default): switch this
    /// player between first- and third-person view ([`PlayerView::mode`]). Ignored when the
    /// player's view is [`PlayerView::locked`], and like every control while the session is not
    /// `Playing` (paused, a menu or a conversation: the window then sends no input) and while the
    /// player is down. With a game camera in use ([`GameSession::set_camera_override`]) the mode
    /// still flips and shows once the camera is cleared. A game reads or cancels it in
    /// [`ManifoldGame::before_step`] like any input.
    #[serde(default)]
    pub toggle_view: bool,
    /// Press edge: interact with what the player faces (talk, use, pick up).
    pub interact: bool,
    /// Held: the interact button is down, for hold-to-interact ("hold to pet"). The session
    /// ignores it; games read it in [`ManifoldGame::before_step`].
    #[serde(default)]
    pub interact_held: bool,
    /// Press edge: drop a marker.
    pub drop_marker: bool,
    /// Camera zoom change this frame (the mouse wheel scaled by 0.15 in the window); the session
    /// adds it to the player's zoom. A game that uses the wheel for something else (weapon
    /// switching) reads [`PlayerInput::scroll`] and sets this to `0.0` in
    /// [`ManifoldGame::before_step`].
    pub zoom_delta: f32,
    /// True on every frame the fire button or key is down (`fire` is only the press edge).
    /// Full-automatic weapons fire while it is held; semi-automatic and burst weapons fire on
    /// `fire`.
    #[serde(default)]
    pub fire_held: bool,
    /// Press edges of the game-defined ability buttons (`ability_1`..`ability_16` in
    /// `controls.toml`, unbound by default). The session ignores them; they exist for games to
    /// read in [`ManifoldGame::before_step`] (weapon slots, grenades, a portal gun, ...).
    #[serde(default)]
    pub abilities: [bool; ABILITY_SLOTS],
    /// Held states of the same ability buttons, slot for slot with
    /// [`PlayerInput::abilities`]: true on every frame the button is down (a drift or boost
    /// button). The session ignores them.
    #[serde(default)]
    pub abilities_held: [bool; ABILITY_SLOTS],
    /// True on every frame the `aim` action is held (unbound by default). The session ignores
    /// it; a game reads it for aim-down-sights, a scope or a charged shot.
    #[serde(default)]
    pub aim_held: bool,
    /// Left and right gamepad trigger axes, `0..1` (0 released): the largest over the connected
    /// pads in a single-player window, the player's own pad in split-screen. A pad that reports
    /// its triggers only as buttons gives 0 or 1, and keys give 0. The
    /// session ignores them; a game reads them for analog throttle and brake. The triggers are
    /// still bound to actions (`primary_fire` on the right one by default) as buttons that hold
    /// at the trigger threshold.
    #[serde(default)]
    pub triggers: [f32; 2],
    /// Press edge of the `reload` action (`R` and the right bumper by default): reloads the
    /// equipped weapon.
    #[serde(default)]
    pub reload: bool,
    /// Raw mouse-wheel movement this frame in notches (lines; touchpad pixels / 40), positive
    /// when the wheel is pushed away from the player. The session ignores it (it zooms with
    /// [`PlayerInput::zoom_delta`]); games read it for weapon switching and the like.
    #[serde(default)]
    pub scroll: f32,
}

/// Number of game-defined ability buttons in [`PlayerInput::abilities`].
pub const ABILITY_SLOTS: usize = 16;

impl PlayerInput {
    /// This input with ability button `slot` (0-based) pressed. Slots past
    /// [`ABILITY_SLOTS`] are ignored. Handy in tests and scripted input:
    /// `PlayerInput::default().with_ability(2)`.
    pub fn with_ability(mut self, slot: usize) -> Self {
        if let Some(a) = self.abilities.get_mut(slot) {
            *a = true;
        }
        self
    }

    /// This input with ability button `slot` (0-based) held ([`PlayerInput::abilities_held`];
    /// the press edge is not set). Slots past [`ABILITY_SLOTS`] are ignored.
    pub fn with_ability_held(mut self, slot: usize) -> Self {
        if let Some(a) = self.abilities_held.get_mut(slot) {
            *a = true;
        }
        self
    }
}

/// High-level gameplay events emitted during [`GameSession::step`].
#[derive(Clone, Debug, PartialEq)]
pub enum GameEvent {
    ActorInteracted {
        actor_id: String,
        tag: Option<String>,
    },
    ActorDestroyed {
        actor_id: String,
    },
    TriggerEntered {
        trigger_id: String,
        event_tag: String,
    },
    DoorOpened {
        door_id: String,
    },
    PlayerJumped,
    PlayerFired,
    Explosion {
        cell: CellId,
        pos: [f32; 3],
        radius: f32,
        /// Who set it off: the projectile's `owner_id` (`"player"` for the player's weapons,
        /// `"npc:<id>"`, a turret's actor id), the instigator of the blast that set off a chain
        /// explosion, empty when unknown.
        owner_id: String,
    },
    ExitReached {
        cell: CellId,
        edge: u8,
    },
    PlayerCaught {
        by_actor_id: String,
    },
    LightsChanged {
        count: usize,
    },
    PortalMirrored {
        mirrored: bool,
    },
    NpcTalked {
        npc_id: String,
    },
    NpcDialogueChoice {
        npc_id: String,
        choice_label: String,
    },
    QuestStarted {
        quest_id: String,
    },
    QuestCompleted {
        quest_id: String,
    },
    NpcDefeated {
        npc_id: String,
    },
    /// An NPC lost `amount` health (a projectile hit or explosion splash; emitted before
    /// [`GameEvent::NpcDefeated`]). `cell` / `pos` is where: the hit point of a projectile, the
    /// NPC's centre for splash. `source` is the instigator, as in [`GameEvent::Explosion`].
    NpcDamaged {
        npc_id: String,
        amount: f32,
        cell: CellId,
        pos: [f32; 3],
        source: String,
    },
    /// The player's equipped weapon fired one shot of `pellets` projectiles from `pos` in `cell`
    /// (the muzzle, absolute in that cell's chart) along `dir` (the aim before spread, toward the
    /// crosshair's target in third person: [`GameSession::aim_camera`]).
    /// [`GameEvent::PlayerFired`] is emitted with it.
    WeaponFired {
        weapon_id: String,
        pellets: u32,
        cell: CellId,
        pos: [f32; 3],
        dir: [f32; 3],
    },
    /// Fire was pressed with an empty magazine.
    WeaponDryFired {
        weapon_id: String,
    },
    WeaponReloadStarted {
        weapon_id: String,
    },
    /// A reload completed and the rounds are in the magazine.
    WeaponReloadFinished {
        weapon_id: String,
    },
    /// The player switched to this weapon.
    WeaponEquipped {
        weapon_id: String,
    },
    JumpPadLaunched {
        field_id: String,
    },
    PlayerWaterEntered,
    ConstraintBroken {
        name: String,
    },
    /// An NPC fell below the kill plane or stood in a void cell and was removed (not a defeat:
    /// [`GameEvent::NpcDefeated`] is not sent).
    NpcFell {
        npc_id: String,
    },
    /// Player `player` lost its last hit point or was caught and is down (no input, not
    /// targeted, camera kept). When it was the last player standing,
    /// [`GameEvent::PlayerCaught`] follows and the game is over. Sent in local multiplayer (a
    /// session with guests), and in every session while [`GameSession::death_ends_game`] is
    /// `false` (then the game is not over: the status stays `Playing`). A single-player session
    /// with the default `death_ends_game` never sends it.
    PlayerDown {
        player: usize,
    },
    /// Player `player` lost `amount` health (what was really removed: at most the health it
    /// had) and has `health` left. Emitted for every hit that takes health, before the events of
    /// a death it causes. `source` names what did it: `"npc:<id>"` for an NPC's melee hit, the
    /// projectile's owner for a shot (`"npc:<id>"`, a turret's actor id, `"turret"` when
    /// unknown), `"explosion"`, `"fall"`, `"rule"` (the `damage_player` rule action), or the text
    /// a game passed to [`GameSession::damage_player`]. `from` is the place it came from, a cell
    /// and a position in that cell's chart (the NPC, the shooter when it is known, the blast's
    /// centre, the point given to [`GameSession::damage_player_from`]); `None` when there is no
    /// place. Health a game writes directly into `CharacterController::health` is not reported.
    PlayerDamaged {
        player: usize,
        amount: f32,
        health: f32,
        source: String,
        from: Option<(CellId, [f32; 2])>,
    },
    /// NPC `npc_id` walked into physics body `body_id`, a body that stops NPCs
    /// (`RigidBody::blocks_npcs`, `[actors.physics] blocks_npcs = true`), and was held back by
    /// it; `actor_id` is the body's actor when it has one, and `cell` / `pos` is where the NPC
    /// stands. Sent when an NPC is first stopped, at once when it goes from one body straight to
    /// another, and every [`NPC_BLOCKED_EVENT_SECS`] (0.5 s) while it stays stopped; an NPC that
    /// only stands next to a body is not stopped. [`NpcEntity::blocked_by`] and
    /// [`NpcEntity::blocked_secs`] hold the same state every frame. For walls NPCs must break
    /// through: the game takes the wall's health down from this event.
    NpcBlocked {
        npc_id: String,
        body_id: BodyId,
        actor_id: Option<String>,
        cell: CellId,
        pos: [f32; 2],
    },
}

/// Portal-aware 3D First-Person Character Controller (Unreal `ACharacter` equivalent).
#[derive(Clone, Debug, PartialEq)]
pub struct CharacterController {
    pub pose: Pose,
    pub pitch: f32,
    pub phys: CharacterPhysics,
    pub crouched: bool,
    pub eye_z_current: f32,
    pub health: f32,
    pub max_health: f32,
    pub stamina: f32,
    /// Flashlight charge, `0..=1`. While the flashlight is on and uses the battery
    /// ([`CharacterController::battery_drains`] is `true` and [`CharacterController::battery_drain`]
    /// is finite and positive) it falls by `battery_drain` per second, and the light switches
    /// itself off when it reaches 0. The engine never recharges it; a game writes it.
    pub battery: f32,
    /// Fraction of a full battery the flashlight uses per second while it is on (default
    /// [`DEFAULT_BATTERY_DRAIN`] = 0.010: a full battery lasts 100 s; 0.0025 makes it last 400 s).
    /// A rate that is not finite and positive (0, negative, NaN, infinite) uses nothing and never
    /// charges, and the light is then never switched off by the engine, also at charge 0 (as
    /// with `battery_drains = false`). A new controller (level load) starts at the default: set it again in
    /// `on_level_loaded`. A new guest copies player 0's.
    pub battery_drain: f32,
    /// Whether the flashlight uses the battery at all (default `true`). With `false` the battery
    /// keeps its charge and the light is never switched off by the engine, also at charge 0.
    pub battery_drains: bool,
    /// Rounds in the equipped weapon's magazine. With `max_ammo`, `fire_cooldown` and
    /// `ammo_regen_accum` this mirrors the equipped [`CarriedWeapon`] (`rounds`, `def.magazine`,
    /// `cooldown`, `regen_accum`; all 0 without a weapon): refreshed after every step and weapon
    /// method, and a value written here is applied to the equipped weapon at the next one.
    pub ammo: u32,
    /// Magazine size of the equipped weapon (see `ammo`).
    pub max_ammo: u32,
    /// Seconds until the equipped weapon may fire again (see `ammo`).
    pub fire_cooldown: f32,
    /// Regeneration progress of the equipped weapon (see `ammo`).
    pub ammo_regen_accum: f32,
    pub flashlight_on: bool,
    pub zoom: f32,
    pub walk_speed: f32,
    pub sprint_speed: f32,
    pub crouch_speed: f32,
    pub comfort_bob_scale: f32,
    /// Camera roll (radians) from wall-running, smoothed by [`CharacterController::update_wall_lean`]:
    /// positive rolls the view so the right of the screen rises (leaning left, away from a wall on
    /// the right). Always `0.0` unless `phys.wall_run_enabled`.
    pub wall_lean: f32,
    /// First or third person, and the third-person camera ([`PlayerView`]). A player setting, not
    /// simulated state: checkpoint restores keep the current one, `LevelManager` level loads carry
    /// it, a new guest copies player 0's. See [`GameSession::set_view_mode`] and the
    /// [`third_person`] module.
    pub view: PlayerView,
    view_ease: third_person::ViewEase,
    /// Mesh drawn as this player's body instead of the `PLAYER_BODY` sprite (`None`: the sprite).
    /// Kept by checkpoint restores, carried by `LevelManager` loads, copied to new guests from
    /// player 0. See [`PlayerAvatar`], [`GameSession::set_player_avatar`] and the [`avatar`]
    /// module.
    pub avatar: Option<PlayerAvatar>,
    /// The avatar's movement state and the seconds its clip has played.
    avatar_anim: (AvatarState, f32),
    bob_phase: f32,
    step_accum: f32,
    /// Carried weapons (default: [`WeaponDef::plasma_bolt`] alone). Give, equip, reload and
    /// refill with the methods in [`weapon`]; edit freely for upgrades.
    pub weapons: Vec<CarriedWeapon>,
    /// Index in `weapons` of the weapon the trigger fires (none if out of range).
    pub equipped: usize,
    /// Upward pitch (radians) from recoil not yet recovered.
    pub recoil_pitch: f32,
    /// Radians per second `recoil_pitch` recovers at: the recovery rate of the weapon that
    /// kicked last, whichever weapon is equipped now.
    pub recoil_recovery: f32,
    ammo_mirror: weapon::AmmoMirror,
    /// Weapon events and sounds from methods and timers, reported by the next step.
    weapon_events: Vec<GameEvent>,
    weapon_sfx: Vec<String>,
    /// This player is down (see [`GameEvent::PlayerDown`]). A down player gets no input and is
    /// not targeted; [`GameSession::revive_player`] stands it up again. Set in local multiplayer
    /// and, while [`GameSession::death_ends_game`] is `false`, in a single-player session too;
    /// never in a single-player session with the default `death_ends_game`.
    pub down: bool,
    /// Local multiplayer: a guest's own throw cooldown and jump-pad cooldowns (one per entry of
    /// `PhysicsWorld::fields`) while it is not acting. The session and the physics world keep
    /// those of the player in the `player` field; a guest's are swapped in for its turn.
    throw_cooldown: f32,
    pad_cooldowns: Vec<f32>,
    /// Local multiplayer: seconds left of a guest's hit marker (player 0's is
    /// [`GameSession::hitmarker_timer`]).
    hitmarker_timer: f32,
    /// Seconds left of the hurt flash ([`CharacterController::hurt_flash`]) and where the hit
    /// that started it came from ([`CharacterController::hurt_source`]).
    hurt_timer: f32,
    hurt_from: Option<(CellId, [f32; 2])>,
    /// The exit edge this player is touching (only kept while
    /// [`GameSession::exit_ends_level`] is `false`), so a touch reports
    /// [`GameEvent::ExitReached`] once and not on every frame of pushing against the panel or
    /// of drifting into it after letting go. It is cleared only once the player has left the
    /// exit (see [`EXIT_RELEASE_DIST`]). A session snapshot restores it with the player: a player
    /// restored while touching an exit reports it again only after leaving it.
    touching_exit: Option<(CellId, u8)>,
}

/// Default [`CharacterController::battery_drain`]: the fraction of a full flashlight battery used
/// per second while the light is on (a full battery lasts 100 s).
pub const DEFAULT_BATTERY_DRAIN: f32 = 0.010;

/// How far (cells) the edge of a player's body may be from the panel of the exit it touched
/// and still count as touching it. A player stopped against the panel stands `EXIT_PANEL_T`
/// plus the body radius from the edge, and as the velocity decays after the key is let go the
/// body drifts the last few hundredths of a cell into the panel, touching it on some frames and
/// not on others; this margin keeps that one touch.
const EXIT_RELEASE_DIST: f32 = 0.1;

/// Whether a player at `pose` is still at the exit `(ec, ee)`: within `BODY_R + EXIT_PANEL_T +
/// EXIT_RELEASE_DIST` of edge `ee` of cell `ec`, either in that cell or in a linked neighbour
/// through a door it stands next to (the probe can reach an exit across a cell boundary).
fn still_at_exit(world: &World, pose: &Pose, (ec, ee): (CellId, u8)) -> bool {
    use manifold_core::consts::EXIT_PANEL_T;
    use manifold_core::topo::edge_coords;
    let reach = BODY_R + EXIT_PANEL_T + EXIT_RELEASE_DIST;
    let p = [pose.x, pose.y];
    if pose.cell == ec {
        return edge_coords(ee, p).0 <= reach;
    }
    if (pose.cell as usize) >= world.len() {
        return false;
    }
    world.cell(pose.cell).edges.iter().enumerate().any(|(e, edge)| {
        edge.linked()
            && edge.to == ec
            && edge_coords(e as u8, p).0 <= reach
            && edge_coords(ee, xf_of(e as u8, edge).point(p)).0 <= reach
    })
}

impl CharacterController {
    pub fn new(spawn: Pose) -> Self {
        let mut c = Self {
            pose: spawn,
            pitch: 0.0,
            phys: CharacterPhysics::default(),
            crouched: false,
            eye_z_current: EYE,
            health: 100.0,
            max_health: 100.0,
            stamina: 1.0,
            battery: 1.0,
            battery_drain: DEFAULT_BATTERY_DRAIN,
            battery_drains: true,
            ammo: 24,
            max_ammo: 24,
            fire_cooldown: 0.0,
            ammo_regen_accum: 0.0,
            flashlight_on: false,
            zoom: 1.0,
            walk_speed: 1.85,
            sprint_speed: 3.15,
            crouch_speed: 0.95,
            comfort_bob_scale: 0.65,
            wall_lean: 0.0,
            view: PlayerView::default(),
            view_ease: Default::default(),
            avatar: None,
            avatar_anim: (AvatarState::Idle, 0.0),
            bob_phase: 0.0,
            step_accum: 0.0,
            weapons: vec![CarriedWeapon::new(WeaponDef::plasma_bolt())],
            equipped: 0,
            recoil_pitch: 0.0,
            recoil_recovery: 0.0,
            ammo_mirror: Default::default(),
            weapon_events: Vec::new(),
            weapon_sfx: Vec::new(),
            down: false,
            throw_cooldown: 0.0,
            pad_cooldowns: Vec::new(),
            hitmarker_timer: 0.0,
            hurt_timer: 0.0,
            hurt_from: None,
            touching_exit: None,
        };
        c.sync_ammo_out();
        c
    }

    /// Largest camera roll of a wall-run lean, in radians (about 8 degrees).
    pub const WALL_LEAN_MAX: f32 = 0.14;

    /// Ease [`CharacterController::wall_lean`] towards the lean of the current wall-run (away from
    /// the wall: right wall rolls positive, left wall negative; mirrored charts are already
    /// accounted for by `phys.wall_run_side`) or back to level. Call once per frame.
    pub fn update_wall_lean(&mut self, dt: f32) {
        if !self.phys.wall_run_enabled && self.wall_lean == 0.0 {
            return;
        }
        let target = if self.phys.wall_running { self.phys.wall_run_side * Self::WALL_LEAN_MAX } else { 0.0 };
        self.wall_lean += (target - self.wall_lean) * (9.0 * dt).clamp(0.0, 1.0);
        if target == 0.0 && self.wall_lean.abs() < 1.0e-4 {
            self.wall_lean = 0.0;
        }
    }

    pub fn camera(&self, _world: &World) -> Camera {
        let bob_z = if self.phys.grounded { (self.bob_phase.sin() * 0.016) * self.comfort_bob_scale } else { 0.0 };
        let roll =
            if self.phys.grounded { ((self.bob_phase * 0.5).cos() * 0.008) * self.comfort_bob_scale } else { 0.0 };
        let roll = if self.wall_lean == 0.0 { roll } else { roll + self.wall_lean };
        Camera {
            cell: self.pose.cell,
            pos: [self.pose.x, self.pose.y, self.phys.z + self.eye_z_current + bob_z],
            yaw: self.pose.yaw,
            pitch: self.pitch,
            roll,
            mirror: self.pose.mirror,
            fov_y: self.eye_fov(),
        }
    }

    /// Battery used per second while the flashlight is on: [`CharacterController::battery_drain`]
    /// when draining is on and the rate is finite and positive, else 0.
    fn effective_battery_drain(&self) -> f32 {
        if self.battery_drains && self.battery_drain.is_finite() && self.battery_drain > 0.0 {
            self.battery_drain
        } else {
            0.0
        }
    }

    /// Seconds of flashlight the battery still holds at the current drain rate; infinite when
    /// the flashlight does not use the battery (draining off, or a rate that uses nothing).
    pub fn battery_seconds(&self) -> f32 {
        let rate = self.effective_battery_drain();
        if rate > 0.0 { self.battery.max(0.0) / rate } else { f32::INFINITY }
    }

    /// Vertical field of view of the eye: 64 degrees divided by the zoom (1..=3), kept within
    /// 0.30..=1.45 rad.
    fn eye_fov(&self) -> f32 {
        let base_fov = 64.0_f32.to_radians();
        (base_fov / self.zoom.clamp(1.0, 3.0)).clamp(0.30, 1.45)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AiBehaviorState {
    Patrol,
    Investigate,
    Chase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActorArchetype {
    StaticProp,
    AnimatedProp,
    StalkerAi,
    DefenseTurret,
}

#[derive(Clone, Debug)]
pub struct Actor {
    pub id: String,
    pub archetype: ActorArchetype,
    pub pose: Pose,
    pub z_offset: f32,
    pub scale: f32,
    pub mesh_asset: Option<String>,
    pub tag: Option<String>,
    /// Name shown to the player (prompt, `collected` / `activated` messages, `shooter_name`);
    /// `None` uses the id. From `ActorSpawnDef::display_name`. See [`Actor::display_label`].
    pub display_name: Option<String>,
    /// Whole label of the interaction prompt (e.g. `"Hold to pet"`); `None` = `Collect <name>` /
    /// `Interact with <name>`. From `ActorSpawnDef::interact_prompt`.
    pub interact_prompt: Option<String>,
    /// How near (cells, straight line in the player's view) the player must be to interact with
    /// this actor or be offered its prompt; a clear line from the player's eye to the actor is
    /// needed as well. From `ActorSpawnDef::interact_radius` (default
    /// [`DEFAULT_ACTOR_INTERACT_RADIUS`]); a game may change it at run time.
    pub interact_radius: f32,
    pub anim_time: f32,
    /// Animation clip of `mesh_asset` to play, by name (`None` = clip 0). An unknown name plays
    /// clip 0 and is reported once in [`GameSession::setup_warnings`].
    pub anim_clip: Option<String>,
    pub highlight_timer: f32,
    pub alive: bool,
    pub health: f32,
    pub max_health: f32,
    pub destructible: bool,
    pub explosive_radius: f32,
    pub explosive_force: f32,
    pub body_id: Option<BodyId>,
    pub ai_state: AiBehaviorState,
    pub ai_target_cell: Option<CellId>,
    pub ai_cooldown: f32,
    /// Speeds, hearing, catch margin and threat range of a [`ActorArchetype::StalkerAi`] (from
    /// `ActorSpawnDef::stalker`); other archetypes ignore it. Read every step, so a game may change
    /// it at run time (`actor.stalker.chase_speed += 0.2`). Negative or non-finite speeds and catch
    /// margins act as 0.
    pub stalker: StalkerTuning,
    /// Seconds since a chasing stalker last saw its target (AI state).
    pub lost_sight_secs: f32,
    /// Edge of the current cell the stalker entered through while patrolling (AI state).
    pub patrol_from: Option<u8>,
    /// Patrol choices made so far (AI state): part of the patrol hash, so the wander does not settle
    /// into a short loop, and bumped to re-pick when the stalker is stuck.
    pub patrol_steps: u32,
    /// Seconds the stalker has not moved while trying to (AI state).
    pub stuck_secs: f32,
    /// Doors of the current cell (bit `e` for edge `e`) a stalker heading for a goal got stuck
    /// trying to reach for 1 s (AI state): the door choice skips them while another door leads
    /// toward the goal. Cleared when it changes cell, and when every such door is in it.
    pub blocked_doors: u8,
    /// Pitch and roll of the mesh after `pose.yaw` (from `ActorSpawnDef::pitch` / `roll`).
    /// Visual only: the physics body does not tilt.
    pub tilt: MeshTilt,
    /// Colour multiplied into the mesh's base colour (default `[1.0; 3]`; see
    /// `MeshPlacement::tint`): a damage flash, team colours, variety between copies of one mesh.
    pub tint: [f32; 3],
    /// Opacity of the mesh in `0.0..=1.0` (default `1.0`; see `MeshPlacement::opacity`). Visual
    /// only: the collider stays.
    pub opacity: f32,
    /// The mesh's glowing parts light the scene (default `true`, from
    /// `ActorSpawnDef::emits_light`). `false`: in physical shading no area light is fitted from
    /// this actor's mesh and its glow adds no bounce light; it is still seen glowing
    /// (`MeshPlacement::emits_light`).
    pub emits_light: bool,
    /// `Some` makes this actor a first-person view model (a held weapon, arms): the engine
    /// places it in front of the player's camera every frame in
    /// [`GameSession::build_visual_entities`], so `pose` and `z_offset` are ignored; it is drawn
    /// over walls, casts no shadow, is in no reflection and has no motion blur under TSR. A view
    /// model has no physics body (one it had is removed first thing in the next step, before
    /// physics, projectiles and blasts run), cannot be interacted
    /// with, pushed or hit by projectiles, and runs no archetype behaviour.
    pub view_model: Option<ViewModelMount>,
    /// `Some` attaches this actor's mesh to another view-model actor (an arm on the tool it
    /// holds): it is placed in the parent's model frame every frame, so it follows the parent's
    /// mount as one rigid piece, is drawn in the parent holder's view, and is a view model in
    /// every other respect ([`Actor::is_view_model`]). Ignored when `view_model` is `Some`.
    /// While the parent is missing, dead or not a view model, it is not drawn.
    pub view_model_parent: Option<ViewModelAttach>,
    /// In which split-screen views the actor is drawn (default: every view). Used by
    /// [`GameSession::build_visual_entities_for_view`].
    pub view_visibility: ViewVisibility,
}

/// Which local players' views draw an [`Actor`] (split-screen). First-person view models are
/// `OnlyIn(player)`; a third-person stand-in for a player is `HiddenIn(player)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewVisibility {
    /// Drawn in every view (the default).
    #[default]
    All,
    /// Drawn only in this player's view.
    OnlyIn(u8),
    /// Drawn in every view except this player's.
    HiddenIn(u8),
}

impl ViewVisibility {
    /// Whether a thing with this visibility is drawn in the view of player `view`.
    pub fn visible_in(self, view: usize) -> bool {
        match self {
            Self::All => true,
            Self::OnlyIn(p) => p as usize == view,
            Self::HiddenIn(p) => p as usize != view,
        }
    }
}

/// Where a view-model actor sits relative to a player's camera (see [`Actor::view_model`]).
/// Offsets follow the camera as it turns, pitches, rolls and crosses portals; in a mirrored
/// chart they are mirrored with the view, so the model looks the same on screen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewModelMount {
    /// Cells along the view direction (keep it within `manifold_assets::VIEW_MODEL_REACH`).
    pub forward: f32,
    /// Cells toward the right edge of the screen.
    pub right: f32,
    /// Cells toward the top edge of the screen.
    pub up: f32,
    /// Radians added to the camera yaw; positive turns the model toward the screen's left.
    pub yaw: f32,
    /// Radians added to the camera pitch (positive tips the model's front up).
    pub pitch: f32,
    /// Radians added to the camera roll (positive raises the model's right side).
    pub roll: f32,
    /// Which local player holds it (0 = `GameSession::player`, `i` = guest `i`): the model is
    /// placed from that player's camera and drawn only in that player's view
    /// ([`GameSession::build_visual_entities_for_view`]); a mount for a player who is not in
    /// the session is not drawn.
    pub player: usize,
}

impl Default for ViewModelMount {
    /// Lower right of the view, a little ahead of the eye, facing where the camera looks.
    fn default() -> Self {
        Self { forward: 0.3, right: 0.12, up: -0.12, yaw: 0.0, pitch: 0.0, roll: 0.0, player: 0 }
    }
}

impl ViewModelMount {
    /// Pose (in `camera.cell`), absolute height and tilt of a model held by `camera`.
    ///
    /// The mount's yaw, pitch and roll are applied in the camera's own frame (forward, screen
    /// left, screen up) and the result is carried into the chart by the camera basis, so the
    /// model keeps the same orientation on screen at any camera pitch and roll. A mount without
    /// angles copies the camera's yaw, pitch and roll exactly.
    pub fn place(&self, camera: &Camera) -> (Pose, f32, MeshTilt) {
        let (f, r, u) = camera.basis();
        let p = [0, 1, 2].map(|k| camera.pos[k] + f[k] * self.forward + r[k] * self.right + u[k] * self.up);
        let (yaw, tilt) = if self.yaw == 0.0 && self.pitch == 0.0 && self.roll == 0.0 {
            (camera.yaw, MeshTilt::new(camera.pitch, camera.roll))
        } else {
            // Screen left is `-r` (the mirrored right in a mirrored chart), so the composed axes
            // have the chart's handedness and the model is the mirror image there.
            let to_chart = |a: [f32; 3]| [0, 1, 2].map(|k| f[k] * a[0] - r[k] * a[1] + u[k] * a[2]);
            let [fwd, left, up] =
                manifold_assets::mesh_axes(self.yaw, MeshTilt::new(self.pitch, self.roll), false).map(to_chart);
            yaw_tilt_of_axes(fwd, left, up)
        };
        let pose = Pose { cell: camera.cell, x: p[0], y: p[1], yaw, mirror: camera.mirror };
        (pose, p[2], tilt)
    }
}

/// Clip of the LOD level `drawn` that stands for clip `clip` of `source`: the same index on the
/// same mesh, else the clip of the same name, else clip 0.
fn lod_clip(source: &manifold_assets::MeshAsset, drawn: &manifold_assets::MeshAsset, clip: usize) -> usize {
    if std::ptr::eq(source, drawn) {
        return clip;
    }
    source.clip_name(clip).and_then(|name| drawn.clip_index(name)).unwrap_or(0)
}

/// Key in the session's warned set for `extra_meshes` handles of another registry.
const STALE_MESH_HANDLE: &str = "<mesh handle of another registry>";

/// A mesh the game draws this frame without an `Actor` (see `GameSession::extra_meshes`).
/// Build it with `..ExtraMesh::default()`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtraMesh {
    /// Mesh id in the session's `AssetRegistry`; an unknown id is not drawn and is reported once
    /// in [`GameSession::setup_warnings`] by the next step. Ignored (leave it empty) when `mesh`
    /// is set.
    pub mesh_id: String,
    /// The mesh as a handle from `session.assets.mesh_handle(id)`, instead of `mesh_id`: `Copy`,
    /// so a list rebuilt every frame allocates no `String` per entry (see
    /// [`ExtraMesh::with_handle`]). A handle from another registry is not drawn and is reported
    /// once in [`GameSession::setup_warnings`].
    pub mesh: Option<manifold_assets::MeshHandle>,
    /// Position, yaw and mirror state in this world (`pose.cell` is the chart of `z`).
    pub pose: Pose,
    /// Height above the floor at the pose, or (with `absolute_z`) absolute in the pose's chart.
    pub z: f32,
    pub absolute_z: bool,
    /// Casts shadows from area lights and the sun (default `true`). `false` lets shadow rays pass
    /// through it (foliage cards, small clutter); camera, reflection and GI rays still see it.
    pub casts_shadow: bool,
    /// Which rays see this mesh (default [`manifold_assets::bvh::RayMask::ALL`]). The three ray
    /// kinds are independent: each bit hides the mesh from its own rays only. `casts_shadow:
    /// false` and `ray_mask.shadow: false` both disable shadows; `secondary: false`
    /// (`RayMask::NO_SECONDARY`) hides it from reflection, GI and probe rays; `primary: false`
    /// hides it from the camera only (`RayMask::NO_PRIMARY`: shadow and secondary rays still see
    /// it). A shadow-only stand-in is `RayMask::SHADOW_ONLY` (primary and secondary off), and a
    /// mask with every ray off draws nothing. See *Ray masks and cheap stand-ins* in AGENTS.md.
    pub ray_mask: manifold_assets::bvh::RayMask,
    /// The mesh's glowing parts light the scene (default `true`). `false`: in physical shading
    /// no area light is fitted from this mesh and its glow adds no bounce light; it is still
    /// seen glowing, also in sharp reflections (`MeshPlacement::emits_light`).
    pub emits_light: bool,
    /// Uniform scale (default 1.0).
    pub scale: f32,
    /// Pitch and roll after `pose.yaw` (visual only; see [`MeshTilt`]).
    pub tilt: MeshTilt,
    /// Seconds into the animation clip (wrapped to the clip's length).
    pub anim_time: f32,
    /// Animation clip by name (`None` = clip 0; an unknown name plays clip 0 and is reported once
    /// in [`GameSession::setup_warnings`]).
    pub anim_clip: Option<String>,
    /// Animation clip by index (`MeshAsset::clip_index`), instead of `anim_clip` and without its
    /// `String`; wins over `anim_clip` when both are set. An index the mesh does not have plays
    /// clip 0.
    pub clip: Option<u32>,
    /// Do not draw the entry in a view whose camera is farther than this many cells from
    /// `pose` (`0.0`, the default, = always drawn). Measured horizontally from the camera to the
    /// pose, through portals ([`GameSession::view_distances`]); the mesh's own size is not
    /// added, so give large meshes a larger distance. A culled entry is gone for every ray of
    /// that view: it casts no shadow and is in no reflection. The count of entries culled in the
    /// last frame built is [`GameSession::last_extra_meshes_culled`]. The flood that measures
    /// the distances stops at [`VIEW_DISTANCE_MAX_CELLS`] (16,384) cell images, breadth first by
    /// portal steps: an entry in a cell left out by that cap counts as beyond the distance and
    /// is culled even when it is within it (a mesh LOD chain falls to its last level for it too).
    /// In an open grid about `pi * distance^2` cells lie within the distance, so the cap bites
    /// from a distance of about 70 cells. A game with a larger world keeps its distances below
    /// that, or culls by its own measure (`cull_distance: 0.0`, and it leaves such entries out
    /// of the list itself).
    pub cull_distance: f32,
    /// Follow the mesh's LOD chain (`AssetRegistry::set_mesh_lods`, `lods` in `assets.toml`):
    /// draw the level that applies at the distance from the view's camera (default `true`).
    /// `false` always draws the mesh named.
    pub lod: bool,
    pub highlighted: bool,
    /// Colour multiplied into the mesh's base colour (default `[1.0; 3]`, no change): each
    /// component is `0.0..=2.0` and multiplies the sRGB-encoded base colour, clamped to a valid
    /// albedo (see `MeshPlacement::tint`). `[1.0, 0.35, 0.35]` reddens, `[0.4; 3]` darkens.
    pub tint: [f32; 3],
    /// Opacity in `0.0..=1.0` (default `1.0`). Below 1 the camera sees a stochastic cut-out that
    /// TSR blends into a steady, slightly grainy translucency; shadows, reflections and GI treat the mesh
    /// as solid from `0.5` up and as absent below (see `MeshPlacement::opacity`). `0.0` draws
    /// nothing.
    pub opacity: f32,
    /// Split-screen views that draw it (default every view).
    pub view_visibility: ViewVisibility,
    /// Persistent entity key for per-object motion vectors (`0` = untracked/static, default).
    ///
    /// Give each moving entry its own non-zero key, the same every frame and unique among the
    /// frame's entries. The engine assigns no keys itself (actors, NPCs and avatars are untracked),
    /// so only a game's own keys can clash. Two
    /// entries with one key are told apart only by mesh and, for the same mesh in one cell, by the
    /// nearest previous position, and animated copies of one mesh under one key share one previous
    /// shape: a clash gives wrong motion vectors (smearing), never a crash. A keyed animated entry
    /// gets a posed copy of its own instead of sharing one with entries at the same clip and time.
    pub motion_key: u64,
}

impl Default for ExtraMesh {
    fn default() -> Self {
        Self {
            mesh_id: String::new(),
            mesh: None,
            pose: Pose::new(0, 0.5, 0.5, 0.0),
            z: 0.0,
            absolute_z: false,
            casts_shadow: true,
            ray_mask: manifold_assets::bvh::RayMask::ALL,
            emits_light: true,
            scale: 1.0,
            tilt: MeshTilt::NONE,
            anim_time: 0.0,
            anim_clip: None,
            clip: None,
            cull_distance: 0.0,
            lod: true,
            highlighted: false,
            tint: [1.0; 3],
            opacity: 1.0,
            view_visibility: ViewVisibility::All,
            motion_key: 0,
        }
    }
}

impl ExtraMesh {
    /// An entry drawing the mesh behind `mesh` (from `session.assets.mesh_handle(id)`) at `pose`,
    /// with every other field at its default and no heap allocation.
    pub fn with_handle(mesh: manifold_assets::MeshHandle, pose: Pose) -> Self {
        Self { mesh: Some(mesh), pose, ..Self::default() }
    }
}

/// Yaw and tilt whose [`manifold_assets::mesh_axes`] are `fwd`, `left`, `up` (orthonormal, of
/// either handedness): pitch in `-pi/2..=pi/2`. With `fwd` vertical, roll is taken as zero and
/// the yaw comes from `up`.
fn yaw_tilt_of_axes(fwd: [f32; 3], left: [f32; 3], up: [f32; 3]) -> (f32, MeshTilt) {
    let h = fwd[0].hypot(fwd[1]);
    let pitch = fwd[2].atan2(h);
    if h > 1e-6 {
        (fwd[1].atan2(fwd[0]), MeshTilt::new(pitch, (-left[2]).atan2(up[2])))
    } else {
        // Nose straight up (or down): up = -sin(pitch) * (cos yaw, sin yaw, 0).
        let s = -pitch.signum();
        ((s * up[1]).atan2(s * up[0]), MeshTilt::new(pitch, 0.0))
    }
}

/// Whether a stalker in `cell` heading for `goal` may go through door `e`: a walkable kind
/// (`pass_walk`: no vents) and `can_walk` (not the arrival side of a one-way door, not into a void
/// cell, no step, drop or ceiling it cannot pass, no prop it cannot stand beside just inside the
/// door). Into the goal cell itself `can_walk_past_props` is used instead, so a player standing
/// beside a desk or rack, or an investigated cell holding one, is still reached (the stalker moves
/// with `try_move`, which decides whether it fits past the prop). On its way through, the route
/// goes round prop cells: it steers straight at the next door; inside a prop cell, a door it
/// cannot reach past the prop is given up after 1 s for the next best one
/// ([`Actor::blocked_doors`]), and it does not walk round a prop to reach a player in the same
/// cell. `goal = None` (patrol) never enters such a cell.
fn stalker_can_step(world: &World, cell: CellId, e: u8, goal: Option<CellId>) -> bool {
    let edge = &world.cell(cell).edges[e as usize];
    pass_walk(edge)
        && if goal == Some(edge.to) { can_walk_past_props(world, cell, e) } else { can_walk(world, cell, e) }
}

/// Walk distances to `to` over the edges a stalker heading for `to` can take
/// ([`stalker_can_step`]: no vents, not the arrival side of a one-way door, prop cells only as
/// the goal). `u32::MAX` = unreachable.
fn stalker_distances_to(world: &World, to: CellId) -> Vec<u32> {
    let mut back: Vec<Vec<CellId>> = vec![Vec::new(); world.len()];
    for c in 0..world.len() as CellId {
        for e in 0..4u8 {
            let edge = &world.cell(c).edges[e as usize];
            if stalker_can_step(world, c, e, Some(to)) {
                back[edge.to as usize].push(c);
            }
        }
    }
    let mut dist = vec![u32::MAX; world.len()];
    let mut queue = VecDeque::new();
    if (to as usize) < world.len() {
        dist[to as usize] = 0;
        queue.push_back(to);
    }
    while let Some(c) = queue.pop_front() {
        for &p in &back[c as usize] {
            if dist[p as usize] == u32::MAX {
                dist[p as usize] = dist[c as usize] + 1;
                queue.push_back(p);
            }
        }
    }
    dist
}

/// A game-set stalker speed or margin as used: negative and non-finite values act as 0.
fn non_negative(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

/// The door a patrolling stalker heads for in its cell: one it can walk through
/// ([`stalker_can_step`]), not the one it came in by (`patrol_from`) unless that is the only
/// one. The pick is a hash of the cell, the actor id, `patrol_steps` and `patrol_from` (no `Rng`):
/// the same every frame in this cell, new after each crossing and each stuck re-pick. `None` =
/// no door (it stands still).
fn patrol_door(world: &World, actor: &Actor) -> Option<u8> {
    let here = actor.pose.cell;
    let mut doors = [0u8; 4];
    let mut n = 0;
    for e in 0..4u8 {
        if stalker_can_step(world, here, e, None) {
            doors[n] = e;
            n += 1;
        }
    }
    if n > 1
        && let Some(k) = doors[..n].iter().position(|&e| Some(e) == actor.patrol_from)
    {
        doors.copy_within(k + 1..n, k);
        n -= 1;
    }
    if n == 0 {
        return None;
    }
    // FNV-1a of the id: a stable per-actor salt.
    let id_hash = actor.id.bytes().fold(0x811C_9DC5u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193));
    let salt = id_hash ^ actor.patrol_steps.wrapping_mul(0x9E37_79B9) ^ actor.patrol_from.unwrap_or(4) as u32;
    Some(doors[hash2(here, salt) as usize % n])
}

impl Actor {
    pub fn from_spawn_def(def: &ActorSpawnDef) -> Self {
        let archetype = match def.archetype.as_str() {
            "stalker_ai" | "hostile" | "enemy" => ActorArchetype::StalkerAi,
            "turret" | "defense_turret" => ActorArchetype::DefenseTurret,
            "static_prop" | "static" => ActorArchetype::StaticProp,
            _ => {
                if def.tag.as_deref() == Some("turret") || def.mesh_asset.as_deref() == Some("defense_turret") {
                    ActorArchetype::DefenseTurret
                } else {
                    ActorArchetype::AnimatedProp
                }
            }
        };

        let mesh_str = def.mesh_asset.as_deref().unwrap_or("");
        let mut health = def.physics.health;
        let mut destructible = def.physics.destructible;
        let mut explosive_radius = def.physics.explosive_radius;
        let mut explosive_force = def.physics.explosive_force;

        if health <= 0.0 {
            if mesh_str == "explosive_barrel" {
                health = 25.0;
                destructible = true;
                explosive_radius = explosive_radius.max(3.2);
                explosive_force = explosive_force.max(18.0);
            } else if archetype == ActorArchetype::DefenseTurret {
                health = 60.0;
                destructible = true;
                explosive_radius = explosive_radius.max(2.0);
                explosive_force = explosive_force.max(10.0);
            } else if archetype == ActorArchetype::StalkerAi {
                health = 120.0;
                destructible = true;
            }
        }

        Self {
            id: def.id.clone(),
            archetype,
            pose: def.pose,
            z_offset: def.z_offset,
            scale: def.scale,
            mesh_asset: def.mesh_asset.clone(),
            tag: def.tag.clone(),
            display_name: def.display_name.clone(),
            interact_prompt: def.interact_prompt.clone(),
            interact_radius: def
                .interact_radius
                .filter(|r| r.is_finite() && *r > 0.0)
                .unwrap_or(DEFAULT_ACTOR_INTERACT_RADIUS),
            anim_time: 0.0,
            highlight_timer: 0.0,
            alive: true,
            health,
            max_health: health,
            destructible,
            explosive_radius,
            explosive_force,
            body_id: None,
            ai_state: AiBehaviorState::Patrol,
            ai_target_cell: None,
            ai_cooldown: 1.0,
            stalker: def.stalker.clone(),
            lost_sight_secs: 0.0,
            patrol_from: None,
            patrol_steps: 0,
            stuck_secs: 0.0,
            blocked_doors: 0,
            anim_clip: None,
            tilt: MeshTilt::new(def.pitch, def.roll),
            tint: [1.0; 3],
            opacity: 1.0,
            emits_light: def.emits_light,
            view_model: None,
            view_model_parent: None,
            view_visibility: ViewVisibility::All,
        }
    }

    /// The name the player sees: `display_name`, or the id when it is unset.
    pub fn display_label(&self) -> String {
        self.display_name.clone().unwrap_or_else(|| self.id.clone())
    }
}

/// Live runtime state of a declarative lockable/openable door in the world.
#[derive(Clone, Debug)]
pub struct DoorState {
    pub def: DoorSpawnDef,
}

#[derive(Clone, Debug)]
struct RuleState {
    def: EventRuleDef,
    fired: bool,
    /// Last value of a state condition (`OnItemCollected`, `OnQuestCompleted`), so they fire on
    /// the frame the state becomes true instead of on every frame while it holds.
    last_state: bool,
}

/// Optional look of a runtime portal opened with [`GameSession::open_portal_with`]: a wall
/// material override and a glowing frame tint for each of its two mouths, so a portal gun can
/// colour its portals differently. `None` keeps whatever visuals that wall already has, and
/// `PortalStyle::default()` means "look like an ordinary opening". Closing the portal restores
/// the walls' previous visuals.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct PortalStyle {
    /// Visuals of the mouth on edge `a` (the first edge passed to `open_portal_with`).
    pub mouth_a: Option<EdgeVisuals>,
    /// Visuals of the mouth on edge `b`.
    pub mouth_b: Option<EdgeVisuals>,
}

impl PortalStyle {
    /// Both mouths get a frame glowing in `rgb` (linear, `0..1`) at `strength`
    /// (`0..EDGE_TINT_MAX_STRENGTH`).
    pub fn tinted(rgb_a: [f32; 3], rgb_b: [f32; 3], strength: f32) -> Self {
        let mouth = |rgb| Some(EdgeVisuals { wall_mat: None, frame_tint: Some(FrameTint { rgb, strength }) });
        Self { mouth_a: mouth(rgb_a), mouth_b: mouth(rgb_b) }
    }
}

/// A positional sound effect queued by [`GameSession::play_sfx_at`], already resolved relative to
/// the listener ([`GameSession::listener_pose`]: the player, or view 0's game camera when one is
/// set) through portals (`pan` -1 = left .. 1 = right, `distance` in cells).
#[derive(Clone, Debug, PartialEq)]
pub struct PositionalSfx {
    pub slug: String,
    pub pan: f32,
    pub distance: f32,
    pub gain: f32,
    /// Playback rate: `1` as recorded, `2` an octave up and twice as fast (clamped to
    /// `0.25..=4.0` when played).
    pub pitch: f32,
}

/// Restorable copy of everything a [`GameSession`] simulates (world edits, lighting, player,
/// physics, actors, NPCs, doors, quests, inventory, rule progress, RNG). Taken with
/// [`GameSession::capture_state`] and put back with [`GameSession::restore_state`].
#[derive(Clone, Debug)]
pub struct SessionState {
    world: World,
    light_bake: LightBake,
    gpu_cells: Vec<GpuCell>,
    player: CharacterController,
    physics: PhysicsWorld,
    actors: Vec<Actor>,
    npcs: Vec<NpcEntity>,
    quests: Vec<QuestEntry>,
    doors: Vec<DoorState>,
    dynamic_lights: Vec<DynamicLightDef>,
    rules: Vec<RuleState>,
    rules_started: bool,
    collected_items: BTreeSet<String>,
    rng: Rng,
    elapsed_secs: f32,
    director_timer: f32,
    hud_objective: String,
    placed_decals: Vec<PlacedDecal>,
    placed_decal_meta: Vec<PlacedDecalMeta>,
    next_decal_id: u64,
    guests: Vec<CharacterController>,
    /// Runtime audio emitters and the combat timer (see `SessionAudio::checkpoint`).
    audio: SessionAudio,
}

impl SessionState {
    /// Local guests (players 1..) when the state was captured.
    pub fn guest_count(&self) -> usize {
        self.guests.len()
    }
    /// Items the player held when the state was captured.
    pub fn collected_items(&self) -> &BTreeSet<String> {
        &self.collected_items
    }
    /// Player health when the state was captured.
    pub fn player_health(&self) -> f32 {
        self.player.health
    }
}

/// Default [`GameSession::particle_budget`]: three quarters of
/// [`MAX_SPRITES`](manifold_core::view::MAX_SPRITES), leaving the rest for characters,
/// projectiles, debris and markers.
pub const DEFAULT_PARTICLE_BUDGET: usize = manifold_core::view::MAX_SPRITES * 3 / 4;

/// Default [`Actor::interact_radius`]: how near, in cells, the player must be to interact with
/// an actor whose `ActorSpawnDef::interact_radius` is not set.
pub const DEFAULT_ACTOR_INTERACT_RADIUS: f32 = 1.65;

/// With [`GameSession::interact_by_gaze`], the largest angle in radians between a player's view
/// direction and the direction from the eye to an NPC or actor for it to be the target.
pub const INTERACT_GAZE_MAX_ANGLE: f32 = 0.6;

/// Meshes whose actors are pushable by default (`ActorPhysicsDef::pushable` unset): a dynamic
/// 15 kg body with restitution 0.28 (unless `mass` / `restitution` are set) that the player can
/// shove and pick up.
pub const DEFAULT_PUSHABLE_MESHES: &[&str] =
    &["cargo_crate", "oil_drum", "explosive_barrel", "traffic_cone", "wooden_pallet"];

/// An actor's collider from `def.physics`: a box when `half_extents` is set, else a cylinder
/// whose `radius` / `height` come from the keys when set and otherwise from the automatic rule
/// (`0.20 * scale` clamped to `0.10..=0.34`; `target_h`, the mesh height times scale, clamped to
/// `0.24..=1.35`). Bad values, keys the box makes moot and a box the player meets only near its
/// centre (not [`manifold_physics::player_body_fully_seen`]; the box is still used) are reported
/// in `warnings`.
fn actor_collider_shape(def: &ActorSpawnDef, target_h: f32, warnings: &mut Vec<String>) -> ColliderShape {
    let p = &def.physics;
    let positive = |v: f32| v.is_finite() && v > 0.0;
    if p.half_extents != [0.0; 3] {
        if p.half_extents.iter().all(|&v| positive(v)) {
            if p.radius != 0.0 || p.height != 0.0 {
                warnings.push(format!(
                    "actor '{}': physics.radius and physics.height are ignored because \
                     physics.half_extents is set",
                    def.id
                ));
            }
            let shape = ColliderShape::Box { half_extents: p.half_extents };
            // The box is still used; the player meets it only near its centre's cell.
            if !manifold_physics::player_body_fully_seen(&shape, BODY_R) {
                warnings.push(format!(
                    "actor '{}': physics.half_extents {:?} has a half diagonal of {:.2} cells; \
                     the player meets it only within {} portal steps of its centre's cell (a \
                     half diagonal up to {:.2} cells is seen in full): split it into several \
                     actors",
                    def.id,
                    p.half_extents,
                    p.half_extents[0].hypot(p.half_extents[1]),
                    manifold_physics::MAX_PLAYER_BODY_STEPS,
                    manifold_physics::MAX_PLAYER_BODY_REACH - BODY_R
                ));
            }
            return shape;
        }
        warnings.push(format!(
            "actor '{}': physics.half_extents {:?} needs three positive numbers; using the \
             automatic collider",
            def.id, p.half_extents
        ));
    }
    let mut key = |name: &str, v: f32, auto: f32| {
        if v == 0.0 {
            auto
        } else if positive(v) {
            v
        } else {
            warnings.push(format!(
                "actor '{}': physics.{name} {v} is not a positive number; using the automatic \
                 collider",
                def.id
            ));
            auto
        }
    };
    let radius = key("radius", p.radius, (0.20 * def.scale).clamp(0.10, 0.34));
    let height = key("height", p.height, target_h.clamp(0.24, 1.35));
    ColliderShape::Cylinder { radius, height }
}

/// What an interact press reaches: `GameSession::npcs[i]` or `GameSession::actors[i]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InteractTarget {
    Npc(usize),
    Actor(usize),
}

/// Portal-aware 3D VFX particle rendered via GPU billboard sprites.
#[derive(Clone, Debug)]
pub struct Particle {
    pub pose: Pose,
    pub z: f32,
    pub vel: [f32; 3],
    pub kind: u8,
    pub radius: f32,
    pub age: f32,
    pub lifetime: f32,
    pub gravity_scale: f32,
    pub glow: f32,
    /// Colour multiplied into the particle's sprite (albedo and glow); white = as drawn.
    /// See [`GameSession::spawn_particle_burst_tinted`].
    pub tint: [f32; 3],
}

/// Keys of the engine's own HUD messages (see [`BuiltinMessages`]); a key's default template is
/// what [`BuiltinMessages::template`] returns for it while it is not overridden.
pub const BUILTIN_MESSAGE_KEYS: &[&str] = &[
    "collected",
    "activated",
    "requires_item",
    "quest_started",
    "quest_completed",
    "mirror_crossed",
    "exit_reached",
    "prop_launched",
    "door_opened",
    "door_locked_key",
    "door_locked",
    "hold_fire",
    "hit_by",
    "level_loaded",
    "level_reloaded",
    "checkpoint_restored",
    "checkpoint_saved",
    "checkpoint_refused",
    "checkpoint_unavailable",
    "music_muted",
    "music_unmuted",
];

/// Default template of each key of [`BUILTIN_MESSAGE_KEYS`], in the same order.
const BUILTIN_MESSAGE_DEFAULTS: &[&str] = &[
    "COLLECTED {name}",
    "ACTIVATED {name}",
    "REQUIRES ITEM: {item}",
    "QUEST STARTED: {title}",
    "QUEST COMPLETED: {quest}",
    "SPATIAL CHIRALITY INVERTED [MIRROR PORTAL]",
    "EXIT REACHED - LEVEL COMPLETE",
    "PROP LAUNCHED",
    "OPENED DOOR '{door}'",
    "LOCKED — REQUIRES '{item}'",
    "LOCKED",
    "HOLD FIRE — {name} IS {disposition}",
    "{player}HIT BY {shooter} (-{damage} HP)",
    "LOADED [{index}/{count}] {title}",
    "HOT-RELOADED '{level}'",
    "CHECKPOINT RESTORED",
    "CHECKPOINT SAVED [F5]",
    "CHECKPOINTS ARE SAVED ONLY WHILE PLAYING",
    "CHECKPOINTS NEED A LEVEL MANAGER",
    "AUDIO CENTER: MUSIC MUTED [M]",
    "AUDIO CENTER: MUSIC ACTIVE [M]",
];
const _: () = assert!(BUILTIN_MESSAGE_KEYS.len() == BUILTIN_MESSAGE_DEFAULTS.len());

/// Texts of the messages the engine shows by itself (pickups, doors, mirror crossings, the exit,
/// level loads, checkpoints, ...), by key of [`BUILTIN_MESSAGE_KEYS`]. `{name}`-style placeholders
/// are filled in when the message is shown. Messages a game or a blueprint rule shows
/// ([`GameSession::show_message`], `ShowMessage` actions) are not built-in and never filtered.
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltinMessages {
    /// `false`: no built-in message is shown (default `true`).
    pub enabled: bool,
    /// Replacement templates by key; an empty template hides that message.
    pub overrides: BTreeMap<String, String>,
}

impl Default for BuiltinMessages {
    fn default() -> Self {
        Self { enabled: true, overrides: BTreeMap::new() }
    }
}

impl BuiltinMessages {
    fn check_key(key: &str) -> Result<(), String> {
        if BUILTIN_MESSAGE_KEYS.contains(&key) {
            Ok(())
        } else {
            Err(format!("unknown built-in message '{key}' (known: {})", BUILTIN_MESSAGE_KEYS.join(", ")))
        }
    }

    /// Replace the template of `key`. Unknown keys are an error listing the known ones.
    pub fn set(&mut self, key: &str, template: impl Into<String>) -> Result<(), String> {
        Self::check_key(key)?;
        self.overrides.insert(key.to_string(), template.into());
        Ok(())
    }

    /// Hide message `key` (same as `set(key, "")`).
    pub fn hide(&mut self, key: &str) -> Result<(), String> {
        self.set(key, "")
    }

    /// The template in use for `key` (override or default); `None` for an unknown key.
    pub fn template(&self, key: &str) -> Option<&str> {
        let i = BUILTIN_MESSAGE_KEYS.iter().position(|k| *k == key)?;
        Some(self.overrides.get(key).map(String::as_str).unwrap_or(BUILTIN_MESSAGE_DEFAULTS[i]))
    }
}

/// Fill `{name}` placeholders of `template` from `vars` in one pass: substituted text is never
/// scanned again, and a placeholder not in `vars` stays as written.
fn fill_message_template(template: &str, vars: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let value = after.find('}').and_then(|close| {
            let name = &after[..close];
            vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v, close))
        });
        match value {
            Some((v, close)) => {
                out.push_str(v);
                rest = &after[close + 1..];
            }
            None => {
                out.push('{');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Identifies a decal placed with [`GameSession::place_decal`] or [`GameSession::stamp_decal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DecalHandle(pub u64);

/// What [`GameSession::stamp_decal`] puts where something hit: the decal id (built-in
/// `consts::decal::*` or `AssetRegistry::add_decal`), its size in cells (square), rotation
/// (radians, counter-clockwise as seen), tint (`rgb` x image, `w` = opacity) and optional
/// lifetime in seconds (it fades out over the last [`DECAL_FADE_SECS`], or the last half of a
/// shorter lifetime).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecalStamp {
    pub decal: u8,
    pub size: f32,
    pub rotation: f32,
    pub tint: [f32; 4],
    pub lifetime: Option<f32>,
}

impl Default for DecalStamp {
    fn default() -> Self {
        Self { decal: decal::SCORCH_MARK, size: 0.12, rotation: 0.0, tint: [1.0; 4], lifetime: None }
    }
}

/// Seconds over which a placed decal with a lifetime fades out before it is removed.
pub const DECAL_FADE_SECS: f32 = 1.0;

/// Longest hearing range (cells) of [`GameSession::play_sfx_at`] and
/// [`GameSession::play_sound_event_at`], whatever the gain.
pub const MAX_SFX_RANGE: f32 = 64.0;

/// Bookkeeping of one placed decal (same index as `GameSession::placed_decals`).
#[derive(Clone, Debug)]
struct PlacedDecalMeta {
    id: u64,
    opacity: f32,
    lifetime: Option<f32>,
    age: f32,
}

/// Placed decals: several per cell on floors, ceilings and walls (issue #31).
impl GameSession {
    /// Place a decal (see [`PlacedDecal`] for its coordinates) and return its handle. With a
    /// `lifetime` (seconds) it fades out over the last [`DECAL_FADE_SECS`] (or the last half of a
    /// shorter lifetime) and is then removed. A cell holds at most [`MAX_DECALS_PER_CELL`] and the
    /// session [`MAX_PLACED_DECALS`]: beyond that the oldest decal (of the cell, then overall) goes.
    /// Placed decals are saved and restored with [`GameSession::capture_state`] /
    /// [`GameSession::restore_state`]; the app uploads them when [`GameSession::decals_revision`]
    /// changes.
    pub fn place_decal(&mut self, decal: PlacedDecal, lifetime: Option<f32>) -> DecalHandle {
        let id = self.next_decal_id;
        self.next_decal_id += 1;
        while self.placed_decals.iter().filter(|d| d.cell == decal.cell).count() >= MAX_DECALS_PER_CELL {
            let oldest = self.placed_decals.iter().position(|d| d.cell == decal.cell).expect("counted");
            self.placed_decals.remove(oldest);
            self.placed_decal_meta.remove(oldest);
        }
        if self.placed_decals.len() >= MAX_PLACED_DECALS {
            self.placed_decals.remove(0);
            self.placed_decal_meta.remove(0);
        }
        self.placed_decals.push(decal);
        self.placed_decal_meta.push(PlacedDecalMeta {
            id,
            opacity: decal.tint[3],
            lifetime: lifetime.map(|l| l.max(0.0)),
            age: 0.0,
        });
        self.decals_revision += 1;
        DecalHandle(id)
    }

    /// Remove a placed decal; `false` when it is already gone.
    pub fn remove_decal(&mut self, handle: DecalHandle) -> bool {
        let Some(i) = self.placed_decal_meta.iter().position(|m| m.id == handle.0) else {
            return false;
        };
        self.placed_decals.remove(i);
        self.placed_decal_meta.remove(i);
        self.decals_revision += 1;
        true
    }

    /// Remove every placed decal.
    pub fn clear_decals(&mut self) {
        if !self.placed_decals.is_empty() {
            self.placed_decals.clear();
            self.placed_decal_meta.clear();
            self.decals_revision += 1;
        }
    }

    /// The placed decals as the renderer draws them (fading ones with their current opacity),
    /// oldest first; pass them to `Renderer::upload_placed_decals` / `sync_placed_decals`.
    pub fn placed_decals(&self) -> &[PlacedDecal] {
        &self.placed_decals
    }

    /// Counter bumped whenever [`GameSession::placed_decals`] changes (placed, removed, faded,
    /// expired, restored), so the renderer uploads them only then.
    pub fn decals_revision(&self) -> u64 {
        self.decals_revision
    }

    /// Stamp `stamp` where something hit `cell` at `pos` with surface normal `normal` (both in
    /// `cell`'s chart, as in `PhysicsEvent::ProjectileHitWorld`): on the floor, the ceiling or
    /// the wall facing the normal, centred on the hit. `None` when the point is not on a floor,
    /// ceiling or wall of the cell (a prop, a pillar, a mesh, a body).
    pub fn stamp_decal(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        normal: [f32; 3],
        stamp: &DecalStamp,
    ) -> Option<DecalHandle> {
        let (surface, at) = decal_surface_at(&self.world, cell, pos, normal)?;
        let decal = PlacedDecal {
            cell,
            surface,
            pos: at,
            size: [stamp.size, stamp.size],
            rotation: stamp.rotation,
            decal: stamp.decal,
            tint: stamp.tint,
        };
        Some(self.place_decal(decal, stamp.lifetime))
    }

    /// [`GameSession::stamp_decal`] at a ray hit (`PhysicsWorld::cast_ray`); a hit on a body
    /// gives `None`.
    pub fn stamp_decal_at_hit(&mut self, hit: &PhysicsRayHit, stamp: &DecalStamp) -> Option<DecalHandle> {
        if hit.body_id.is_some() {
            return None;
        }
        self.stamp_decal(hit.cell, hit.pos, hit.normal, stamp)
    }

    /// Age decals that have a lifetime: fade them, remove the expired ones.
    fn step_placed_decals(&mut self, dt: f32) {
        let mut changed = false;
        let mut i = 0;
        while i < self.placed_decals.len() {
            let m = &mut self.placed_decal_meta[i];
            let Some(life) = m.lifetime else {
                i += 1;
                continue;
            };
            m.age += dt;
            if m.age >= life {
                self.placed_decals.remove(i);
                self.placed_decal_meta.remove(i);
                changed = true;
                continue;
            }
            let fade = DECAL_FADE_SECS.min(life * 0.5).max(1.0e-3);
            let k = ((life - m.age) / fade).min(1.0);
            let alpha = m.opacity * k;
            if alpha != self.placed_decals[i].tint[3] {
                self.placed_decals[i].tint[3] = alpha;
                changed = true;
            }
            i += 1;
        }
        if changed {
            self.decals_revision += 1;
        }
    }
}

#[derive(Clone, Debug)]
struct TransientLight {
    cell: CellId,
    pos: [f32; 3],
    color: [f32; 3],
    intensity: f32,
    radius: f32,
    age: f32,
    lifetime: f32,
}

pub struct SessionStepOut {
    pub events: Vec<GameEvent>,
    pub sound_cues: Vec<SoundCue>,
    pub dirty_cells: Vec<CellId>,
    pub threat_level: f32,
    /// One entry per event in `events`: `Some(i)` when player `i`'s own controls produced it this
    /// frame (jumping, firing and weapon events, interacting and what the interaction did,
    /// entering water, crossing a mirror portal, reaching an exit), `None` for everything the
    /// world did (NPCs, projectiles, explosions, rules, triggers).
    pub event_players: Vec<Option<usize>>,
}

/// Complete game world, 3D physics, dynamic lights, rules, particles & entity simulation session.
pub struct GameSession {
    pub world: World,
    pub light_bake: LightBake,
    pub bake_config: BakeConfig,
    pub gpu_cells: Vec<GpuCell>,
    pub assets: AssetRegistry,
    pub player: CharacterController,
    pub physics: PhysicsWorld,
    pub actors: Vec<Actor>,
    pub npcs: Vec<NpcEntity>,
    pub quests: Vec<QuestEntry>,
    pub doors: Vec<DoorState>,
    pub particles: Vec<Particle>,
    /// Meshes the game draws this frame without actors (props of its own simulation, karts, ragdoll
    /// limbs), after the actors. The poses refer to this world. The session does not change this
    /// list during play and does not save it in checkpoints; unknown mesh ids are skipped, and
    /// reported once each in [`GameSession::setup_warnings`] by the next step.
    /// [`GameSession::replace_world`] empties it (its poses name cells of the old world) and forgets
    /// which ids were reported, so a game adds its meshes again for the new world.
    pub extra_meshes: Vec<ExtraMesh>,
    /// Mesh ids of `extra_meshes` already reported as unknown.
    warned_extra_meshes: BTreeSet<String>,
    /// Entries of `extra_meshes` left out by `cull_distance` in the last frame built.
    extra_meshes_culled: std::sync::atomic::AtomicU32,
    /// Ids of attached view models already reported for a parent that cannot hold them.
    warned_view_model_parents: BTreeSet<String>,
    pub dynamic_lights: Vec<DynamicLightDef>,
    /// Every local player's flashlight: colour (linear RGB), cone (`spot_cos`), reach (`range`,
    /// cells) and strength (`candela` in physical shading, `intensity` in stylised shading).
    /// `enabled` is ignored: a player's own `flashlight_on` switches it. Default
    /// `FlashlightState::default()` (2,000 cd, a 31-degree half-angle, 12 cells); a session
    /// setting, so set it again in `on_level_loaded`.
    pub flashlight: FlashlightState,
    /// Where the first-person flashlight sits: the camera headlamp (default) or a shadow-casting
    /// spot held away from the eye. See [`FlashlightMode`].
    pub flashlight_mode: FlashlightMode,
    /// Physical shading: a cylindrical horizon backdrop (distant hills, a skyline) composited
    /// into the sky of every view, or `None` (default). `manifold-app` hands it to the renderers
    /// each frame (`Renderer::set_backdrop_shared`); replacing the `Arc` re-uploads the sky, so
    /// build it once and keep it ([`GameSession::set_backdrop`] keeps the `Arc` when given an
    /// equal image). It is not part of the world: [`GameSession::replace_world`] keeps it, a new
    /// session starts without one, and checkpoints do not save it.
    pub sky_backdrop: Option<std::sync::Arc<manifold_core::world::Backdrop>>,
    /// Physical shading, `SkyModel::Map`: the environment map of every view
    /// (`manifold_render::load_environment_hdr(path)?.prepare()`), or `None` (default; `Map`
    /// then falls back to the gradient sky). Handed over and kept like [`Self::sky_backdrop`].
    pub sky_environment: Option<std::sync::Arc<manifold_render::PreparedEnvironment>>,
    transient_lights: Vec<TransientLight>,
    rules: Vec<RuleState>,
    rules_started: bool,
    pub collected_items: BTreeSet<String>,
    pub active_dialogue: Option<(String, String)>,
    pub active_npc_dialogue: Option<ActiveNpcDialogue>,
    pub nearby_prompt: Option<UiInteractPrompt>,
    /// How the interact key and the prompt choose among the NPCs and actors in reach: `false`
    /// (default) the nearest; `true` the one closest to where the player looks (the smallest
    /// angle between the eye's view direction and the direction to it, if below
    /// [`INTERACT_GAZE_MAX_ANGLE`]; nothing otherwise).
    pub interact_by_gaze: bool,
    /// What reaching an exit does. `true` (default): walking into an exit edge or using its panel
    /// ends the level (status [`GameStatus::Victory`], [`GameEvent::ExitReached`], the objective
    /// chime and the built-in `exit_reached` message). `false`: it only emits
    /// [`GameEvent::ExitReached`] (once per touch and player while walking into it, and on every
    /// press at the panel) and, for a touch, the objective chime; the status stays `Playing`, no
    /// message is shown, and the game decides what happens. A [`LevelManager`] still loads the
    /// next level on that event while its `auto_advance_on_exit` is on.
    pub exit_ends_level: bool,
    /// What a player's death does. `true` (default): in a single-player session the status
    /// becomes [`GameStatus::GameOver`] and [`GameEvent::PlayerCaught`] is emitted; with guests a
    /// player goes down ([`GameEvent::PlayerDown`]) and the game is over when nobody is left
    /// standing. `false`: the game handles death. The status stays `Playing` whatever happens,
    /// and every player, also the only one, goes *down* at 0 HP or when caught
    /// ([`CharacterController::down`]: health 0, no input, not targeted, spared by blasts):
    /// [`GameEvent::PlayerDown`] is emitted once, followed by [`GameEvent::PlayerCaught`] (naming
    /// what killed it) when nobody is left standing, and nothing more until the game stands the
    /// player up again with [`GameSession::revive_player`]. The world keeps simulating meanwhile.
    /// A [`LevelManager`] starts its automatic respawn on [`GameEvent::PlayerCaught`] only while
    /// this is `true`, so with it off the manager does not restore the checkpoint by itself.
    pub death_ends_game: bool,
    /// Draw the built-in hurt indicator in the HUD (default `true`): a red arc round the screen
    /// centre on the side the damage came from (a full thin ring when the source has no place),
    /// fading with [`CharacterController::hurt_flash`]. `false` draws none, for a game with its
    /// own effect; [`GameEvent::PlayerDamaged`], the `player_damaged` sound-event name and
    /// `hurt_flash` / [`GameSession::hurt_direction`] work either way.
    pub hurt_feedback: bool,
    /// Events raised between steps ([`GameSession::damage_player`], [`GameSession::kill_player`]),
    /// reported at the start of the next step's events.
    pending_events: Vec<GameEvent>,
    /// Seconds left of player 0's hit marker (set when a projectile that is not a guest's hits
    /// an NPC or actor; each guest has its own).
    pub hitmarker_timer: f32,
    pending_dirty_cells: Vec<CellId>,
    pub queued_sfx: Vec<String>,
    pub queued_music: Option<String>,
    pub queued_ambience: Option<String>,
    pub queued_load_level: Option<String>,
    pub queued_checkpoint: bool,
    pub status: GameStatus,
    /// The session belongs to a `LevelManager`: the built-in Game Over / Victory subtitles mention
    /// `[F9]` / `[F6]`; set by `LevelManager` on every session it creates. Default `false`.
    pub has_level_manager: bool,
    /// The post settings of the game. A physical frame is drawn with
    /// [`GameSession::frame_post`], which fills in what is left unset here.
    pub post: PostEffectsState,
    /// The shading model frames are drawn with (`manifold_render::Renderer::active_shading`):
    /// `Physical` only when it was asked for (`--shading physical`) and the device supports it.
    /// The app writes it before the first `before_step` and keeps it current; it is carried over
    /// `replace_world` and `LevelManager` level loads. `Stylised` in a session nothing draws
    /// (tests, `--simulate`). A game that supports both models branches on it, e.g. to pick the
    /// palette or to set `world.meta.sky` values that only one model reads.
    pub shading: ShadingModel,
    /// Whether a physical frame takes [`PostEffectsState::for_physical`] of `post` (default
    /// `true`): automatic exposure when `post.exposure_mode` was left at `Fixed`, and the
    /// photographic look when the look fields were left at their stylised defaults. Set `false`
    /// to draw physical frames with `post` exactly as it is. Carried over like `shading`.
    pub physical_post_defaults: bool,
    pub hud: HudState,
    /// Game-defined HUD elements (boss bars, score and wave counters, banners) drawn over the
    /// built-in HUD. The session never changes this list; the game owns it.
    pub hud_custom: Vec<UiCustomElement>,
    /// Game-defined HUD elements for one local player each (`hud_custom_per_player[i]` is drawn in
    /// player `i`'s view after the shared `hud_custom`). Missing entries mean none. The session never
    /// changes it, except that `remove_guest(i)` removes entry `i`.
    pub hud_custom_per_player: Vec<Vec<UiCustomElement>>,
    /// When set, replaces the built-in `CELL .. HP .. AMMO ..` status line, which
    /// [`GameSession::step`] otherwise rewrites every frame.
    pub status_line_override: Option<String>,
    pub rng: Rng,
    pub elapsed_secs: f32,
    pub director_flicker_enabled: bool,
    /// Threat (`0..1`) the game adds this frame (its own enemies): the step's `threat_level` (the
    /// score's `threat` parameter) and `post.threat` are the larger of this and the stalkers' threat.
    /// The session never changes it. While the game is not `Playing` the step reports `threat_level`
    /// 0 (`post.threat` keeps its last value then). Values above 1 count as 1; NaN, infinities and
    /// values below 0 add nothing. Default 0.
    pub extra_threat: f32,
    director_timer: f32,
    message_timer: f32,
    /// Maximum live VFX particles; the oldest are dropped beyond it (default
    /// [`DEFAULT_PARTICLE_BUDGET`], three quarters of `MAX_SPRITES`). Particles are listed last in
    /// [`GameSession::build_visual_entities`], so when a frame has more sprites than the renderer
    /// draws, particles are the ones left out.
    pub particle_budget: usize,
    /// Portal depth of the player's sight neighbourhood used by turrets, stalkers and NPCs (default 10).
    pub sight_depth: u32,
    /// Cell cap of the player's sight neighbourhood (default 256).
    pub sight_max_cells: usize,
    /// Most thrown physics orbs alive at once; the oldest is removed beyond it (default 8).
    pub max_thrown_orbs: usize,
    /// Seconds a thrown orb lives (default 12).
    pub thrown_orb_lifetime: f32,
    /// Texts of the engine's own HUD messages: replace, hide or switch them off (see
    /// [`BuiltinMessages`]). A [`LevelManager`] copies its table into each session it creates.
    pub messages: BuiltinMessages,
    throw_cooldown: f32,
    /// Positional sound effects queued by [`GameSession::play_sfx_at`]; drained by
    /// [`ManifoldGame::sync_audio`] (or the [`LevelManager`]).
    pub queued_positional_sfx: Vec<PositionalSfx>,
    /// Problems found while building the session (constraints that could not be bound, entities
    /// placed in cells that do not exist). The session still runs.
    pub setup_warnings: Vec<String>,
    /// See [`GameSession::world_generation`].
    world_generation: u64,
    /// `(mesh, clip)` names already reported as unknown.
    warned_anim_clips: BTreeSet<(String, String)>,
    /// Placed decals (what the renderer draws, fades applied) and their bookkeeping, same order.
    placed_decals: Vec<PlacedDecal>,
    placed_decal_meta: Vec<PlacedDecalMeta>,
    next_decal_id: u64,
    decals_revision: u64,
    /// Ids of actors already reported as spawned without a physics body by `spawn_actor`.
    warned_bodyless: BTreeSet<String>,
    /// Score and sound-palette requests for the Audio Center (music states, parameters,
    /// stingers, sounds, emitters), applied by `sync_audio`; see [`session_audio`].
    pub audio: SessionAudio,
    /// Local guest players 1.. (the `player` field is player 0). Add them with
    /// [`GameSession::add_guest`]; address any player by index with [`GameSession::player()`]
    /// and [`GameSession::player_mut`].
    pub guests: Vec<CharacterController>,
    /// The player whose conversation is open (`active_npc_dialogue` / `active_dialogue`): only
    /// that player's interact press advances or closes it, and only that player's HUD shows it.
    /// A conversation opened by a rule or by game code belongs to player 0.
    pub dialogue_player: usize,
    /// Interaction prompt of each guest (`guest_prompts[i - 1]` for player `i`), the guests'
    /// counterpart of `nearby_prompt`.
    pub guest_prompts: Vec<Option<UiInteractPrompt>>,
    /// The game's own interaction prompt for each local player (`interact_prompt_overrides[i]`
    /// for player `i`; missing or `None` = the engine's prompt). While an entry is `Some`, that
    /// player's HUD shows it instead of the engine's prompt (`nearby_prompt` / `guest_prompts`,
    /// which keep holding what the engine found, so a game can read them to decide). Set it with
    /// [`GameSession::set_interact_prompt`]; it stays until the game clears it. The session never
    /// changes it, except that `remove_guest(i)` removes entry `i`; it is not saved in
    /// checkpoints, and a new session ([`GameSession::replace_world`], a level load) starts
    /// without any. The interact key is not routed: the game reads `PlayerInput::interact` in
    /// `before_step` for its own target (and may clear it there so the engine does not act).
    pub interact_prompt_overrides: Vec<Option<UiInteractPrompt>>,
    /// Game-supplied camera of each local player's view (`camera_overrides[i]` for player `i`;
    /// missing or `None` = that player's eye). Set with [`GameSession::set_camera_override`].
    /// Not saved in checkpoints (`restore_state` keeps the live ones); a new session (level
    /// load) starts without overrides. [`GameSession::replace_world`] clears them too (their
    /// cells name the old world): set them again in `on_level_loaded`.
    pub camera_overrides: Vec<Option<Camera>>,
    /// `(view, reason)` of refused game cameras already reported in `setup_warnings`.
    warned_camera_overrides: BTreeSet<(usize, &'static str)>,
    /// `(player, setting, field)` of bad player settings (third-person rig, avatar) already
    /// reported in `setup_warnings`, so a value that keeps changing is reported once.
    warned_player_values: BTreeSet<(usize, &'static str, &'static str)>,
    /// Draw a `PLAYER_BODY` billboard for each local player (default `true`). A game that draws
    /// its own bodies (a kart, a rider) turns it off. Like `camera_overrides` it belongs to this
    /// session: a new session (level load, hot reload, a respawn that rebuilds the session,
    /// [`GameSession::replace_world`]) starts with it `true`, so a game sets it again in
    /// `on_level_loaded`.
    pub player_body_sprites: bool,
    /// Player whose controls `step` is simulating (0 outside the per-player part of the step).
    acting_player: usize,
}

impl GameSession {
    pub fn new(world: World, assets: AssetRegistry, post_profile: PostProfile) -> Self {
        let bake_config = BakeConfig::default();
        let light_bake = bake(&world, &bake_config);
        let gpu_cells = pack_cells(&world, &light_bake);

        let mut player = CharacterController::new(world.meta.spawn);
        if (player.pose.cell as usize) < world.len() {
            player.phys.z = world.cell(player.pose.cell).floor.at(player.pose.x, player.pose.y);
        }

        let mut physics = PhysicsWorld::new();
        for tr in &world.meta.triggers {
            physics.add_trigger(TriggerVolume {
                id: tr.id.clone(),
                cell: tr.cell,
                pos: tr.pos,
                radius: tr.radius,
                once: tr.once,
                player_inside: false,
                fired_count: 0,
                event_tag: tr.event_tag.clone(),
            });
        }
        for ff in &world.meta.force_fields {
            physics.add_field_def(ff);
        }

        let doors: Vec<DoorState> = world.meta.doors.iter().cloned().map(|def| DoorState { def }).collect();
        let rules: Vec<RuleState> =
            world.meta.rules.iter().cloned().map(|def| RuleState { def, fired: false, last_state: false }).collect();
        let dynamic_lights = world.meta.lights.clone();

        let seed = world.meta.seed;
        let title = world.meta.name.clone();
        let post = PostEffectsState { profile: post_profile, ..PostEffectsState::default() };
        let hud = HudState {
            title,
            status: GameStatus::Playing,
            objective_text: if world.meta.exits.is_empty() {
                "EXPLORE THE MANIFOLD".into()
            } else {
                "REACH THE EXIT PORTAL [E INTERACT | SPACE JUMP | LMB FIRE]".into()
            },
            ..HudState::default()
        };

        let mut session = Self {
            world,
            light_bake,
            bake_config,
            gpu_cells,
            assets,
            player,
            physics,
            actors: Vec::new(),
            npcs: Vec::new(),
            quests: Vec::new(),
            doors,
            particles: Vec::new(),
            extra_meshes: Vec::new(),
            warned_extra_meshes: BTreeSet::new(),
            extra_meshes_culled: std::sync::atomic::AtomicU32::new(0),
            warned_view_model_parents: BTreeSet::new(),
            dynamic_lights,
            flashlight: FlashlightState::default(),
            flashlight_mode: FlashlightMode::Headlamp,
            sky_backdrop: None,
            sky_environment: None,
            transient_lights: Vec::new(),
            rules,
            rules_started: false,
            collected_items: BTreeSet::new(),
            active_dialogue: None,
            active_npc_dialogue: None,
            nearby_prompt: None,
            interact_by_gaze: false,
            exit_ends_level: true,
            death_ends_game: true,
            hurt_feedback: true,
            pending_events: Vec::new(),
            hitmarker_timer: 0.0,
            pending_dirty_cells: Vec::new(),
            queued_sfx: Vec::new(),
            queued_music: None,
            queued_ambience: None,
            queued_load_level: None,
            queued_checkpoint: false,
            status: GameStatus::Playing,
            has_level_manager: false,
            post,
            shading: ShadingModel::Stylised,
            physical_post_defaults: true,
            hud,
            hud_custom: Vec::new(),
            hud_custom_per_player: Vec::new(),
            status_line_override: None,
            rng: Rng::new(seed ^ 0xA5A5_5A5A),
            elapsed_secs: 0.0,
            director_flicker_enabled: post_profile == PostProfile::RetroCamcorder,
            extra_threat: 0.0,
            director_timer: 4.0,
            message_timer: 0.0,
            particle_budget: DEFAULT_PARTICLE_BUDGET,
            sight_depth: 10,
            sight_max_cells: 256,
            max_thrown_orbs: 8,
            thrown_orb_lifetime: 12.0,
            messages: BuiltinMessages::default(),
            throw_cooldown: 0.0,
            queued_positional_sfx: Vec::new(),
            setup_warnings: Vec::new(),
            world_generation: 1,
            warned_anim_clips: BTreeSet::new(),
            placed_decals: Vec::new(),
            placed_decal_meta: Vec::new(),
            next_decal_id: 1,
            decals_revision: 0,
            warned_bodyless: BTreeSet::new(),
            audio: SessionAudio::default(),
            guests: Vec::new(),
            dialogue_player: 0,
            guest_prompts: Vec::new(),
            interact_prompt_overrides: Vec::new(),
            camera_overrides: Vec::new(),
            warned_camera_overrides: BTreeSet::new(),
            warned_player_values: BTreeSet::new(),
            player_body_sprites: true,
            acting_player: 0,
        };

        // Actors referenced by a constraint must be able to move, so they get a dynamic body
        // even when their mesh would otherwise make them a static prop.
        let constrained: BTreeSet<String> = session
            .world
            .meta
            .constraints
            .iter()
            .flat_map(|c| std::iter::once(c.actor_a.clone()).chain(c.actor_b.clone()))
            .collect();
        let actor_defs = session.world.meta.actors.clone();
        for def in &actor_defs {
            session.add_actor_from_def(def, constrained.contains(&def.id));
        }

        // Bind declarative physics constraints (`DistanceRope`, `SpringDamper`, `SliderRail`, `MotorSpinner`)
        let constraint_defs = session.world.meta.constraints.clone();
        for con in &constraint_defs {
            if let Err(e) = session.physics.add_constraint_from_def(con) {
                session.setup_warnings.push(e);
            }
        }

        let npc_defs = session.world.meta.npcs.clone();
        for def in &npc_defs {
            session.spawn_npc(def);
        }
        session
    }

    /// Build an [`Actor`] and its physics body from a spawn definition.
    fn add_actor_from_def(&mut self, def: &ActorSpawnDef, needs_dynamic_body: bool) {
        let mut actor = Actor::from_spawn_def(def);
        let cell_ok = (def.pose.cell as usize) < self.world.len();
        if !cell_ok {
            self.setup_warnings.push(format!(
                "actor '{}' is placed in cell {} but the world has {} cells; it is disabled",
                def.id,
                def.pose.cell,
                self.world.len()
            ));
            actor.alive = false;
            self.actors.push(actor);
            return;
        }
        let floor_z = self.world.cell(def.pose.cell).floor.at(def.pose.x, def.pose.y);
        let mesh_str = def.mesh_asset.as_deref().unwrap_or("");
        // The list gives the default; `physics.pushable` decides only whether the player may
        // shove or pick the body up (a listed mesh keeps its 15 kg body either way).
        let listed = DEFAULT_PUSHABLE_MESHES.contains(&mesh_str);
        let pushable = def.physics.pushable.unwrap_or(listed);
        let mass = if def.physics.mass > 0.0 {
            def.physics.mass
        } else if listed || pushable {
            15.0
        } else if needs_dynamic_body {
            5.0
        } else {
            0.0
        };
        let rest = if def.physics.restitution > 0.0 {
            def.physics.restitution
        } else if listed || pushable {
            0.28
        } else {
            0.15
        };
        let target_h = def
            .mesh_asset
            .as_deref()
            .and_then(|id| self.assets.mesh(id))
            .map(|m| m.target_height * def.scale)
            .unwrap_or(0.65);
        let shape = actor_collider_shape(def, target_h, &mut self.setup_warnings);
        if def.physics.pushable == Some(true) && actor.archetype == ActorArchetype::StalkerAi {
            self.setup_warnings.push(format!(
                "actor '{}': physics.pushable = true is ignored: a stalker always gets a static \
                 hitbox",
                def.id
            ));
        }
        let mut body = if mass > 0.0 && actor.archetype != ActorArchetype::StalkerAi {
            RigidBody::dynamic_prop(0, Some(actor.id.clone()), def.pose, floor_z + def.z_offset, shape, mass, rest)
        } else {
            RigidBody::static_hitbox(0, Some(actor.id.clone()), def.pose, floor_z + def.z_offset, shape)
        };
        if def.physics.pushable == Some(false) {
            body.can_be_pushed = false;
        }
        // Pickups are walked over and collected, not bumped into.
        body.blocks_player = actor.tag.as_deref() != Some("pickup");
        body.blocks_npcs = def.physics.blocks_npcs == Some(true);
        actor.body_id = Some(self.physics.add_body(body));
        self.actors.push(actor);
    }

    /// Spawn an NPC (and its hitbox) into the running session, e.g. reinforcements or a boss.
    /// [`GameSession::new`] uses this for the level's own `[[npcs]]`. An NPC placed in a cell that
    /// does not exist is added dead and reported in [`GameSession::setup_warnings`].
    pub fn spawn_npc(&mut self, def: &NpcSpawnDef) -> &mut NpcEntity {
        let mut npc = NpcEntity::from_spawn_def(def);
        if (def.pose.cell as usize) < self.world.len() {
            let shape = ColliderShape::Cylinder { radius: npc.hitbox_radius, height: npc.hitbox_height };
            let body =
                RigidBody::static_hitbox(0, Some(format!("npc:{}", npc.id)), def.pose, npc.feet_z(&self.world), shape);
            npc.body_id = Some(self.physics.add_body(body));
        } else {
            self.setup_warnings.push(format!(
                "npc '{}' is placed in cell {} but the world has {} cells; it is disabled",
                def.id,
                def.pose.cell,
                self.world.len()
            ));
            npc.alive = false;
        }
        self.npcs.push(npc);
        self.npcs.last_mut().expect("just pushed")
    }

    /// Add an already built [`Actor`] as it is: no physics body is created, so the player walks
    /// through it and projectiles pass it. Meant for view models and decoration; to spawn a
    /// stalker, turret or solid prop with the body a level actor gets, use
    /// [`GameSession::spawn_actor_from_def`]. A body-less stalker or turret (without a view
    /// model) is reported once per id in [`GameSession::setup_warnings`].
    pub fn spawn_actor(&mut self, actor: Actor) {
        if actor.body_id.is_none()
            && !actor.is_view_model()
            && matches!(actor.archetype, ActorArchetype::StalkerAi | ActorArchetype::DefenseTurret)
            && self.warned_bodyless.insert(actor.id.clone())
        {
            let msg = format!(
                "actor '{}' was spawned without a physics body: the player walks through it and it \
                 cannot be shot (its catch reach uses a 0.16 default radius); use \
                 GameSession::spawn_actor_from_def",
                actor.id
            );
            eprintln!("manifold-gameplay: warning: {msg}");
            self.setup_warnings.push(msg);
        }
        self.actors.push(actor);
    }

    /// Spawn an actor from a spawn definition with everything a level actor gets: its physics body
    /// (collider that blocks the player unless tagged `pickup`, projectile hits, explosions; a
    /// stalker's catch radius comes from it), dynamic for pushable meshes
    /// ([`DEFAULT_PUSHABLE_MESHES`] or `physics.pushable = true`) or a positive `physics.mass`,
    /// shaped by the `physics` collider keys (`radius`, `half_extents`, `height`). (A level constraint naming its id makes the body dynamic, but constraints are
    /// bound only when the session is built: none is created here.) Returns its index in `actors`.
    /// A def placed in a cell that does not exist adds a dead actor and a `setup_warnings` entry,
    /// as for level actors. The def is not added to `world.meta.actors`.
    pub fn spawn_actor_from_def(&mut self, def: &ActorSpawnDef) -> usize {
        let constrained = self
            .world
            .meta
            .constraints
            .iter()
            .any(|c| c.actor_a == def.id || c.actor_b.as_deref() == Some(def.id.as_str()));
        self.add_actor_from_def(def, constrained);
        self.actors.len() - 1
    }

    pub fn show_message(&mut self, text: impl Into<String>, duration_secs: f32) {
        self.hud.message = Some(text.into());
        self.message_timer = duration_secs.max(0.5);
    }

    /// Show built-in message `key` (one of [`BUILTIN_MESSAGE_KEYS`]) with `vars`
    /// (`("name", "lantern")` fills `{name}`) for `secs`, unless [`GameSession::messages`] is
    /// disabled or the key's template is empty. An unknown key shows nothing and is reported once
    /// in [`GameSession::setup_warnings`].
    pub fn builtin_message(&mut self, key: &str, vars: &[(&str, &str)], secs: f32) {
        let Some(template) = self.messages.template(key) else {
            let warning = format!("unknown built-in message '{key}'");
            if !self.setup_warnings.contains(&warning) {
                self.setup_warnings.push(warning);
            }
            return;
        };
        if !self.messages.enabled || template.is_empty() {
            return;
        }
        let text = fill_message_template(template, vars);
        self.show_message(text, secs);
    }

    pub fn dismiss_dialogue(&mut self) {
        self.active_dialogue = None;
        self.active_npc_dialogue = None;
    }

    pub fn has_open_dialogue(&self) -> bool {
        self.active_npc_dialogue.is_some() || self.active_dialogue.is_some()
    }

    /// Open an interactive branching dialogue overlay with NPC `npc_id` at `node_id` (defaults to the
    /// NPC's first node; an id the NPC does not have also falls back to the first node).
    pub fn open_npc_dialogue(&mut self, npc_id: &str, node_id: Option<&str>) -> bool {
        let Some(npc) = self.npcs.iter_mut().find(|n| n.id == npc_id && n.alive) else {
            return false;
        };
        npc.talked_count = npc.talked_count.saturating_add(1);
        npc.highlight_timer = 1.6;
        let start_node = npc.start_node_id(node_id);
        let voice = npc.voice_sfx.clone().unwrap_or_else(|| "npc_greet_chime".into());
        self.active_dialogue = None;
        self.active_npc_dialogue =
            Some(ActiveNpcDialogue { npc_id: npc.id.clone(), node_id: start_node, selected_choice: 0 });
        self.dialogue_player = self.acting_player;
        self.queued_sfx.push(voice);
        true
    }

    /// Select choice index `choice_idx` in the active branching NPC dialogue, executing its actions & rules.
    /// The choice is made by the player who owns the conversation
    /// ([`GameSession::dialogue_player`]): its actions and the rules it triggers heal, hurt and
    /// show text to that player.
    pub fn select_dialogue_choice(&mut self, choice_idx: usize) -> Vec<GameEvent> {
        let mut events = Vec::new();
        let mut dirty = Vec::new();
        let chooser = if self.dialogue_player < self.player_count() { self.dialogue_player } else { 0 };
        if self.select_dialogue_choice_inner(chooser, choice_idx, &mut events, &mut dirty) {
            let snap = events.clone();
            let by = vec![Some(chooser); snap.len()];
            self.evaluate_rules_for(&snap, &by, &mut events, &mut dirty);
        }
        self.pending_dirty_cells.extend(dirty);
        // Outside `step`: record the events for score bindings and palette sounds here.
        self.note_audio_events(&events);
        events
    }

    /// Index of the choice the interact key picks: the highlighted one if it is available,
    /// otherwise the first choice whose item requirement is met. `None` when every choice is locked
    /// or the node has no choices.
    fn interact_choice(&self, active: &ActiveNpcDialogue) -> Option<usize> {
        let npc = self.npcs.iter().find(|n| n.id == active.npc_id)?;
        let node = npc.dialogue_node(&active.node_id)?;
        let open = |c: &manifold_core::world::DialogueChoiceDef| {
            c.require_item.as_ref().is_none_or(|r| self.collected_items.contains(r))
        };
        if node.choices.get(active.selected_choice).is_some_and(open) {
            return Some(active.selected_choice);
        }
        node.choices.iter().position(open)
    }

    /// Apply a dialogue choice: its actions run and its events are appended to `events`, but rules
    /// are not evaluated (the caller evaluates each event exactly once). `player` makes the
    /// choice (the actions act on it). Returns `false` when nothing was chosen.
    fn select_dialogue_choice_inner(
        &mut self,
        player: usize,
        choice_idx: usize,
        events: &mut Vec<GameEvent>,
        dirty: &mut Vec<CellId>,
    ) -> bool {
        let Some(active) = self.active_npc_dialogue.clone() else {
            return false;
        };
        let Some(npc) = self.npcs.iter().find(|n| n.id == active.npc_id && n.alive) else {
            self.active_npc_dialogue = None;
            return false;
        };
        let Some(node) = npc.dialogue_node(&active.node_id) else {
            self.active_npc_dialogue = None;
            return false;
        };
        if node.choices.is_empty() {
            self.active_npc_dialogue = None;
            return false;
        }
        let Some(choice) = node.choices.get(choice_idx).cloned() else {
            return false;
        };
        let next_exists = choice.next_node.as_deref().map(|id| npc.dialogue_node(id).is_some());
        if let Some(req) = &choice.require_item
            && !self.collected_items.contains(req)
        {
            let item = req.to_ascii_uppercase();
            self.builtin_message("requires_item", &[("item", &item)], 2.4);
            self.queued_sfx.push("ui_back_whoosh".into());
            return false;
        }

        self.queued_sfx.push("ui_click_confirm".into());
        events.push(GameEvent::NpcDialogueChoice { npc_id: active.npc_id.clone(), choice_label: choice.label.clone() });

        self.execute_rule_actions_for(player, choice.actions, events, dirty);

        match (choice.next_node, next_exists) {
            (Some(next_id), Some(true)) => {
                self.active_npc_dialogue =
                    Some(ActiveNpcDialogue { npc_id: active.npc_id, node_id: next_id, selected_choice: 0 });
            }
            (Some(next_id), _) => {
                // A misspelled `next_node` ends the conversation instead of looping to the start.
                self.setup_warnings.push(format!(
                    "npc '{}': dialogue choice '{}' points to unknown node '{next_id}'",
                    active.npc_id, choice.label
                ));
                self.active_npc_dialogue = None;
            }
            (None, _) => {
                // Unless an action opened a different conversation, this one is over.
                if self.active_npc_dialogue.as_ref().is_some_and(|d| *d == active) {
                    self.active_npc_dialogue = None;
                }
            }
        }
        true
    }

    /// Spawn a burst of portal-aware VFX particles (`VFX_SPARK`, `VFX_FIREBALL`, `VFX_SMOKE`, `VFX_PORTAL_RING`).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_particle_burst(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        kind: u8,
        count: usize,
        speed: f32,
        lifetime: f32,
        gravity_scale: f32,
        radius: f32,
        glow: f32,
    ) {
        self.spawn_particle_burst_tinted(
            cell,
            pos,
            kind,
            count,
            speed,
            lifetime,
            gravity_scale,
            radius,
            glow,
            [1.0; 3],
        );
    }

    /// [`GameSession::spawn_particle_burst`] with every particle's sprite multiplied by `tint`
    /// (`0..1` per channel, sRGB like the atlas; white = unchanged): a red blood spray from the
    /// white-ish `VFX_SPARK` or `VFX_WATER_SPLASH`, green acid from `VFX_SMOKE`, and so on. Draws
    /// the same random numbers as the untinted call.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_particle_burst_tinted(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        kind: u8,
        count: usize,
        speed: f32,
        lifetime: f32,
        gravity_scale: f32,
        radius: f32,
        glow: f32,
        tint: [f32; 3],
    ) {
        if self.particle_budget == 0 {
            return;
        }
        for _ in 0..count {
            while self.particles.len() >= self.particle_budget {
                self.particles.remove(0);
            }
            let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
            let elev = self.rng.range_f32(-0.2, 0.9);
            let spd = speed * self.rng.range_f32(0.45, 1.15);
            self.particles.push(Particle {
                pose: Pose::new(cell, pos[0].clamp(0.02, 0.98), pos[1].clamp(0.02, 0.98), ang),
                z: pos[2],
                vel: [ang.cos() * spd, ang.sin() * spd, elev * spd],
                kind,
                radius,
                age: 0.0,
                lifetime: lifetime * self.rng.range_f32(0.7, 1.2),
                gravity_scale,
                glow,
                tint,
            });
        }
    }

    /// Trigger a portal-propagating explosion with radial blast physics, scorch decal, fire/smoke VFX & dynamic flash!
    ///
    /// `pos` is absolute in `cell`'s chart (floor height included). The player takes
    /// `player_damage * falloff`; destructible actors and hostile NPCs in range take
    /// [`DEFAULT_SPLASH_DAMAGE`]` * falloff`. The owner is unknown (empty); see
    /// [`GameSession::trigger_explosion_owned`].
    #[allow(clippy::too_many_arguments)]
    pub fn trigger_explosion(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        radius: f32,
        force: f32,
        player_damage: f32,
        events: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
        raw_sounds: &mut Vec<SoundAt>,
    ) {
        self.trigger_explosion_owned(
            cell,
            pos,
            radius,
            force,
            player_damage,
            DEFAULT_SPLASH_DAMAGE,
            "",
            events,
            dirty_cells,
            raw_sounds,
        );
    }

    /// [`GameSession::trigger_explosion`] with the damage dealt to hostile NPCs and destructible
    /// actors at the centre (`splash_damage * falloff`) and the instigator `owner_id`, reported
    /// in [`GameEvent::Explosion`] and as the `source` of [`GameEvent::NpcDamaged`]. Barrels it
    /// sets off explode with the same owner.
    #[allow(clippy::too_many_arguments)]
    pub fn trigger_explosion_owned(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        radius: f32,
        force: f32,
        player_damage: f32,
        splash_damage: f32,
        owner_id: &str,
        events: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
        raw_sounds: &mut Vec<SoundAt>,
    ) {
        events.push(GameEvent::Explosion { cell, pos, radius, owner_id: owner_id.to_string() });
        self.queued_sfx.push("explosion_thud".into());
        raw_sounds.push(SoundAt { kind: SoundKind::ImpactKnock, cell, pos: [pos[0], pos[1]], gain: 1.0 });

        // Stamp scorch decal onto the blast cell
        if (cell as usize) < self.world.len() {
            self.world.cell_mut(cell).decal = decal::SCORCH_MARK;
            self.gpu_cells[cell as usize] = pack_cell(&self.world, &self.light_bake, cell);
            dirty_cells.push(cell);
        }

        // Fiery orange transient light flash + fireball/smoke/spark bursts
        self.transient_lights.push(TransientLight {
            cell,
            pos,
            color: [1.0, 0.48, 0.10],
            intensity: 6.5,
            radius: radius.max(3.5) * 1.4,
            age: 0.0,
            lifetime: 0.45,
        });
        self.spawn_particle_burst(cell, pos, sprite_kind::VFX_FIREBALL, 6, 1.5, 0.55, -0.15, 0.24, 1.8);
        self.spawn_particle_burst(cell, pos, sprite_kind::VFX_SMOKE, 5, 0.9, 1.15, -0.25, 0.26, 0.0);
        self.spawn_particle_burst(cell, pos, sprite_kind::VFX_SPARK, 8, 3.2, 0.60, 0.8, 0.09, 2.0);
        let shard_seed = self.rng.next_u32() as u64;
        self.physics.spawn_shatter_debris(cell, pos, 6, 3.6, shard_seed);

        let hits = self.physics.apply_radial_impulse(
            &self.world,
            cell,
            pos,
            radius,
            force,
            // A down player is not pushed or hurt (as `blast_guests` does for guests).
            (!self.player.down).then_some(self.player.pose),
            self.player.phys.z,
        );

        let mut chain_explosions = Vec::new();
        for h in hits {
            if h.is_player {
                self.player.phys.vel[0] += h.impulse[0] * 0.22;
                self.player.phys.vel[1] += h.impulse[1] * 0.22;
                self.player.phys.vel[2] += h.impulse[2] * 0.22;
                if h.impulse[2] > 0.2 {
                    self.player.phys.grounded = false;
                }
                let dmg = player_damage.max(0.0) * h.falloff;
                // The `player` field holds the acting player (a guest during its own turn).
                self.hurt_player(self.acting_player, dmg, "explosion", Some((cell, [pos[0], pos[1]])), events);
            } else if let Some(aid) = &h.actor_id {
                if let Some(npc_id) = aid.strip_prefix("npc:") {
                    if let Some(ni) = self
                        .npcs
                        .iter()
                        .position(|n| n.id == npc_id && n.alive && n.disposition == NpcDisposition::Hostile)
                    {
                        let npc = &self.npcs[ni];
                        let at = [npc.pose.x, npc.pose.y, npc.feet_z(&self.world) + npc.hitbox_height * 0.5];
                        let ncell = npc.pose.cell;
                        self.npcs[ni].highlight_timer = 0.45;
                        self.damage_npc(ni, splash_damage * h.falloff, ncell, at, owner_id, events);
                    }
                } else if let Some(a) = self.actors.iter_mut().find(|a| a.id == *aid && a.alive)
                    && a.destructible
                {
                    a.health -= splash_damage * h.falloff;
                    a.highlight_timer = 0.4;
                    if a.health <= 0.0 {
                        a.alive = false;
                        let destroyed_id = a.id.clone();
                        let e_rad = a.explosive_radius;
                        let e_force = a.explosive_force;
                        let ap = a.pose;
                        let az_off = a.z_offset;
                        if let Some(bid) = a.body_id.take() {
                            self.physics.remove_body(bid);
                        }
                        events.push(GameEvent::ActorDestroyed { actor_id: destroyed_id });
                        if e_rad > 0.0 {
                            let az = self.actor_blast_z(ap, az_off);
                            chain_explosions.push((ap.cell, [ap.x, ap.y, az], e_rad, e_force));
                        }
                    }
                }
            }
        }
        self.blast_guests(cell, pos, radius, force, player_damage, events);

        for (cc, cp, cr, cf) in chain_explosions {
            self.trigger_explosion_owned(
                cc,
                cp,
                cr,
                cf,
                DEFAULT_EXPLOSION_DAMAGE,
                DEFAULT_SPLASH_DAMAGE,
                owner_id,
                events,
                dirty_cells,
                raw_sounds,
            );
        }
    }

    /// Take `amount` health from the NPC at `index` (reporting [`GameEvent::NpcDamaged`] when it
    /// is more than 0) and defeat it when its health runs out.
    fn damage_npc(
        &mut self,
        index: usize,
        amount: f32,
        cell: CellId,
        pos: [f32; 3],
        source: &str,
        events: &mut Vec<GameEvent>,
    ) {
        let npc = &mut self.npcs[index];
        npc.health -= amount;
        if amount > 0.0 {
            events.push(GameEvent::NpcDamaged {
                npc_id: npc.id.clone(),
                amount,
                cell,
                pos,
                source: source.to_string(),
            });
        }
        if npc.health <= 0.0 {
            npc.alive = false;
            let defeated_id = npc.id.clone();
            if let Some(bid) = npc.body_id.take() {
                self.physics.remove_body(bid);
            }
            events.push(GameEvent::NpcDefeated { npc_id: defeated_id });
        }
    }

    /// Absolute height (in the actor's cell chart) at which a destroyed actor bursts:
    /// its floor plus `z_offset` plus 0.3.
    fn actor_blast_z(&self, pose: Pose, z_offset: f32) -> f32 {
        let floor = if (pose.cell as usize) < self.world.len() {
            self.world.cell(pose.cell).floor.at(pose.x, pose.y)
        } else {
            0.0
        };
        floor + z_offset + 0.3
    }

    /// Rebake lighting around `cells`, repack them (and every cell whose light changed) for the
    /// GPU, and queue them so the next [`GameSession::step`] reports them in `dirty_cells`.
    /// Call it after editing cells at runtime (materials, edges, lights, floors).
    pub fn refresh_cells(&mut self, cells: &[CellId]) {
        let mut dirty = Vec::new();
        self.refresh_cells_into(cells, &mut dirty);
        for c in dirty {
            if !self.pending_dirty_cells.contains(&c) {
                self.pending_dirty_cells.push(c);
            }
        }
    }

    /// Counter that `replace_world` increments (1 for a new session). The default
    /// `ManifoldGame::world_generation` returns it.
    pub fn world_generation(&self) -> u64 {
        self.world_generation
    }

    /// Replace the world: a new session for `world` with this session's `AssetRegistry` moved in
    /// (not cloned) and the same number of local guests (standing next to the new spawn), then
    /// `world_generation()` + 1. Lighting is baked for the new world; player, actors, NPCs,
    /// physics, HUD (`session.hud`, including its panel switches, `minimal` and the Game Over /
    /// Victory texts) and every setting are those of `GameSession::new` (`has_level_manager`
    /// included: it is `false` again). `extra_meshes` and `camera_overrides` are emptied, since
    /// their poses and cameras name cells of the old world; `sky_backdrop`, `sky_environment`,
    /// `shading` and `physical_post_defaults` are kept. Audio requests queued and not yet
    /// synced (music and ambience requests, `queued_sfx`, `queued_positional_sfx`,
    /// `audio.commands`, the frame's game events for palette sounds and score bindings, and
    /// sounds queued by [`GameSession::register_sound`]) are carried into the new session ahead
    /// of anything queued after the swap, as a `LevelManager` level change does: the Audio Center
    /// outlives sessions, and a positional sound was resolved to pan and distance when it was
    /// queued. Runtime emitters are not carried (the next sync fades them out), and `audio_param`
    /// answers for the new session only; the luminaire hum switch (`audio.ambient_hum`) is
    /// carried. Call it from
    /// `ManifoldGame::before_step` or `on_tick`: the app then
    /// notices the new generation at the end of the frame, gives each player whose new view is
    /// still the default its previous [`PlayerView`] back, calls `on_level_loaded` (which may set
    /// the views again) and re-uploads everything to the GPU. Called from anywhere else (a window event, a menu callback), the GPU
    /// re-upload still happens at the next render, but `on_level_loaded` is not called.
    ///
    /// Not for a session owned by a `LevelManager` (`ManagedGame`): its
    /// `ManifoldGame::world_generation` is the manager's counter, which this does not change, so
    /// the app neither calls `on_level_loaded` nor re-uploads the world, and a respawn restores the
    /// manager's checkpoint of the old world. There, give the level a
    /// `LevelSource::World` or `LevelSource::Generator` and load it with
    /// `LevelManager::load_level`.
    pub fn replace_world(&mut self, world: World, post_profile: PostProfile) {
        let assets = std::mem::replace(&mut self.assets, AssetRegistry::empty());
        let guests = self.guests.len();
        let generation = self.world_generation;
        let outbox = self.take_audio_outbox();
        let mut fresh = GameSession::new(world, assets, post_profile);
        fresh.audio.ambient_hum = self.audio.ambient_hum;
        for i in 1..=guests {
            let spawn = fresh.default_guest_spawn(i);
            if fresh.add_guest(spawn).is_err() {
                break;
            }
        }
        fresh.world_generation = generation.wrapping_add(1);
        fresh.put_audio_outbox(outbox);
        fresh.carry_render_state(self);
        // The sky assets are not part of the world: `replace_world` keeps them (a `LevelManager`
        // level load builds a new session, which starts without them).
        fresh.sky_backdrop = self.sky_backdrop.take();
        fresh.sky_environment = self.sky_environment.take();
        *self = fresh;
    }

    /// Take over what the app and the game set about drawing (`shading`,
    /// `physical_post_defaults`) from the session this one replaces.
    pub(crate) fn carry_render_state(&mut self, old: &GameSession) {
        self.shading = old.shading;
        self.physical_post_defaults = old.physical_post_defaults;
    }

    /// The post state this frame is drawn with: `post`, and on a physical frame (`shading`) with
    /// `physical_post_defaults` set, [`PostEffectsState::for_physical`] of it. The app and the
    /// CLI use this; a game drawing its own frames should too.
    pub fn frame_post(&self) -> PostEffectsState {
        if self.shading == ShadingModel::Physical && self.physical_post_defaults {
            self.post.for_physical()
        } else {
            self.post
        }
    }

    fn refresh_cells_into(&mut self, cells: &[CellId], dirty_cells: &mut Vec<CellId>) {
        let n = self.world.len();
        let seeds: Vec<CellId> = cells.iter().copied().filter(|&c| (c as usize) < n).collect();
        if seeds.is_empty() {
            return;
        }
        if self.gpu_cells.len() != n {
            // Cells were added or removed: repack everything.
            self.light_bake = bake(&self.world, &self.bake_config);
            self.gpu_cells = pack_cells(&self.world, &self.light_bake);
            dirty_cells.extend(0..n as CellId);
            return;
        }
        let rebaked = rebake_around(&self.world, &mut self.light_bake, &seeds, &self.bake_config);
        for &rc in rebaked.iter().chain(seeds.iter()) {
            self.gpu_cells[rc as usize] = pack_cell(&self.world, &self.light_bake, rc);
            if !dirty_cells.contains(&rc) {
                dirty_cells.push(rc);
            }
        }
    }

    /// Set a door's edge kind on its own side and, when the gluing is two-way, on the far side;
    /// then rebake and repack the affected cells.
    fn set_door_edge(&mut self, cid: CellId, e: u8, kind: EdgeKind, dirty_cells: &mut Vec<CellId>) {
        if (cid as usize) >= self.world.len() || e >= 4 {
            return;
        }
        let edge = self.world.cell(cid).edges[e as usize];
        self.world.cell_mut(cid).edges[e as usize].kind = kind;
        let mut seeds = vec![cid];
        if edge.linked() && (edge.to as usize) < self.world.len() && edge.to_edge < 4 {
            let twin = self.world.cell(edge.to).edges[edge.to_edge as usize];
            // Only a symmetric gluing shares the door; a one-way portal's far edge leads elsewhere.
            if twin.linked() && twin.to == cid && twin.to_edge == e {
                self.world.cell_mut(edge.to).edges[edge.to_edge as usize].kind = kind;
                seeds.push(edge.to);
            }
        }
        self.refresh_cells_into(&seeds, dirty_cells);
    }

    /// The other side `(cell, edge)` of a door, when its gluing is two-way.
    fn door_twin(&self, cid: CellId, e: u8) -> Option<(CellId, u8)> {
        if (cid as usize) >= self.world.len() || e >= 4 {
            return None;
        }
        let edge = self.world.cell(cid).edges[e as usize];
        if !edge.linked() || (edge.to as usize) >= self.world.len() || edge.to_edge >= 4 {
            return None;
        }
        let twin = self.world.cell(edge.to).edges[edge.to_edge as usize];
        (twin.linked() && twin.to == cid && twin.to_edge == e).then_some((edge.to, edge.to_edge))
    }

    /// Open a registered door (`DoorState`), rebaking lighting incrementally so light spills through immediately!
    /// Returns `false` (and emits nothing) for an unknown, already open or misplaced door.
    pub fn open_door(&mut self, door_id: &str, events: &mut Vec<GameEvent>, dirty_cells: &mut Vec<CellId>) -> bool {
        let n = self.world.len();
        let Some(door) = self.doors.iter_mut().find(|d| d.def.id == door_id) else {
            return false;
        };
        if door.def.open || (door.def.cell as usize) >= n || door.def.edge >= 4 {
            return false;
        }
        door.def.locked = false;
        door.def.open = true;
        let (cid, e, kind) = (door.def.cell, door.def.edge, door.def.open_kind);
        self.set_door_edge(cid, e, kind, dirty_cells);
        events.push(GameEvent::DoorOpened { door_id: door_id.to_string() });
        self.queued_sfx.push("door_hydraulic_open".into());
        true
    }

    /// Edge slots `(cell, edge)` that belong to a declared door (both faces of a two-way gluing)
    /// or to an exit.
    fn reserved_edge(&self, cell: CellId, edge: u8) -> Option<String> {
        for d in &self.doors {
            if (d.def.cell, d.def.edge) == (cell, edge) || self.door_twin(d.def.cell, d.def.edge) == Some((cell, edge))
            {
                return Some(format!("edge {edge} of cell {cell} holds door '{}'", d.def.id));
            }
        }
        let is_exit = self.world.meta.exits.contains(&(cell, edge))
            || ((cell as usize) < self.world.len()
                && edge < 4
                && self.world.cell(cell).edges[edge as usize].kind == EdgeKind::Exit);
        is_exit.then(|| format!("edge {edge} of cell {cell} is a level exit"))
    }

    /// Open a runtime portal gluing edge `a = (cell, edge)` to edge `b` with an opening of `kind`
    /// (see [`World::glue_runtime`]): lighting and GPU cells of the changed cells are refreshed
    /// (reported in the next `step`'s `dirty_cells`) and sleeping bodies in and next to them are
    /// woken so they react to the new opening. Refuses edges a declared door or exit sits on, and
    /// edges whose old neighbour face is a door. Close it with [`GameSession::close_portal`].
    pub fn open_portal(&mut self, a: (CellId, u8), b: (CellId, u8), kind: EdgeKind) -> Result<GlueHandle, String> {
        self.open_portal_with(a, b, kind, &PortalStyle::default())
    }

    /// [`GameSession::open_portal`] with an explicit [`PortalStyle`].
    pub fn open_portal_with(
        &mut self,
        a: (CellId, u8),
        b: (CellId, u8),
        kind: EdgeKind,
        style: &PortalStyle,
    ) -> Result<GlueHandle, String> {
        for slot in [a, b] {
            self.check_portal_edge("open_portal", slot)?;
        }
        let current = |w: &World, (c, e): (CellId, u8)| w.cell(c).edges[e as usize].visuals;
        let visuals_a = style.mouth_a.unwrap_or_else(|| current(&self.world, a));
        let visuals_b = style.mouth_b.unwrap_or_else(|| current(&self.world, b));
        let handle = self.world.glue_runtime_with(a, b, kind, visuals_a, visuals_b)?;
        let changed = handle.changed_cells().to_vec();
        self.after_topology_change(&changed);
        Ok(handle)
    }

    /// Close a portal opened with [`GameSession::open_portal`] or
    /// [`GameSession::open_one_way_portal`], restoring every edge it replaced exactly, refreshing
    /// the changed cells and waking bodies next to them. `Err` for a handle whose portal is no
    /// longer open.
    pub fn close_portal(&mut self, handle: GlueHandle) -> Result<(), String> {
        let changed = self.world.unglue(handle)?;
        self.after_topology_change(&changed);
        Ok(())
    }

    /// [`GameSession::open_portal`] for a one-way portal (see [`World::glue_runtime_one_way`]):
    /// `from` leads to `to`; when `to` was a plain wall it leads back to `from` as the arrival
    /// side (`no_return`), so rays, light and sound see through both ways. Bodies (the player and
    /// guests, NPCs and AI actors, rigid bodies) may walk or roll from `from` into `to` but not
    /// back; shots and particles cross both ways, like rays.
    ///
    /// Refuses edges a declared door or exit sits on (`to` too when it already leads elsewhere
    /// and is left unchanged) and edges whose old neighbour face is a door; refreshes lighting
    /// and GPU cells of the changed cells (reported in the next `step`'s `dirty_cells`) and wakes
    /// nearby bodies. Close it with [`GameSession::close_portal`].
    pub fn open_one_way_portal(
        &mut self,
        from: (CellId, u8),
        to: (CellId, u8),
        kind: EdgeKind,
    ) -> Result<GlueHandle, String> {
        self.open_one_way_portal_with(from, to, kind, &PortalStyle::default())
    }

    /// [`GameSession::open_one_way_portal`] with an explicit [`PortalStyle`]: `mouth_a` is the
    /// look of `from`, `mouth_b` the look of `to`, used only when `to` was a plain wall (an edge
    /// that already leads somewhere keeps its look).
    pub fn open_one_way_portal_with(
        &mut self,
        from: (CellId, u8),
        to: (CellId, u8),
        kind: EdgeKind,
        style: &PortalStyle,
    ) -> Result<GlueHandle, String> {
        for slot in [from, to] {
            self.check_portal_edge("open_one_way_portal", slot)?;
        }
        let current = |w: &World, (c, e): (CellId, u8)| w.cell(c).edges[e as usize].visuals;
        let visuals_from = style.mouth_a.unwrap_or_else(|| current(&self.world, from));
        let visuals_to = style.mouth_b.unwrap_or_else(|| current(&self.world, to));
        let handle = self.world.glue_runtime_one_way_with(from, to, kind, visuals_from, visuals_to)?;
        let changed = handle.changed_cells().to_vec();
        self.after_topology_change(&changed);
        Ok(handle)
    }

    /// `Err` (prefixed with `what`) if the edge `(c, e)` does not exist, or if it or the old
    /// neighbour face behind it holds a declared door or exit: a portal there would replace the
    /// door or wall off its other face.
    fn check_portal_edge(&self, what: &str, (c, e): (CellId, u8)) -> Result<(), String> {
        if (c as usize) >= self.world.len() || e > 3 {
            return Err(format!("{what}: edge {e} of cell {c} does not exist"));
        }
        // The glue also walls off the old neighbour's face, so that face must be free too.
        let mut slots = vec![(c, e)];
        if let Some(twin) = self.door_twin(c, e) {
            slots.push(twin);
        }
        for (sc, se) in slots {
            if let Some(why) = self.reserved_edge(sc, se) {
                return Err(format!("{what}: {why}"));
            }
        }
        Ok(())
    }

    /// The `(cell, edge)` of the solid wall under the crosshair (player 0's aim camera,
    /// [`GameSession::aim_camera`]) within `max_dist` cells of the eye, if it can take a portal: a
    /// plain `Wall` edge that is not a door, an exit or part of an open runtime portal. `None` for
    /// floors, props, openings and anything out of range.
    pub fn portal_target(&self, max_dist: f32) -> Option<(CellId, u8)> {
        let cam = self.aim_camera(0);
        let fwd = cam.basis().0;
        let steps = 4 * (max_dist.max(0.0).ceil() as u32 + 2);
        let hit = march(&self.world, cam.cell, cam.pos, fwd, max_dist, steps);
        if hit.surf != Surf::Wall || hit.index > 3 || (hit.cell as usize) >= self.world.len() {
            return None;
        }
        let (cell, edge) = (hit.cell, hit.index);
        let ok = self.world.cell(cell).edges[edge as usize].kind == EdgeKind::Wall
            && !self.world.is_runtime_portal_edge(cell, edge)
            && self.reserved_edge(cell, edge).is_none()
            && self.door_twin(cell, edge).is_none_or(|(tc, te)| self.reserved_edge(tc, te).is_none());
        ok.then_some((cell, edge))
    }

    /// Refresh lighting/GPU cells for `changed` and wake sleeping bodies in those cells and their
    /// neighbours. NPC and AI paths, sight and constraint unfoldings are recomputed every frame,
    /// so nothing else caches the topology.
    fn after_topology_change(&mut self, changed: &[CellId]) {
        self.refresh_cells(changed);
        let n = self.world.len();
        let mut near: BTreeSet<CellId> = changed.iter().copied().collect();
        for &c in changed {
            if (c as usize) < n {
                for e in &self.world.cell(c).edges {
                    if e.linked() && (e.to as usize) < n {
                        near.insert(e.to);
                    }
                }
            }
        }
        for b in &mut self.physics.bodies {
            if b.sleeping && b.inv_mass() > 0.0 && near.contains(&b.pose.cell) {
                b.wake();
                b.grounded = false;
            }
        }
    }

    /// Close an open door again: its edge becomes the door's `closed_kind` (both sides of a
    /// two-way gluing) and lighting is rebaked. Returns `false` for an unknown, already closed or
    /// misplaced door. The lock state is left as it is.
    pub fn close_door(&mut self, door_id: &str, dirty_cells: &mut Vec<CellId>) -> bool {
        let n = self.world.len();
        let Some(door) = self.doors.iter_mut().find(|d| d.def.id == door_id) else {
            return false;
        };
        if !door.def.open || (door.def.cell as usize) >= n || door.def.edge >= 4 {
            return false;
        }
        door.def.open = false;
        let (cid, e, kind) = (door.def.cell, door.def.edge, door.def.closed_kind);
        self.set_door_edge(cid, e, kind, dirty_cells);
        self.queued_sfx.push("door_hydraulic_open".into());
        true
    }

    /// Evaluate the blueprint rules against `new_events`, run the actions of the rules that match,
    /// then evaluate again against the events those actions produced (up to 4 rounds). Each event
    /// is seen by the rules exactly once; state conditions (`OnItemCollected`, `OnQuestCompleted`)
    /// fire when the state becomes true, not on every frame while it holds.
    ///
    /// `players[k]` is the player who caused `new_events[k]` (missing or `None`: player 0). A
    /// rule's actions act on the player of the first event that matched it (player 0 for
    /// `OnLevelStart` and state conditions), and the events those actions produce count as that
    /// player's in the next round.
    fn evaluate_rules_for(
        &mut self,
        new_events: &[GameEvent],
        players: &[Option<usize>],
        events_out: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
    ) {
        let mut batch: Vec<GameEvent> = new_events.to_vec();
        let mut batch_players: Vec<Option<usize>> = players.to_vec();
        for _round in 0..4 {
            let matched = self.match_rules(&batch, &batch_players);
            self.rules_started = true;
            if matched.iter().all(|(_, actions)| actions.is_empty()) {
                break;
            }
            let before = events_out.len();
            batch_players.clear();
            for (player, actions) in matched {
                self.execute_rule_actions_for(player, actions, events_out, dirty_cells);
                batch_players.resize(events_out.len() - before, Some(player));
            }
            batch = events_out[before..].to_vec();
        }
    }

    /// The rules that match `new_events` (marked fired), in rule order, each with its actions and
    /// the player they act on (see [`GameSession::evaluate_rules_for`]).
    fn match_rules(&mut self, new_events: &[GameEvent], players: &[Option<usize>]) -> Vec<(usize, Vec<RuleAction>)> {
        let mut actions_to_run = Vec::new();
        // Whether an event matched, and the player of the first event that did.
        let by_event = |k: Option<usize>| match k {
            Some(k) => (true, players.get(k).copied().flatten().unwrap_or(0)),
            None => (false, 0),
        };
        for r in &mut self.rules {
            if r.def.once && r.fired {
                continue;
            }
            let req_ok = r.def.require_item.as_ref().is_none_or(|req| self.collected_items.contains(req));
            let state = match &r.def.when {
                RuleCondition::OnItemCollected { item } => Some(self.collected_items.contains(item)),
                RuleCondition::OnQuestCompleted { quest_id } => {
                    Some(self.quests.iter().any(|q| q.id == *quest_id && q.status == QuestStatus::Completed))
                }
                _ => None,
            };
            let (matched, player) =
                if let Some(s) = state {
                    let now = s && req_ok;
                    let rising = now && !r.last_state;
                    r.last_state = now;
                    (rising, 0)
                } else if !req_ok {
                    (false, 0)
                } else {
                    match &r.def.when {
                        RuleCondition::OnLevelStart => (!self.rules_started, 0),
                        RuleCondition::OnActorInteracted { actor_id } => by_event(new_events.iter().position(
                            |ev| matches!(ev, GameEvent::ActorInteracted { actor_id: a, .. } if a == actor_id),
                        )),
                        RuleCondition::OnActorDestroyed { actor_id } => {
                            by_event(new_events.iter().position(
                                |ev| matches!(ev, GameEvent::ActorDestroyed { actor_id: a } if a == actor_id),
                            ))
                        }
                        RuleCondition::OnTriggerEntered { trigger_id } => by_event(new_events.iter().position(
                            |ev| matches!(ev, GameEvent::TriggerEntered { trigger_id: t, .. } if t == trigger_id),
                        )),
                        RuleCondition::OnNpcTalked { npc_id } => by_event(
                            new_events
                                .iter()
                                .position(|ev| matches!(ev, GameEvent::NpcTalked { npc_id: n } if n == npc_id)),
                        ),
                        RuleCondition::OnDialogueChoice { npc_id, choice_label } => {
                            by_event(new_events.iter().position(|ev| {
                                matches!(
                                    ev,
                                    GameEvent::NpcDialogueChoice { npc_id: n, choice_label: l }
                                    if n == npc_id && l == choice_label
                                )
                            }))
                        }
                        RuleCondition::OnNpcDefeated { npc_id } => by_event(
                            new_events
                                .iter()
                                .position(|ev| matches!(ev, GameEvent::NpcDefeated { npc_id: n } if n == npc_id)),
                        ),
                        RuleCondition::OnItemCollected { .. } | RuleCondition::OnQuestCompleted { .. } => (false, 0),
                    }
                };
            if matched {
                r.fired = true;
                actions_to_run.push((player, r.def.actions.clone()));
            }
        }
        actions_to_run
    }

    /// The player a rule or dialogue action for player `player` acts on: the one in the
    /// `player` field while its controls run (a guest is swapped in there), otherwise
    /// `player`'s own slot (player 0 for a player that does not exist).
    fn rule_target_mut(&mut self, player: usize) -> &mut CharacterController {
        if player == self.acting_player || player >= self.player_count() {
            &mut self.player
        } else {
            self.player_mut(player)
        }
    }

    /// Run rule or dialogue `actions` on behalf of player `player`: `HealPlayer` and
    /// `DamagePlayer` change that player's health, `ShowDialogue` and `OpenNpcDialogue` open
    /// the conversation for that player. Everything else is shared.
    fn execute_rule_actions_for(
        &mut self,
        player: usize,
        actions: Vec<RuleAction>,
        events_out: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
    ) {
        let player = if player < self.player_count() { player } else { 0 };
        for act in actions {
            match act {
                RuleAction::ShowMessage { text, duration } => self.show_message(text, duration),
                RuleAction::SetObjective { text } => self.hud.objective_text = text,
                RuleAction::ShowDialogue { speaker, text } => {
                    self.active_npc_dialogue = None;
                    self.active_dialogue = Some((speaker, text));
                    self.dialogue_player = player;
                }
                RuleAction::GiveItem { item } => {
                    self.collected_items.insert(item);
                }
                RuleAction::HealPlayer { amount } => {
                    let p = self.rule_target_mut(player);
                    p.health = (p.health + amount).min(p.max_health);
                    let (pose, z) = (p.pose, p.phys.z);
                    self.spawn_particle_burst(
                        pose.cell,
                        [pose.x, pose.y, z + 0.45],
                        sprite_kind::VFX_HEAL_RING,
                        4,
                        0.6,
                        0.6,
                        -0.1,
                        0.18,
                        1.4,
                    );
                }
                RuleAction::DamagePlayer { amount } => {
                    // Death (GameOver + PlayerCaught) is handled once, at the end of `step`.
                    if amount > 0.0 {
                        let who = if player == self.acting_player || player >= self.player_count() {
                            self.acting_player
                        } else {
                            player
                        };
                        self.hurt_player(who, amount, "rule", None, events_out);
                    } else if !amount.is_nan() {
                        let p = self.rule_target_mut(player);
                        p.health = (p.health - amount).max(0.0);
                    }
                }
                RuleAction::UnlockDoor { door_id } => {
                    if let Some(d) = self.doors.iter_mut().find(|d| d.def.id == door_id) {
                        d.def.locked = false;
                    }
                }
                RuleAction::OpenDoor { door_id } => {
                    self.open_door(&door_id, events_out, dirty_cells);
                }
                RuleAction::CloseDoor { door_id } => {
                    self.close_door(&door_id, dirty_cells);
                }
                RuleAction::PlaySfx { slug } => self.queued_sfx.push(slug),
                RuleAction::PlayMusic { track } => self.queued_music = Some(track),
                RuleAction::SetAmbience { track } => self.queued_ambience = Some(track),
                RuleAction::LoadLevel { level_id } => self.queued_load_level = Some(level_id),
                RuleAction::SaveCheckpoint => self.queued_checkpoint = true,
                RuleAction::StartQuest { quest_id, title, objective } => {
                    if let Some(q) = self.quests.iter_mut().find(|q| q.id == quest_id) {
                        q.title = title.clone();
                        q.objective = objective.clone();
                    } else {
                        self.quests.push(QuestEntry {
                            id: quest_id.clone(),
                            title: title.clone(),
                            objective: objective.clone(),
                            status: QuestStatus::Active,
                            reward_item: None,
                        });
                    }
                    self.hud.objective_text = objective;
                    let title = title.to_ascii_uppercase();
                    self.builtin_message("quest_started", &[("title", &title)], 3.4);
                    events_out.push(GameEvent::QuestStarted { quest_id });
                }
                RuleAction::CompleteQuest { quest_id, reward_item } => {
                    if let Some(q) = self.quests.iter_mut().find(|q| q.id == quest_id) {
                        q.status = QuestStatus::Completed;
                        q.reward_item = reward_item.clone();
                    } else {
                        self.quests.push(QuestEntry {
                            id: quest_id.clone(),
                            title: quest_id.replace('_', " "),
                            objective: "Completed".into(),
                            status: QuestStatus::Completed,
                            reward_item: reward_item.clone(),
                        });
                    }
                    if let Some(item) = reward_item {
                        self.collected_items.insert(item);
                    }
                    let quest = quest_id.to_ascii_uppercase();
                    self.builtin_message("quest_completed", &[("quest", &quest)], 3.6);
                    events_out.push(GameEvent::QuestCompleted { quest_id });
                }
                RuleAction::SetNpcBehavior { npc_id, behavior } => {
                    if let Some(npc) = self.npcs.iter_mut().find(|n| n.id == npc_id) {
                        npc.behavior = behavior;
                    }
                }
                RuleAction::SetNpcDisposition { npc_id, disposition } => {
                    if let Some(npc) = self.npcs.iter_mut().find(|n| n.id == npc_id) {
                        npc.disposition = disposition;
                    }
                }
                RuleAction::OpenNpcDialogue { npc_id, node_id } => {
                    if self.open_npc_dialogue(&npc_id, node_id.as_deref()) {
                        self.dialogue_player = player;
                        events_out.push(GameEvent::NpcTalked { npc_id });
                    }
                }
                RuleAction::SetMusicState { state } => self.request_music_state(&state),
                RuleAction::PlayStinger { stinger } => self.fire_stinger(&stinger),
                RuleAction::SetAudioParam { param, value } => self.set_audio_param(&param, value),
            }
        }
    }

    /// True when pressing interact near this actor does something: it has an interactable tag
    /// (`pickup`, `interactable`, `relic`, `loot`, `objective_beacon`, `keycard`) or a blueprint
    /// rule reacts to interacting with it. Crates, barrels, turrets and view models are not
    /// interactable.
    pub fn actor_is_interactable(&self, actor: &Actor) -> bool {
        !actor.is_view_model()
            && (matches!(
                actor.tag.as_deref(),
                Some("pickup" | "interactable" | "relic" | "loot" | "objective_beacon" | "keycard")
            ) || self
                .rules
                .iter()
                .any(|r| matches!(&r.def.when, RuleCondition::OnActorInteracted { actor_id } if *actor_id == actor.id)))
    }

    /// Removes the physics body of every view-model actor. Called first in [`Self::step`], so an
    /// actor the game turned into a view model since the last step cannot be pushed, shot or
    /// caught in a blast during this one.
    fn remove_view_model_bodies(&mut self) {
        for actor in &mut self.actors {
            if actor.is_view_model()
                && let Some(bid) = actor.body_id.take()
            {
                self.physics.remove_body(bid);
            }
        }
    }

    /// Display name of a projectile's owner for HUD messages: an NPC's name for `"npc:<id>"`, an
    /// actor's `display_name` or else its id (underscores as spaces), upper-cased, for an actor,
    /// `TURRET` otherwise.
    pub fn shooter_name(&self, owner_id: &str) -> String {
        if let Some(npc_id) = owner_id.strip_prefix("npc:")
            && let Some(npc) = self.npcs.iter().find(|n| n.id == npc_id)
        {
            return npc.name.to_ascii_uppercase();
        }
        if !owner_id.is_empty()
            && let Some(actor) = self.actors.iter().find(|a| a.id == owner_id)
        {
            return match &actor.display_name {
                Some(name) => name.to_ascii_uppercase(),
                None => owner_id.replace('_', " ").to_ascii_uppercase(),
            };
        }
        "TURRET".into()
    }

    /// Where the shooter with projectile owner id `owner_id` stands (`"npc:<id>"` or an actor's
    /// id): its cell and position, `None` when there is no such live NPC or actor.
    fn shooter_place(&self, owner_id: &str) -> Option<(CellId, [f32; 2])> {
        let pose = match owner_id.strip_prefix("npc:") {
            Some(npc_id) => self.npcs.iter().find(|n| n.id == npc_id && n.alive)?.pose,
            None if owner_id.is_empty() => return None,
            None => self.actors.iter().find(|a| a.id == owner_id && a.alive)?.pose,
        };
        Some((pose.cell, [pose.x, pose.y]))
    }

    /// Aim a projectile from `shooter` (muzzle at absolute height `muzzle_z` in its chart) at the
    /// player's chest, using the session's sight neighbourhood. `None` without a clear line of
    /// sight. Spawn the result with `session.physics.spawn_projectile(..)`.
    /// See [`aim_projectile_at_player`].
    pub fn aim_at_player(&self, shooter: Pose, muzzle_z: f32, spec: &ShotSpec) -> Option<Projectile> {
        self.aim_at_player_index(0, shooter, muzzle_z, spec)
    }

    /// Queue sound effect `slug` emitted at `pos` in `cell`, panned and attenuated relative to the
    /// listener ([`GameSession::listener_pose`]: view 0's game camera, else the player) through
    /// portals. The sound is heard as far as it is audible: within
    /// `manifold_audio::audible_distance(gain)` cells (about 27 at gain 1, 53 at gain 4), at most
    /// [`MAX_SFX_RANGE`], measured as straight-line distance through sight-passable portals, not
    /// as a count of cell crossings. That range is the mixer's cut-off for the default rolloff
    /// and a catalog entry gain of 1; a palette sound with a smaller `rolloff` or a larger entry
    /// gain can be cut early, so give it an explicit range with
    /// [`GameSession::play_sfx_at_range`]. A sound this session registered with its own gain or
    /// rolloff ([`GameSession::register_sound_with`]) is heard as far as those carry it
    /// ([`GameSession::sound_hearing_range`]). Nothing is queued when the listener cannot hear the
    /// spot. Returns whether it was queued; [`ManifoldGame::sync_audio`] plays the queue.
    pub fn play_sfx_at(&mut self, cell: CellId, pos: [f32; 3], slug: &str, gain: f32) -> bool {
        let range = self.sound_hearing_range(slug, gain);
        self.play_sfx_at_range(cell, pos, slug, gain, range)
    }

    /// [`GameSession::play_sfx_at`] with an explicit hearing range: queued only when the
    /// listener ([`GameSession::listener_pose`]) is within `max_dist` cells of the spot, measured
    /// as straight-line distance through sight-passable portals (see
    /// [`manifold_core::view::hear_within`]). Use it for a palette sound whose `rolloff` or entry
    /// gain makes it carry farther than its gain alone says. A non-finite or negative `max_dist`
    /// queues nothing. Returns whether it was queued.
    pub fn play_sfx_at_range(&mut self, cell: CellId, pos: [f32; 3], slug: &str, gain: f32, max_dist: f32) -> bool {
        if (cell as usize) >= self.world.len() {
            return false;
        }
        let at = SoundAt { kind: SoundKind::ImpactKnock, cell, pos: [pos[0], pos[1]], gain };
        let Some(cue) = manifold_core::view::hear_within(&self.world, &self.listener_pose(), &at, max_dist) else {
            return false;
        };
        self.queued_positional_sfx.push(PositionalSfx {
            slug: slug.to_string(),
            pan: cue.pan,
            distance: cue.distance,
            gain,
            pitch: 1.0,
        });
        true
    }

    /// [`GameSession::play_sfx_at`] at playback rate `pitch`: `2` plays an octave up and twice
    /// as fast, `0.5` an octave down (an engine rev, a pitched impact). Clamped to `0.25..=4.0`
    /// when played; NaN plays as recorded. Heard within the same range as `play_sfx_at`.
    pub fn play_sfx_at_pitched(&mut self, cell: CellId, pos: [f32; 3], slug: &str, gain: f32, pitch: f32) -> bool {
        if !self.play_sfx_at(cell, pos, slug, gain) {
            return false;
        }
        if let Some(p) = self.queued_positional_sfx.last_mut() {
            p.pitch = pitch;
        }
        true
    }

    /// Snapshot everything the session simulates, for checkpoints.
    pub fn capture_state(&self) -> SessionState {
        SessionState {
            world: self.world.clone(),
            light_bake: self.light_bake.clone(),
            gpu_cells: self.gpu_cells.clone(),
            player: self.player.clone(),
            physics: self.physics.clone(),
            actors: self.actors.clone(),
            npcs: self.npcs.clone(),
            quests: self.quests.clone(),
            doors: self.doors.clone(),
            dynamic_lights: self.dynamic_lights.clone(),
            rules: self.rules.clone(),
            rules_started: self.rules_started,
            collected_items: self.collected_items.clone(),
            rng: self.rng,
            elapsed_secs: self.elapsed_secs,
            director_timer: self.director_timer,
            hud_objective: self.hud.objective_text.clone(),
            placed_decals: self.placed_decals.clone(),
            placed_decal_meta: self.placed_decal_meta.clone(),
            next_decal_id: self.next_decal_id,
            guests: self.guests.clone(),
            audio: self.audio.checkpoint(),
        }
    }

    /// Put back a state taken with [`GameSession::capture_state`] on a session of the same level.
    /// Transient effects (particles, lights, dialogue, queued sounds) are cleared, the status is
    /// set to `Playing`, every player stands (not down; a saved health of 0 or less becomes full
    /// health), and every cell is queued as dirty so the GPU copy is refreshed.
    /// Local guests come back as they were saved, but the number of guests stays what it is
    /// now: a guest who joined after the snapshot stands up fresh next to player 0, a saved
    /// guest who has since left is not brought back. Every player keeps its current view
    /// ([`CharacterController::view`], a player setting) and the camera's eased reach, and its
    /// current avatar ([`CharacterController::avatar`]) and the avatar's clip time.
    pub fn restore_state(&mut self, state: &SessionState) {
        let s = state.clone();
        let live_views: Vec<_> = (0..self.player_count())
            .map(|i| {
                let p = self.player(i);
                (p.view, p.view_ease, p.avatar.clone(), p.avatar_anim)
            })
            .collect();
        self.world = s.world;
        self.light_bake = s.light_bake;
        self.gpu_cells = s.gpu_cells;
        self.player = s.player;
        self.physics = s.physics;
        self.actors = s.actors;
        self.npcs = s.npcs;
        self.quests = s.quests;
        self.doors = s.doors;
        self.dynamic_lights = s.dynamic_lights;
        self.rules = s.rules;
        self.rules_started = s.rules_started;
        self.collected_items = s.collected_items;
        self.rng = s.rng;
        self.elapsed_secs = s.elapsed_secs;
        self.director_timer = s.director_timer;
        self.hud.objective_text = s.hud_objective;
        self.placed_decals = s.placed_decals;
        self.placed_decal_meta = s.placed_decal_meta;
        self.next_decal_id = s.next_decal_id;
        self.decals_revision += 1;
        self.restore_guests(s.guests);
        for (i, (view, ease, avatar, anim)) in live_views.into_iter().enumerate().take(self.player_count()) {
            let p = self.player_mut(i);
            p.view = view;
            p.view_ease = ease;
            p.avatar = avatar;
            p.avatar_anim = anim;
        }
        self.stand_all_players();
        self.restore_audio(&s.audio);
        self.particles.clear();
        self.transient_lights.clear();
        self.active_dialogue = None;
        self.active_npc_dialogue = None;
        self.nearby_prompt = None;
        // Deaths and hits of the abandoned timeline are not reported after the restore.
        self.pending_events.clear();
        self.queued_load_level = None;
        self.queued_checkpoint = false;
        self.status = GameStatus::Playing;
        self.hud.status = GameStatus::Playing;
        self.pending_dirty_cells = (0..self.world.len() as CellId).collect();
    }

    /// Carry campaign progress into this session: items become held, completed quests appear
    /// completed in the journal. Used by the [`LevelManager`] on every level load.
    pub fn seed_progress(&mut self, items: &BTreeSet<String>, completed_quests: &BTreeSet<String>) {
        self.collected_items.extend(items.iter().cloned());
        for q in completed_quests {
            if let Some(e) = self.quests.iter_mut().find(|e| e.id == *q) {
                e.status = QuestStatus::Completed;
            } else {
                self.quests.push(QuestEntry {
                    id: q.clone(),
                    title: q.replace('_', " "),
                    objective: "Completed".into(),
                    status: QuestStatus::Completed,
                    reward_item: None,
                });
            }
        }
    }

    /// Whether the player at `pose` (feet at `feet_z`, eye `eye_z` above them) can reach actor
    /// `a`, seen through `u` (the actor's cell in the player's sight unfolding): within
    /// `a.interact_radius` (straight line in the player's chart) and with a clear line from the
    /// eye to the actor (aimed at 0.25 above its base, or, if blocked, 0.6 above it). Returns the
    /// squared distance and the point (in the player's chart) the clear line reached.
    fn actor_in_reach(&self, pose: Pose, feet_z: f32, eye_z: f32, a: &Actor, u: &Unfolded) -> Option<(f32, [f32; 3])> {
        let ap = u.to_root.point([a.pose.x, a.pose.y]);
        let d2 = (ap[0] - pose.x).powi(2) + (ap[1] - pose.y).powi(2);
        // Written so that a NaN distance or radius is out of reach.
        (d2 <= a.interact_radius * a.interact_radius).then_some(())?;
        let base = self.world.cell(a.pose.cell).floor.at(a.pose.x, a.pose.y) + u.to_root.dz + a.z_offset;
        let eye = [pose.x, pose.y, feet_z + eye_z];
        [0.25, 0.6]
            .into_iter()
            .map(|h| [ap[0], ap[1], base + h])
            .find(|&target| clear_line(&self.world, pose.cell, eye, target))
            .map(|target| (d2, target))
    }

    /// What an interact press by the player at `pose` (feet at `feet_z`, eye `eye_z` above them,
    /// looking along `view_dir`) reaches, among the cells of its sight unfolding `sight`:
    /// friendly NPCs within their `interact_radius + npc_slack` (none when `npc_slack` is
    /// `None`) and interactable actors that pass [`Self::actor_in_reach`]. The nearest wins
    /// (an NPC wins a tie), or with [`Self::interact_by_gaze`] the one at the smallest angle
    /// from `view_dir`, if below [`INTERACT_GAZE_MAX_ANGLE`]. The prompt and the press use this
    /// one rule, so they agree on every actor; they differ only for a friendly NPC between its
    /// `interact_radius` and 0.35 beyond it, which the prompt offers (`npc_slack` 0.35) and the
    /// press does not reach (`npc_slack` 0): there the prompt can name the NPC while a press acts
    /// on another target or on nothing.
    pub(crate) fn interact_target(
        &self,
        pose: Pose,
        feet_z: f32,
        eye_z: f32,
        view_dir: [f32; 3],
        sight: &[Unfolded],
        npc_slack: Option<f32>,
    ) -> Option<InteractTarget> {
        let eye = [pose.x, pose.y, feet_z + eye_z];
        // Nearest-first scores by distance, gaze by angle; `None` = not a candidate.
        let score = |d2: f32, target: [f32; 3]| -> Option<f32> {
            if !self.interact_by_gaze {
                return Some(d2);
            }
            let v = [0, 1, 2].map(|k| target[k] - eye[k]);
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let angle = if len < 1.0e-6 {
                0.0
            } else {
                let dot = v[0] * view_dir[0] + v[1] * view_dir[1] + v[2] * view_dir[2];
                (dot / len).clamp(-1.0, 1.0).acos()
            };
            (angle < INTERACT_GAZE_MAX_ANGLE).then_some(angle)
        };
        let mut best: Option<(f32, InteractTarget)> = None;
        if let Some(slack) = npc_slack {
            for (ni, npc) in self.npcs.iter().enumerate() {
                if !npc.alive || npc.disposition == NpcDisposition::Hostile {
                    continue;
                }
                let Some(u) = sight.iter().find(|u| u.cell == npc.pose.cell) else {
                    continue;
                };
                let np = u.to_root.point([npc.pose.x, npc.pose.y]);
                let d2 = (np[0] - pose.x).powi(2) + (np[1] - pose.y).powi(2);
                let reach = npc.interact_radius + slack;
                if d2 > reach * reach {
                    continue;
                }
                let target = [np[0], np[1], npc.feet_z(&self.world) + u.to_root.dz + 0.6];
                if let Some(s) = score(d2, target)
                    && best.as_ref().is_none_or(|(b, _)| s < *b)
                {
                    best = Some((s, InteractTarget::Npc(ni)));
                }
            }
        }
        for (ai, actor) in self.actors.iter().enumerate() {
            if !actor.alive || !self.actor_is_interactable(actor) {
                continue;
            }
            let Some(u) = sight.iter().find(|u| u.cell == actor.pose.cell) else {
                continue;
            };
            if let Some((d2, target)) = self.actor_in_reach(pose, feet_z, eye_z, actor, u)
                && let Some(s) = score(d2, target)
                && best.as_ref().is_none_or(|(b, _)| s < *b)
            {
                best = Some((s, InteractTarget::Actor(ai)));
            }
        }
        best.map(|(_, t)| t)
    }

    /// Interact with the friendly NPC or interactable actor [`Self::interact_target`] picks for
    /// the acting player (only actors when `talk` is false: another player's conversation is
    /// open).
    fn interact_nearby(&mut self, events: &mut Vec<GameEvent>, raw_sounds: &mut Vec<SoundAt>, talk: bool) {
        // The same neighbourhood the prompt uses, so the prompt and the press agree.
        let unfolded =
            unfold(&self.world, self.player.pose.cell, self.sight_depth, self.sight_max_cells.max(1), pass_sight);
        let target = self.interact_target(
            self.player.pose,
            self.player.phys.z,
            self.player.eye_z_current,
            self.acting_aim_camera().basis().0,
            &unfolded,
            talk.then_some(0.0),
        );

        if let Some(InteractTarget::Npc(ni)) = target {
            let npc_id = self.npcs[ni].id.clone();
            if self.open_npc_dialogue(&npc_id, None) {
                events.push(GameEvent::NpcTalked { npc_id });
            }
        } else if let Some(InteractTarget::Actor(ai)) = target {
            let actor = &mut self.actors[ai];
            actor.highlight_timer = 2.0;
            let is_pickup = actor.tag.as_deref() == Some("pickup");
            if is_pickup {
                self.collected_items.insert(actor.id.clone());
                actor.alive = false;
                if let Some(bid) = actor.body_id.take() {
                    self.physics.remove_body(bid);
                }
            }
            events.push(GameEvent::ActorInteracted { actor_id: actor.id.clone(), tag: actor.tag.clone() });
            raw_sounds.push(SoundAt {
                kind: SoundKind::InteractChime,
                cell: actor.pose.cell,
                pos: [actor.pose.x, actor.pose.y],
                gain: 0.9,
            });
            let key = if is_pickup { "collected" } else { "activated" };
            let name = actor.display_label();
            self.builtin_message(key, &[("name", &name)], 2.5);
        }
    }

    /// Advance 3D character physics, dynamic rigid bodies, projectiles, rules, AI, particles & audio by `dt`.
    /// Report (once each) actors and NPCs whose `anim_clip` names a clip their mesh lacks, and
    /// players' avatars with bad values, an unknown mesh or clip names their mesh lacks
    /// ([`GameSession::set_player_avatar`]).
    fn check_anim_clips(&mut self) {
        self.check_avatars();
        let named = self
            .actors
            .iter()
            .filter_map(|a| Some((a.mesh_asset.as_deref()?, a.anim_clip.as_deref()?, a.id.as_str())))
            .chain(
                self.npcs.iter().filter_map(|n| Some((n.mesh_asset.as_str(), n.anim_clip.as_deref()?, n.id.as_str()))),
            );
        let mut new = Vec::new();
        for (mesh, clip, who) in named {
            let Some(m) = self.assets.mesh(mesh) else { continue };
            if m.clip_index(clip).is_none() && !self.warned_anim_clips.contains(&(mesh.to_string(), clip.to_string())) {
                let names: Vec<&str> = (0..m.clip_count()).filter_map(|i| m.clip_name(i)).collect();
                new.push((
                    (mesh.to_string(), clip.to_string()),
                    format!("'{who}': mesh '{mesh}' has no animation clip '{clip}' (clips: {names:?}); playing clip 0"),
                ));
            }
        }
        for (key, msg) in new {
            if self.warned_anim_clips.insert(key) {
                eprintln!("manifold-gameplay: warning: {msg}");
                self.setup_warnings.push(msg);
            }
        }
    }

    /// Void cells and the kill plane. The player dies (Game Over, [`GameEvent::PlayerCaught`] with
    /// `by_actor_id: "void"`, then the usual checkpoint respawn) once standing in a void cell or
    /// with the feet below `kill_z`; NPCs ([`GameEvent::NpcFell`]), actors
    /// ([`GameEvent::ActorDestroyed`]) and loose physics bodies are removed. Does nothing in a
    /// level without void cells and without a kill plane.
    fn apply_void(&mut self, events: &mut Vec<GameEvent>) {
        if self.world.meta.kill_z.is_none() && !self.world.cells.iter().any(|c| c.flags & flag::VOID != 0) {
            return;
        }
        let len = self.world.len();
        for i in 0..self.player_count() {
            let pl = self.player(i);
            if self.status == GameStatus::Playing && !pl.down && (pl.pose.cell as usize) < len {
                let p = pl.pose;
                if self.world.lost_to_void(p.cell, [p.x, p.y], pl.phys.z) {
                    self.player_mut(i).health = 0.0;
                    players::knock_down(
                        &mut self.player,
                        &mut self.guests,
                        &mut self.status,
                        self.death_ends_game,
                        i,
                        "void".into(),
                        events,
                    );
                }
            }
        }
        for npc in &mut self.npcs {
            if !npc.alive || (npc.pose.cell as usize) >= len {
                continue;
            }
            // A hovering NPC floats over a void cell; only the kill plane takes it.
            let z = npc.feet_z(&self.world);
            let lost = if npc.hover > 0.0 {
                self.world.below_kill_plane(z)
            } else {
                self.world.lost_to_void(npc.pose.cell, [npc.pose.x, npc.pose.y], z)
            };
            if lost {
                npc.alive = false;
                if let Some(bid) = npc.body_id.take() {
                    self.physics.remove_body(bid);
                }
                events.push(GameEvent::NpcFell { npc_id: npc.id.clone() });
            }
        }
        for actor in &mut self.actors {
            if !actor.alive || (actor.pose.cell as usize) >= len {
                continue;
            }
            // An actor with a body is judged by the body (it can be pushed or fall); one
            // without by its pose, standing on the floor of its cell.
            let lost = match actor.body_id.and_then(|b| self.physics.body(b)) {
                Some(b) if (b.pose.cell as usize) < len => {
                    self.world.lost_to_void(b.pose.cell, [b.pose.x, b.pose.y], b.z)
                }
                _ => {
                    let z = self.world.cell(actor.pose.cell).floor.at(actor.pose.x, actor.pose.y) + actor.z_offset;
                    self.world.lost_to_void(actor.pose.cell, [actor.pose.x, actor.pose.y], z)
                }
            };
            if lost {
                actor.alive = false;
                if let Some(bid) = actor.body_id.take() {
                    self.physics.remove_body(bid);
                }
                events.push(GameEvent::ActorDestroyed { actor_id: actor.id.clone() });
            }
        }
        // Loose bodies (thrown orbs, debris, bodies without an actor).
        let gone: Vec<BodyId> = self
            .physics
            .bodies
            .iter()
            .filter(|b| {
                b.actor_id.is_none()
                    && (b.pose.cell as usize) < len
                    && self.world.lost_to_void(b.pose.cell, [b.pose.x, b.pose.y], b.z)
            })
            .map(|b| b.id)
            .collect();
        for id in gone {
            self.physics.remove_body(id);
        }
    }

    /// Advance the session by `dt` with `input` driving player 0 (guests, if any, get no input).
    /// Same as [`GameSession::step_players`] with one input.
    pub fn step(&mut self, input: &PlayerInput, dt: f32) -> SessionStepOut {
        self.step_players(std::slice::from_ref(input), dt)
    }

    /// Advance the session by `dt`: `inputs[i]` drives player `i` (player 0 is the `player`
    /// field, guests follow; a missing entry means no input, extra entries are ignored). Each
    /// player's controls are simulated in player order, then the world (physics, projectiles,
    /// actors, NPCs, rules) once.
    pub fn step_players(&mut self, inputs: &[PlayerInput], dt: f32) -> SessionStepOut {
        self.check_anim_clips();
        self.check_view_rigs();
        self.check_extra_meshes();
        self.check_view_model_parents();
        self.remove_view_model_bodies();
        let dt = dt.clamp(0.0, 0.1);
        // Events raised between steps (`damage_player`, `kill_player`) come first; they are
        // reported even when one of them ended the game.
        let mut events = std::mem::take(&mut self.pending_events);
        let mut raw_sounds: Vec<SoundAt> = Vec::new();
        let mut dirty_cells = std::mem::take(&mut self.pending_dirty_cells);

        if self.status != GameStatus::Playing {
            if !events.is_empty() {
                self.note_audio_events(&events);
            }
            if matches!(self.status, GameStatus::GameOver | GameStatus::Victory) {
                // The game has ended, not stopped: the hurt flash of the last hit fades out
                // instead of staying on the end screen.
                for g in &mut self.guests {
                    g.tick_hurt(dt);
                }
                self.player.tick_hurt(dt);
            }
            return SessionStepOut {
                event_players: vec![None; events.len()],
                events,
                sound_cues: Vec::new(),
                dirty_cells,
                threat_level: 0.0,
            };
        }

        self.elapsed_secs += dt;
        self.hitmarker_timer = (self.hitmarker_timer - dt).max(0.0);
        for g in &mut self.guests {
            g.hitmarker_timer = (g.hitmarker_timer - dt).max(0.0);
            g.tick_hurt(dt);
        }
        self.player.tick_hurt(dt);
        let (noises, spans) = self.step_all_player_controls(inputs, dt, &mut events, &mut raw_sounds, &mut dirty_cells);
        self.step_world(dt, &noises, &spans, events, raw_sounds, dirty_cells)
    }

    /// Sections 1 to 5 of the step for the player in the `player` field (a guest is swapped in
    /// there while its controls run): look, flashlight, movement, jumps, weapons, throwing,
    /// markers and interaction. Returns the noise the player made (for stalkers).
    pub(crate) fn step_player_controls(
        &mut self,
        input: &PlayerInput,
        dt: f32,
        events: &mut Vec<GameEvent>,
        raw_sounds: &mut Vec<SoundAt>,
        dirty_cells: &mut Vec<CellId>,
    ) -> f32 {
        self.player.tick_weapons(dt);

        // 1. Camera look (preserving screen-right turning even after Möbius mirror portal flips!)
        let turn_sign = if self.player.pose.mirror { 1.0 } else { -1.0 };
        self.player.pose.yaw += input.look_yaw_delta * turn_sign;
        // The view toggle comes before the pitch clamp, so this step already keeps to the new
        // mode's limits.
        if input.toggle_view && !self.player.view.locked {
            self.player.view.mode = match self.player.view.mode {
                ViewMode::FirstPerson => ViewMode::ThirdPerson,
                ViewMode::ThirdPerson => ViewMode::FirstPerson,
            };
        }
        let (lo, hi) = self.player.pitch_limits();
        self.player.pitch = (self.player.pitch - input.look_pitch_delta).clamp(lo, hi);
        self.player.zoom = (self.player.zoom + input.zoom_delta).clamp(1.0, 3.0);

        if input.toggle_flashlight {
            self.player.flashlight_on = !self.player.flashlight_on;
            raw_sounds.push(SoundAt {
                kind: SoundKind::SwitchToggle,
                cell: self.player.pose.cell,
                pos: [self.player.pose.x, self.player.pose.y],
                gain: 0.55,
            });
        }
        // Only a light that uses the battery (draining on, a finite positive rate) runs it down
        // and is switched off by it.
        let rate = self.player.effective_battery_drain();
        if self.player.flashlight_on && rate > 0.0 {
            self.player.battery = (self.player.battery - dt * rate).max(0.0);
            if self.player.battery <= 0.0 {
                self.player.flashlight_on = false;
            }
        }

        // 2. Full 3D Portal-Aware Character Physics (Jump, Gravity, Crouch, Sprint, Ledge/Prop Stepping!)
        self.player.crouched = input.crouch;
        let target_eye = if self.player.crouched { EYE_CROUCH } else { EYE };
        self.player.eye_z_current += (target_eye - self.player.eye_z_current) * (12.0 * dt).min(1.0);

        let sprinting = input.sprint && !self.player.crouched && self.player.stamina > 0.05;
        let speed = if self.player.crouched {
            self.player.crouch_speed
        } else if sprinting {
            self.player.sprint_speed
        } else {
            self.player.walk_speed
        };

        let (sy, cy) = self.player.pose.yaw.sin_cos();
        let side = if self.player.pose.mirror { -1.0 } else { 1.0 };
        let fwd = [cy, sy];
        let right = [sy * side, -cy * side];
        let mut wish = [
            fwd[0] * input.move_forward + right[0] * input.move_right,
            fwd[1] * input.move_forward + right[1] * input.move_right,
        ];
        let wish_len = (wish[0] * wish[0] + wish[1] * wish[1]).sqrt();
        if wish_len > 1.0 {
            wish[0] /= wish_len;
            wish[1] /= wish_len;
        }

        let player_h_pre = if self.player.crouched { BODY_H_CROUCH } else { BODY_H };
        let was_in_water = self.player.phys.in_water;
        let (char_env, fired_pad_id) = self.physics.sample_player_environment(
            &self.world,
            self.player.pose,
            self.player.phys.z,
            BODY_R,
            player_h_pre,
            dt,
        );
        let move_res = step_character_physics_ex(
            &self.world,
            self.player.pose,
            &mut self.player.phys,
            &CharacterMoveCmd {
                wish_vel_xy: [wish[0] * speed, wish[1] * speed],
                jump_pressed: input.jump,
                crouched: self.player.crouched,
                radius: BODY_R,
            },
            &char_env,
            dt,
        );
        self.player.pose = move_res.pose;

        self.player.update_wall_lean(dt);
        self.player.update_view(&self.world, dt);
        self.player.update_avatar_anim(dt);

        if move_res.jumped || move_res.wall_jumped || move_res.double_jumped {
            events.push(GameEvent::PlayerJumped);
            if move_res.wall_jumped || move_res.double_jumped {
                self.queued_sfx.push("wall_jump_kick".into());
                self.spawn_particle_burst(
                    self.player.pose.cell,
                    [self.player.pose.x, self.player.pose.y, self.player.phys.z + 0.15],
                    sprite_kind::VFX_DUST_PUFF,
                    3,
                    1.1,
                    0.35,
                    0.15,
                    0.12,
                    0.4,
                );
            } else {
                raw_sounds.push(SoundAt {
                    kind: SoundKind::Footstep(self.world.cell(self.player.pose.cell).floor_mat),
                    cell: self.player.pose.cell,
                    pos: [self.player.pose.x, self.player.pose.y],
                    gain: 0.65,
                });
            }
        }
        if move_res.jump_pad_boosted {
            events
                .push(GameEvent::JumpPadLaunched { field_id: fired_pad_id.unwrap_or_else(|| "trampoline_pad".into()) });
            self.queued_sfx.push("jump_pad_boing".into());
            self.spawn_particle_burst(
                self.player.pose.cell,
                [self.player.pose.x, self.player.pose.y, self.player.phys.z + 0.10],
                sprite_kind::VFX_SPARK,
                6,
                2.2,
                0.45,
                0.35,
                0.10,
                1.8,
            );
        }
        if !was_in_water && move_res.in_water {
            events.push(GameEvent::PlayerWaterEntered);
            self.queued_sfx.push("water_splash_big".into());
            self.spawn_particle_burst(
                self.player.pose.cell,
                [self.player.pose.x, self.player.pose.y, self.player.phys.z + 0.30],
                sprite_kind::VFX_WATER_SPLASH,
                5,
                1.4,
                0.50,
                0.65,
                0.14,
                0.8,
            );
        }
        // The carried body follows player 0 (the physics world has one carry grip).
        if self.physics.carried_body.is_some() && self.acting_player == 0 {
            self.physics.step_carry_grab(
                &self.world,
                self.player.pose,
                self.player.phys.z,
                self.player.pitch,
                0.95,
                dt,
            );
        }
        if move_res.landed_impact_speed > 0.8 {
            raw_sounds.push(SoundAt {
                kind: SoundKind::Footstep(self.world.cell(self.player.pose.cell).floor_mat),
                cell: self.player.pose.cell,
                pos: [self.player.pose.x, self.player.pose.y],
                gain: (move_res.landed_impact_speed * 0.35).clamp(0.4, 1.0),
            });
            if move_res.landed_impact_speed > 5.5 {
                let fall_dmg = (move_res.landed_impact_speed - 5.5) * 14.0;
                self.hurt_player(self.acting_player, fall_dmg, "fall", None, events);
            }
        }

        if move_res.crossed_mirror {
            events.push(GameEvent::PortalMirrored { mirrored: self.player.pose.mirror });
            self.spawn_particle_burst(
                self.player.pose.cell,
                [self.player.pose.x, self.player.pose.y, self.player.phys.z + 0.55],
                sprite_kind::VFX_PORTAL_RING,
                4,
                0.7,
                0.65,
                0.0,
                0.24,
                1.4,
            );
            self.builtin_message("mirror_crossed", &[], 2.8);
        }

        if self.exit_ends_level {
            if let Some((ec, ee)) = move_res.touched_exit {
                self.status = GameStatus::Victory;
                events.push(GameEvent::ExitReached { cell: ec, edge: ee });
                raw_sounds.push(SoundAt { kind: SoundKind::ObjectiveComplete, cell: ec, pos: [0.5, 0.5], gain: 0.95 });
                self.builtin_message("exit_reached", &[], 5.0);
            }
        } else {
            // The game decides what an exit does: report each new touch once, keep playing.
            if let Some((ec, ee)) = move_res.touched_exit
                && self.player.touching_exit != move_res.touched_exit
            {
                events.push(GameEvent::ExitReached { cell: ec, edge: ee });
                raw_sounds.push(SoundAt { kind: SoundKind::ObjectiveComplete, cell: ec, pos: [0.5, 0.5], gain: 0.95 });
            }
            if move_res.touched_exit.is_some() {
                self.player.touching_exit = move_res.touched_exit;
            } else if let Some(t) = self.player.touching_exit
                && !still_at_exit(&self.world, &self.player.pose, t)
            {
                self.player.touching_exit = None;
            }
        }

        let move_dist = wish_len.min(1.0) * speed * dt;
        let player_noise = if move_dist > 1.0e-4 && self.player.phys.grounded {
            if sprinting {
                self.player.stamina = (self.player.stamina - dt * 0.22).max(0.0);
                1.0
            } else if self.player.crouched {
                0.15
            } else {
                0.45
            }
        } else {
            self.player.stamina = (self.player.stamina + dt * 0.18).min(1.0);
            0.0
        };

        if move_dist > 1.0e-4 && self.player.phys.grounded {
            self.player.bob_phase += move_dist * 5.2;
            self.player.step_accum += move_dist;
            let stride = if sprinting { 0.88 } else { 0.72 };
            if self.player.step_accum >= stride {
                self.player.step_accum = 0.0;
                let floor_mat = self.world.cell(self.player.pose.cell).floor_mat;
                raw_sounds.push(SoundAt {
                    kind: SoundKind::Footstep(floor_mat),
                    cell: self.player.pose.cell,
                    pos: [self.player.pose.x, self.player.pose.y],
                    gain: if self.player.crouched {
                        0.25
                    } else if sprinting {
                        0.90
                    } else {
                        0.55
                    },
                });
            }
        }

        // 3. Primary Fire (the equipped weapon, see `weapon.rs`) & Secondary Throw (Bouncy Physics Orb / Kick Prop)
        self.step_player_weapon(input, events);

        self.throw_cooldown = (self.throw_cooldown - dt).max(0.0);
        if input.throw_prop && self.throw_cooldown <= 0.0 {
            self.throw_cooldown = 0.35;
            let cam = self.acting_aim_camera();
            let fwd3 = cam.basis().0;
            // Launch a bouncy portal-crossing physics impulse orb OR kick nearest physics prop!
            let index = self.physics.body_index();
            if let Some((hit, to_hit)) =
                self.physics.cast_ray_with_body_chart(&index, &self.world, cam.cell, cam.pos, fwd3, 2.2, Some("player"))
                && let Some(bid) = hit.body_id
                && self.physics.body(bid).is_some_and(|b| b.inv_mass() > 0.0)
            {
                // The kick follows the aim into the prop's own chart: the ray turns through
                // portals, and a prop can be struck from across a link it reaches over.
                let kick = to_hit.inverse().dir3(hit.dir);
                self.physics.apply_impulse(bid, [kick[0] * 48.0, kick[1] * 48.0, (kick[2] + 0.35) * 42.0]);
                self.builtin_message("prop_launched", &[], 1.5);
            } else {
                let mut orb = RigidBody::dynamic_prop(
                    0,
                    None,
                    Pose::new(
                        cam.cell,
                        (cam.pos[0] + fwd3[0] * 0.22).clamp(0.05, 0.95),
                        (cam.pos[1] + fwd3[1] * 0.22).clamp(0.05, 0.95),
                        cam.yaw,
                    ),
                    (cam.pos[2] - 0.12).max(0.05),
                    ColliderShape::Sphere { radius: 0.11 },
                    2.5,
                    0.82,
                );
                orb.vel = [fwd3[0] * 4.8, fwd3[1] * 4.8, fwd3[2] * 4.2 + 1.1];
                orb.tag = "bouncy_orb".into();
                orb.lifetime = Some(self.thrown_orb_lifetime.max(0.5));
                // Keep at most `max_thrown_orbs` alive: the oldest (lowest id) goes first.
                let mut orbs: Vec<BodyId> = self
                    .physics
                    .bodies
                    .iter()
                    .filter(|b| b.tag == "bouncy_orb" && b.actor_id.is_none())
                    .map(|b| b.id)
                    .collect();
                orbs.sort_unstable();
                let keep = self.max_thrown_orbs.max(1) - 1;
                if orbs.len() > keep {
                    for id in orbs[..orbs.len() - keep].iter().copied() {
                        self.physics.remove_body(id);
                    }
                }
                self.physics.add_body(orb);
            }
            self.queued_sfx.push("portal_transition".into());
        }

        // 4. Drop chalk/waypoint floor decal marker (`Q`)
        if input.drop_marker {
            let cid = self.player.pose.cell;
            self.world.cell_mut(cid).decal = decal::MARKER;
            self.gpu_cells[cid as usize] = pack_cell(&self.world, &self.light_bake, cid);
            dirty_cells.push(cid);
            raw_sounds.push(SoundAt {
                kind: SoundKind::MarkerDrop,
                cell: cid,
                pos: [self.player.pose.x, self.player.pose.y],
                gain: 0.6,
            });
        }

        // 5. Interact (`E`) with dialogue, nearby NPCs, 3D Actors, locked/unlocked doors, or Exit panels
        // An open conversation only listens to the player who owns it; another player's press
        // goes to doors, exit panels and things nearby, but starts no second conversation.
        let other_talking = self.has_open_dialogue() && self.dialogue_player != self.acting_player;
        if input.interact {
            if other_talking {
                self.interact_world(events, raw_sounds, dirty_cells, false);
            } else if let Some(active) = self.active_npc_dialogue.clone() {
                let has_choices = self
                    .npcs
                    .iter()
                    .find(|n| n.id == active.npc_id)
                    .and_then(|n| n.dialogue_node(&active.node_id))
                    .is_some_and(|node| !node.choices.is_empty());
                match self.interact_choice(&active) {
                    // Events from the choice join this frame's events and are evaluated once below.
                    Some(idx) if has_choices => {
                        self.select_dialogue_choice_inner(self.acting_player, idx, events, dirty_cells);
                    }
                    // No choices, or every choice is locked: E closes the conversation.
                    _ => self.active_npc_dialogue = None,
                }
            } else if self.active_dialogue.is_some() {
                self.active_dialogue = None;
            } else {
                self.interact_world(events, raw_sounds, dirty_cells, true);
            }
        }
        player_noise
    }

    /// An interact press that is not about the open conversation: a door or exit panel the
    /// player aims at ([`GameSession::aim_camera`]: under the crosshair in third person) wins over
    /// anything merely nearby; `talk` lets it start a conversation with a nearby NPC.
    fn interact_world(
        &mut self,
        events: &mut Vec<GameEvent>,
        raw_sounds: &mut Vec<SoundAt>,
        dirty_cells: &mut Vec<CellId>,
        talk: bool,
    ) {
        let cam = self.acting_aim_camera();
        let fwd3 = cam.basis().0;
        let hit = march(&self.world, cam.cell, cam.pos, fwd3, 1.4, 4);
        let door_match = if hit.surf == Surf::Wall {
            self.doors
                .iter()
                .find(|d| {
                    !d.def.open
                        && ((d.def.cell == hit.cell && d.def.edge == hit.index)
                            || self.door_twin(d.def.cell, d.def.edge) == Some((hit.cell, hit.index)))
                })
                .map(|d| (d.def.id.clone(), d.def.locked, d.def.required_item.clone()))
        } else {
            None
        };
        if hit.surf == Surf::ExitPanel {
            if self.exit_ends_level {
                self.status = GameStatus::Victory;
            }
            events.push(GameEvent::ExitReached { cell: hit.cell, edge: hit.index });
        } else if let Some((did, locked, req)) = door_match {
            // A locked door opens only with its key; one with no key is opened by rules.
            let has_key = req.as_ref().is_some_and(|k| self.collected_items.contains(k));
            if !locked || has_key {
                self.open_door(&did, events, dirty_cells);
                self.builtin_message("door_opened", &[("door", &did)], 2.5);
            } else if let Some(k) = req {
                self.builtin_message("door_locked_key", &[("item", &k)], 2.8);
            } else {
                self.builtin_message("door_locked", &[], 2.8);
            }
        } else {
            self.interact_nearby(events, raw_sounds, talk);
        }
    }

    /// Sections 6 to 11 of the step, once per frame after every player's controls: physics,
    /// projectiles, actors, NPCs, particles, void, rules, director, HUD and sound.
    /// `noises[i]` is player `i`'s noise; `spans` attributes event ranges to players.
    fn step_world(
        &mut self,
        dt: f32,
        noises: &[f32],
        spans: &[(usize, std::ops::Range<usize>)],
        mut events: Vec<GameEvent>,
        mut raw_sounds: Vec<SoundAt>,
        mut dirty_cells: Vec<CellId>,
    ) -> SessionStepOut {
        // 6. Step Portal-Aware 3D Physics World (Rigid Bodies, Bounces, Pushing, Projectiles, Triggers!)
        let player_h = if self.player.crouched { BODY_H_CROUCH } else { BODY_H };
        let phys_events = self.physics.step_players(&self.world, &self.player_probes(), dt);
        // Whatever the push step could not move out of the way blocks the player.
        self.player.pose = self.physics.separate_player_from_bodies(
            &self.world,
            self.player.pose,
            &mut self.player.phys,
            BODY_R,
            player_h,
        );
        for g in &mut self.guests {
            let h = if g.crouched { BODY_H_CROUCH } else { BODY_H };
            g.pose = self.physics.separate_player_from_bodies(&self.world, g.pose, &mut g.phys, BODY_R, h);
        }

        let mut pending_explosions = Vec::new();
        for pev in phys_events {
            match pev {
                PhysicsEvent::BodyImpact { impact_speed, cell, pos, .. } => {
                    raw_sounds.push(SoundAt {
                        kind: SoundKind::ImpactKnock,
                        cell,
                        pos: [pos[0], pos[1]],
                        gain: (impact_speed * 0.25).clamp(0.2, 0.9),
                    });
                }
                PhysicsEvent::BodyPortalMirrored { .. } => {
                    self.queued_sfx.push("mirror_chirality_flip".into());
                }
                PhysicsEvent::BodyEnteredWater { cell, pos, .. } => {
                    self.queued_sfx.push("water_splash_big".into());
                    self.spawn_particle_burst(cell, pos, sprite_kind::VFX_WATER_SPLASH, 4, 1.3, 0.45, 0.6, 0.12, 0.7);
                }
                PhysicsEvent::BodyWoke { .. } => {}
                PhysicsEvent::JumpPadLaunched { field_id, .. } => {
                    self.queued_sfx.push("jump_pad_boing".into());
                    events.push(GameEvent::JumpPadLaunched { field_id });
                }
                PhysicsEvent::ConstraintBroken { name, .. } => {
                    self.queued_sfx.push("rope_snap_twang".into());
                    events.push(GameEvent::ConstraintBroken { name });
                }
                PhysicsEvent::ProjectileBounced { cell, pos, .. } => {
                    self.spawn_particle_burst(cell, pos, sprite_kind::VFX_SPARK, 3, 1.8, 0.30, 0.5, 0.08, 1.8);
                }
                PhysicsEvent::ProjectileHitWorld {
                    owner_id,
                    cell,
                    pos,
                    explosion_radius,
                    explosion_force,
                    explosion_damage,
                    explosion_splash_damage,
                    ..
                } => {
                    self.spawn_particle_burst(cell, pos, sprite_kind::VFX_SPARK, 4, 2.2, 0.35, 0.6, 0.08, 1.8);
                    if explosion_radius > 0.0 {
                        pending_explosions.push((
                            cell,
                            pos,
                            explosion_radius,
                            explosion_force,
                            explosion_damage,
                            explosion_splash_damage,
                            owner_id,
                        ));
                    }
                }
                PhysicsEvent::ProjectileHitBody {
                    owner_id,
                    actor_id,
                    cell,
                    pos,
                    damage,
                    explosion_radius,
                    explosion_force,
                    explosion_damage,
                    explosion_splash_damage,
                    ..
                } => {
                    self.spawn_particle_burst(cell, pos, sprite_kind::VFX_SPARK, 5, 2.4, 0.40, 0.6, 0.09, 2.0);
                    // The hit marker of the guest who fired; player 0's for everything else.
                    let marker = match players::player_of_owner(&owner_id, self.player_count()) {
                        Some(g) if g > 0 => &mut self.guests[g - 1].hitmarker_timer,
                        _ => &mut self.hitmarker_timer,
                    };
                    if let Some(aid) = actor_id {
                        if let Some(npc_id) = aid.strip_prefix("npc:") {
                            if let Some(ni) = self.npcs.iter().position(|n| n.id == npc_id && n.alive) {
                                let npc = &mut self.npcs[ni];
                                npc.highlight_timer = 0.45;
                                *marker = 0.22;
                                self.queued_sfx.push("hitmarker_ping".into());
                                if npc.disposition == NpcDisposition::Hostile {
                                    self.damage_npc(ni, damage, cell, pos, &owner_id, &mut events);
                                } else {
                                    let name = npc.name.to_ascii_uppercase();
                                    let disposition = npc.disposition.as_str().to_ascii_uppercase();
                                    self.builtin_message(
                                        "hold_fire",
                                        &[("name", &name), ("disposition", &disposition)],
                                        2.0,
                                    );
                                }
                            }
                        } else if let Some(actor) = self.actors.iter_mut().find(|a| a.id == aid && a.alive) {
                            actor.highlight_timer = 0.5;
                            *marker = 0.22;
                            self.queued_sfx.push("hitmarker_ping".into());
                            if actor.destructible {
                                actor.health -= damage;
                                if actor.health <= 0.0 {
                                    actor.alive = false;
                                    let dead_id = actor.id.clone();
                                    let er = actor.explosive_radius;
                                    let ef = actor.explosive_force;
                                    let ap = actor.pose;
                                    let az_off = actor.z_offset;
                                    if let Some(bid) = actor.body_id.take() {
                                        self.physics.remove_body(bid);
                                    }
                                    events.push(GameEvent::ActorDestroyed { actor_id: dead_id });
                                    let az = self.actor_blast_z(ap, az_off);
                                    if er > 0.0 {
                                        pending_explosions.push((
                                            ap.cell,
                                            [ap.x, ap.y, az],
                                            er,
                                            ef,
                                            DEFAULT_EXPLOSION_DAMAGE,
                                            DEFAULT_SPLASH_DAMAGE,
                                            owner_id.clone(),
                                        ));
                                    } else {
                                        self.queued_sfx.push("crate_wood_smash".into());
                                        let seed = self.rng.next_u32() as u64;
                                        self.physics.spawn_shatter_debris(ap.cell, [ap.x, ap.y, az], 5, 2.8, seed);
                                    }
                                }
                            }
                        }
                    }
                    if explosion_radius > 0.0 {
                        pending_explosions.push((
                            cell,
                            pos,
                            explosion_radius,
                            explosion_force,
                            explosion_damage,
                            explosion_splash_damage,
                            owner_id,
                        ));
                    }
                }
                PhysicsEvent::ProjectileHitPlayer { damage, owner_id, player, .. } => {
                    // A shot with a NaN damage does nothing (it used to zero the health).
                    if player >= self.player_count() || damage.is_nan() {
                        continue;
                    }
                    if damage > 0.0 {
                        let source = if owner_id.is_empty() { "turret" } else { owner_id.as_str() };
                        let from = self.shooter_place(&owner_id);
                        self.hurt_player(player, damage, source, from, &mut events);
                    } else {
                        let hit = players::slot(&mut self.player, &mut self.guests, player);
                        hit.health = (hit.health - damage).max(0.0);
                    }
                    let dead = self.player(player).health <= 0.0;
                    let shooter = self.shooter_name(&owner_id);
                    let who = if player == 0 { String::new() } else { format!("P{} ", player + 1) };
                    let damage_text = format!("{damage:.0}");
                    self.builtin_message(
                        "hit_by",
                        &[("player", &who), ("shooter", &shooter), ("damage", &damage_text)],
                        1.6,
                    );
                    if dead {
                        let by = if owner_id.is_empty() { "turret".into() } else { owner_id };
                        players::knock_down(
                            &mut self.player,
                            &mut self.guests,
                            &mut self.status,
                            self.death_ends_game,
                            player,
                            by,
                            &mut events,
                        );
                    }
                }
                PhysicsEvent::TriggerEntered { trigger_id, event_tag, .. } => {
                    events.push(GameEvent::TriggerEntered { trigger_id, event_tag });
                }
                PhysicsEvent::TriggerExited { .. } => {}
            }
        }
        for (ec, ep, er, ef, ed, es, owner) in pending_explosions {
            self.trigger_explosion_owned(
                ec,
                ep,
                er,
                ef,
                ed,
                es,
                &owner,
                &mut events,
                &mut dirty_cells,
                &mut raw_sounds,
            );
        }

        // Sync dynamic RigidBodies back into their corresponding Actors!
        for actor in &mut self.actors {
            if !actor.alive {
                continue;
            }
            // A view model is drawn at the camera and must not collide, be pushed or be shot.
            if actor.is_view_model() {
                if let Some(bid) = actor.body_id.take() {
                    self.physics.remove_body(bid);
                }
                continue;
            }
            if let Some(bid) = actor.body_id
                && let Some(b) = self.physics.body(bid)
                && b.inv_mass() > 0.0
                && (b.pose.cell as usize) < self.world.len()
            {
                let floor_z = self.world.cell(b.pose.cell).floor.at(b.pose.x, b.pose.y);
                actor.pose = b.pose;
                actor.z_offset = (b.z - floor_z).max(0.0);
            }
        }

        // 7. Update 3D Actors, Automated Defense Turrets & Portal-Aware Stalker AI
        let player_pose = self.player.pose;
        let dist_to_player = walk_distances_to(&self.world, &[player_pose.cell]);
        // Fields the stalkers descend, one per target cell this frame (see `stalker_distances_to`).
        let mut stalker_fields: Vec<(CellId, Vec<u32>)> = Vec::new();
        let sight_from_player =
            unfold(&self.world, player_pose.cell, self.sight_depth, self.sight_max_cells.max(1), pass_sight);
        // Local multiplayer: threats go for the nearest standing player (see `players.rs`).
        let guest_maps = self.guest_threat_maps();
        let targets = players::threat_targets(
            &self.player,
            &self.guests,
            noises,
            (&dist_to_player, &sight_from_player),
            &guest_maps,
        );
        let mut max_threat = 0.0f32;
        let mut turret_shots = Vec::new();
        let world_len = self.world.len();

        for actor in &mut self.actors {
            if !actor.alive || (!actor.is_view_model() && (actor.pose.cell as usize) >= world_len) {
                continue;
            }
            let t = players::nearest_target(&targets, actor.pose.cell, [actor.pose.x, actor.pose.y]);
            let (player_pose, player_z, player_noise) = (t.pose, t.z, t.noise);
            let (dist_to_player, sight_from_player) = (t.dist, t.sight);
            let speed_mult = if actor.highlight_timer > 0.0 {
                actor.highlight_timer = (actor.highlight_timer - dt).max(0.0);
                2.8
            } else {
                1.0
            };
            actor.anim_time += dt * speed_mult;
            if actor.is_view_model() {
                continue; // animates, but runs no turret or stalker behaviour
            }

            if actor.archetype == ActorArchetype::DefenseTurret {
                actor.ai_cooldown = (actor.ai_cooldown - dt).max(0.0);
                if actor.ai_cooldown <= 0.0
                    && let Some(u) = sight_from_player.iter().find(|u| u.cell == actor.pose.cell)
                {
                    let ap = u.to_root.point([actor.pose.x, actor.pose.y]);
                    let dx = player_pose.x - ap[0];
                    let dy = player_pose.y - ap[1];
                    let d2 = dx * dx + dy * dy;
                    if d2 > 0.3 * 0.3 && d2 < 5.5 * 5.5 {
                        let a_z = self.world.cell(actor.pose.cell).floor.at(actor.pose.x, actor.pose.y) + 0.55;
                        let spec = ShotSpec {
                            owner_id: actor.id.clone(),
                            speed: 6.5,
                            damage: 12.0,
                            radius: 0.05,
                            lifetime: 2.0,
                            tag: "turret_laser".into(),
                            ..ShotSpec::default()
                        };
                        if let Some(shot) = aim_projectile_at_player(
                            &self.world,
                            sight_from_player,
                            actor.pose,
                            a_z,
                            player_pose,
                            player_z + 0.65,
                            &spec,
                        ) {
                            actor.pose.yaw = shot.vel[1].atan2(shot.vel[0]);
                            actor.ai_cooldown = 1.85;
                            turret_shots.push(shot);
                        }
                    }
                }
                continue;
            }

            if actor.archetype != ActorArchetype::StalkerAi {
                continue;
            }

            // Nobody is left to hunt (the last player is down while the session keeps `Playing`,
            // `death_ends_game` off): it gives up and patrols until somebody stands again.
            let nobody_to_hunt = if t.player == 0 { self.player.down } else { self.guests[t.player - 1].down };
            if nobody_to_hunt && actor.ai_state != AiBehaviorState::Patrol {
                actor.ai_state = AiBehaviorState::Patrol;
                actor.ai_target_cell = None;
                actor.lost_sight_secs = 0.0;
            }

            let graph_d = dist_to_player.get(actor.pose.cell as usize).copied().unwrap_or(u32::MAX);
            let threat_cells = actor.stalker.threat_cells;
            if threat_cells > 0 && graph_d < threat_cells {
                let t = 1.0 - (graph_d as f32 / threat_cells as f32);
                max_threat = max_threat.max(t);
            }

            let mut sees_player = false;
            if let Some(u) = sight_from_player.iter().find(|u| u.cell == actor.pose.cell) {
                let ap = u.to_root.point([actor.pose.x, actor.pose.y]);
                let p_z = player_z + 0.7;
                let a_z = self.world.cell(actor.pose.cell).floor.at(actor.pose.x, actor.pose.y) + u.to_root.dz + 0.7;
                if clear_line(&self.world, player_pose.cell, [player_pose.x, player_pose.y, p_z], [ap[0], ap[1], a_z]) {
                    sees_player = true;
                }
            }

            if sees_player {
                if actor.ai_state != AiBehaviorState::Chase {
                    raw_sounds.push(SoundAt {
                        kind: SoundKind::AgentAlert,
                        cell: actor.pose.cell,
                        pos: [actor.pose.x, actor.pose.y],
                        gain: 1.0,
                    });
                }
                actor.ai_state = AiBehaviorState::Chase;
                actor.ai_target_cell = Some(player_pose.cell);
                actor.lost_sight_secs = 0.0;
                max_threat = max_threat.max(0.85);
            } else if player_noise > actor.stalker.hearing_noise && graph_d <= actor.stalker.hearing_cells {
                // A chasing stalker that hears the player keeps chasing (it hears where they are)
                // and gains no lost-sight time; any other goes to look.
                if actor.ai_state != AiBehaviorState::Chase {
                    actor.ai_state = AiBehaviorState::Investigate;
                }
                actor.ai_target_cell = Some(player_pose.cell);
            } else if actor.ai_state == AiBehaviorState::Chase {
                actor.lost_sight_secs += dt;
                if !actor.stalker.omniscient && actor.lost_sight_secs >= non_negative(actor.stalker.lose_sight_secs) {
                    // `ai_target_cell` stays the cell where it last saw (or heard) the player.
                    actor.ai_state = AiBehaviorState::Investigate;
                }
            }
            let omniscient = actor.stalker.omniscient && !nobody_to_hunt;

            // The player is pushed out of the stalker's hitbox, so "caught" means touching it.
            let stalker_r =
                actor.body_id.and_then(|b| self.physics.body(b)).map(|b| b.shape.radius_xy()).unwrap_or(0.16);
            let catch_r = BODY_R + stalker_r + non_negative(actor.stalker.catch_margin);

            let here = actor.pose.cell;
            if here == player_pose.cell
                && (omniscient || actor.ai_state != AiBehaviorState::Patrol)
                && self.status == GameStatus::Playing
            {
                let dx = player_pose.x - actor.pose.x;
                let dy = player_pose.y - actor.pose.y;
                if dx * dx + dy * dy < catch_r * catch_r {
                    players::knock_down(
                        &mut self.player,
                        &mut self.guests,
                        &mut self.status,
                        self.death_ends_game,
                        t.player,
                        actor.id.clone(),
                        &mut events,
                    );
                }
            }

            // Where it goes this frame: Chase (and an omniscient stalker in any state) homes on
            // the player; Investigate walks to `ai_target_cell`, goes for the player if they are
            // in that cell and otherwise gives up there; Patrol wanders door to door. `None` =
            // stand still this frame.
            let door_point = |e: u8| match e {
                0 => [1.05, 0.5],
                1 => [0.5, 1.05],
                2 => [-0.05, 0.5],
                _ => [0.5, -0.05],
            };
            let mut target_xy = None;
            let mut goal_cell = None;
            let mut give_up = false;
            if omniscient || actor.ai_state == AiBehaviorState::Chase {
                if here == player_pose.cell {
                    target_xy = Some([player_pose.x, player_pose.y]);
                } else {
                    goal_cell = Some(player_pose.cell);
                }
            } else if actor.ai_state == AiBehaviorState::Investigate {
                match actor.ai_target_cell {
                    Some(tc) if (tc as usize) < world_len => {
                        if here != tc {
                            goal_cell = Some(tc);
                        } else if player_pose.cell == tc {
                            target_xy = Some([player_pose.x, player_pose.y]);
                        } else {
                            give_up = true; // arrived; nobody here
                        }
                    }
                    _ => give_up = true, // no target, or one outside the world (level change)
                }
            }
            let mut chosen_edge = None;
            if let Some(goal) = goal_cell {
                // Descend a field over the doors the stalker can walk through, and only step
                // toward such a door: `dist_to_player` runs through vents and `pass_walk` alone
                // takes the arrival side of a one-way door, where `try_move` refuses to cross.
                let field = match stalker_fields.iter().position(|(c, _)| *c == goal) {
                    Some(k) => &stalker_fields[k].1,
                    None => {
                        let f = stalker_distances_to(&self.world, goal);
                        stalker_fields.push((goal, f));
                        &stalker_fields[stalker_fields.len() - 1].1
                    }
                };
                // The best door, preferring one not given up (`blocked_doors`); ties go to the
                // lowest edge, so with an empty mask the choice is the plain best door.
                let mut best_d = u32::MAX;
                let mut best_free = u32::MAX;
                let mut free_edge = None;
                for e in 0..4u8 {
                    let edge = &self.world.cell(here).edges[e as usize];
                    if stalker_can_step(&self.world, here, e, Some(goal)) {
                        let nd = field.get(edge.to as usize).copied().unwrap_or(u32::MAX);
                        if nd < best_d {
                            best_d = nd;
                            chosen_edge = Some(e);
                        }
                        if actor.blocked_doors & (1 << e) == 0 && nd < best_free {
                            best_free = nd;
                            free_edge = Some(e);
                        }
                    }
                }
                if free_edge.is_some() {
                    chosen_edge = free_edge;
                } else if best_d != u32::MAX {
                    actor.blocked_doors = 0; // every way on is masked: try them again in turn
                }
                match chosen_edge {
                    Some(e) => target_xy = Some(door_point(e)),
                    // An investigated cell it cannot walk to (void, one-way, vent only).
                    None if !omniscient && actor.ai_state == AiBehaviorState::Investigate => give_up = true,
                    // Chasing a player it cannot walk to: wait in the middle of the cell.
                    None => target_xy = Some([0.5, 0.5]),
                }
            }
            if give_up {
                actor.ai_state = AiBehaviorState::Patrol;
                actor.ai_target_cell = None;
            } else if actor.ai_state == AiBehaviorState::Patrol && !omniscient {
                chosen_edge = patrol_door(&self.world, actor);
                target_xy = chosen_edge.map(door_point);
            }
            if actor.ai_state != AiBehaviorState::Patrol {
                actor.patrol_from = None;
            }
            let ai_speed = non_negative(match actor.ai_state {
                AiBehaviorState::Chase => actor.stalker.chase_speed,
                AiBehaviorState::Investigate => actor.stalker.investigate_speed,
                AiBehaviorState::Patrol => actor.stalker.patrol_speed,
            });

            let target_xy = target_xy.unwrap_or([actor.pose.x, actor.pose.y]);
            let vx = target_xy[0] - actor.pose.x;
            let vy = target_xy[1] - actor.pose.y;
            let vlen = (vx * vx + vy * vy).sqrt();
            if vlen > 1.0e-3 {
                let old = actor.pose;
                actor.pose.yaw = vy.atan2(vx);
                let ai_body = Body { radius: BODY_R * 0.9, height: BODY_H };
                let mv = try_move(
                    &self.world,
                    actor.pose.cell,
                    [actor.pose.x, actor.pose.y],
                    [(vx / vlen) * ai_speed * dt, (vy / vlen) * ai_speed * dt],
                    ai_body,
                );
                actor.pose.cell = mv.cell;
                actor.pose.x = mv.p[0];
                actor.pose.y = mv.p[1];
                actor.pose.yaw = mv.xf.yaw(actor.pose.yaw);
                actor.pose.mirror ^= mv.xf.mirror;
                if let Some(bid) = actor.body_id
                    && let Some(b) = self.physics.body_mut(bid)
                {
                    b.pose = actor.pose;
                    b.z = self.world.cell(actor.pose.cell).floor.at(actor.pose.x, actor.pose.y);
                }
                if mv.cell != old.cell {
                    // The edge it came in by: the far side of the door it chose, else any edge
                    // of the new cell leading back.
                    let came_by = chosen_edge
                        .map(|e| self.world.cell(old.cell).edges[e as usize])
                        .filter(|edge| edge.to == mv.cell)
                        .map(|edge| edge.to_edge)
                        .or_else(|| (0..4u8).find(|&e| self.world.cell(mv.cell).edges[e as usize].to == old.cell));
                    actor.patrol_from = if actor.ai_state == AiBehaviorState::Patrol { came_by } else { None };
                    actor.patrol_steps = actor.patrol_steps.wrapping_add(1);
                    actor.stuck_secs = 0.0;
                    actor.blocked_doors = 0;
                } else if ai_speed > 0.0 && (mv.p[0] - old.x).hypot(mv.p[1] - old.y) < 1.0e-4 {
                    actor.stuck_secs += dt;
                    if actor.stuck_secs >= 1.0 {
                        // Re-pick. Heading for a goal (Chase, Investigate, omniscient): give up
                        // the door it was steering at (a prop in this cell stands between them)
                        // and take the next best one. A patroller takes the next hash that names
                        // another door, if its cell has one (a fixed number of tries;
                        // deterministic).
                        if (actor.ai_state != AiBehaviorState::Patrol || omniscient)
                            && goal_cell.is_some()
                            && let Some(e) = chosen_edge
                        {
                            actor.blocked_doors |= 1 << e;
                        }
                        actor.patrol_steps = actor.patrol_steps.wrapping_add(1);
                        if actor.ai_state == AiBehaviorState::Patrol && !omniscient {
                            for _ in 0..16 {
                                if patrol_door(&self.world, actor) != chosen_edge {
                                    break;
                                }
                                actor.patrol_steps = actor.patrol_steps.wrapping_add(1);
                            }
                        }
                        actor.stuck_secs = 0.0;
                    }
                } else {
                    actor.stuck_secs = 0.0;
                }
            }
        }

        for shot in turret_shots {
            raw_sounds.push(SoundAt {
                kind: SoundKind::GlitchPulse,
                cell: shot.pose.cell,
                pos: [shot.pose.x, shot.pose.y],
                gain: 0.75,
            });
            self.physics.spawn_projectile(shot);
        }

        // 7b. Step Portal-Aware NPCs (Patrol, Companion Follow, Guard, Wander, Hostile) & compute Nearby Prompt
        let talking_id = self.active_npc_dialogue.as_ref().map(|d| d.npc_id.clone());
        let mut npc_shots = Vec::new();
        // Looked up once (again only when an NPC's blocking hitbox changes cell): without a body
        // that stops NPCs they move as they always did.
        let mut npc_blockers = self.physics.npc_blockers();
        for npc in &mut self.npcs {
            if !npc.alive || (npc.pose.cell as usize) >= world_len {
                continue;
            }
            let is_talking = talking_id.as_deref() == Some(npc.id.as_str());
            // Hostiles go for the nearest standing player, a follower follows its player, a
            // talking NPC faces whoever it is talking to.
            let t = players::npc_target(&targets, npc, is_talking, self.dialogue_player);
            let tp = if t.player == 0 { &self.player } else { &self.guests[t.player - 1] };
            let ctx = NpcStepContext {
                world: &self.world,
                player_pose: t.pose,
                player_z: t.z,
                dist_to_player: t.dist,
                sight_from_player: t.sight,
                player_crouching: tp.crouched,
                player_speed: tp.phys.vel[0].hypot(tp.phys.vel[1]),
                dt,
            };
            let before = npc.pose;
            let out = npc::step_npc_locomotion(npc, &ctx, is_talking, &mut self.rng);
            npc::settle_against_bodies(npc, before, &self.world, &self.physics, &npc_blockers, dt, &mut events);
            if out.damaged_player > 0.0 {
                let hurt = players::slot(&mut self.player, &mut self.guests, t.player);
                damage::apply_hurt(
                    hurt,
                    t.player,
                    out.damaged_player,
                    &format!("npc:{}", npc.id),
                    Some((npc.pose.cell, [npc.pose.x, npc.pose.y])),
                    &mut events,
                );
                if hurt.health <= 0.0 {
                    players::knock_down(
                        &mut self.player,
                        &mut self.guests,
                        &mut self.status,
                        self.death_ends_game,
                        t.player,
                        npc.id.clone(),
                        &mut events,
                    );
                }
            }
            if let Some(shot) = out.fired {
                npc_shots.push(shot);
            }
            if let Some(bid) = npc.body_id
                && let Some(b) = self.physics.body_mut(bid)
            {
                let regather = b.blocks_npcs && !b.is_debris && b.pose.cell != npc.pose.cell;
                // The hitbox follows the NPC where it is drawn, hover height included.
                b.pose = npc.pose;
                b.z = npc.feet_z(&self.world);
                if regather {
                    // The NPCs after this one find a hitbox that stops them in its new cell.
                    npc_blockers = self.physics.npc_blockers();
                }
            }
        }
        for shot in npc_shots {
            raw_sounds.push(SoundAt {
                kind: SoundKind::GlitchPulse,
                cell: shot.pose.cell,
                pos: [shot.pose.x, shot.pose.y],
                gain: 0.7,
            });
            self.physics.spawn_projectile(shot);
        }
        self.nearby_prompt = self.interact_prompt_for(
            player_pose,
            self.player.phys.z,
            self.player.eye_z_current,
            self.aim_camera(0).basis().0,
            &sight_from_player,
        );
        self.guest_prompts = (0..self.guests.len())
            .map(|gi| {
                let g = &self.guests[gi];
                let (_, sight) = guest_maps.get(gi)?.as_ref()?;
                let view_dir = self.aim_camera(gi + 1).basis().0;
                self.interact_prompt_for(g.pose, g.phys.z, g.eye_z_current, view_dir, sight)
            })
            .collect();

        // 8. Step Portal-Aware VFX Particles & Transient Explosion/Muzzle Lights
        for p in &mut self.particles {
            p.age += dt;
            p.vel[2] -= self.physics.gravity * p.gravity_scale * dt;
            p.pose.x += p.vel[0] * dt;
            p.pose.y += p.vel[1] * dt;
            p.z = (p.z + p.vel[2] * dt).max(0.02);
            if let Some(e) = exit_edge([p.pose.x, p.pose.y])
                && (p.pose.cell as usize) < self.world.len()
            {
                let edge = &self.world.cell(p.pose.cell).edges[e as usize];
                if edge.linked() && edge.kind.see_through() {
                    let x = xf_of(e, edge);
                    let np = x.point([p.pose.x, p.pose.y]);
                    let nv = x.dir([p.vel[0], p.vel[1]]);
                    p.pose.x = np[0];
                    p.pose.y = np[1];
                    p.vel[0] = nv[0];
                    p.vel[1] = nv[1];
                    p.z += edge.dz;
                    p.pose.cell = edge.to;
                }
            }
        }
        self.particles.retain(|p| p.age < p.lifetime);

        for tl in &mut self.transient_lights {
            tl.age += dt;
        }
        self.transient_lights.retain(|tl| tl.age < tl.lifetime);
        self.step_placed_decals(dt);

        // 8b. Void cells and the kill plane
        self.apply_void(&mut events);

        // 9. Evaluate Declarative Blueprint Event Rules (Unlock Doors, Triggers, Dialogues, Items!)
        // A rule acts on the player whose controls produced the event it reacts to.
        let event_snapshot = events.clone();
        let by = players::event_players(spans, event_snapshot.len());
        self.evaluate_rules_for(&event_snapshot, &by, &mut events, &mut dirty_cells);

        // 9b. Whatever took the last hit point (explosion, fall, rule damage) ends the game here.
        for i in 0..self.player_count() {
            let pl = self.player(i);
            if self.status == GameStatus::Playing && !pl.down && pl.health <= 0.0 {
                players::knock_down(
                    &mut self.player,
                    &mut self.guests,
                    &mut self.status,
                    self.death_ends_game,
                    i,
                    "environment".into(),
                    &mut events,
                );
            }
        }
        self.close_dialogue_of_down_owner();

        // 10. Optional Director dynamic luminaire events & incremental light rebake
        if self.director_flicker_enabled && !self.world.is_empty() {
            self.director_timer -= dt;
            if self.director_timer <= 0.0 {
                self.director_timer = self.rng.range_f32(4.0, 9.0);
                let pick = self.rng.below(self.world.len()) as CellId;
                let cur = self.world.cell(pick).light;
                if cur == Light::On {
                    self.world.cell_mut(pick).light = Light::Flicker;
                    let rebaked = rebake_around(&self.world, &mut self.light_bake, &[pick], &self.bake_config);
                    for &cid in &rebaked {
                        self.gpu_cells[cid as usize] = pack_cell(&self.world, &self.light_bake, cid);
                    }
                    if !rebaked.is_empty() {
                        events.push(GameEvent::LightsChanged { count: rebaked.len() });
                        dirty_cells.extend(rebaked);
                    }
                }
            }
        }

        // 11. Update HUD & Post-Process state
        if self.message_timer > 0.0 {
            self.message_timer -= dt;
            if self.message_timer <= 0.0 {
                self.hud.message = None;
            }
        }
        self.post.time = self.elapsed_secs;
        let max_threat =
            max_threat.max(if self.extra_threat.is_finite() { self.extra_threat.clamp(0.0, 1.0) } else { 0.0 });
        self.post.threat = max_threat;
        self.post.glitch = if self.post.profile == PostProfile::RetroCamcorder { max_threat * 0.45 } else { 0.0 };
        self.post.snow = if self.status == GameStatus::GameOver { 0.85 } else { 0.0 };

        self.hud.status = self.status;
        self.hud.elapsed_secs = self.elapsed_secs;
        self.hud.stamina = self.player.stamina;
        self.hud.battery = self.player.battery;
        self.hud.flashlight_on = self.player.flashlight_on;
        self.hud.crouched = self.player.crouched;
        self.hud.mirrored = self.player.pose.mirror;
        self.hud.zoom = self.player.zoom;
        self.hud.status_line = match &self.status_line_override {
            Some(line) => line.clone(),
            None => players::status_line(&self.player),
        };

        let listener = self.listener_pose();
        let sound_cues: Vec<SoundCue> = raw_sounds.iter().filter_map(|s| hear(&self.world, &listener, s, 10)).collect();

        // Audio only (reads the frame, changes nothing the simulation uses).
        self.note_audio_frame(&events, dt);

        let event_players = players::event_players(spans, events.len());
        SessionStepOut { events, sound_cues, dirty_cells, threat_level: max_threat, event_players }
    }

    /// Build the dynamic 3D mesh BVH frame and billboard sprites (NPCs, actors, projectiles, physics orbs, and VFX particles).
    /// The entities of player 0's view; see [`GameSession::build_visual_entities_for_view`].
    pub fn build_visual_entities(&self) -> (MeshGpuFrame, Vec<SpriteInst>) {
        self.build_visual_entities_for_view(0)
    }

    /// Hand a mesh frame from [`GameSession::build_visual_entities`] back once it has been
    /// rendered, so the next one is written into its allocations
    /// (`AssetRegistry::recycle_gpu_frame`). Optional; the engine's own run loop does it.
    pub fn recycle_visual_entities(&self, meshes: MeshGpuFrame) {
        self.assets.recycle_gpu_frame(meshes);
    }

    /// [`GameSession::build_visual_entities`] for player `view`'s view (split-screen): actors
    /// whose [`Actor::view_visibility`] hides them in this view are left out. Every player's
    /// body is a sprite owned by its player index, so the renderer skips a body right in front
    /// of its own camera (`FrameScene::view_player`); in a built-in third-person view
    /// ([`GameSession::third_person_active`]) the viewing player's own body is instead drawn from
    /// [`OWN_BODY_HIDE_DIST`] of the camera on, with copies in the neighbour cells it reaches into
    /// (see the [`third_person`] module), and view models are not drawn. A player with an avatar
    /// ([`GameSession::set_player_avatar`]) is its mesh instead, except in its own view while
    /// [`GameSession::own_body_visible`] is `false` (see the [`avatar`] module).
    pub fn build_visual_entities_for_view(&self, view: usize) -> (MeshGpuFrame, Vec<SpriteInst>) {
        let mut placements = Vec::with_capacity(self.actors.len() + self.npcs.len());
        // Animation clip of each placement (0 when unnamed or unknown).
        let mut clips: Vec<usize> = Vec::with_capacity(self.actors.len() + self.npcs.len());
        let clip_of =
            |mesh: &str, clip: Option<&str>| clip.and_then(|c| self.assets.mesh(mesh)?.clip_index(c)).unwrap_or(0);
        let mut sprites = Vec::new();
        // Distances from this view's camera, for LOD chains and `ExtraMesh::cull_distance`
        // (flooded on first use, so a frame that needs neither pays nothing).
        let mut distances = view_distance::LazyViewDistances::new(
            &self.world,
            (view < self.player_count()).then(|| self.view_camera(view)),
            self.assets.max_lod_distance().max(self.extra_mesh_cull_range(view)),
        );

        // Render all alive articulated 3D NPCs + floating world-space quest/talk badges
        for npc in &self.npcs {
            if !npc.alive {
                continue;
            }
            if let Some(source) = self.assets.mesh(&npc.mesh_asset) {
                let mesh = self.lod_mesh_in_view(source, &npc.pose, &mut distances);
                clips.push(lod_clip(source, mesh, clip_of(&npc.mesh_asset, npc.anim_clip.as_deref())));
                placements.push(MeshPlacement {
                    mesh_id: &mesh.id,
                    pose: npc.pose,
                    z_offset: npc.z_offset,
                    scale: npc.scale,
                    anim_time: npc.anim_time,
                    highlighted: npc.highlight_timer > 0.0,
                    tilt: npc.tilt,
                    tint: npc.tint,
                    opacity: npc.opacity,
                    ..Default::default()
                });
            }
            if (npc.pose.cell as usize) < self.world.len() {
                let nf = self.world.cell(npc.pose.cell).floor.at(npc.pose.x, npc.pose.y);
                let bob = (self.elapsed_secs * 3.0).sin() * 0.03;
                let has_open_quest = npc
                    .quest_id
                    .as_ref()
                    .is_some_and(|qid| !self.quests.iter().any(|q| q.id == *qid && q.status == QuestStatus::Completed));
                if has_open_quest || npc.role == NpcRole::QuestGiver {
                    sprites.push(SpriteInst {
                        cell: npc.pose.cell,
                        pos: [npc.pose.x, npc.pose.y, nf + 1.05 * npc.scale + bob],
                        half_width: 0.13,
                        height: 0.26,
                        kind: sprite_kind::NPC_QUEST_STAR,
                        frame: ((self.elapsed_secs * 6.0) as u8) & 3,
                        owner: NO_OWNER,
                        yaw: npc.pose.yaw,
                        glow: 1.65,
                        alpha: 0.96,
                        near_skip: 0.05,
                        ..SpriteInst::default()
                    });
                } else if npc.disposition == NpcDisposition::Friendly {
                    sprites.push(SpriteInst {
                        cell: npc.pose.cell,
                        pos: [npc.pose.x, npc.pose.y, nf + 1.02 * npc.scale + bob],
                        half_width: 0.11,
                        height: 0.22,
                        kind: sprite_kind::NPC_FRIENDLY_BADGE,
                        frame: ((self.elapsed_secs * 4.0) as u8) & 3,
                        owner: NO_OWNER,
                        yaw: npc.pose.yaw,
                        glow: 1.1,
                        alpha: 0.88,
                        near_skip: 0.05,
                        ..SpriteInst::default()
                    });
                }
            }
        }

        // A game that draws its own bodies turns the billboards off (`player_body_sprites`). In a
        // built-in third-person view the viewing player's own body is drawn whole and up close.
        // A player with an avatar is its mesh instead, where the view shows it (see `avatar`).
        let body_sprites = self.player_body_sprites;
        let own_third_person = self.third_person_active(view).then_some(view);
        let mut body_sprite = [false; manifold_core::view::MAX_PLAYERS];
        for (i, sprite) in body_sprite.iter_mut().enumerate().take(self.player_count()) {
            match self.body_draw(i, view) {
                avatar::BodyDraw::Mesh(m, clip) => {
                    clips.push(clip);
                    placements.push(m);
                }
                avatar::BodyDraw::Nothing => {}
                avatar::BodyDraw::Sprite => *sprite = body_sprites,
            }
        }
        if body_sprite[0] {
            third_person::push_body_sprite(
                &self.world,
                &mut sprites,
                SpriteInst {
                    cell: self.player.pose.cell,
                    pos: [self.player.pose.x, self.player.pose.y, self.player.phys.z],
                    half_width: 0.20,
                    height: if self.player.crouched { 0.50 } else { 0.90 },
                    kind: sprite_kind::PLAYER_BODY,
                    frame: ((self.elapsed_secs * 4.0) as u8) & 3,
                    owner: 0,
                    yaw: self.player.pose.yaw,
                    glow: if self.player.flashlight_on { 0.4 } else { 0.0 },
                    alpha: 1.0,
                    // With guests, the renderer's owner rule hides each body from its own camera, so
                    // the others can see it up close.
                    near_skip: if self.guests.is_empty() { 0.65 } else { 0.05 },
                    ..SpriteInst::default()
                },
                own_third_person == Some(0),
            );
        }
        for (gi, g) in self.guests.iter().enumerate().filter(|(gi, _)| body_sprite[gi + 1]) {
            third_person::push_body_sprite(
                &self.world,
                &mut sprites,
                SpriteInst {
                    cell: g.pose.cell,
                    pos: [g.pose.x, g.pose.y, g.phys.z],
                    half_width: 0.20,
                    height: if g.crouched || g.down { 0.50 } else { 0.90 },
                    kind: sprite_kind::PLAYER_BODY,
                    frame: ((self.elapsed_secs * 4.0) as u8) & 3,
                    owner: (gi + 1) as u8,
                    yaw: g.pose.yaw,
                    glow: if g.flashlight_on { 0.4 } else { 0.0 },
                    alpha: 1.0,
                    near_skip: 0.05,
                    ..SpriteInst::default()
                },
                own_third_person == Some(gi + 1),
            );
        }

        // View models are held in front of the camera of this very frame (no lag, and the right
        // cell and mirror state right after a portal crossing). Each one is drawn only in the
        // view of the player holding it, placed from that player's camera; not in the built-in
        // third-person view (a game camera still holds them).
        let view_camera = (view < self.player_count() && own_third_person.is_none()).then(|| self.view_camera(view));
        for a in &self.actors {
            if !a.alive || !a.view_visibility.visible_in(view) {
                continue;
            }
            if a.is_view_model() {
                if let Some(mount) = self.view_model_mount(a)
                    && mount.player == view
                    && let Some(view_camera) = &view_camera
                    && let Some(mesh_id) = &a.mesh_asset
                    && self.assets.mesh(mesh_id).is_some()
                {
                    let (pose, z, tilt) = mount.place(view_camera);
                    clips.push(clip_of(mesh_id, a.anim_clip.as_deref()));
                    placements.push(MeshPlacement {
                        mesh_id,
                        pose,
                        z_offset: z,
                        scale: a.scale,
                        anim_time: a.anim_time,
                        tilt,
                        view_model: true,
                        tint: a.tint,
                        opacity: a.opacity,
                        ..Default::default()
                    });
                }
                continue;
            }
            if let Some(mesh_id) = &a.mesh_asset
                && let Some(source) = self.assets.mesh(mesh_id)
            {
                let mesh = self.lod_mesh_in_view(source, &a.pose, &mut distances);
                clips.push(lod_clip(source, mesh, clip_of(mesh_id, a.anim_clip.as_deref())));
                placements.push(MeshPlacement {
                    mesh_id: &mesh.id,
                    pose: a.pose,
                    z_offset: a.z_offset,
                    scale: a.scale,
                    anim_time: a.anim_time,
                    highlighted: a.highlight_timer > 0.0,
                    tilt: a.tilt,
                    tint: a.tint,
                    opacity: a.opacity,
                    emits_light: a.emits_light,
                    ..Default::default()
                });
            } else if a.archetype == ActorArchetype::StalkerAi && (a.pose.cell as usize) < self.world.len() {
                let af = self.world.cell(a.pose.cell).floor.at(a.pose.x, a.pose.y);
                sprites.push(SpriteInst {
                    cell: a.pose.cell,
                    pos: [a.pose.x, a.pose.y, af],
                    half_width: 0.24,
                    height: 1.05,
                    kind: sprite_kind::STALKER_ENTITY,
                    frame: ((a.anim_time * 5.0) as u8) & 3,
                    owner: NO_OWNER,
                    yaw: a.pose.yaw,
                    glow: 0.35,
                    alpha: 1.0,
                    near_skip: 0.05,
                    ..SpriteInst::default()
                });
            }
        }

        // Render free-standing thrown physics orbs & bouncing shatter debris shards (non-actor rigid
        // bodies). Debris is listed after projectiles: the renderer draws the first `MAX_SPRITES`
        // of the list, so the least important sprites (debris, then particles) come last.
        let mut debris = Vec::new();
        for b in &self.physics.bodies {
            if b.actor_id.is_none() && b.tag == "bouncy_orb" {
                let r = b.shape.radius_xy();
                sprites.push(SpriteInst {
                    cell: b.pose.cell,
                    pos: [b.pose.x, b.pose.y, b.z],
                    half_width: r,
                    height: r * 2.0,
                    kind: sprite_kind::HOLOGRAM_BEACON,
                    frame: ((self.elapsed_secs * 8.0) as u8) & 3,
                    owner: NO_OWNER,
                    yaw: b.pose.yaw,
                    glow: 1.4,
                    alpha: 0.95,
                    near_skip: 0.05,
                    ..SpriteInst::default()
                });
            } else if b.is_debris {
                let r = b.shape.radius_xy().max(0.04);
                debris.push(SpriteInst {
                    cell: b.pose.cell,
                    pos: [b.pose.x, b.pose.y, b.z],
                    half_width: r * 1.4,
                    height: r * 2.4,
                    kind: sprite_kind::VFX_DUST_PUFF,
                    frame: 0,
                    owner: NO_OWNER,
                    yaw: b.pose.yaw,
                    glow: 0.25,
                    alpha: 0.90,
                    near_skip: 0.05,
                    ..SpriteInst::default()
                });
            }
        }
        // Render glowing anchor nodes for active rope & spring physics constraints!
        for con in &self.physics.constraints {
            if !con.broken
                && matches!(
                    con.kind,
                    manifold_core::world::ConstraintKind::DistanceRope
                        | manifold_core::world::ConstraintKind::SpringDamper
                )
            {
                sprites.push(SpriteInst {
                    cell: con.anchor_cell,
                    pos: [con.anchor_pos[0], con.anchor_pos[1], (con.anchor_pos[2] - 0.12).max(0.02)],
                    half_width: 0.11,
                    height: 0.22,
                    kind: sprite_kind::VFX_GRAPPLE_NODE,
                    frame: ((self.elapsed_secs * 6.0) as u8) & 3,
                    owner: NO_OWNER,
                    yaw: 0.0,
                    glow: 1.5,
                    alpha: 0.95,
                    near_skip: 0.05,
                    ..SpriteInst::default()
                });
            }
        }

        // Render airborne portal-crossing projectiles
        for proj in &self.physics.projectiles {
            let kind = if proj.color[0] > 0.7 { sprite_kind::VFX_FIREBALL } else { sprite_kind::VFX_SPARK };
            sprites.push(SpriteInst {
                cell: proj.pose.cell,
                pos: [proj.pose.x, proj.pose.y, (proj.z - proj.radius).max(0.0)],
                half_width: proj.radius * 1.9,
                height: proj.radius * 3.8,
                kind,
                frame: ((self.elapsed_secs * 16.0) as u8) & 3,
                owner: NO_OWNER,
                yaw: proj.pose.yaw,
                glow: 2.2,
                alpha: 1.0,
                near_skip: 0.05,
                ..SpriteInst::default()
            });
        }
        sprites.append(&mut debris);

        // Render portal-aware VFX particles (last: the first sprites dropped past the cap)
        for p in &self.particles {
            let frac = (p.age / p.lifetime.max(0.01)).clamp(0.0, 1.0);
            let frame = ((frac * 3.99) as u8).min(3);
            sprites.push(SpriteInst {
                cell: p.pose.cell,
                pos: [p.pose.x, p.pose.y, (p.z - p.radius).max(0.0)],
                half_width: p.radius * (1.0 + frac * 0.4),
                height: p.radius * 2.0 * (1.0 + frac * 0.4),
                kind: p.kind,
                frame,
                owner: NO_OWNER,
                yaw: p.pose.yaw,
                glow: p.glow * (1.0 - frac * 0.7),
                alpha: (1.0 - frac).clamp(0.15, 1.0),
                near_skip: 0.05,
                tint: p.tint,
            });
        }

        // The game's own meshes, after the actors.
        let mut culled = 0u32;
        for e in &self.extra_meshes {
            if !e.view_visibility.visible_in(view) {
                continue;
            }
            let Some(source) = self.extra_mesh_asset(e) else {
                continue;
            };
            if e.cull_distance.is_finite()
                && e.cull_distance > 0.0
                && distances.get().is_some_and(|t| t.beyond(&e.pose, e.cull_distance))
            {
                culled += 1;
                continue;
            }
            let mesh = if e.lod { self.lod_mesh_in_view(source, &e.pose, &mut distances) } else { source };
            let clip = match e.clip {
                Some(c) => Some(c as usize).filter(|&c| c < source.clip_count()).unwrap_or(0),
                None => e.anim_clip.as_deref().and_then(|c| source.clip_index(c)).unwrap_or(0),
            };
            clips.push(lod_clip(source, mesh, clip));
            placements.push(MeshPlacement {
                mesh_id: &mesh.id,
                pose: e.pose,
                z_offset: e.z,
                absolute_z: e.absolute_z,
                casts_shadow: e.casts_shadow,
                ray_mask: e.ray_mask,
                emits_light: e.emits_light,
                scale: e.scale,
                tilt: e.tilt,
                anim_time: e.anim_time,
                highlighted: e.highlighted,
                tint: e.tint,
                opacity: e.opacity,
                motion_key: e.motion_key,
                ..Default::default()
            });
        }

        self.extra_meshes_culled.store(culled, std::sync::atomic::Ordering::Relaxed);

        debug_assert_eq!(clips.len(), placements.len());
        let mesh_frame = self.assets.build_gpu_frame_with_clips(&self.world, &placements, &clips);
        (mesh_frame, sprites)
    }

    /// The mesh an `extra_meshes` entry draws: its handle's when it has one, else its id's.
    fn extra_mesh_asset(&self, e: &ExtraMesh) -> Option<&manifold_assets::MeshAsset> {
        match e.mesh {
            Some(handle) => self.assets.mesh_by_handle(handle),
            None => self.assets.mesh(&e.mesh_id),
        }
    }

    /// The largest `cull_distance` of the `extra_meshes` entries visible in player `view`'s view
    /// (`0.0` when none asks for culling).
    fn extra_mesh_cull_range(&self, view: usize) -> f32 {
        self.extra_meshes
            .iter()
            .filter(|e| e.view_visibility.visible_in(view) && e.cull_distance.is_finite())
            .map(|e| e.cull_distance)
            .fold(0.0f32, f32::max)
    }

    /// The mesh to draw for `mesh` at `pose` in the view `distances` measures: the level of its
    /// LOD chain (`AssetRegistry::set_mesh_lods`) for the camera's distance, or `mesh` itself
    /// when it has no chain or the view has no camera. A pose beyond the measured range is at
    /// the last level.
    fn lod_mesh_in_view<'a>(
        &'a self,
        mesh: &'a manifold_assets::MeshAsset,
        pose: &Pose,
        distances: &mut view_distance::LazyViewDistances<'_>,
    ) -> &'a manifold_assets::MeshAsset {
        if !self.assets.has_mesh_lods(mesh) {
            return mesh;
        }
        match distances.get() {
            Some(table) => self.assets.lod_mesh(mesh, table.distance(pose)),
            None => mesh,
        }
    }

    /// Distances from the camera of player `view`'s view ([`GameSession::view_camera`]) to poses
    /// within `range` cells of it, through portals: one flood over the cells in range, then a
    /// cheap query per pose (`table.distance(&pose)`, `None` = beyond the range). It is what
    /// `ExtraMesh::cull_distance` uses; a game can call it once a frame for its own distance
    /// logic (spawning, far-mesh swaps). `None` when `view` is not a player.
    pub fn view_distances(&self, view: usize, range: f32) -> Option<ViewDistances> {
        (view < self.player_count()).then(|| ViewDistances::new(&self.world, &self.view_camera(view), range))
    }

    /// How many `extra_meshes` entries their `cull_distance` left out of the frame built last
    /// ([`GameSession::build_visual_entities_for_view`]; with several views, of the view built
    /// last).
    pub fn last_extra_meshes_culled(&self) -> usize {
        self.extra_meshes_culled.load(std::sync::atomic::Ordering::Relaxed) as usize
    }

    /// Report (once each) `extra_meshes` entries whose mesh id the registry does not hold, or
    /// whose `anim_clip` names a clip their mesh lacks, in [`GameSession::setup_warnings`].
    fn check_extra_meshes(&mut self) {
        let mut new: Vec<(String, Option<String>, String)> = Vec::new();
        for e in &self.extra_meshes {
            if let Some(handle) = e.mesh {
                // A handle names its mesh by index, and `clip` its clip: only a handle of another
                // registry can be wrong, and all of those share one warning.
                if self.assets.mesh_by_handle(handle).is_none()
                    && !self.warned_extra_meshes.contains(STALE_MESH_HANDLE)
                    && !new.iter().any(|(id, ..)| id == STALE_MESH_HANDLE)
                {
                    let msg = "extra_meshes: a mesh handle is not from this session's registry \
                               (AssetRegistry::mesh_handle): not drawn"
                        .to_string();
                    new.push((STALE_MESH_HANDLE.to_string(), None, msg));
                }
                continue;
            }
            match (self.assets.mesh(&e.mesh_id), e.anim_clip.as_deref().filter(|_| e.clip.is_none())) {
                (None, _) if !self.warned_extra_meshes.contains(&e.mesh_id) => {
                    let msg = format!("unknown mesh '{}' used by extra_meshes: not drawn", e.mesh_id);
                    new.push((e.mesh_id.clone(), None, msg));
                }
                // The warned set is searched by reference: an entry that keeps an unknown clip
                // name costs no allocation per frame once it has been reported.
                (Some(m), Some(clip))
                    if m.clip_index(clip).is_none()
                        && !self.warned_anim_clips.iter().any(|(wm, wc)| *wm == e.mesh_id && wc == clip) =>
                {
                    let names: Vec<&str> = (0..m.clip_count()).filter_map(|i| m.clip_name(i)).collect();
                    let msg = format!(
                        "extra_meshes: mesh '{}' has no animation clip '{clip}' (clips: {names:?}); playing clip 0",
                        e.mesh_id
                    );
                    new.push((e.mesh_id.clone(), Some(clip.to_string()), msg));
                }
                _ => {}
            }
        }
        for (mesh, clip, msg) in new {
            let first = match clip {
                None => self.warned_extra_meshes.insert(mesh),
                Some(clip) => self.warned_anim_clips.insert((mesh, clip)),
            };
            if first {
                eprintln!("manifold-gameplay: warning: {msg}");
                self.setup_warnings.push(msg);
            }
        }
    }

    /// Build active colored dynamic point/spot lights for [`manifold_render::FrameScene::dynamic_lights`].
    ///
    /// A player's flashlight is one of them whenever it is not the camera headlamp: in a built-in
    /// third-person view ([`GameSession::third_person_active`]) a spot light at the character's
    /// eye (0.15 cells ahead of it along the aim, [`GameSession::aim_camera`]), and in first
    /// person with [`FlashlightMode::Handheld`] a spot at the mode's offset from the eye. Both
    /// point along the aim, take [`GameSession::flashlight`]'s colour, cone and reach (`range`),
    /// its `candela` in physical shading (where they are shadowed like any dynamic light) and its
    /// `intensity` in stylised shading ([`DynamicLightInput::stylised_intensity`]), and are seen
    /// in every view. Every light takes one entry of the frame's GPU dynamic-light table
    /// ([`manifold_render::MAX_GPU_DYN_LIGHTS`], 4,096 entries) per cell within its reach.
    pub fn build_dynamic_lights(&self) -> Vec<DynamicLightInput> {
        let mut out = Vec::with_capacity(
            self.dynamic_lights.len()
                + self.transient_lights.len()
                + self.player_count()
                + self.physics.projectiles.len(),
        );
        for (i, dl) in self.dynamic_lights.iter().enumerate() {
            let flick = if dl.flicker > 0.001 {
                let wave = (self.elapsed_secs * 11.5 + i as f32 * 2.3).sin()
                    * (self.elapsed_secs * 23.7 + i as f32 * 1.1).cos();
                (1.0 + wave * dl.flicker).clamp(0.45, 1.45)
            } else {
                1.0
            };
            out.push(DynamicLightInput {
                cell: dl.cell,
                pos: dl.pos,
                color: dl.color,
                intensity: dl.intensity * flick,
                radius: dl.radius,
                spot_dir: dl.spot_dir,
                spot_cos: dl.spot_cos,
                shape: dl.shape,
                units: dl.units,
                half_size: dl.half_size,
                axis_u: dl.axis_u,
                axis_v: dl.axis_v,
                two_sided: dl.two_sided,
                casts_shadow: dl.casts_shadow,
                profile_id: dl.profile_id,
                ..DynamicLightInput::default()
            });
        }
        for tl in &self.transient_lights {
            let fade = (1.0 - tl.age / tl.lifetime.max(0.01)).clamp(0.0, 1.0);
            out.push(DynamicLightInput {
                cell: tl.cell,
                pos: tl.pos,
                color: tl.color,
                intensity: tl.intensity * fade * fade,
                radius: tl.radius,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..DynamicLightInput::default()
            });
        }
        // Flashlights that are spot lights this frame (third-person views, handheld mode).
        out.extend((0..self.player_count()).filter_map(|i| self.flashlight_spot(i)));
        for proj in &self.physics.projectiles {
            out.push(DynamicLightInput {
                cell: proj.pose.cell,
                pos: [proj.pose.x, proj.pose.y, proj.z],
                color: proj.color,
                intensity: 2.6,
                radius: 3.2,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..DynamicLightInput::default()
            });
        }
        out
    }

    /// Build a complete [`UiRenderContext`] snapshot for `manifold-ui` (including branching dialogue,
    /// live NPC directory, quest journal, portal-unfolded radar minimap, and engine asset stats).
    pub fn build_ui_context(
        &self,
        levels: Vec<UiLevelItem>,
        settings: UiSettingsSnapshot,
        active_music: Option<String>,
    ) -> UiRenderContext {
        self.build_ui_context_for_player(0, levels, settings, active_music)
    }

    /// [`GameSession::build_ui_context`] for player `player`'s view (split-screen HUD): that
    /// player's vitals, weapon, minimap, status line and interaction prompt; the conversation
    /// only in the HUD of the player who owns it ([`GameSession::dialogue_player`]). Messages,
    /// objective, quests and inventory are shared. Custom elements: the shared
    /// [`GameSession::hud_custom`] followed by [`GameSession::hud_custom_per_player`]`[player]`
    /// (none when that entry is missing). Panics when `player >= player_count()`.
    pub fn build_ui_context_for_player(
        &self,
        player: usize,
        levels: Vec<UiLevelItem>,
        settings: UiSettingsSnapshot,
        active_music: Option<String>,
    ) -> UiRenderContext {
        let me = self.player(player);
        let owns_dialogue = self.dialogue_player == player;
        let dialogue_tree = self.active_npc_dialogue.as_ref().filter(|_| owns_dialogue).and_then(|active| {
            self.npcs
                .iter()
                .find(|n| n.id == active.npc_id && n.alive)
                .map(|npc| npc.build_dialogue_view(&active.node_id, active.selected_choice, &self.collected_items))
        });

        let unfolded_mm = unfold(&self.world, me.pose.cell, 4, 48, pass_sight);
        let px = me.pose.x;
        let py = me.pose.y;

        let mut mm_cells = Vec::with_capacity(unfolded_mm.len());
        for u in &unfolded_mm {
            let center = u.to_root.point([0.5, 0.5]);
            let cell = self.world.cell(u.cell);
            let is_exit = cell.edges.iter().any(|e| e.kind == EdgeKind::Exit);
            mm_cells.push(UiMinimapCell {
                dx: center[0] - px,
                dy: center[1] - py,
                is_exit,
                is_open_sky: cell.ceil_mat == manifold_core::consts::mat::SKY,
            });
        }

        let mut mm_dots = Vec::new();
        let mut npc_summaries = Vec::with_capacity(self.npcs.len());
        for npc in &self.npcs {
            if !npc.alive {
                continue;
            }
            let dist = unfolded_mm.iter().find(|u| u.cell == npc.pose.cell).map(|u| {
                let np = u.to_root.point([npc.pose.x, npc.pose.y]);
                let dx = np[0] - px;
                let dy = np[1] - py;
                let has_q = npc.quest_id.is_some();
                mm_dots.push(UiMinimapDot {
                    dx,
                    dy,
                    color: if has_q { [255, 212, 74] } else { npc.disposition_color() },
                    is_quest: has_q,
                });
                dx.hypot(dy)
            });
            npc_summaries.push(UiNpcSummary {
                id: npc.id.clone(),
                name: npc.name.clone(),
                title: npc.title.clone(),
                faction: npc.faction.clone(),
                role_label: npc.role_display().into(),
                disposition_label: npc.disposition.as_str().into(),
                disposition_color: npc.disposition_color(),
                portrait_color: npc.portrait_color,
                behavior_label: npc.behavior_display().into(),
                distance_cells: dist,
                talked: npc.talked_count > 0,
                has_quest: npc.quest_id.is_some(),
            });
        }

        let quest_summaries = self
            .quests
            .iter()
            .map(|q| UiQuestSummary {
                id: q.id.clone(),
                title: q.title.clone(),
                objective: q.objective.clone(),
                completed: q.status == QuestStatus::Completed,
                reward_item: q.reward_item.clone(),
            })
            .collect();

        UiRenderContext {
            profile: self.post.profile,
            game_status: self.status,
            title: self.hud.title.clone(),
            objective: self.hud.objective_text.clone(),
            status_line: self.status_line_for(player),
            message: self.hud.message.clone(),
            dialogue: self.active_dialogue.clone().filter(|_| owns_dialogue),
            dialogue_tree,
            nearby_prompt: self.interact_prompt(player).cloned(),
            npcs: npc_summaries,
            quests: quest_summaries,
            minimap: Some(UiMinimapSnapshot {
                cells: mm_cells,
                dots: mm_dots,
                player_yaw: me.pose.yaw,
                mirrored: me.pose.mirror,
            }),
            health: me.health,
            max_health: me.max_health,
            stamina: me.stamina,
            battery: me.battery,
            ammo: me.hud_ammo().0,
            max_ammo: me.hud_ammo().1,
            weapon_label: me.equipped_weapon().map_or_else(|| "UNARMED".into(), |w| w.def.name.clone()),
            reserve_ammo: me
                .equipped_weapon()
                .filter(|w| w.def.reserve > 0 || w.reserve > 0 || w.def.infinite_reserve)
                .map(|w| w.reserve),
            reserve_infinite: me.equipped_weapon().is_some_and(|w| w.def.infinite_reserve),
            reload_progress: me
                .equipped_weapon()
                .filter(|w| w.reloading)
                .map(|w| 1.0 - w.reload_timer / w.def.reload_secs.max(1e-6)),
            grounded: me.phys.grounded,
            crouched: me.crouched,
            mirrored: me.pose.mirror,
            flashlight_on: me.flashlight_on,
            player_yaw: me.pose.yaw,
            hitmarker_alpha: (if player == 0 { self.hitmarker_timer } else { me.hitmarker_timer } / 0.22)
                .clamp(0.0, 1.0),
            hurt_alpha: if self.hurt_feedback { me.hurt_flash() } else { 0.0 },
            hurt_angle: if self.hurt_feedback && me.hurt_flash() > 0.0 { self.hurt_direction(player) } else { None },
            fps: 60.0,
            items: self.collected_items.iter().cloned().collect(),
            active_music,
            elapsed_secs: self.elapsed_secs,
            crosshair: self.hud.crosshair,
            panels: self.hud.effective_panels(),
            game_over_text: self.hud.game_over_text.clone(),
            victory_text: self.hud.victory_text.clone(),
            has_level_manager: self.has_level_manager,
            levels,
            settings,
            asset_stats: UiAssetStats {
                meshes: self.assets.meshes().len(),
                materials: self.assets.materials.len(),
                audio_clips: 64,
                npcs_in_level: self.npcs.iter().filter(|n| n.alive).count(),
                active_actors: self.actors.iter().filter(|a| a.alive).count(),
                cells: self.world.len(),
            },
            custom: {
                let mut v = self.hud_custom.clone();
                if let Some(own) = self.hud_custom_per_player.get(player) {
                    v.extend(own.iter().cloned());
                }
                v
            },
        }
    }

    /// [`GameSession::flashlight_state_for`] of player 0's view.
    pub fn flashlight_state(&self) -> FlashlightState {
        self.flashlight_state_for(0)
    }
}

/// Frame timing and sizes passed to [`ManifoldGame::adjust_render_config`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStats {
    /// Size of the window's drawable area (the headless image's size in a headless shot), in
    /// pixels.
    pub output_size: (u32, u32),
    /// Size player 0's view was traced at in the last frame (before upscaling; before the first
    /// frame, the size it will use), in pixels.
    pub render_size: (u32, u32),
    /// Duration of the last frame in seconds (headless: the fixed step,
    /// `manifold_app::HEADLESS_DT`, unless `manifold_app::AppOptions::headless_frame_timing`
    /// asks for a measured or simulated frame time).
    pub frame_secs: f32,
    /// Frames per second, smoothed over the last frames (headless: `1 / frame_secs`; smoothed
    /// with a measured frame time).
    pub fps: f32,
    /// The shading model frames are drawn with (the same value as [`GameSession::shading`]):
    /// `config.shading` in `adjust_render_config` is the model that was asked for, this is the
    /// one in use.
    pub shading: ShadingModel,
}

/// Top-level trait implemented by games built on Manifold Engine.
///
/// Each frame `manifold_app::tick_game` calls [`ManifoldGame::before_step_players`] (by
/// default [`ManifoldGame::before_step`] with player 0's input), then
/// [`GameSession::step_players`], then [`ManifoldGame::on_tick`], then
/// [`ManifoldGame::on_level_loaded`] if [`ManifoldGame::world_generation`] changed; the app
/// then uploads the changed cells and draws. `step` simulates nothing unless the status is
/// [`GameStatus::Playing`], but `before_step` and `on_tick` run on every frame (paused, in a
/// menu, Game Over, Victory), so a game guards its own logic with the session status.
pub trait ManifoldGame {
    fn title(&self) -> &str;
    fn session(&self) -> &GameSession;
    fn session_mut(&mut self) -> &mut GameSession;
    /// Called once per frame before [`GameSession::step`], with the input the app built for this
    /// frame. A game can read its own buttons here ([`PlayerInput::abilities`],
    /// [`PlayerInput::fire_held`]), change or cancel what the session will see, and edit the
    /// session (spawn NPCs, change cells) before it is simulated.
    fn before_step(&mut self, _input: &mut PlayerInput, _dt: f32) {}
    /// Local multiplayer form of [`ManifoldGame::before_step`]: `inputs[i]` is player `i`'s
    /// input for this frame (one entry per player in the session, at least one), and what is
    /// left in it after this call is what [`GameSession::step_players`] sees. The default calls
    /// `before_step` with player 0's input only, so a single-player game needs nothing new;
    /// override this one instead of `before_step` to see or rewrite the guests' inputs.
    fn before_step_players(&mut self, inputs: &mut [PlayerInput], dt: f32) {
        if let Some(first) = inputs.first_mut() {
            self.before_step(first, dt);
        }
    }
    /// Called once per frame after [`GameSession::step`] with the events it produced (none
    /// while the game is not `Playing`, but the call still happens).
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {}
    /// Called every frame after `on_tick` with the renderer settings of player 0's view; change
    /// `config` to adapt quality, preset, upscaler or `max_render_height` (applied to every view;
    /// `output_size` is the window's and is ignored). Headless shots call it too. It runs after
    /// the app's dynamic resolution (`--target-fps`), so a game that sets `max_render_height`
    /// every frame overrides it. A window without focus skips it in its few redraws a second,
    /// keeping the last settings. The default changes nothing.
    fn adjust_render_config(&mut self, _config: &mut RenderConfig, _stats: &FrameStats) {}
    /// Called after [`ManifoldGame::world_generation`] changes: a level was loaded, restored
    /// from a checkpoint or hot-reloaded, and [`ManifoldGame::session`] is now a new session.
    fn on_level_loaded(&mut self) {}
    /// Changes whenever the session's world is replaced (see [`GameSession::replace_world`]); a
    /// game that builds new sessions itself returns its own counter, and if it also calls
    /// `replace_world` it returns `(own << 32) ^ self.session().world_generation()` (not a sum:
    /// a new session restarts at 1, so `own + 1` after a level change can equal the old sum after
    /// a `replace_world`, and the change would go unseen). The app calls
    /// [`ManifoldGame::on_level_loaded`] and uploads the whole world to the GPU again when it
    /// changes.
    fn world_generation(&self) -> u64 {
        self.session().world_generation()
    }
    /// Synchronize level music, ambient beds, queued sounds and the score (music states,
    /// parameters, stingers, game-event sounds, bindings, emitters; see [`session_audio`])
    /// with the live [`manifold_audio::AudioEngine`].
    fn sync_audio(&mut self, audio: &manifold_audio::AudioEngine) {
        let sess = self.session_mut();
        audio.with_center(|ac| session_audio::apply_pending_sounds(sess, ac));
        if let Some(m) = sess.queued_music.take() {
            audio.play_music(&m, 1.0);
        }
        if let Some(a) = sess.queued_ambience.take() {
            audio.set_ambience(&a, 1.0);
        }
        for sfx in sess.queued_sfx.drain(..) {
            audio.play_ui(&sfx, 1.0);
        }
        for p in sess.queued_positional_sfx.drain(..) {
            audio.play_sfx_pitched(&p.slug, p.pan, p.distance, p.gain, p.pitch);
        }
        let inputs = session_audio::audio_frame_inputs(sess, audio);
        audio.with_center(|ac| session_audio::apply_session_score_audio(sess, ac, &inputs));
    }
    /// Optional access to [`LevelManager`] for in-window level switching (`F6`/`F7`), checkpoints (`F5`/`F9`), and hot-reload (`F8`).
    fn level_manager(&self) -> Option<&LevelManager> {
        None
    }
    fn level_manager_mut(&mut self) -> Option<&mut LevelManager> {
        None
    }
}

/// Ready-to-run game wrapper around any [`GameSession`] or compiled [`manifold_core::blueprint::LevelBlueprint`].
pub struct StandardGame {
    pub title: String,
    pub session: GameSession,
}

impl StandardGame {
    pub fn new(title: impl Into<String>, session: GameSession) -> Self {
        Self { title: title.into(), session }
    }
}

impl ManifoldGame for StandardGame {
    fn title(&self) -> &str {
        &self.title
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_assets::{starter_euclidean_blueprint, starter_scifi_reactor_blueprint};

    #[test]
    fn game_session_steps_player_jump_fire_and_builds_dynamic_lights() {
        let bp = starter_euclidean_blueprint();
        let world = bp.compile().unwrap();
        let assets = AssetRegistry::builtin_starter();
        let mut session = GameSession::new(world, assets, PostProfile::CleanModern);

        let out = session.step(
            &PlayerInput {
                move_forward: 1.0,
                jump: true,
                fire: true,
                toggle_flashlight: true,
                ..PlayerInput::default()
            },
            0.05,
        );
        assert!(session.player.flashlight_on);
        assert!(!session.player.phys.grounded);
        assert!(session.player.phys.z > 0.05);
        assert!(out.events.contains(&GameEvent::PlayerJumped));
        assert!(out.events.contains(&GameEvent::PlayerFired));
        assert!(!session.physics.projectiles.is_empty());

        let (meshes, sprites) = session.build_visual_entities();
        assert!(!meshes.instances.is_empty());
        assert!(!sprites.is_empty());
        assert!(!session.build_dynamic_lights().is_empty());
    }

    #[test]
    fn declarative_rule_unlocks_and_opens_keycard_door_with_light_rebake() {
        let bp = starter_scifi_reactor_blueprint();
        let world = bp.compile().unwrap();
        let assets = AssetRegistry::builtin_starter();
        let mut session = GameSession::new(world, assets, PostProfile::HighContrastSciFi);

        // Initially the medbay bulkhead door is locked & closed!
        assert!(session.doors.iter().any(|d| d.def.id == "medbay_bulkhead" && d.def.locked && !d.def.open));

        // Move player right next to `clearance_card` and press Interact (`E`)
        let card_pose = session.actors.iter().find(|a| a.id == "clearance_card").unwrap().pose;
        session.player.pose = card_pose;
        let out = session.step(&PlayerInput { interact: true, ..PlayerInput::default() }, 0.02);
        assert!(session.collected_items.contains("clearance_card"));
        assert!(session.doors.iter().any(|d| d.def.id == "medbay_bulkhead" && !d.def.locked && d.def.open));
        assert!(
            out.events.iter().any(|e| matches!(e, GameEvent::DoorOpened { door_id } if door_id == "medbay_bulkhead"))
        );
        assert!(!out.dirty_cells.is_empty(), "opening door must rebake and dirty GPU cells!");
    }

    #[test]
    fn level_manager_switches_levels_restores_checkpoints_and_syncs_audio_center() {
        let mut mgr = LevelManager::builtin_starter();
        let mut ac = manifold_audio::AudioCenter::builtin_starter(22_050);

        assert_eq!(mgr.levels().len(), 10);
        assert_eq!(mgr.current_level().id, "euclidean_facility");
        let gen0 = mgr.world_generation();

        mgr.flush_audio_center(&mut ac);
        assert_eq!(ac.inspect().active_music_track.as_deref(), Some("track_aether_ambient_synth"));

        mgr.session_mut().player.pose.x = 0.82;
        mgr.save_checkpoint();

        assert!(mgr.load_next_level().expect("advance level"));
        assert_eq!(mgr.current_level().id, "scifi_reactor_station");
        assert!(mgr.world_generation() > gen0);

        mgr.flush_audio_center(&mut ac);
        assert_eq!(ac.inspect().active_music_track.as_deref(), Some("track_helios_cyber_pulse"));
        assert_eq!(ac.inspect().active_ambience_track.as_deref(), Some("ambient_reactor_drone"));

        assert!(mgr.restore_checkpoint().expect("restore checkpoint"));
        assert_eq!(mgr.current_level().id, "euclidean_facility");
        assert!((mgr.session().player.pose.x - 0.82).abs() < 1e-4);
    }

    #[test]
    fn npc_branching_dialogue_quest_and_portal_companion_follow_work_end_to_end() {
        let bp = manifold_assets::starter_nexus_citadel_blueprint();
        let world = bp.compile().unwrap();
        let assets = AssetRegistry::builtin_starter();
        let mut session = GameSession::new(world, assets, PostProfile::HighContrastSciFi);

        assert_eq!(session.npcs.len(), 6);

        // Talk to Dr. Elena Vance and accept the Folded Archive quest
        let vance_pose = session.npcs.iter().find(|n| n.id == "npc_dr_vance").unwrap().pose;
        session.player.pose = vance_pose;
        let out = session.step(&PlayerInput { interact: true, ..PlayerInput::default() }, 0.02);
        assert!(out.events.iter().any(|e| matches!(e, GameEvent::NpcTalked { npc_id } if npc_id == "npc_dr_vance")));
        assert!(session.active_npc_dialogue.is_some());

        // Select choice 0 ("Accept Quest: Retrieve the Quantum Data Core")
        let choice_evs = session.select_dialogue_choice(0);
        assert!(
            choice_evs
                .iter()
                .any(|e| matches!(e, GameEvent::QuestStarted { quest_id } if quest_id == "citadel_data_core"))
        );
        assert!(session.quests.iter().any(|q| q.id == "citadel_data_core" && q.status == QuestStatus::Active));

        // Collect archive_data_core inside the chirality-reversing Folded Archive
        let core_pose = session.actors.iter().find(|a| a.id == "archive_data_core").unwrap().pose;
        session.active_npc_dialogue = None;
        session.player.pose = core_pose;
        let _ = session.step(&PlayerInput { interact: true, ..PlayerInput::default() }, 0.02);
        assert!(session.collected_items.contains("archive_data_core"));

        // Return to Dr. Vance and select choice 1 ("Deliver Quantum Data Core") -> completes quest + opens bazaar_gate!
        session.player.pose = vance_pose;
        let _ = session.step(&PlayerInput { interact: true, ..PlayerInput::default() }, 0.02);
        let comp_evs = session.select_dialogue_choice(1);
        assert!(
            comp_evs
                .iter()
                .any(|e| matches!(e, GameEvent::QuestCompleted { quest_id } if quest_id == "citadel_data_core"))
        );
        assert!(session.collected_items.contains("citadel_passkey"));
        assert!(session.doors.iter().any(|d| d.def.id == "bazaar_gate" && d.def.open));

        // Verify UI context builds cleanly with NPCs, Quests, Minimap, and Dialogue!
        let ui_ctx = session.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
        assert_eq!(ui_ctx.npcs.len(), 6);
        assert_eq!(ui_ctx.quests.len(), 1);
        assert!(ui_ctx.minimap.is_some());
    }
}
