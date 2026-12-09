//! # Manifold Gameplay (`manifold-gameplay`)
//!
//! Unreal-Engine-inspired code-and-data gameplay framework designed for LLMs to build complete 3D
//! Euclidean and Non-Euclidean games:
//! - [`CharacterController`]: Full 3D portal-aware character physics (gravity, jumping, coyote time,
//!   walk/sprint/crouch, flashlight, health, plasma weapon, prop throwing, raycast interaction).
//! - [`LevelManager`] & [`ManagedGame`]: Multi-level campaign playlists, checkpoints, persistent
//!   cross-level inventory/progress, live blueprint hot-reloading, and Audio Center sync.
//! - [`Actor`], [`DoorState`], [`Particle`], & Declarative [`EventRuleDef`] engine: Dynamic pushable
//!   and destructible physics props, explosive chain reactions, locked keycard doors with incremental
//!   light rebaking, portal-aware Stalker AI & Defense Turrets, and portal-crossing VFX particles.

#![forbid(unsafe_code)]

pub mod level_manager;
pub mod npc;

pub use level_manager::{
    CheckpointSnapshot, LevelDescriptor, LevelManager, LevelPlaylistEntry, LevelPlaylistManifest,
    LevelSource, ManagedGame, PersistentProgress, builtin_level_playlist_entries,
};
pub use npc::{ActiveNpcDialogue, NpcEntity, QuestEntry, QuestStatus};

use manifold_assets::{AssetRegistry, MeshGpuFrame, MeshPlacement};
use manifold_core::consts::{BODY_H, BODY_H_CROUCH, BODY_R, EYE, EYE_CROUCH, decal};
use manifold_core::gpu::{GpuCell, LightBake, pack_cell, pack_cells};
use manifold_core::march::{Surf, clear_line, march};
use manifold_core::motion::{Body, try_move};
use manifold_core::rng::Rng;
use manifold_core::topo::{exit_edge, pass_sight, pass_walk, unfold, xf_of};
use manifold_core::validate::walk_distances_to;
use manifold_core::view::{
    Camera, GameStatus, HudState, NO_OWNER, PostEffectsState, PostProfile, SoundAt, SoundCue,
    SoundKind, SpriteInst, hear, sprite_kind,
};
use manifold_core::world::{
    ActorSpawnDef, CellId, DoorSpawnDef, DynamicLightDef, EdgeKind, EventRuleDef, Light,
    NpcDisposition, NpcRole, Pose, RuleAction, RuleCondition, World,
};
use manifold_light::{BakeConfig, bake, rebake_around};
use manifold_physics::{
    BodyId, CharacterMoveCmd, CharacterPhysics, ColliderShape, PhysicsEvent, PhysicsWorld,
    Projectile, RigidBody, TriggerVolume, step_character_physics_ex,
};
use manifold_render::{DynamicLightInput, FlashlightState};
pub use manifold_ui::{UiAnchor, UiCustomElement};
use manifold_ui::{
    UiAssetStats, UiInteractPrompt, UiLevelItem, UiMinimapCell, UiMinimapDot, UiMinimapSnapshot,
    UiNpcSummary, UiQuestSummary, UiRenderContext, UiSettingsSnapshot,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Device-independent per-frame player controls (from Keyboard/Mouse, Gamepad, or Playtest Script).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayerInput {
    pub move_forward: f32,
    pub move_right: f32,
    pub look_yaw_delta: f32,
    pub look_pitch_delta: f32,
    pub sprint: bool,
    pub crouch: bool,
    #[serde(default)]
    pub jump: bool,
    #[serde(default)]
    pub fire: bool,
    #[serde(default)]
    pub throw_prop: bool,
    pub toggle_flashlight: bool,
    pub interact: bool,
    pub drop_marker: bool,
    pub zoom_delta: f32,
    /// True on every frame the fire button or key is down (`fire` is only the press edge).
    /// The session itself fires on `fire`; a game can do hold-to-fire by setting `fire` from
    /// this in [`ManifoldGame::before_step`].
    #[serde(default)]
    pub fire_held: bool,
    /// Press edges of the four game-defined ability buttons (`ability_1`..`ability_4` in
    /// `controls.toml`, unbound by default). The session ignores them; they exist for games to
    /// read in [`ManifoldGame::before_step`].
    #[serde(default)]
    pub abilities: [bool; 4],
}

/// High-level gameplay events emitted during [`GameSession::step`].
#[derive(Clone, Debug, PartialEq)]
pub enum GameEvent {
    ActorInteracted { actor_id: String, tag: Option<String> },
    ActorDestroyed { actor_id: String },
    TriggerEntered { trigger_id: String, event_tag: String },
    DoorOpened { door_id: String },
    PlayerJumped,
    PlayerFired,
    Explosion { cell: CellId, pos: [f32; 3], radius: f32 },
    ExitReached { cell: CellId, edge: u8 },
    PlayerCaught { by_actor_id: String },
    LightsChanged { count: usize },
    PortalMirrored { mirrored: bool },
    NpcTalked { npc_id: String },
    NpcDialogueChoice { npc_id: String, choice_label: String },
    QuestStarted { quest_id: String },
    QuestCompleted { quest_id: String },
    NpcDefeated { npc_id: String },
    JumpPadLaunched { field_id: String },
    PlayerWaterEntered,
    ConstraintBroken { name: String },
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
    pub battery: f32,
    pub ammo: u32,
    pub max_ammo: u32,
    pub fire_cooldown: f32,
    pub ammo_regen_accum: f32,
    pub flashlight_on: bool,
    pub zoom: f32,
    pub walk_speed: f32,
    pub sprint_speed: f32,
    pub crouch_speed: f32,
    pub comfort_bob_scale: f32,
    bob_phase: f32,
    step_accum: f32,
}

impl CharacterController {
    pub fn new(spawn: Pose) -> Self {
        Self {
            pose: spawn,
            pitch: 0.0,
            phys: CharacterPhysics::default(),
            crouched: false,
            eye_z_current: EYE,
            health: 100.0,
            max_health: 100.0,
            stamina: 1.0,
            battery: 1.0,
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
            bob_phase: 0.0,
            step_accum: 0.0,
        }
    }

    pub fn camera(&self, _world: &World) -> Camera {
        let bob_z = if self.phys.grounded {
            (self.bob_phase.sin() * 0.016) * self.comfort_bob_scale
        } else {
            0.0
        };
        let roll = if self.phys.grounded {
            ((self.bob_phase * 0.5).cos() * 0.008) * self.comfort_bob_scale
        } else {
            0.0
        };
        let base_fov = 64.0_f32.to_radians();
        let zoomed_fov = (base_fov / self.zoom.clamp(1.0, 3.0)).clamp(0.30, 1.45);
        Camera {
            cell: self.pose.cell,
            pos: [self.pose.x, self.pose.y, self.phys.z + self.eye_z_current + bob_z],
            yaw: self.pose.yaw,
            pitch: self.pitch,
            roll,
            mirror: self.pose.mirror,
            fov_y: zoomed_fov,
        }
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
    pub anim_time: f32,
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
}

impl Actor {
    pub fn from_spawn_def(def: &ActorSpawnDef) -> Self {
        let archetype = match def.archetype.as_str() {
            "stalker_ai" | "hostile" | "enemy" => ActorArchetype::StalkerAi,
            "turret" | "defense_turret" => ActorArchetype::DefenseTurret,
            "static_prop" | "static" => ActorArchetype::StaticProp,
            _ => {
                if def.tag.as_deref() == Some("turret")
                    || def.mesh_asset.as_deref() == Some("defense_turret")
                {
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
        }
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
    pub dynamic_lights: Vec<DynamicLightDef>,
    transient_lights: Vec<TransientLight>,
    rules: Vec<RuleState>,
    rules_started: bool,
    pub collected_items: BTreeSet<String>,
    pub active_dialogue: Option<(String, String)>,
    pub active_npc_dialogue: Option<ActiveNpcDialogue>,
    pub nearby_prompt: Option<UiInteractPrompt>,
    pub hitmarker_timer: f32,
    pending_dirty_cells: Vec<CellId>,
    pub queued_sfx: Vec<String>,
    pub queued_music: Option<String>,
    pub queued_ambience: Option<String>,
    pub queued_load_level: Option<String>,
    pub queued_checkpoint: bool,
    pub status: GameStatus,
    pub post: PostEffectsState,
    pub hud: HudState,
    /// Game-defined HUD elements (boss bars, score and wave counters, banners) drawn over the
    /// built-in HUD. The session never changes this list; the game owns it.
    pub hud_custom: Vec<UiCustomElement>,
    /// When set, replaces the built-in `CELL .. HP .. AMMO ..` status line, which
    /// [`GameSession::step`] otherwise rewrites every frame.
    pub status_line_override: Option<String>,
    pub rng: Rng,
    pub elapsed_secs: f32,
    pub director_flicker_enabled: bool,
    director_timer: f32,
    message_timer: f32,
}

impl GameSession {
    pub fn new(world: World, assets: AssetRegistry, post_profile: PostProfile) -> Self {
        let bake_config = BakeConfig::default();
        let light_bake = bake(&world, &bake_config);
        let gpu_cells = pack_cells(&world, &light_bake);

        let mut player = CharacterController::new(world.meta.spawn);
        if (player.pose.cell as usize) < world.len() {
            player.phys.z = world
                .cell(player.pose.cell)
                .floor
                .at(player.pose.x, player.pose.y);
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

        let mut actors = Vec::with_capacity(world.meta.actors.len());
        for def in &world.meta.actors {
            let mut actor = Actor::from_spawn_def(def);
            let floor_z = if (def.pose.cell as usize) < world.len() {
                world.cell(def.pose.cell).floor.at(def.pose.x, def.pose.y)
            } else {
                0.0
            };
            let mesh_str = def.mesh_asset.as_deref().unwrap_or("");
            let is_pushable_mesh = matches!(
                mesh_str,
                "cargo_crate" | "oil_drum" | "explosive_barrel" | "traffic_cone" | "wooden_pallet"
            );
            let mass = if def.physics.mass > 0.0 {
                def.physics.mass
            } else if is_pushable_mesh {
                15.0
            } else {
                0.0
            };
            let rest = if def.physics.restitution > 0.0 {
                def.physics.restitution
            } else if is_pushable_mesh {
                0.28
            } else {
                0.15
            };
            let target_h = def
                .mesh_asset
                .as_deref()
                .and_then(|id| assets.mesh(id))
                .map(|m| m.target_height * def.scale)
                .unwrap_or(0.65);
            let shape = ColliderShape::Cylinder {
                radius: (0.20 * def.scale).clamp(0.10, 0.34),
                height: target_h.clamp(0.24, 1.35),
            };
            let body = if mass > 0.0 && actor.archetype != ActorArchetype::StalkerAi {
                RigidBody::dynamic_prop(
                    0,
                    Some(actor.id.clone()),
                    def.pose,
                    floor_z + def.z_offset,
                    shape,
                    mass,
                    rest,
                )
            } else {
                RigidBody::static_hitbox(
                    0,
                    Some(actor.id.clone()),
                    def.pose,
                    floor_z + def.z_offset,
                    shape,
                )
            };
            actor.body_id = Some(physics.add_body(body));
            actors.push(actor);
        }

        // Bind declarative physics constraints (`DistanceRope`, `SpringDamper`, `SliderRail`, `MotorSpinner`)
        for con in &world.meta.constraints {
            let _ = physics.add_constraint_from_def(con);
        }

        let mut npcs = Vec::with_capacity(world.meta.npcs.len());
        for def in &world.meta.npcs {
            let mut npc = NpcEntity::from_spawn_def(def);
            let floor_z = if (def.pose.cell as usize) < world.len() {
                world.cell(def.pose.cell).floor.at(def.pose.x, def.pose.y)
            } else {
                0.0
            };
            let shape = ColliderShape::Cylinder {
                radius: (0.20 * def.scale).clamp(0.14, 0.30),
                height: (0.95 * def.scale).clamp(0.55, 1.30),
            };
            let body = RigidBody::static_hitbox(
                0,
                Some(format!("npc:{}", npc.id)),
                def.pose,
                floor_z,
                shape,
            );
            npc.body_id = Some(physics.add_body(body));
            npcs.push(npc);
        }

        let doors: Vec<DoorState> = world
            .meta
            .doors
            .iter()
            .cloned()
            .map(|def| DoorState { def })
            .collect();
        let rules: Vec<RuleState> = world
            .meta
            .rules
            .iter()
            .cloned()
            .map(|def| RuleState { def, fired: false })
            .collect();
        let dynamic_lights = world.meta.lights.clone();

        let seed = world.meta.seed;
        let title = world.meta.name.clone();
        let post = PostEffectsState {
            profile: post_profile,
            ..PostEffectsState::default()
        };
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

        Self {
            world,
            light_bake,
            bake_config,
            gpu_cells,
            assets,
            player,
            physics,
            actors,
            npcs,
            quests: Vec::new(),
            doors,
            particles: Vec::new(),
            dynamic_lights,
            transient_lights: Vec::new(),
            rules,
            rules_started: false,
            collected_items: BTreeSet::new(),
            active_dialogue: None,
            active_npc_dialogue: None,
            nearby_prompt: None,
            hitmarker_timer: 0.0,
            pending_dirty_cells: Vec::new(),
            queued_sfx: Vec::new(),
            queued_music: None,
            queued_ambience: None,
            queued_load_level: None,
            queued_checkpoint: false,
            status: GameStatus::Playing,
            post,
            hud,
            hud_custom: Vec::new(),
            status_line_override: None,
            rng: Rng::new(seed ^ 0xA5A5_5A5A),
            elapsed_secs: 0.0,
            director_flicker_enabled: post_profile == PostProfile::RetroCamcorder,
            director_timer: 4.0,
            message_timer: 0.0,
        }
    }

    pub fn spawn_actor(&mut self, actor: Actor) {
        self.actors.push(actor);
    }

    pub fn show_message(&mut self, text: impl Into<String>, duration_secs: f32) {
        self.hud.message = Some(text.into());
        self.message_timer = duration_secs.max(0.5);
    }

    pub fn dismiss_dialogue(&mut self) {
        self.active_dialogue = None;
        self.active_npc_dialogue = None;
    }

    pub fn has_open_dialogue(&self) -> bool {
        self.active_npc_dialogue.is_some() || self.active_dialogue.is_some()
    }

    /// Open an interactive branching dialogue overlay with NPC `npc_id` at `node_id` (defaults to `"root"`).
    pub fn open_npc_dialogue(&mut self, npc_id: &str, node_id: Option<&str>) -> bool {
        let Some(npc) = self.npcs.iter_mut().find(|n| n.id == npc_id && n.alive) else {
            return false;
        };
        npc.talked_count = npc.talked_count.saturating_add(1);
        npc.highlight_timer = 1.6;
        let start_node = node_id
            .map(str::to_string)
            .or_else(|| npc.dialogue.first().map(|n| n.id.clone()))
            .unwrap_or_else(|| "root".into());
        let voice = npc
            .voice_sfx
            .clone()
            .unwrap_or_else(|| "npc_greet_chime".into());
        self.active_dialogue = None;
        self.active_npc_dialogue = Some(ActiveNpcDialogue {
            npc_id: npc.id.clone(),
            node_id: start_node,
            selected_choice: 0,
        });
        self.queued_sfx.push(voice);
        true
    }

    /// Select choice index `choice_idx` in the active branching NPC dialogue, executing its actions & rules.
    pub fn select_dialogue_choice(&mut self, choice_idx: usize) -> Vec<GameEvent> {
        let mut events = Vec::new();
        let Some(active) = self.active_npc_dialogue.clone() else {
            return events;
        };
        let Some(npc) = self.npcs.iter().find(|n| n.id == active.npc_id && n.alive) else {
            self.active_npc_dialogue = None;
            return events;
        };
        let Some(node) = npc.dialogue_node(&active.node_id) else {
            self.active_npc_dialogue = None;
            return events;
        };
        if node.choices.is_empty() {
            self.active_npc_dialogue = None;
            return events;
        }
        let Some(choice) = node.choices.get(choice_idx).cloned() else {
            return events;
        };
        if let Some(req) = &choice.require_item
            && !self.collected_items.contains(req)
        {
            self.show_message(format!("REQUIRES ITEM: {}", req.to_ascii_uppercase()), 2.4);
            self.queued_sfx.push("ui_back_whoosh".into());
            return events;
        }

        self.queued_sfx.push("ui_click_confirm".into());
        events.push(GameEvent::NpcDialogueChoice {
            npc_id: active.npc_id.clone(),
            choice_label: choice.label.clone(),
        });

        let mut dirty = Vec::new();
        self.execute_rule_actions(choice.actions, &mut events, &mut dirty);

        if let Some(next_id) = choice.next_node {
            self.active_npc_dialogue = Some(ActiveNpcDialogue {
                npc_id: active.npc_id,
                node_id: next_id,
                selected_choice: 0,
            });
        } else {
            self.active_npc_dialogue = None;
        }

        let snap = events.clone();
        self.evaluate_rules(&snap, &mut events, &mut dirty);
        self.pending_dirty_cells.extend(dirty);
        events
    }

    /// Spawn a burst of portal-aware VFX particles (`VFX_SPARK`, `VFX_FIREBALL`, `VFX_SMOKE`, `VFX_PORTAL_RING`).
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
        for _ in 0..count {
            if self.particles.len() >= 48 {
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
            });
        }
    }

    /// Trigger a portal-propagating explosion with radial blast physics, scorch decal, fire/smoke VFX & dynamic flash!
    pub fn trigger_explosion(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        radius: f32,
        force: f32,
        events: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
        raw_sounds: &mut Vec<SoundAt>,
    ) {
        events.push(GameEvent::Explosion { cell, pos, radius });
        self.queued_sfx.push("explosion_thud".into());
        raw_sounds.push(SoundAt {
            kind: SoundKind::ImpactKnock,
            cell,
            pos: [pos[0], pos[1]],
            gain: 1.0,
        });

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
            Some(self.player.pose),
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
                let dmg = 35.0 * h.falloff;
                self.player.health = (self.player.health - dmg).max(0.0);
            } else if let Some(aid) = &h.actor_id {
                if let Some(a) = self.actors.iter_mut().find(|a| a.id == *aid && a.alive)
                    && a.destructible
                {
                    a.health -= 85.0 * h.falloff;
                    a.highlight_timer = 0.4;
                    if a.health <= 0.0 {
                        a.alive = false;
                        let destroyed_id = a.id.clone();
                        let e_rad = a.explosive_radius;
                        let e_force = a.explosive_force;
                        let ap = a.pose;
                        let az = a.z_offset + 0.3;
                        if let Some(bid) = a.body_id.take() {
                            self.physics.remove_body(bid);
                        }
                        events.push(GameEvent::ActorDestroyed {
                            actor_id: destroyed_id,
                        });
                        if e_rad > 0.0 {
                            chain_explosions.push((ap.cell, [ap.x, ap.y, az], e_rad, e_force));
                        }
                    }
                }
            }
        }

        for (cc, cp, cr, cf) in chain_explosions {
            self.trigger_explosion(cc, cp, cr, cf, events, dirty_cells, raw_sounds);
        }
    }

    /// Open a registered door (`DoorState`), rebaking lighting incrementally so light spills through immediately!
    pub fn open_door(
        &mut self,
        door_id: &str,
        events: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
    ) -> bool {
        let Some(door) = self.doors.iter_mut().find(|d| d.def.id == door_id) else {
            return false;
        };
        if door.def.open {
            return false;
        }
        door.def.locked = false;
        door.def.open = true;
        let cid = door.def.cell;
        let e = door.def.edge;
        let open_kind = door.def.open_kind;

        let mut seeds = vec![cid];
        if (cid as usize) < self.world.len() && e < 4 {
            let edge = self.world.cell(cid).edges[e as usize];
            self.world.cell_mut(cid).edges[e as usize].kind = open_kind;
            if edge.linked() && (edge.to as usize) < self.world.len() {
                self.world.cell_mut(edge.to).edges[edge.to_edge as usize].kind = open_kind;
                seeds.push(edge.to);
            }
            let rebaked = rebake_around(&self.world, &mut self.light_bake, &seeds, &self.bake_config);
            for &rc in &rebaked {
                self.gpu_cells[rc as usize] = pack_cell(&self.world, &self.light_bake, rc);
                dirty_cells.push(rc);
            }
            for &sc in &seeds {
                self.gpu_cells[sc as usize] = pack_cell(&self.world, &self.light_bake, sc);
                if !dirty_cells.contains(&sc) {
                    dirty_cells.push(sc);
                }
            }
        }
        events.push(GameEvent::DoorOpened {
            door_id: door_id.to_string(),
        });
        self.queued_sfx.push("door_hydraulic_open".into());
        true
    }

    fn evaluate_rules(
        &mut self,
        new_events: &[GameEvent],
        events_out: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
    ) {
        let mut actions_to_run = Vec::new();
        for r in &mut self.rules {
            if r.def.once && r.fired {
                continue;
            }
            if let Some(req) = &r.def.require_item
                && !self.collected_items.contains(req)
            {
                continue;
            }
            let matched = match &r.def.when {
                RuleCondition::OnLevelStart => !self.rules_started,
                RuleCondition::OnActorInteracted { actor_id } => new_events.iter().any(|ev| {
                    matches!(ev, GameEvent::ActorInteracted { actor_id: a, .. } if a == actor_id)
                }),
                RuleCondition::OnActorDestroyed { actor_id } => new_events.iter().any(|ev| {
                    matches!(ev, GameEvent::ActorDestroyed { actor_id: a } if a == actor_id)
                }),
                RuleCondition::OnTriggerEntered { trigger_id } => new_events.iter().any(|ev| {
                    matches!(ev, GameEvent::TriggerEntered { trigger_id: t, .. } if t == trigger_id)
                }),
                RuleCondition::OnItemCollected { item } => self.collected_items.contains(item),
                RuleCondition::OnNpcTalked { npc_id } => new_events.iter().any(|ev| {
                    matches!(ev, GameEvent::NpcTalked { npc_id: n } if n == npc_id)
                }),
                RuleCondition::OnDialogueChoice { npc_id, choice_label } => new_events.iter().any(|ev| {
                    matches!(
                        ev,
                        GameEvent::NpcDialogueChoice { npc_id: n, choice_label: l }
                        if n == npc_id && l == choice_label
                    )
                }),
                RuleCondition::OnQuestCompleted { quest_id } => {
                    self.quests
                        .iter()
                        .any(|q| q.id == *quest_id && q.status == QuestStatus::Completed)
                        || new_events.iter().any(|ev| {
                            matches!(ev, GameEvent::QuestCompleted { quest_id: q } if q == quest_id)
                        })
                }
                RuleCondition::OnNpcDefeated { npc_id } => new_events.iter().any(|ev| {
                    matches!(ev, GameEvent::NpcDefeated { npc_id: n } if n == npc_id)
                }),
            };
            if matched {
                r.fired = true;
                actions_to_run.extend(r.def.actions.clone());
            }
        }
        self.rules_started = true;
        self.execute_rule_actions(actions_to_run, events_out, dirty_cells);
    }

    fn execute_rule_actions(
        &mut self,
        actions: Vec<RuleAction>,
        events_out: &mut Vec<GameEvent>,
        dirty_cells: &mut Vec<CellId>,
    ) {
        for act in actions {
            match act {
                RuleAction::ShowMessage { text, duration } => self.show_message(text, duration),
                RuleAction::SetObjective { text } => self.hud.objective_text = text,
                RuleAction::ShowDialogue { speaker, text } => {
                    self.active_npc_dialogue = None;
                    self.active_dialogue = Some((speaker, text));
                }
                RuleAction::GiveItem { item } => {
                    self.collected_items.insert(item);
                }
                RuleAction::HealPlayer { amount } => {
                    self.player.health = (self.player.health + amount).min(self.player.max_health);
                    self.spawn_particle_burst(
                        self.player.pose.cell,
                        [self.player.pose.x, self.player.pose.y, self.player.phys.z + 0.45],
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
                    self.player.health = (self.player.health - amount).max(0.0);
                    if self.player.health <= 0.0 {
                        self.status = GameStatus::GameOver;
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
                RuleAction::PlaySfx { slug } => self.queued_sfx.push(slug),
                RuleAction::PlayMusic { track } => self.queued_music = Some(track),
                RuleAction::SetAmbience { track } => self.queued_ambience = Some(track),
                RuleAction::LoadLevel { level_id } => self.queued_load_level = Some(level_id),
                RuleAction::SaveCheckpoint => self.queued_checkpoint = true,
                RuleAction::StartQuest {
                    quest_id,
                    title,
                    objective,
                } => {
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
                    self.show_message(format!("QUEST STARTED: {}", title.to_ascii_uppercase()), 3.4);
                    events_out.push(GameEvent::QuestStarted { quest_id });
                }
                RuleAction::CompleteQuest {
                    quest_id,
                    reward_item,
                } => {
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
                    self.show_message(format!("QUEST COMPLETED: {}", quest_id.to_ascii_uppercase()), 3.6);
                    events_out.push(GameEvent::QuestCompleted { quest_id });
                }
                RuleAction::SetNpcBehavior { npc_id, behavior } => {
                    if let Some(npc) = self.npcs.iter_mut().find(|n| n.id == npc_id) {
                        npc.behavior = behavior;
                    }
                }
                RuleAction::SetNpcDisposition {
                    npc_id,
                    disposition,
                } => {
                    if let Some(npc) = self.npcs.iter_mut().find(|n| n.id == npc_id) {
                        npc.disposition = disposition;
                    }
                }
                RuleAction::OpenNpcDialogue { npc_id, node_id } => {
                    self.open_npc_dialogue(&npc_id, node_id.as_deref());
                }
            }
        }
    }

    /// Advance 3D character physics, dynamic rigid bodies, projectiles, rules, AI, particles & audio by `dt`.
    pub fn step(&mut self, input: &PlayerInput, dt: f32) -> SessionStepOut {
        let dt = dt.clamp(0.0, 0.1);
        let mut events = Vec::new();
        let mut raw_sounds: Vec<SoundAt> = Vec::new();
        let mut dirty_cells = std::mem::take(&mut self.pending_dirty_cells);

        if self.status != GameStatus::Playing {
            return SessionStepOut {
                events,
                sound_cues: Vec::new(),
                dirty_cells,
                threat_level: 0.0,
            };
        }

        self.elapsed_secs += dt;
        self.hitmarker_timer = (self.hitmarker_timer - dt).max(0.0);
        self.player.fire_cooldown = (self.player.fire_cooldown - dt).max(0.0);
        if self.player.ammo < self.player.max_ammo {
            self.player.ammo_regen_accum += dt;
            if self.player.ammo_regen_accum >= 1.15 {
                self.player.ammo_regen_accum = 0.0;
                self.player.ammo += 1;
            }
        }

        // 1. Camera look (preserving screen-right turning even after Möbius mirror portal flips!)
        let turn_sign = if self.player.pose.mirror { 1.0 } else { -1.0 };
        self.player.pose.yaw += input.look_yaw_delta * turn_sign;
        self.player.pitch = (self.player.pitch - input.look_pitch_delta).clamp(-1.45, 1.45);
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
        if self.player.flashlight_on {
            self.player.battery = (self.player.battery - dt * 0.010).max(0.0);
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
            events.push(GameEvent::JumpPadLaunched {
                field_id: fired_pad_id.unwrap_or_else(|| "trampoline_pad".into()),
            });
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
        if self.physics.carried_body.is_some() {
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
                self.player.health = (self.player.health - fall_dmg).max(0.0);
            }
        }

        if move_res.crossed_mirror {
            events.push(GameEvent::PortalMirrored {
                mirrored: self.player.pose.mirror,
            });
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
            self.show_message("SPATIAL CHIRALITY INVERTED [MIRROR PORTAL]", 2.8);
        }

        if let Some((ec, ee)) = move_res.touched_exit {
            self.status = GameStatus::Victory;
            events.push(GameEvent::ExitReached { cell: ec, edge: ee });
            raw_sounds.push(SoundAt {
                kind: SoundKind::ObjectiveComplete,
                cell: ec,
                pos: [0.5, 0.5],
                gain: 0.95,
            });
            self.show_message("EXIT REACHED - LEVEL COMPLETE", 5.0);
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

        // 3. Primary Fire (Portal-Crossing Plasma Bolt) & Secondary Throw (Bouncy Physics Orb / Kick Prop)
        if input.fire && self.player.fire_cooldown <= 0.0 && self.player.ammo > 0 {
            self.player.fire_cooldown = 0.24;
            self.player.ammo -= 1;
            let cam = self.player.camera(&self.world);
            let fwd3 = cam.basis().0;
            let spawn_p = [
                (cam.pos[0] + fwd3[0] * 0.18).clamp(0.02, 0.98),
                (cam.pos[1] + fwd3[1] * 0.18).clamp(0.02, 0.98),
                cam.pos[2] - 0.06 + fwd3[2] * 0.18,
            ];
            self.physics.spawn_projectile(Projectile {
                id: 0,
                owner_id: "player".into(),
                pose: Pose::new(cam.cell, spawn_p[0], spawn_p[1], cam.yaw),
                z: spawn_p[2],
                vel: [fwd3[0] * 12.5, fwd3[1] * 12.5, fwd3[2] * 12.5],
                radius: 0.06,
                gravity_scale: 0.02,
                damage: 32.0,
                bounces_left: 1,
                restitution: 0.85,
                explosion_radius: 0.0,
                explosion_force: 0.0,
                explosion_damage: manifold_physics::DEFAULT_EXPLOSION_DAMAGE,
                lifetime: 3.0,
                color: [0.18, 0.90, 1.0],
                tag: "plasma_bolt".into(),
            });
            self.transient_lights.push(TransientLight {
                cell: cam.cell,
                pos: spawn_p,
                color: [0.22, 0.90, 1.0],
                intensity: 3.4,
                radius: 3.0,
                age: 0.0,
                lifetime: 0.10,
            });
            self.queued_sfx.push("laser_turret_pulse".into());
            events.push(GameEvent::PlayerFired);
        }

        if input.throw_prop {
            let cam = self.player.camera(&self.world);
            let fwd3 = cam.basis().0;
            // Launch a bouncy portal-crossing physics impulse orb OR kick nearest physics prop!
            if let Some(hit) = self
                .physics
                .cast_ray(&self.world, cam.cell, cam.pos, fwd3, 2.2, Some("player"))
                && let Some(bid) = hit.body_id
                && self.physics.body(bid).is_some_and(|b| b.inv_mass() > 0.0)
            {
                self.physics.apply_impulse(
                    bid,
                    [fwd3[0] * 48.0, fwd3[1] * 48.0, (fwd3[2] + 0.35) * 42.0],
                );
                self.show_message("PROP LAUNCHED", 1.5);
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
        if input.interact {
            if let Some(active) = self.active_npc_dialogue.clone() {
                let has_choices = self
                    .npcs
                    .iter()
                    .find(|n| n.id == active.npc_id)
                    .and_then(|n| n.dialogue_node(&active.node_id))
                    .is_some_and(|node| !node.choices.is_empty());
                if has_choices {
                    let choice_evs = self.select_dialogue_choice(active.selected_choice);
                    events.extend(choice_evs);
                } else {
                    self.active_npc_dialogue = None;
                }
            } else if self.active_dialogue.is_some() {
                self.active_dialogue = None;
            } else {
                let unfolded = unfold(&self.world, self.player.pose.cell, 2, 16, pass_sight);

                // Pick the closest valid interactable between nearby friendly/neutral NPCs and 3D Actors!
                let mut closest_npc: Option<(String, f32)> = None;
                for npc in &self.npcs {
                    if !npc.alive || npc.disposition == NpcDisposition::Hostile {
                        continue;
                    }
                    if let Some(u) = unfolded.iter().find(|u| u.cell == npc.pose.cell) {
                        let np = u.to_root.point([npc.pose.x, npc.pose.y]);
                        let d2 = (np[0] - self.player.pose.x).powi(2)
                            + (np[1] - self.player.pose.y).powi(2);
                        if d2 <= npc.interact_radius * npc.interact_radius
                            && closest_npc.as_ref().is_none_or(|(_, best)| d2 < *best)
                        {
                            closest_npc = Some((npc.id.clone(), d2));
                        }
                    }
                }

                let mut closest_actor: Option<(usize, f32)> = None;
                for (ai, actor) in self.actors.iter().enumerate() {
                    if !actor.alive {
                        continue;
                    }
                    if let Some(u) = unfolded.iter().find(|u| u.cell == actor.pose.cell) {
                        let ap = u.to_root.point([actor.pose.x, actor.pose.y]);
                        let d2 = (ap[0] - self.player.pose.x).powi(2)
                            + (ap[1] - self.player.pose.y).powi(2);
                        if d2 <= 1.65 * 1.65
                            && closest_actor.as_ref().is_none_or(|(_, best)| d2 < *best)
                        {
                            closest_actor = Some((ai, d2));
                        }
                    }
                }

                let pick_npc = match (&closest_npc, &closest_actor) {
                    (Some((_, nd2)), Some((_, ad2))) => *nd2 <= *ad2,
                    (Some(_), None) => true,
                    _ => false,
                };

                if pick_npc && let Some((npc_id, _)) = closest_npc {
                    if self.open_npc_dialogue(&npc_id, None) {
                        events.push(GameEvent::NpcTalked { npc_id });
                    }
                } else if let Some((ai, _)) = closest_actor {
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
                    events.push(GameEvent::ActorInteracted {
                        actor_id: actor.id.clone(),
                        tag: actor.tag.clone(),
                    });
                    raw_sounds.push(SoundAt {
                        kind: SoundKind::InteractChime,
                        cell: actor.pose.cell,
                        pos: [actor.pose.x, actor.pose.y],
                        gain: 0.9,
                    });
                    let msg = if is_pickup {
                        format!("COLLECTED {}", actor.id)
                    } else {
                        format!("ACTIVATED {}", actor.id)
                    };
                    self.show_message(msg, 2.5);
                } else {
                    // Check nearby interactive DoorState or Exit panel via raycast
                    let cam = self.player.camera(&self.world);
                    let fwd3 = cam.basis().0;
                    let hit = march(&self.world, cam.cell, cam.pos, fwd3, 1.4, 4);
                    if hit.surf == Surf::ExitPanel {
                        self.status = GameStatus::Victory;
                        events.push(GameEvent::ExitReached {
                            cell: hit.cell,
                            edge: hit.index,
                        });
                    } else if hit.surf == Surf::Wall {
                        let door_match = self
                            .doors
                            .iter()
                            .find(|d| {
                                d.def.cell == hit.cell && d.def.edge == hit.index && !d.def.open
                            })
                            .map(|d| {
                                (d.def.id.clone(), d.def.locked, d.def.required_item.clone())
                            });
                        if let Some((did, locked, req)) = door_match {
                            let has_key = req
                                .as_ref()
                                .is_none_or(|k| self.collected_items.contains(k));
                            if !locked || has_key {
                                self.open_door(&did, &mut events, &mut dirty_cells);
                                self.show_message(format!("OPENED DOOR '{did}'"), 2.5);
                            } else {
                                self.show_message(
                                    format!(
                                        "LOCKED — REQUIRES '{}'",
                                        req.unwrap_or_default()
                                    ),
                                    2.8,
                                );
                            }
                        }
                    }
                }
            }
        }

        // 6. Step Portal-Aware 3D Physics World (Rigid Bodies, Bounces, Pushing, Projectiles, Triggers!)
        let player_h = if self.player.crouched { BODY_H_CROUCH } else { BODY_H };
        let phys_events = self.physics.step(
            &self.world,
            self.player.pose,
            self.player.phys.z,
            self.player.phys.vel,
            BODY_R,
            player_h,
            dt,
        );

        let mut pending_explosions = Vec::new();
        for pev in phys_events {
            match pev {
                PhysicsEvent::BodyImpact {
                    impact_speed,
                    cell,
                    pos,
                    ..
                } => {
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
                    self.spawn_particle_burst(
                        cell,
                        pos,
                        sprite_kind::VFX_WATER_SPLASH,
                        4,
                        1.3,
                        0.45,
                        0.6,
                        0.12,
                        0.7,
                    );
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
                    cell,
                    pos,
                    explosion_radius,
                    explosion_force,
                    ..
                } => {
                    self.spawn_particle_burst(cell, pos, sprite_kind::VFX_SPARK, 4, 2.2, 0.35, 0.6, 0.08, 1.8);
                    if explosion_radius > 0.0 {
                        pending_explosions.push((cell, pos, explosion_radius, explosion_force));
                    }
                }
                PhysicsEvent::ProjectileHitBody {
                    actor_id,
                    cell,
                    pos,
                    damage,
                    explosion_radius,
                    explosion_force,
                    ..
                } => {
                    self.spawn_particle_burst(cell, pos, sprite_kind::VFX_SPARK, 5, 2.4, 0.40, 0.6, 0.09, 2.0);
                    if let Some(aid) = actor_id {
                        if let Some(npc_id) = aid.strip_prefix("npc:") {
                            if let Some(npc) = self.npcs.iter_mut().find(|n| n.id == npc_id && n.alive) {
                                npc.highlight_timer = 0.45;
                                self.hitmarker_timer = 0.22;
                                self.queued_sfx.push("hitmarker_ping".into());
                                if npc.disposition == NpcDisposition::Hostile {
                                    npc.health -= damage;
                                    if npc.health <= 0.0 {
                                        npc.alive = false;
                                        let defeated_id = npc.id.clone();
                                        if let Some(bid) = npc.body_id.take() {
                                            self.physics.remove_body(bid);
                                        }
                                        events.push(GameEvent::NpcDefeated { npc_id: defeated_id });
                                    }
                                } else {
                                    let warn = format!("HOLD FIRE — {} IS {}", npc.name.to_ascii_uppercase(), npc.disposition.as_str().to_ascii_uppercase());
                                    self.show_message(warn, 2.0);
                                }
                            }
                        } else if let Some(actor) = self.actors.iter_mut().find(|a| a.id == aid && a.alive) {
                            actor.highlight_timer = 0.5;
                            self.hitmarker_timer = 0.22;
                            self.queued_sfx.push("hitmarker_ping".into());
                            if actor.destructible {
                                actor.health -= damage;
                                if actor.health <= 0.0 {
                                    actor.alive = false;
                                    let dead_id = actor.id.clone();
                                    let er = actor.explosive_radius;
                                    let ef = actor.explosive_force;
                                    let ap = actor.pose;
                                    let az = actor.z_offset + 0.30;
                                    if let Some(bid) = actor.body_id.take() {
                                        self.physics.remove_body(bid);
                                    }
                                    events.push(GameEvent::ActorDestroyed { actor_id: dead_id });
                                    if er > 0.0 {
                                        pending_explosions.push((ap.cell, [ap.x, ap.y, az], er, ef));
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
                        pending_explosions.push((cell, pos, explosion_radius, explosion_force));
                    }
                }
                PhysicsEvent::ProjectileHitPlayer { damage, .. } => {
                    self.player.health = (self.player.health - damage).max(0.0);
                    self.show_message(format!("HIT BY TURRET (-{:.0} HP)", damage), 1.6);
                    if self.player.health <= 0.0 {
                        self.status = GameStatus::GameOver;
                        events.push(GameEvent::PlayerCaught {
                            by_actor_id: "turret".into(),
                        });
                    }
                }
                PhysicsEvent::TriggerEntered {
                    trigger_id,
                    event_tag,
                    ..
                } => {
                    events.push(GameEvent::TriggerEntered {
                        trigger_id,
                        event_tag,
                    });
                }
                PhysicsEvent::TriggerExited { .. } => {}
            }
        }
        for (ec, ep, er, ef) in pending_explosions {
            self.trigger_explosion(ec, ep, er, ef, &mut events, &mut dirty_cells, &mut raw_sounds);
        }

        // Sync dynamic RigidBodies back into their corresponding Actors!
        for actor in &mut self.actors {
            if !actor.alive {
                continue;
            }
            if let Some(bid) = actor.body_id
                && let Some(b) = self.physics.body(bid)
                && b.inv_mass() > 0.0
            {
                let floor_z = self.world.cell(b.pose.cell).floor.at(b.pose.x, b.pose.y);
                actor.pose = b.pose;
                actor.z_offset = (b.z - floor_z).max(0.0);
            }
        }

        // 7. Update 3D Actors, Automated Defense Turrets & Portal-Aware Stalker AI
        let player_pose = self.player.pose;
        let dist_to_player = walk_distances_to(&self.world, &[player_pose.cell]);
        let sight_from_player = unfold(&self.world, player_pose.cell, 10, 256, pass_sight);
        let mut max_threat = 0.0f32;
        let mut turret_shots = Vec::new();

        for actor in &mut self.actors {
            if !actor.alive {
                continue;
            }
            let speed_mult = if actor.highlight_timer > 0.0 {
                actor.highlight_timer = (actor.highlight_timer - dt).max(0.0);
                2.8
            } else {
                1.0
            };
            actor.anim_time += dt * speed_mult;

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
                        let p_z = self.player.phys.z + 0.65;
                        let a_z = self.world.cell(actor.pose.cell).floor.at(actor.pose.x, actor.pose.y)
                            + u.to_root.dz
                            + 0.55;
                        if clear_line(&self.world, player_pose.cell, [player_pose.x, player_pose.y, p_z], [ap[0], ap[1], a_z]) {
                            let inv = u.to_root.inverse();
                            let local_dir_xy = inv.dir([dx, dy]);
                            let dist = (d2 + (p_z - a_z) * (p_z - a_z)).sqrt().max(0.01);
                            let dir3 = [local_dir_xy[0] / dist, local_dir_xy[1] / dist, (p_z - a_z) / dist];
                            actor.pose.yaw = local_dir_xy[1].atan2(local_dir_xy[0]);
                            actor.ai_cooldown = 1.85;
                            turret_shots.push((actor.id.clone(), actor.pose, a_z - u.to_root.dz, dir3));
                        }
                    }
                }
                continue;
            }

            if actor.archetype != ActorArchetype::StalkerAi {
                continue;
            }

            let graph_d = dist_to_player
                .get(actor.pose.cell as usize)
                .copied()
                .unwrap_or(u32::MAX);
            if graph_d < 10 {
                let t = 1.0 - (graph_d as f32 / 10.0);
                max_threat = max_threat.max(t);
            }

            let mut sees_player = false;
            if let Some(u) = sight_from_player.iter().find(|u| u.cell == actor.pose.cell) {
                let ap = u.to_root.point([actor.pose.x, actor.pose.y]);
                let p_z = self.player.phys.z + 0.7;
                let a_z = self
                    .world
                    .cell(actor.pose.cell)
                    .floor
                    .at(actor.pose.x, actor.pose.y)
                    + u.to_root.dz
                    + 0.7;
                if clear_line(
                    &self.world,
                    player_pose.cell,
                    [player_pose.x, player_pose.y, p_z],
                    [ap[0], ap[1], a_z],
                ) {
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
                max_threat = max_threat.max(0.85);
            } else if player_noise > 0.4 && graph_d <= 12 {
                actor.ai_state = AiBehaviorState::Investigate;
                actor.ai_target_cell = Some(player_pose.cell);
            }

            let ai_speed = match actor.ai_state {
                AiBehaviorState::Chase => 2.15,
                AiBehaviorState::Investigate => 1.35,
                AiBehaviorState::Patrol => 0.85,
            };

            let mut target_xy = [0.5f32, 0.5f32];
            if actor.pose.cell == player_pose.cell && actor.ai_state == AiBehaviorState::Chase {
                target_xy = [player_pose.x, player_pose.y];
                let dx = player_pose.x - actor.pose.x;
                let dy = player_pose.y - actor.pose.y;
                if dx * dx + dy * dy < 0.34 * 0.34 {
                    self.status = GameStatus::GameOver;
                    events.push(GameEvent::PlayerCaught {
                        by_actor_id: actor.id.clone(),
                    });
                }
            } else {
                let mut best_edge = None;
                let mut best_d = u32::MAX;
                for e in 0..4u8 {
                    let edge = &self.world.cell(actor.pose.cell).edges[e as usize];
                    if pass_walk(edge) {
                        let nd = dist_to_player
                            .get(edge.to as usize)
                            .copied()
                            .unwrap_or(u32::MAX);
                        if nd < best_d {
                            best_d = nd;
                            best_edge = Some(e);
                        }
                    }
                }
                if let Some(e) = best_edge {
                    target_xy = match e {
                        0 => [1.05, 0.5],
                        1 => [0.5, 1.05],
                        2 => [-0.05, 0.5],
                        _ => [0.5, -0.05],
                    };
                }
            }

            let vx = target_xy[0] - actor.pose.x;
            let vy = target_xy[1] - actor.pose.y;
            let vlen = (vx * vx + vy * vy).sqrt();
            if vlen > 1.0e-3 {
                actor.pose.yaw = vy.atan2(vx);
                let ai_body = Body {
                    radius: BODY_R * 0.9,
                    height: BODY_H,
                };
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
            }
        }

        for (tid, tpose, tz, tdir) in turret_shots {
            self.physics.spawn_projectile(Projectile {
                id: 0,
                owner_id: tid,
                pose: Pose::new(
                    tpose.cell,
                    (tpose.x + tdir[0] * 0.25).clamp(0.02, 0.98),
                    (tpose.y + tdir[1] * 0.25).clamp(0.02, 0.98),
                    tpose.yaw,
                ),
                z: tz,
                vel: [tdir[0] * 6.5, tdir[1] * 6.5, tdir[2] * 6.5],
                radius: 0.05,
                gravity_scale: 0.0,
                damage: 12.0,
                bounces_left: 0,
                restitution: 0.2,
                explosion_radius: 0.0,
                explosion_force: 0.0,
                explosion_damage: manifold_physics::DEFAULT_EXPLOSION_DAMAGE,
                lifetime: 2.0,
                color: [1.0, 0.18, 0.10],
                tag: "turret_laser".into(),
            });
            raw_sounds.push(SoundAt {
                kind: SoundKind::GlitchPulse,
                cell: tpose.cell,
                pos: [tpose.x, tpose.y],
                gain: 0.75,
            });
        }

        // 7b. Step Portal-Aware NPCs (Patrol, Companion Follow, Guard, Wander, Hostile) & compute Nearby Prompt
        let talking_id = self
            .active_npc_dialogue
            .as_ref()
            .map(|d| d.npc_id.clone());
        let mut best_prompt: Option<(f32, UiInteractPrompt)> = None;
        for npc in &mut self.npcs {
            if !npc.alive {
                continue;
            }
            let is_talking = talking_id.as_deref() == Some(npc.id.as_str());
            let out = npc::step_npc_locomotion(
                npc,
                &self.world,
                player_pose,
                &dist_to_player,
                &sight_from_player,
                is_talking,
                dt,
                &mut self.rng,
            );
            if out.damaged_player > 0.0 {
                self.player.health = (self.player.health - out.damaged_player).max(0.0);
                if self.player.health <= 0.0 {
                    self.status = GameStatus::GameOver;
                    events.push(GameEvent::PlayerCaught {
                        by_actor_id: npc.id.clone(),
                    });
                }
            }
            if let Some(bid) = npc.body_id
                && let Some(b) = self.physics.body_mut(bid)
            {
                b.pose = npc.pose;
                b.z = self.world.cell(npc.pose.cell).floor.at(npc.pose.x, npc.pose.y);
            }

            if npc.disposition != NpcDisposition::Hostile
                && let Some(u) = sight_from_player.iter().find(|u| u.cell == npc.pose.cell)
            {
                let np = u.to_root.point([npc.pose.x, npc.pose.y]);
                let d = (np[0] - player_pose.x).hypot(np[1] - player_pose.y);
                if d <= npc.interact_radius + 0.35
                    && best_prompt.as_ref().is_none_or(|(bd, _)| d < *bd)
                {
                    best_prompt = Some((
                        d,
                        UiInteractPrompt {
                            key_hint: "E".into(),
                            label: format!("Talk to {}", npc.name),
                            subtitle: if npc.title.is_empty() {
                                npc.role_display().into()
                            } else {
                                format!("{} · {}", npc.title, npc.faction)
                            },
                            accent: npc.portrait_color,
                        },
                    ));
                }
            }
        }
        for actor in &self.actors {
            if !actor.alive {
                continue;
            }
            let is_int = matches!(
                actor.tag.as_deref(),
                Some("pickup" | "interactable" | "relic" | "loot" | "objective_beacon")
            );
            if !is_int {
                continue;
            }
            if let Some(u) = sight_from_player.iter().find(|u| u.cell == actor.pose.cell) {
                let ap = u.to_root.point([actor.pose.x, actor.pose.y]);
                let d = (ap[0] - player_pose.x).hypot(ap[1] - player_pose.y);
                if d <= 1.65 && best_prompt.as_ref().is_none_or(|(bd, _)| d < *bd) {
                    let verb = if actor.tag.as_deref() == Some("pickup") {
                        "Collect"
                    } else {
                        "Interact with"
                    };
                    best_prompt = Some((
                        d,
                        UiInteractPrompt {
                            key_hint: "E".into(),
                            label: format!("{verb} {}", actor.id.replace('_', " ")),
                            subtitle: actor.tag.clone().unwrap_or_default().to_ascii_uppercase(),
                            accent: [252, 212, 92],
                        },
                    ));
                }
            }
        }
        self.nearby_prompt = best_prompt.map(|(_, p)| p);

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

        // 9. Evaluate Declarative Blueprint Event Rules (Unlock Doors, Triggers, Dialogues, Items!)
        let event_snapshot = events.clone();
        self.evaluate_rules(&event_snapshot, &mut events, &mut dirty_cells);

        // 10. Optional Director dynamic luminaire events & incremental light rebake
        if self.director_flicker_enabled && !self.world.is_empty() {
            self.director_timer -= dt;
            if self.director_timer <= 0.0 {
                self.director_timer = self.rng.range_f32(4.0, 9.0);
                let pick = self.rng.below(self.world.len()) as CellId;
                let cur = self.world.cell(pick).light;
                if cur == Light::On {
                    self.world.cell_mut(pick).light = Light::Flicker;
                    let rebaked = rebake_around(
                        &self.world,
                        &mut self.light_bake,
                        &[pick],
                        &self.bake_config,
                    );
                    for &cid in &rebaked {
                        self.gpu_cells[cid as usize] =
                            pack_cell(&self.world, &self.light_bake, cid);
                    }
                    if !rebaked.is_empty() {
                        events.push(GameEvent::LightsChanged {
                            count: rebaked.len(),
                        });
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
        self.post.threat = max_threat;
        self.post.glitch = if self.post.profile == PostProfile::RetroCamcorder {
            max_threat * 0.45
        } else {
            0.0
        };
        self.post.snow = if self.status == GameStatus::GameOver {
            0.85
        } else {
            0.0
        };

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
            None => format!(
                "CELL {:03}  HP {:3.0}  AMMO {:02}  LIGHT {}{}",
                self.player.pose.cell,
                self.player.health,
                self.player.ammo,
                if self.player.flashlight_on { "ON" } else { "OFF" },
                if self.player.pose.mirror { "  [MIRRORED]" } else { "" }
            ),
        };

        let sound_cues: Vec<SoundCue> = raw_sounds
            .iter()
            .filter_map(|s| hear(&self.world, &self.player.pose, s, 10))
            .collect();

        SessionStepOut {
            events,
            sound_cues,
            dirty_cells,
            threat_level: max_threat,
        }
    }

    /// Build the dynamic 3D mesh BVH frame and billboard sprites (NPCs, actors, projectiles, physics orbs, and VFX particles).
    pub fn build_visual_entities(&self) -> (MeshGpuFrame, Vec<SpriteInst>) {
        let mut placements = Vec::with_capacity(self.actors.len() + self.npcs.len());
        let mut sprites = Vec::new();

        // Render all alive articulated 3D NPCs + floating world-space quest/talk badges
        for npc in &self.npcs {
            if !npc.alive {
                continue;
            }
            if self.assets.mesh(&npc.mesh_asset).is_some() {
                placements.push(MeshPlacement {
                    mesh_id: &npc.mesh_asset,
                    pose: npc.pose,
                    z_offset: npc.z_offset,
                    scale: npc.scale,
                    anim_time: npc.anim_time,
                    highlighted: npc.highlight_timer > 0.0,
                });
            }
            if (npc.pose.cell as usize) < self.world.len() {
                let nf = self.world.cell(npc.pose.cell).floor.at(npc.pose.x, npc.pose.y);
                let bob = (self.elapsed_secs * 3.0).sin() * 0.03;
                let has_open_quest = npc.quest_id.as_ref().is_some_and(|qid| {
                    !self
                        .quests
                        .iter()
                        .any(|q| q.id == *qid && q.status == QuestStatus::Completed)
                });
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
                    });
                }
            }
        }

        sprites.push(SpriteInst {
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
            near_skip: 0.65,
        });

        for a in &self.actors {
            if !a.alive {
                continue;
            }
            if let Some(mesh_id) = &a.mesh_asset
                && self.assets.mesh(mesh_id).is_some()
            {
                placements.push(MeshPlacement {
                    mesh_id,
                    pose: a.pose,
                    z_offset: a.z_offset,
                    scale: a.scale,
                    anim_time: a.anim_time,
                    highlighted: a.highlight_timer > 0.0,
                });
            } else if a.archetype == ActorArchetype::StalkerAi {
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
                });
            }
        }

        // Render free-standing thrown physics orbs & bouncing shatter debris shards (non-actor rigid bodies)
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
                });
            } else if b.is_debris {
                let r = b.shape.radius_xy().max(0.04);
                sprites.push(SpriteInst {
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
                });
            }
        }
        // Render glowing anchor nodes for active rope & spring physics constraints!
        for con in &self.physics.constraints {
            if !con.broken && matches!(con.kind, manifold_core::world::ConstraintKind::DistanceRope | manifold_core::world::ConstraintKind::SpringDamper) {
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
                });
            }
        }

        // Render airborne portal-crossing projectiles
        for proj in &self.physics.projectiles {
            let kind = if proj.color[0] > 0.7 {
                sprite_kind::VFX_FIREBALL
            } else {
                sprite_kind::VFX_SPARK
            };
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
            });
        }

        // Render portal-aware VFX particles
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
            });
        }

        let mesh_frame = self.assets.build_gpu_frame(&self.world, &placements);
        (mesh_frame, sprites)
    }

    /// Build active colored dynamic point/spot lights for [`manifold_render::FrameScene::dynamic_lights`].
    pub fn build_dynamic_lights(&self) -> Vec<DynamicLightInput> {
        let mut out = Vec::with_capacity(
            self.dynamic_lights.len() + self.transient_lights.len() + self.physics.projectiles.len(),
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
            });
        }
        for proj in &self.physics.projectiles {
            out.push(DynamicLightInput {
                cell: proj.pose.cell,
                pos: [proj.pose.x, proj.pose.y, proj.z],
                color: proj.color,
                intensity: 2.6,
                radius: 3.2,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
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
        let dialogue_tree = self.active_npc_dialogue.as_ref().and_then(|active| {
            self.npcs
                .iter()
                .find(|n| n.id == active.npc_id && n.alive)
                .map(|npc| {
                    npc.build_dialogue_view(
                        &active.node_id,
                        active.selected_choice,
                        &self.collected_items,
                    )
                })
        });

        let unfolded_mm = unfold(&self.world, self.player.pose.cell, 4, 48, pass_sight);
        let px = self.player.pose.x;
        let py = self.player.pose.y;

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
            let dist = unfolded_mm
                .iter()
                .find(|u| u.cell == npc.pose.cell)
                .map(|u| {
                    let np = u.to_root.point([npc.pose.x, npc.pose.y]);
                    let dx = np[0] - px;
                    let dy = np[1] - py;
                    let has_q = npc.quest_id.is_some();
                    mm_dots.push(UiMinimapDot {
                        dx,
                        dy,
                        color: if has_q {
                            [255, 212, 74]
                        } else {
                            npc.disposition_color()
                        },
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
            status_line: self.hud.status_line.clone(),
            message: self.hud.message.clone(),
            dialogue: self.active_dialogue.clone(),
            dialogue_tree,
            nearby_prompt: self.nearby_prompt.clone(),
            npcs: npc_summaries,
            quests: quest_summaries,
            minimap: Some(UiMinimapSnapshot {
                cells: mm_cells,
                dots: mm_dots,
                player_yaw: self.player.pose.yaw,
                mirrored: self.player.pose.mirror,
            }),
            health: self.player.health,
            max_health: self.player.max_health,
            stamina: self.player.stamina,
            battery: self.player.battery,
            ammo: self.player.ammo,
            max_ammo: self.player.max_ammo,
            grounded: self.player.phys.grounded,
            crouched: self.player.crouched,
            mirrored: self.player.pose.mirror,
            flashlight_on: self.player.flashlight_on,
            player_yaw: self.player.pose.yaw,
            hitmarker_alpha: (self.hitmarker_timer / 0.22).clamp(0.0, 1.0),
            fps: 60.0,
            items: self.collected_items.iter().cloned().collect(),
            active_music,
            elapsed_secs: self.elapsed_secs,
            crosshair: self.hud.crosshair,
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
            custom: self.hud_custom.clone(),
        }
    }

    pub fn flashlight_state(&self) -> FlashlightState {
        FlashlightState {
            enabled: self.player.flashlight_on,
            ..FlashlightState::default()
        }
    }
}

/// Top-level trait implemented by games built on Manifold Engine.
pub trait ManifoldGame {
    fn title(&self) -> &str;
    fn session(&self) -> &GameSession;
    fn session_mut(&mut self) -> &mut GameSession;
    /// Called once per frame before [`GameSession::step`], with the input the app built for this
    /// frame. A game can read its own buttons here ([`PlayerInput::abilities`],
    /// [`PlayerInput::fire_held`]), change or cancel what the session will see, and edit the
    /// session (spawn NPCs, change cells) before it is simulated.
    fn before_step(&mut self, _input: &mut PlayerInput, _dt: f32) {}
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {}
    /// Called after [`ManifoldGame::world_generation`] changes: a level was loaded, restored
    /// from a checkpoint or hot-reloaded, and [`ManifoldGame::session`] is now a new session.
    fn on_level_loaded(&mut self) {}
    /// Monotonically increasing counter incremented whenever the underlying `World` is replaced or hot-reloaded.
    fn world_generation(&self) -> u64 {
        1
    }
    /// Synchronize level music, ambient beds, or queued stingers with the live [`manifold_audio::AudioEngine`].
    fn sync_audio(&mut self, audio: &manifold_audio::AudioEngine) {
        let sess = self.session_mut();
        if let Some(m) = sess.queued_music.take() {
            audio.play_music(&m, 1.0);
        }
        if let Some(a) = sess.queued_ambience.take() {
            audio.set_ambience(&a, 1.0);
        }
        for sfx in sess.queued_sfx.drain(..) {
            audio.play_ui(&sfx, 1.0);
        }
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
        Self {
            title: title.into(),
            session,
        }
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
        let card_pose = session
            .actors
            .iter()
            .find(|a| a.id == "clearance_card")
            .unwrap()
            .pose;
        session.player.pose = card_pose;
        let out = session.step(
            &PlayerInput {
                interact: true,
                ..PlayerInput::default()
            },
            0.02,
        );
        assert!(session.collected_items.contains("clearance_card"));
        assert!(
            session
                .doors
                .iter()
                .any(|d| d.def.id == "medbay_bulkhead" && !d.def.locked && d.def.open)
        );
        assert!(out.events.iter().any(|e| matches!(e, GameEvent::DoorOpened { door_id } if door_id == "medbay_bulkhead")));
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
        assert_eq!(
            ac.inspect().active_music_track.as_deref(),
            Some("track_aether_ambient_synth")
        );

        mgr.session_mut().player.pose.x = 0.82;
        mgr.save_checkpoint();

        assert!(mgr.load_next_level().expect("advance level"));
        assert_eq!(mgr.current_level().id, "scifi_reactor_station");
        assert!(mgr.world_generation() > gen0);

        mgr.flush_audio_center(&mut ac);
        assert_eq!(
            ac.inspect().active_music_track.as_deref(),
            Some("track_helios_cyber_pulse")
        );
        assert_eq!(
            ac.inspect().active_ambience_track.as_deref(),
            Some("ambient_reactor_drone")
        );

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
        let vance_pose = session
            .npcs
            .iter()
            .find(|n| n.id == "npc_dr_vance")
            .unwrap()
            .pose;
        session.player.pose = vance_pose;
        let out = session.step(
            &PlayerInput {
                interact: true,
                ..PlayerInput::default()
            },
            0.02,
        );
        assert!(out.events.iter().any(|e| matches!(e, GameEvent::NpcTalked { npc_id } if npc_id == "npc_dr_vance")));
        assert!(session.active_npc_dialogue.is_some());

        // Select choice 0 ("Accept Quest: Retrieve the Quantum Data Core")
        let choice_evs = session.select_dialogue_choice(0);
        assert!(choice_evs.iter().any(|e| matches!(e, GameEvent::QuestStarted { quest_id } if quest_id == "citadel_data_core")));
        assert!(session.quests.iter().any(|q| q.id == "citadel_data_core" && q.status == QuestStatus::Active));

        // Collect archive_data_core inside the chirality-reversing Folded Archive
        let core_pose = session
            .actors
            .iter()
            .find(|a| a.id == "archive_data_core")
            .unwrap()
            .pose;
        session.active_npc_dialogue = None;
        session.player.pose = core_pose;
        let _ = session.step(
            &PlayerInput {
                interact: true,
                ..PlayerInput::default()
            },
            0.02,
        );
        assert!(session.collected_items.contains("archive_data_core"));

        // Return to Dr. Vance and select choice 1 ("Deliver Quantum Data Core") -> completes quest + opens bazaar_gate!
        session.player.pose = vance_pose;
        let _ = session.step(
            &PlayerInput {
                interact: true,
                ..PlayerInput::default()
            },
            0.02,
        );
        let comp_evs = session.select_dialogue_choice(1);
        assert!(comp_evs.iter().any(|e| matches!(e, GameEvent::QuestCompleted { quest_id } if quest_id == "citadel_data_core")));
        assert!(session.collected_items.contains("citadel_passkey"));
        assert!(session.doors.iter().any(|d| d.def.id == "bazaar_gate" && d.def.open));

        // Verify UI context builds cleanly with NPCs, Quests, Minimap, and Dialogue!
        let ui_ctx = session.build_ui_context(Vec::new(), UiSettingsSnapshot::default(), None);
        assert_eq!(ui_ctx.npcs.len(), 6);
        assert_eq!(ui_ctx.quests.len(), 1);
        assert!(ui_ctx.minimap.is_some());
    }
}
