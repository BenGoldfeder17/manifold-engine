//! A mesh drawn as a local player's body ([`PlayerAvatar`]), animated by its movement state.
//!
//! By default a player's body is the `PLAYER_BODY` sprite. A game gives a player a mesh instead
//! with [`GameSession::set_player_avatar`] (or [`CharacterController::avatar`]); the mesh must be
//! in the session's registry ([`manifold_assets::AssetRegistry::mesh`]), else the sprite stays and
//! the id is reported once in `GameSession::setup_warnings`.
//!
//! - **Where it is drawn.** Upright at the player's feet and heading, mirrored in a mirrored chart
//!   like every mesh, casting shadows unless [`PlayerAvatar::casts_shadow`] is `false`. Other
//!   players' views always draw it. The player's own view draws it when
//!   [`GameSession::own_body_visible`]: in third person with the camera at least
//!   [`OWN_BODY_HIDE_DIST`] from the eye, or with a game camera at least that far. Otherwise the
//!   own view keeps the body sprite in first person and under a game camera (seen through a
//!   portal loop or a mirror seam, a player's own body is the sprite: a mesh cannot be hidden from
//!   its own camera per ray), and draws nothing in third person (the camera is at the body).
//! - **Clips.** [`AvatarState`] picks the clip: the name given in [`AvatarClips`] when the mesh has
//!   it, else the first clip with one of the state's usual names (case-insensitive, also after
//!   the last `|` of an exported name such as `"Armature|Walk"`): idle `"idle"`; walk `"walk"`;
//!   run `"run"`, `"sprint"`; crouch `"crouch"`; air `"jump"`, `"fall"`, `"air"`; down `"down"`,
//!   `"death"`, `"dead"`. A state without a clip falls back: run to walk to idle, crouch, air and
//!   down to idle, then clip 0 (a mesh without clips shows its rest pose). A name in
//!   [`AvatarClips`] the mesh lacks is reported once and that state is chosen automatically. The
//!   clip restarts when the state changes and plays at real time; there is no blending. Give the
//!   mesh a `down` clip: without one a down player is drawn standing.
//! - **A player setting.** A checkpoint restore keeps the live avatar, `LevelManager` loads carry
//!   it, a new guest copies player 0's. `replace_world` makes fresh players without one: set it
//!   again in `on_level_loaded`.

use crate::third_person::{OWN_BODY_HIDE_DIST, join_problems};
use crate::{CharacterController, GameSession};
use manifold_assets::{MeshAsset, MeshPlacement};
use manifold_core::topo::{pass_link, unfold};
use manifold_core::world::Pose;
use serde::{Deserialize, Serialize};

/// Movement state that picks an avatar's animation clip ([`CharacterController::avatar_state`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AvatarState {
    /// Standing still.
    #[default]
    Idle,
    /// Moving below the run speed.
    Walk,
    /// Moving at least halfway from `walk_speed` to `sprint_speed`.
    Run,
    /// Crouched, moving or not.
    Crouch,
    /// Not on the ground and not in water.
    Air,
    /// Down in local multiplayer ([`CharacterController::down`]).
    Down,
}

impl AvatarState {
    const ALL: [Self; 6] = [Self::Idle, Self::Walk, Self::Run, Self::Crouch, Self::Air, Self::Down];

    /// The snake_case name (`"idle"`, `"walk"`, ...).
    fn name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk",
            Self::Run => "run",
            Self::Crouch => "crouch",
            Self::Air => "air",
            Self::Down => "down",
        }
    }

    /// Clip names this state looks for (lower case).
    fn usual_names(self) -> &'static [&'static str] {
        match self {
            Self::Idle => &["idle"],
            Self::Walk => &["walk"],
            Self::Run => &["run", "sprint"],
            Self::Crouch => &["crouch"],
            Self::Air => &["jump", "fall", "air"],
            Self::Down => &["down", "death", "dead"],
        }
    }

    /// This state, then the states it falls back to, in order.
    fn chain(self) -> &'static [AvatarState] {
        match self {
            Self::Idle => &[Self::Idle],
            Self::Walk => &[Self::Walk, Self::Idle],
            Self::Run => &[Self::Run, Self::Walk, Self::Idle],
            Self::Crouch => &[Self::Crouch, Self::Idle],
            Self::Air => &[Self::Air, Self::Idle],
            Self::Down => &[Self::Down, Self::Idle],
        }
    }
}

/// Clip names per state; `None` = find one by the state's usual names (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AvatarClips {
    pub idle: Option<String>,
    pub walk: Option<String>,
    pub run: Option<String>,
    pub crouch: Option<String>,
    pub air: Option<String>,
    pub down: Option<String>,
}

impl AvatarClips {
    /// The name given for `state`, if any.
    fn get(&self, state: AvatarState) -> Option<&str> {
        match state {
            AvatarState::Idle => self.idle.as_deref(),
            AvatarState::Walk => self.walk.as_deref(),
            AvatarState::Run => self.run.as_deref(),
            AvatarState::Crouch => self.crouch.as_deref(),
            AvatarState::Air => self.air.as_deref(),
            AvatarState::Down => self.down.as_deref(),
        }
    }
}

/// A mesh drawn as a player's body (see [`CharacterController::avatar`] and the module docs).
/// Bad values (a non-finite offset, a scale that is not finite and above 0) are reported in
/// `GameSession::setup_warnings`, once per player and field (a value that keeps changing is not
/// reported again), and replaced ([`PlayerAvatar::sanitized`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlayerAvatar {
    /// Registry id of the mesh ([`manifold_assets::AssetRegistry::mesh`]). A mesh about `BODY_H`
    /// (0.92 cells) tall at scale 1 matches the collision body. Give it a `down` clip: without
    /// one a down player is drawn standing.
    pub mesh: String,
    /// Size factor (default 1.0; finite, above 0).
    pub scale: f32,
    /// Height of the mesh origin above the feet, cells (default 0).
    pub z_offset: f32,
    /// Radians added to the player's heading (default 0), for meshes not facing +x (a mesh facing
    /// +y takes `-FRAC_PI_2`); subtracted in a mirrored chart, so the mesh faces the heading in
    /// every chart.
    pub yaw_offset: f32,
    /// The mesh casts shadows (default true).
    pub casts_shadow: bool,
    /// Clip names per movement state (default: chosen by name, see the module docs).
    pub clips: AvatarClips,
}

impl Default for PlayerAvatar {
    fn default() -> Self {
        Self {
            mesh: String::new(),
            scale: 1.0,
            z_offset: 0.0,
            yaw_offset: 0.0,
            casts_shadow: true,
            clips: AvatarClips::default(),
        }
    }
}

impl PlayerAvatar {
    /// Mesh `mesh` with the default values.
    pub fn new(mesh: impl Into<String>) -> Self {
        Self { mesh: mesh.into(), ..Self::default() }
    }

    /// `Err` naming every non-finite or out-of-range field in one message (`"scale is NaN;
    /// z_offset is inf"`).
    pub fn check(&self) -> Result<(), String> {
        join_problems(&self.problems())
    }

    /// What [`PlayerAvatar::check`] reports, one `(field, message)` per problem.
    fn problems(&self) -> Vec<(&'static str, String)> {
        let mut bad = Vec::new();
        if !self.scale.is_finite() {
            bad.push(("scale", format!("scale is {}", self.scale)));
        } else if self.scale <= 0.0 {
            bad.push(("scale", format!("scale {} is not above 0", self.scale)));
        }
        if !self.z_offset.is_finite() {
            bad.push(("z_offset", format!("z_offset is {}", self.z_offset)));
        }
        if !self.yaw_offset.is_finite() {
            bad.push(("yaw_offset", format!("yaw_offset is {}", self.yaw_offset)));
        }
        bad
    }

    /// The same avatar with a non-finite or non-positive `scale` replaced by 1.0 and a
    /// non-finite `z_offset` or `yaw_offset` by 0.
    pub fn sanitized(&self) -> Self {
        let finite_or_zero = |v: f32| if v.is_finite() { v } else { 0.0 };
        Self {
            scale: if self.scale.is_finite() && self.scale > 0.0 { self.scale } else { 1.0 },
            z_offset: finite_or_zero(self.z_offset),
            yaw_offset: finite_or_zero(self.yaw_offset),
            ..self.clone()
        }
    }
}

/// Whether clip `name` is one of `wanted` (lower case), case-insensitive, whole or after its
/// last `|`.
fn clip_matches(name: &str, wanted: &[&str]) -> bool {
    let tail = name.rsplit('|').next().unwrap_or(name);
    wanted.iter().any(|w| name.eq_ignore_ascii_case(w) || tail.eq_ignore_ascii_case(w))
}

/// The clip `mesh` plays for `state`: along the state's fallback chain, the name given in
/// `clips` when the mesh has it, else the first clip with one of that state's usual names;
/// clip 0 when nothing in the chain matches.
fn resolve_clip(mesh: &MeshAsset, clips: &AvatarClips, state: AvatarState) -> usize {
    for &s in state.chain() {
        if let Some(i) = clips.get(s).and_then(|n| mesh.clip_index(n)) {
            return i;
        }
        let usual = s.usual_names();
        if let Some(i) = (0..mesh.clip_count()).find(|&i| mesh.clip_name(i).is_some_and(|n| clip_matches(n, usual))) {
            return i;
        }
    }
    0
}

impl CharacterController {
    /// The movement state now: `Down` when down; `Air` when not grounded and not in water;
    /// `Crouch` when crouched; else by horizontal speed (cells/s, `phys.vel`): `Run` when it is
    /// above `max(0.1 * walk_speed, 0.05)` and at least `(walk_speed + sprint_speed) / 2`, `Walk`
    /// when it is above `max(0.1 * walk_speed, 0.05)`, else `Idle`.
    pub fn avatar_state(&self) -> AvatarState {
        if self.down {
            return AvatarState::Down;
        }
        if !self.phys.grounded && !self.phys.in_water {
            return AvatarState::Air;
        }
        if self.crouched {
            return AvatarState::Crouch;
        }
        let speed = self.phys.vel[0].hypot(self.phys.vel[1]);
        let moving = speed > (0.1 * self.walk_speed).max(0.05);
        if moving && speed >= 0.5 * (self.walk_speed + self.sprint_speed) {
            AvatarState::Run
        } else if moving {
            AvatarState::Walk
        } else {
            AvatarState::Idle
        }
    }

    /// Seconds the current state's clip has played (0 when the state last changed).
    pub fn avatar_anim_time(&self) -> f32 {
        self.avatar_anim.1
    }

    /// Advance the avatar's clip by `dt` (the session calls it once per step for every player,
    /// after its movement): a new state starts its clip at 0.
    pub(crate) fn update_avatar_anim(&mut self, dt: f32) {
        let state = self.avatar_state();
        self.avatar_anim = if state == self.avatar_anim.0 { (state, self.avatar_anim.1 + dt) } else { (state, 0.0) };
    }
}

/// How one player's body appears in one view.
pub(crate) enum BodyDraw<'a> {
    /// The `PLAYER_BODY` sprite (when `player_body_sprites`), with the third-person own-body rule
    /// where it applies (`third_person::push_body_sprite`).
    Sprite,
    /// The avatar mesh and its clip.
    Mesh(MeshPlacement<'a>, usize),
    /// Nothing (the own avatar with the third-person camera at the body).
    Nothing,
}

impl GameSession {
    /// Give player `player` an avatar (`None`: back to the body sprite). `false` (nothing
    /// changed) for a player that does not exist. Bad values are reported in `setup_warnings`
    /// (once per player and field) and stored sanitized ([`PlayerAvatar::sanitized`]); a mesh id
    /// the registry lacks is reported at the next step and the sprite is drawn.
    pub fn set_player_avatar(&mut self, player: usize, avatar: Option<PlayerAvatar>) -> bool {
        if player >= self.player_count() {
            return false;
        }
        let avatar = avatar.map(|av| {
            let bad = av.problems();
            if bad.is_empty() {
                return av;
            }
            self.warn_avatar_values(player, &bad);
            av.sanitized()
        });
        self.player_mut(player).avatar = avatar;
        true
    }

    /// Clip index and time the frame builder uses for player `player`'s avatar, or `None` without
    /// a drawable avatar (no avatar, a mesh not in the registry, no such player).
    pub fn avatar_clip(&self, player: usize) -> Option<(usize, f32)> {
        if player >= self.player_count() {
            return None;
        }
        let p = self.player(player);
        let av = p.avatar.as_ref()?;
        let mesh = self.assets.mesh(&av.mesh)?;
        Some((resolve_clip(mesh, &av.clips, p.avatar_anim.0), p.avatar_anim.1))
    }

    /// Whether player `view`'s own avatar is drawn in its own view. With a game camera in use for
    /// `view` ([`GameSession::camera_override`]), whatever the mode: the camera, in the eye's
    /// chart unfolded across up to 2 portal steps, is at least [`OWN_BODY_HIDE_DIST`] from the
    /// eye ([`CharacterController::eye_pos`]; a camera farther by portal steps counts as far).
    /// Without one: the built-in third-person view is active and its camera stands at least that
    /// far from the eye. Otherwise (first person, no such player) `false`.
    pub fn own_body_visible(&self, view: usize) -> bool {
        if view >= self.player_count() {
            return false;
        }
        let p = self.player(view);
        let eye = p.eye_pos();
        let dist = |c: [f32; 3]| {
            let d = [c[0] - eye[0], c[1] - eye[1], c[2] - eye[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        };
        if let Some(cam) = self.camera_override(view) {
            return unfold(&self.world, p.pose.cell, 2, 16, pass_link)
                .iter()
                .find(|u| u.cell == cam.cell)
                .is_none_or(|u| dist(u.to_root.point3(cam.pos)) >= OWN_BODY_HIDE_DIST);
        }
        if !self.third_person_active(view) {
            return false;
        }
        let Some(fc) = p.third_person_camera(&self.world) else {
            return false;
        };
        // The camera's offset from the eye in the eye's unfolded frame.
        let (sy, cy) = p.pose.yaw.sin_cos();
        let (sp, cp) = p.pitch.sin_cos();
        let f = [cy * cp, sy * cp, sp];
        let o = fc.pivot_offset;
        dist([
            eye[0] + o[0] - f[0] * fc.boom,
            eye[1] + o[1] - f[1] * fc.boom,
            eye[2] + o[2] - f[2] * fc.boom,
        ]) >= OWN_BODY_HIDE_DIST
    }

    /// How player `p`'s body appears in view `view` (see the module docs).
    pub(crate) fn body_draw(&self, p: usize, view: usize) -> BodyDraw<'_> {
        let pl = self.player(p);
        let (Some(avatar), Some((clip, anim_time))) = (pl.avatar.as_ref(), self.avatar_clip(p)) else {
            return BodyDraw::Sprite;
        };
        if p != view || self.own_body_visible(view) {
            // Sanitized here too: a value a game wrote into the field since the last step never
            // reaches a frame.
            let av = avatar.sanitized();
            let pose = pl.pose;
            let yaw = if pose.mirror { pose.yaw - av.yaw_offset } else { pose.yaw + av.yaw_offset };
            BodyDraw::Mesh(
                MeshPlacement {
                    mesh_id: &avatar.mesh,
                    pose: Pose { yaw, ..pose },
                    z_offset: pl.phys.z + av.z_offset,
                    absolute_z: true,
                    scale: av.scale,
                    anim_time,
                    casts_shadow: av.casts_shadow,
                    ..Default::default()
                },
                clip,
            )
        } else if self.third_person_active(view) {
            // The third-person camera is at the body.
            BodyDraw::Nothing
        } else {
            // First person, or a game camera close to the eye: today's sprite (seen through
            // portal loops and mirror seams).
            BodyDraw::Sprite
        }
    }

    /// Report avatars with bad values (written back sanitized; once per player and field),
    /// unknown meshes and clip names their mesh lacks (once each) in `setup_warnings`.
    pub(crate) fn check_avatars(&mut self) {
        for i in 0..self.player_count() {
            let Some(av) = self.player(i).avatar.as_ref() else {
                continue;
            };
            let bad = av.problems();
            if !bad.is_empty() {
                let fixed = av.sanitized();
                self.warn_avatar_values(i, &bad);
                self.player_mut(i).avatar = Some(fixed);
            }
            let av = self.player(i).avatar.as_ref().expect("checked above");
            let Some(mesh) = self.assets.mesh(&av.mesh) else {
                let msg =
                    format!("player {i}: avatar mesh '{}' is not in the registry; drawing the body sprite", av.mesh);
                self.warn_avatar(msg);
                continue;
            };
            let mut new = Vec::new();
            for state in AvatarState::ALL {
                let Some(clip) = av.clips.get(state) else { continue };
                let key = (av.mesh.clone(), clip.to_string());
                if mesh.clip_index(clip).is_none() && !self.warned_anim_clips.contains(&key) {
                    let names: Vec<&str> = (0..mesh.clip_count()).filter_map(|c| mesh.clip_name(c)).collect();
                    let msg = format!(
                        "player {i} avatar: mesh '{}' has no animation clip '{clip}' (clips: {names:?}); using the automatic choice for '{}'",
                        av.mesh,
                        state.name()
                    );
                    new.push((key, msg));
                }
            }
            for (key, msg) in new {
                if self.warned_anim_clips.insert(key) {
                    eprintln!("manifold-gameplay: warning: {msg}");
                    self.setup_warnings.push(msg);
                }
            }
        }
    }

    /// Report player `player`'s bad avatar values (`(field, message)` problems), once per player
    /// and field: a value that keeps changing is not reported again.
    fn warn_avatar_values(&mut self, player: usize, bad: &[(&'static str, String)]) {
        if self.first_report(player, "avatar", bad)
            && let Err(err) = join_problems(bad)
        {
            self.warn_avatar(format!("player {player} avatar: {err}; using the corrected values"));
        }
    }

    /// Push `msg` to `setup_warnings` (and stderr) unless it is there already.
    fn warn_avatar(&mut self, msg: String) {
        if !self.setup_warnings.contains(&msg) {
            eprintln!("manifold-gameplay: warning: {msg}");
            self.setup_warnings.push(msg);
        }
    }
}
