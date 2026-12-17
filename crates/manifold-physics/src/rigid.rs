//! Portal-aware 3D dynamic rigid bodies, 4-iteration 3D stacking & cross-portal collisions,
//! force fields (buoyancy, low-G, wind, vortex, jump pads), constraints (ropes, springs, rails, motors),
//! gravity-gun object carrying, shatter debris, swept projectiles, raycast hitboxes, radial explosions, and triggers.

use crate::character::{CharacterEnv, CharacterPhysics, DEFAULT_GRAVITY};
use crate::constraints::{ConstraintId, PhysicsConstraint, solve_constraints};
use crate::fields::{FieldSample, ForceField, sample_fields_at};
use crate::materials::surface_physics;
use manifold_core::consts::{STEP_MAX, mat};
use manifold_core::march::{Surf, march, snap_to_edge};
use manifold_core::motion::{Body as MotionBody, try_move};
use manifold_core::rng::Rng;
use manifold_core::solid::{cell_boxes, edge_blocks};
use manifold_core::topo::{Unfolded, V2, Xf, edge_coords, exit_edge, pass_sight, unfold, xf_of};
use manifold_core::world::{CellId, ConstraintDef, ConstraintKind, ForceFieldDef, Pose, World};
use serde::{Deserialize, Serialize};

pub type BodyId = u32;
pub type ProjectileId = u32;

fn default_buoyancy() -> f32 {
    1.35
}

/// Analytic 3D collision volume for a dynamic or static rigid body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ColliderShape {
    Sphere {
        radius: f32,
    },
    Cylinder {
        radius: f32,
        height: f32,
    },
    /// A box turned with the body's yaw. The player meets a box whose half diagonal plus the
    /// player's radius reaches [`MAX_PLAYER_BODY_REACH`] or more only within
    /// [`MAX_PLAYER_BODY_STEPS`] portal steps of its centre's cell ([`player_body_fully_seen`]):
    /// split longer walls into several boxes. Only actor boxes the engine builds from
    /// `[actors.physics] half_extents` are warned about; a box added with
    /// [`PhysicsWorld::add_body`] is not checked.
    Box {
        half_extents: [f32; 3],
    },
}

impl ColliderShape {
    pub fn radius_xy(self) -> f32 {
        match self {
            Self::Sphere { radius } => radius,
            Self::Cylinder { radius, .. } => radius,
            Self::Box { half_extents } => half_extents[0].max(half_extents[1]),
        }
    }

    pub fn height(self) -> f32 {
        match self {
            Self::Sphere { radius } => radius * 2.0,
            Self::Cylinder { height, .. } => height,
            Self::Box { half_extents } => half_extents[2] * 2.0,
        }
    }
}

/// Contact of a circle (centre `p`, `radius`) with a box footprint (centre `c`, half sizes
/// `half` along and across `yaw`) in one chart: `Some((normal, depth))` when they overlap, with
/// `normal` pointing from the box to the circle (unit) and `depth` the distance to move the
/// circle along it to separate them. A centre inside the box leaves along the face of least
/// penetration. Non-finite input gives `None`; negative half sizes are taken as their absolute
/// value.
pub fn circle_box_contact_xy(
    p: [f32; 2],
    radius: f32,
    c: [f32; 2],
    yaw: f32,
    half: [f32; 2],
) -> Option<([f32; 2], f32)> {
    let inputs = [p[0], p[1], radius, c[0], c[1], yaw, half[0], half[1]];
    if inputs.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let (s, co) = yaw.sin_cos();
    let d = [p[0] - c[0], p[1] - c[1]];
    // Into the box frame (turn by -yaw).
    let local = [d[0] * co + d[1] * s, -d[0] * s + d[1] * co];
    let h = [half[0].abs(), half[1].abs()];
    // Not `f32::clamp`: it panics on bad bounds, and the shape comes from user data.
    let q = [local[0].max(-h[0]).min(h[0]), local[1].max(-h[1]).min(h[1])];
    let off = [local[0] - q[0], local[1] - q[1]];
    let dist = (off[0] * off[0] + off[1] * off[1]).sqrt();
    let (n_local, depth) = if dist <= 1e-6 {
        let gap = [h[0] - local[0].abs(), h[1] - local[1].abs()];
        let i = usize::from(gap[1] < gap[0]);
        let mut n = [0.0f32; 2];
        n[i] = if local[i] < 0.0 { -1.0 } else { 1.0 };
        (n, gap[i] + radius)
    } else {
        ([off[0] / dist, off[1] / dist], radius - dist)
    };
    if depth <= 0.0 {
        return None;
    }
    // Back by +yaw.
    let n = [n_local[0] * co - n_local[1] * s, n_local[0] * s + n_local[1] * co];
    Some((n, depth))
}

/// Most portal steps around the player that the player-vs-body tests look through for a body
/// that reaches far (a body whose reach is [`MAX_PLAYER_BODY_REACH`] or more is seen only within
/// these steps of its centre's cell).
pub const MAX_PLAYER_BODY_STEPS: u32 = 8;

/// Footprint reach (half diagonal of a box, radius of a sphere or cylinder, plus the player's
/// radius) below which the player-vs-body tests see a body in full; from this reach on, a body
/// is looked for only within [`MAX_PLAYER_BODY_STEPS`] portal steps of its centre's cell.
// The uncapped bound `min(2 * ceil(r), floor(r * sqrt 2) + 2)` of `player_body_steps` is at most
// 8 exactly when `r <= 4` or `floor(r * sqrt 2) <= 6`, i.e. when `r < 7 / sqrt 2`; at
// `r = 7 / sqrt 2` it is 9.
pub const MAX_PLAYER_BODY_REACH: f32 = 7.0 / std::f32::consts::SQRT_2;

/// Whether the player-vs-body tests see every part of `shape` that a player of `radius` can
/// touch: its reach is below [`MAX_PLAYER_BODY_REACH`]. False for a NaN or infinite size.
pub fn player_body_fully_seen(shape: &ColliderShape, radius: f32) -> bool {
    player_body_reach(shape, radius) < MAX_PLAYER_BODY_REACH
}

/// How far from a body's centre a player of `radius` can touch it: the half diagonal of a box or
/// the radius of a sphere or cylinder, plus `radius` (a non-finite `radius` counts as 0).
pub(crate) fn player_body_reach(shape: &ColliderShape, radius: f32) -> f32 {
    let radius = if radius.is_finite() { radius.abs() } else { 0.0 };
    let footprint = match *shape {
        ColliderShape::Box { half_extents } => half_extents[0].hypot(half_extents[1]),
        _ => shape.radius_xy(),
    };
    footprint + radius
}

/// Portal steps from the player's cell within which `shape` can touch a player of `radius`: two
/// for every body whose footprint plus `radius` (`reach`, [`player_body_reach`]) reaches at most
/// one cell from its centre (stock crates, actor cylinders up to 0.34 and NPC hitboxes up to 0.82
/// all do); more for longer boxes and larger circles. A point within `reach` of a centre is
/// `|dx| + |dy| <= reach * sqrt(2)` away, which is at most `min(2 * ceil(reach), floor(reach *
/// sqrt(2)) + 2)` cell steps; capped at [`MAX_PLAYER_BODY_STEPS`]. NaN sizes never touch (the
/// contact tests fail) and keep two steps; infinite ones hit the cap.
pub(crate) fn player_body_steps(shape: &ColliderShape, radius: f32) -> u32 {
    let reach = player_body_reach(shape, radius);
    if reach.is_nan() || reach <= 1.0 {
        return 2;
    }
    let steps = (2.0 * reach.ceil()).min((reach * std::f32::consts::SQRT_2).floor() + 2.0);
    steps.min(MAX_PLAYER_BODY_STEPS as f32) as u32
}

/// Cells around `root` where a body can touch a player of `radius`: as many portal steps as the
/// furthest-reaching non-debris body needs ([`player_body_steps`]; two when no body reaches
/// beyond one cell). Each caller skips a body found deeper than its own [`player_body_steps`], so
/// a far-reaching body somewhere does not bring every other body in from far away (in a portal
/// level a cell several steps out can unfold onto the player's own spot while being another
/// place). Beyond two steps the flood stops at the cell count of a flat grid's diamond of that
/// depth.
fn unfold_player_bodies(world: &World, root: CellId, bodies: &[RigidBody], radius: f32) -> Vec<Unfolded> {
    let depth = bodies.iter().filter(|b| !b.is_debris).map(|b| player_body_steps(&b.shape, radius)).max().unwrap_or(2);
    if depth > 2 {
        let d = depth as usize;
        unfold(world, root, depth, 2 * d * (d + 1) + 1, pass_sight)
    } else {
        // 1 + 4 + 12: every distinct cell two portal steps can reach.
        unfold(world, root, 2, 17, pass_sight)
    }
}

/// The unfolded appearance of `body`'s cell around the player, if it is within the steps that
/// body can reach the player from.
fn player_body_cell<'a>(unfolded: &'a [Unfolded], body: &RigidBody, radius: f32) -> Option<&'a Unfolded> {
    unfolded.iter().find(|u| u.cell == body.pose.cell).filter(|u| u.depth <= player_body_steps(&body.shape, radius))
}

/// Portal-aware 3D rigid body (stackable crates, buoyant barrels, bouncing orbs, shatter debris, actor hitboxes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBody {
    pub id: BodyId,
    pub tag: String,
    pub actor_id: Option<String>,
    pub pose: Pose,
    /// Base elevation `z` in `pose.cell`'s vertical coordinate chart (feet / bottom of body).
    pub z: f32,
    pub vel: [f32; 3],
    pub ang_vel_yaw: f32,
    pub shape: ColliderShape,
    /// Mass in kg (`0.0` = static / immovable kinematic collider).
    pub mass: f32,
    /// Coefficient of restitution (`0.0` = dead stop, `0.85` = bouncy ball).
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub gravity_scale: f32,
    pub grounded: bool,
    pub can_be_pushed: bool,
    /// True when the body has settled at rest and is skipped until disturbed.
    #[serde(default)]
    pub sleeping: bool,
    #[serde(default)]
    pub sleep_timer: f32,
    /// Visual impact wobble angles (radians) damped back to 0 over time.
    #[serde(default)]
    pub tilt_pitch: f32,
    #[serde(default)]
    pub tilt_roll: f32,
    /// Archimedes buoyancy ratio (`> 1.0` floats in water, `< 1.0` sinks slowly).
    #[serde(default = "default_buoyancy")]
    pub buoyancy: f32,
    #[serde(default)]
    pub is_debris: bool,
    #[serde(default)]
    pub lifetime: Option<f32>,
    #[serde(default)]
    pub in_water: bool,
    /// When `true` (the default) the player cannot walk through this body
    /// (see [`PhysicsWorld::separate_player_from_bodies`]). Pickups clear it.
    #[serde(default = "default_true")]
    pub blocks_player: bool,
    /// When `true`, NPCs cannot walk through this body
    /// (see [`PhysicsWorld::separate_npc_from_bodies`]). Default `false`: NPCs move against cell
    /// geometry only, as they always did. Set it on walls and barricades NPCs must stop at.
    #[serde(default)]
    pub blocks_npcs: bool,
}

fn default_true() -> bool {
    true
}

/// Default player damage at the centre of a projectile's explosion ([`Projectile::explosion_damage`]).
pub const DEFAULT_EXPLOSION_DAMAGE: f32 = 35.0;

fn default_explosion_damage() -> f32 {
    DEFAULT_EXPLOSION_DAMAGE
}

/// Default damage an explosion deals at its centre to hostile NPCs and destructible actors
/// ([`Projectile::explosion_splash_damage`]); the session used this flat value before the field
/// existed.
pub const DEFAULT_SPLASH_DAMAGE: f32 = 85.0;

fn default_splash_damage() -> f32 {
    DEFAULT_SPLASH_DAMAGE
}

impl RigidBody {
    pub fn dynamic_prop(
        id: BodyId,
        actor_id: Option<String>,
        pose: Pose,
        z: f32,
        shape: ColliderShape,
        mass: f32,
        restitution: f32,
    ) -> Self {
        Self {
            id,
            tag: "prop".into(),
            actor_id,
            pose,
            z,
            vel: [0.0; 3],
            ang_vel_yaw: 0.0,
            shape,
            mass: mass.max(0.05),
            restitution: restitution.clamp(0.0, 0.96),
            friction: 0.65,
            linear_damping: 0.12,
            gravity_scale: 1.0,
            grounded: false,
            can_be_pushed: true,
            sleeping: false,
            sleep_timer: 0.0,
            tilt_pitch: 0.0,
            tilt_roll: 0.0,
            buoyancy: default_buoyancy(),
            is_debris: false,
            lifetime: None,
            in_water: false,
            blocks_player: true,
            blocks_npcs: false,
        }
    }

    pub fn static_hitbox(id: BodyId, actor_id: Option<String>, pose: Pose, z: f32, shape: ColliderShape) -> Self {
        Self {
            id,
            tag: "hitbox".into(),
            actor_id,
            pose,
            z,
            vel: [0.0; 3],
            ang_vel_yaw: 0.0,
            shape,
            mass: 0.0,
            restitution: 0.1,
            friction: 0.8,
            linear_damping: 0.0,
            gravity_scale: 0.0,
            grounded: true,
            can_be_pushed: false,
            sleeping: true,
            sleep_timer: 0.0,
            tilt_pitch: 0.0,
            tilt_roll: 0.0,
            buoyancy: 0.0,
            is_debris: false,
            lifetime: None,
            in_water: false,
            blocks_player: true,
            blocks_npcs: false,
        }
    }

    /// Construct a lightweight bouncing fracture/shatter debris shard with automatic lifetime expiry.
    pub fn debris_shard(id: BodyId, pose: Pose, z: f32, vel: [f32; 3], radius: f32, lifetime: f32) -> Self {
        Self {
            id,
            tag: "debris".into(),
            actor_id: None,
            pose,
            z,
            vel,
            ang_vel_yaw: (vel[0] - vel[1]) * 3.5,
            shape: ColliderShape::Box { half_extents: [radius, radius, radius * 0.65] },
            mass: 0.45,
            restitution: 0.42,
            friction: 0.72,
            linear_damping: 0.18,
            gravity_scale: 1.0,
            grounded: false,
            can_be_pushed: false,
            sleeping: false,
            sleep_timer: 0.0,
            tilt_pitch: 0.25,
            tilt_roll: -0.20,
            buoyancy: 1.1,
            is_debris: true,
            lifetime: Some(lifetime.max(0.5)),
            in_water: false,
            blocks_player: true,
            blocks_npcs: false,
        }
    }

    pub fn inv_mass(&self) -> f32 {
        if !self.mass.is_finite() || self.mass <= 1e-5 { 0.0 } else { 1.0 / self.mass }
    }

    pub fn center_xyz(&self) -> [f32; 3] {
        [self.pose.x, self.pose.y, self.z + self.shape.height() * 0.5]
    }

    pub fn wake(&mut self) {
        if self.inv_mass() > 0.0 {
            self.sleeping = false;
            self.sleep_timer = 0.0;
        }
    }
}

/// Portal-crossing ballistic projectile (laser bolt, plasma grenade, rocket, thrown energy orb).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Projectile {
    pub id: ProjectileId,
    pub owner_id: String,
    pub pose: Pose,
    pub z: f32,
    pub vel: [f32; 3],
    pub radius: f32,
    pub gravity_scale: f32,
    pub damage: f32,
    pub bounces_left: u8,
    pub restitution: f32,
    pub explosion_radius: f32,
    pub explosion_force: f32,
    /// Damage the explosion deals to the player at its centre, scaled by distance falloff
    /// (`35.0` by default, the value the session used before this field existed).
    #[serde(default = "default_explosion_damage")]
    pub explosion_damage: f32,
    /// Damage the explosion deals to hostile NPCs and destructible actors at its centre, scaled
    /// by the same falloff ([`DEFAULT_SPLASH_DAMAGE`] = 85 by default).
    #[serde(default = "default_splash_damage")]
    pub explosion_splash_damage: f32,
    pub lifetime: f32,
    pub color: [f32; 3],
    pub tag: String,
}

/// Spatial sensor zone emitting enter/exit events when the player or physics bodies cross inside.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggerVolume {
    pub id: String,
    pub cell: CellId,
    pub pos: V2,
    pub radius: f32,
    pub once: bool,
    pub player_inside: bool,
    pub fired_count: u32,
    pub event_tag: String,
}

/// Events emitted during [`PhysicsWorld::step`].
#[derive(Clone, Debug, PartialEq)]
pub enum PhysicsEvent {
    BodyImpact {
        body_a: BodyId,
        body_b: Option<BodyId>,
        impact_speed: f32,
        cell: CellId,
        pos: [f32; 3],
    },
    BodyPortalMirrored {
        body_id: BodyId,
        mirrored: bool,
    },
    BodyEnteredWater {
        body_id: BodyId,
        cell: CellId,
        pos: [f32; 3],
    },
    BodyWoke {
        body_id: BodyId,
    },
    JumpPadLaunched {
        field_id: String,
        body_id: Option<BodyId>,
    },
    ConstraintBroken {
        constraint_id: ConstraintId,
        name: String,
    },
    ProjectileBounced {
        projectile_id: ProjectileId,
        cell: CellId,
        pos: [f32; 3],
        normal: [f32; 3],
    },
    ProjectileHitWorld {
        projectile_id: ProjectileId,
        owner_id: String,
        cell: CellId,
        pos: [f32; 3],
        normal: [f32; 3],
        damage: f32,
        explosion_radius: f32,
        explosion_force: f32,
        /// Player damage at the blast centre (scaled by falloff); see [`Projectile::explosion_damage`].
        explosion_damage: f32,
        /// NPC and actor damage at the blast centre; see [`Projectile::explosion_splash_damage`].
        explosion_splash_damage: f32,
    },
    ProjectileHitBody {
        projectile_id: ProjectileId,
        owner_id: String,
        body_id: BodyId,
        actor_id: Option<String>,
        cell: CellId,
        pos: [f32; 3],
        damage: f32,
        explosion_radius: f32,
        explosion_force: f32,
        /// Player damage at the blast centre (scaled by falloff); see [`Projectile::explosion_damage`].
        explosion_damage: f32,
        /// NPC and actor damage at the blast centre; see [`Projectile::explosion_splash_damage`].
        explosion_splash_damage: f32,
    },
    ProjectileHitPlayer {
        projectile_id: ProjectileId,
        owner_id: String,
        damage: f32,
        cell: CellId,
        pos: [f32; 3],
        /// Index of the struck player in the slice given to [`PhysicsWorld::step_players`]
        /// (always 0 from [`PhysicsWorld::step`]).
        player: usize,
    },
    TriggerEntered {
        trigger_id: String,
        event_tag: String,
        cell: CellId,
    },
    TriggerExited {
        trigger_id: String,
        event_tag: String,
        cell: CellId,
    },
}

/// Hit result from [`PhysicsWorld::cast_ray`] against both world geometry and dynamic rigid bodies across portals.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsRayHit {
    pub cell: CellId,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub dist: f32,
    pub surf: Surf,
    pub body_id: Option<BodyId>,
    pub actor_id: Option<String>,
    pub mirrored: bool,
    /// Unit ray direction at the hit, in `cell`'s chart (the ray turns as it crosses portals).
    pub dir: [f32; 3],
}

/// One player's body as [`PhysicsWorld::step_players`] sees it: feet at `z` (absolute in
/// `pose.cell`'s chart), a cylinder of `radius` and `height`, moving at `vel`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerProbe {
    pub pose: Pose,
    pub z: f32,
    pub vel: [f32; 3],
    pub radius: f32,
    pub height: f32,
    /// Whether this player takes part in the step (`false` for a player who is down):
    /// projectiles hit it, it pushes bodies and it counts as inside triggers.
    pub targetable: bool,
}

/// True for the owner id of a player's projectile: `"player"` (player 0) or `"player:<i>"`
/// (local guest `i`). Player projectiles never hit players.
pub fn is_player_owner(owner_id: &str) -> bool {
    owner_id == "player" || owner_id.starts_with("player:")
}

/// Result of a radial portal-aware explosion impulse.
#[derive(Clone, Debug, PartialEq)]
pub struct ExplosionHit {
    pub body_id: Option<BodyId>,
    pub actor_id: Option<String>,
    pub is_player: bool,
    pub distance: f32,
    /// `0.0..=1.0` linear-quadratic blast attenuation factor.
    pub falloff: f32,
    pub impulse: [f32; 3],
}

/// Unified portal-aware 3D physics world owning dynamic rigid bodies, force fields, constraints, projectiles, and triggers.
#[derive(Clone, Debug, Default)]
pub struct PhysicsWorld {
    pub gravity: f32,
    pub bodies: Vec<RigidBody>,
    pub fields: Vec<ForceField>,
    pub constraints: Vec<PhysicsConstraint>,
    pub projectiles: Vec<Projectile>,
    pub triggers: Vec<TriggerVolume>,
    pub carried_body: Option<BodyId>,
    next_body_id: BodyId,
    next_proj_id: ProjectileId,
    next_constraint_id: ConstraintId,
}

impl PhysicsWorld {
    pub fn new() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            bodies: Vec::new(),
            fields: Vec::new(),
            constraints: Vec::new(),
            projectiles: Vec::new(),
            triggers: Vec::new(),
            carried_body: None,
            next_body_id: 1,
            next_proj_id: 1,
            next_constraint_id: 1,
        }
    }

    pub fn add_body(&mut self, mut body: RigidBody) -> BodyId {
        let id = self.next_body_id;
        self.next_body_id += 1;
        body.id = id;
        self.bodies.push(body);
        id
    }

    pub fn remove_body(&mut self, id: BodyId) {
        if self.carried_body == Some(id) {
            self.carried_body = None;
        }
        // Wake anything resting on or against the removed body so it does not hang in the air.
        if let Some(gone) = self.body(id).cloned() {
            let reach = gone.shape.radius_xy() + 0.05;
            for b in &mut self.bodies {
                if b.id == id || b.pose.cell != gone.pose.cell || !b.sleeping {
                    continue;
                }
                let dx = b.pose.x - gone.pose.x;
                let dy = b.pose.y - gone.pose.y;
                let r = reach + b.shape.radius_xy();
                if dx * dx + dy * dy <= r * r && b.z >= gone.z {
                    b.wake();
                    b.grounded = false;
                }
            }
        }
        self.bodies.retain(|b| b.id != id);
        self.constraints.retain(|c| c.body_a != id && c.body_b != Some(id));
    }

    pub fn remove_body_by_actor(&mut self, actor_id: &str) {
        let removed_ids: Vec<BodyId> =
            self.bodies.iter().filter(|b| b.actor_id.as_deref() == Some(actor_id)).map(|b| b.id).collect();
        for id in removed_ids {
            self.remove_body(id);
        }
    }

    pub fn body(&self, id: BodyId) -> Option<&RigidBody> {
        self.bodies.iter().find(|b| b.id == id)
    }

    pub fn body_mut(&mut self, id: BodyId) -> Option<&mut RigidBody> {
        self.bodies.iter_mut().find(|b| b.id == id)
    }

    pub fn body_by_actor(&self, actor_id: &str) -> Option<&RigidBody> {
        self.bodies.iter().find(|b| b.actor_id.as_deref() == Some(actor_id))
    }

    pub fn body_by_actor_mut(&mut self, actor_id: &str) -> Option<&mut RigidBody> {
        self.bodies.iter_mut().find(|b| b.actor_id.as_deref() == Some(actor_id))
    }

    pub fn add_field(&mut self, field: ForceField) {
        self.fields.push(field);
    }

    pub fn add_field_def(&mut self, def: &ForceFieldDef) {
        self.fields.push(ForceField::from_def(def));
    }

    pub fn add_constraint(&mut self, mut c: PhysicsConstraint) -> ConstraintId {
        let id = self.next_constraint_id;
        self.next_constraint_id += 1;
        c.id = id;
        self.constraints.push(c);
        id
    }

    /// Resolve actor IDs from a declarative [`ConstraintDef`] and register a live physics constraint.
    ///
    /// Fails (registering nothing) when `actor_a` or a named `actor_b` has no body, or when no
    /// body the constraint would move is dynamic (`mass > 0`). Negative stiffness, damping and
    /// rest length are clamped to zero.
    pub fn add_constraint_from_def(&mut self, def: &ConstraintDef) -> Result<ConstraintId, String> {
        let a = self
            .body_by_actor(&def.actor_a)
            .ok_or_else(|| format!("constraint '{}': actor_a '{}' has no body", def.id, def.actor_a))?;
        let (body_a, a_dynamic) = (a.id, a.inv_mass() > 0.0);
        let (body_b, b_dynamic) = match def.actor_b.as_deref() {
            Some(aid) => {
                let b = self
                    .body_by_actor(aid)
                    .ok_or_else(|| format!("constraint '{}': actor_b '{aid}' has no body", def.id))?;
                (Some(b.id), b.inv_mass() > 0.0)
            }
            None => (None, false),
        };
        let moves_only_a = matches!(def.kind, ConstraintKind::SliderRail | ConstraintKind::MotorSpinner);
        if !a_dynamic && (moves_only_a || !b_dynamic) {
            return Err(format!(
                "constraint '{}': actor '{}' is static (mass 0), so the {:?} would never move it",
                def.id, def.actor_a, def.kind
            ));
        }
        let c = PhysicsConstraint {
            id: 0,
            name: def.id.clone(),
            kind: def.kind,
            body_a,
            body_b,
            anchor_cell: def.anchor_cell,
            anchor_pos: def.anchor_pos,
            rest_length: def.rest_length.max(0.0),
            stiffness: def.stiffness.max(0.0),
            damping: def.damping.max(0.0),
            break_force: def.break_force,
            axis: def.axis,
            broken: false,
            last_tension: 0.0,
        };
        Ok(self.add_constraint(c))
    }

    pub fn spawn_projectile(&mut self, mut proj: Projectile) -> ProjectileId {
        let id = self.next_proj_id;
        self.next_proj_id += 1;
        proj.id = id;
        self.projectiles.push(proj);
        id
    }

    pub fn add_trigger(&mut self, trigger: TriggerVolume) {
        self.triggers.push(trigger);
    }

    /// Spawn a deterministic radial burst of bouncing fracture/shatter debris shards!
    pub fn spawn_shatter_debris(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        count: usize,
        spread_speed: f32,
        seed: u64,
    ) -> Vec<BodyId> {
        let mut rng = Rng::new(seed ^ 0x51A7_7E2D);
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count.min(24) {
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let spd = rng.range_f32(0.35, 1.0) * spread_speed.max(0.5);
            let vz = rng.range_f32(0.8, 2.2) * (spread_speed * 0.45).max(0.6);
            let ox = rng.range_f32(-0.08, 0.08);
            let oy = rng.range_f32(-0.08, 0.08);
            let r = rng.range_f32(0.03, 0.065);
            let life = rng.range_f32(2.6, 5.2);
            let shard = RigidBody::debris_shard(
                0,
                Pose::new(cell, (pos[0] + ox).clamp(0.05, 0.95), (pos[1] + oy).clamp(0.05, 0.95), ang),
                (pos[2] + rng.range_f32(0.02, 0.16)).max(0.02),
                [ang.cos() * spd, ang.sin() * spd, vz],
                r,
                life,
            );
            ids.push(self.add_body(shard));
        }
        ids
    }

    /// Pick up a dynamic rigid body with the portal-aware gravity-grabber.
    pub fn grab_body(&mut self, body_id: BodyId) -> bool {
        if let Some(b) = self.body_mut(body_id)
            && b.inv_mass() > 0.0
            && b.can_be_pushed
        {
            b.wake();
            b.grounded = false;
            self.carried_body = Some(body_id);
            return true;
        }
        false
    }

    /// Drop or throw the currently carried rigid body.
    pub fn release_carried_body(&mut self, throw_vel: Option<[f32; 3]>) -> Option<BodyId> {
        let bid = self.carried_body.take()?;
        if let Some(b) = self.body_mut(bid) {
            b.wake();
            if let Some(tv) = throw_vel {
                b.vel = tv;
            }
        }
        Some(bid)
    }

    /// PD spring-damper controller floating the carried object in front of the player across portals!
    pub fn step_carry_grab(
        &mut self,
        world: &World,
        player_pose: Pose,
        player_z: f32,
        look_pitch: f32,
        hold_dist: f32,
        dt: f32,
    ) {
        let Some(bid) = self.carried_body else {
            return;
        };
        if (player_pose.cell as usize) >= world.len() || dt <= 1e-6 {
            return;
        }
        let Some(idx) = self.bodies.iter().position(|b| b.id == bid) else {
            self.carried_body = None;
            return;
        };
        // Compute target hold point in player's root chart
        let fwd_xy = [
            player_pose.yaw.cos() * look_pitch.cos(),
            player_pose.yaw.sin() * look_pitch.cos(),
        ];
        let target_root = [
            player_pose.x + fwd_xy[0] * hold_dist,
            player_pose.y + fwd_xy[1] * hold_dist,
            player_z + 0.55 + look_pitch.sin() * hold_dist * 0.75,
        ];

        let unfolded = unfold(world, player_pose.cell, 2, 24, pass_sight);
        let body_cell = self.bodies[idx].pose.cell;
        let Some(u) = unfolded.iter().find(|u| u.cell == body_cell) else {
            // Lost portal sightline: gently release
            self.carried_body = None;
            return;
        };
        let from_root = u.to_root.inverse();
        let target_local_xy = from_root.point([target_root[0], target_root[1]]);
        let target_local_z = target_root[2] - u.to_root.dz;

        let b = &mut self.bodies[idx];
        let bc = b.center_xyz();
        let err = [target_local_xy[0] - bc[0], target_local_xy[1] - bc[1], target_local_z - bc[2]];
        // Critically damped PD spring pulling the body smoothly to the hold point
        let kp = 22.0;
        let kd = 7.5;
        b.vel[0] += (err[0] * kp - b.vel[0] * kd) * dt;
        b.vel[1] += (err[1] * kp - b.vel[1] * kd) * dt;
        b.vel[2] += (err[2] * kp - b.vel[2] * kd + self.gravity * b.gravity_scale) * dt;
        b.grounded = false;
        b.wake();
    }

    /// Compute highest walkable top surface `z` from dynamic rigid bodies beneath the player (for standing on crates!).
    ///
    /// A body counts when its top is within `step_up` above `player_z` (and at most 0.18 below)
    /// and the player's centre, widened to `0.65 * player_radius`, overlaps the body's footprint:
    /// a box's turned rectangle ([`circle_box_contact_xy`]), a sphere's or cylinder's circle.
    /// Bodies within two portal steps of the player's cell are looked at, and further when a
    /// box body's footprint reaches that far (up to eight steps).
    pub fn player_support_z(
        &self,
        world: &World,
        player_pose: Pose,
        player_z: f32,
        player_radius: f32,
        step_up: f32,
    ) -> Option<f32> {
        if (player_pose.cell as usize) >= world.len() || self.bodies.is_empty() {
            return None;
        }
        let unfolded = unfold_player_bodies(world, player_pose.cell, &self.bodies, player_radius);
        let mut best: Option<f32> = None;
        for b in &self.bodies {
            if b.is_debris || Some(b.id) == self.carried_body {
                continue;
            }
            let Some(u) = player_body_cell(&unfolded, b, player_radius) else {
                continue;
            };
            let b_xy = u.to_root.point([b.pose.x, b.pose.y]);
            let b_top = b.z + b.shape.height() + u.to_root.dz;
            let within = match b.shape {
                // A box carries the player over its turned footprint only.
                ColliderShape::Box { half_extents } => circle_box_contact_xy(
                    [player_pose.x, player_pose.y],
                    player_radius * 0.65,
                    b_xy,
                    u.to_root.yaw(b.pose.yaw),
                    [half_extents[0], half_extents[1]],
                )
                .is_some(),
                _ => {
                    let dx = player_pose.x - b_xy[0];
                    let dy = player_pose.y - b_xy[1];
                    let reach = b.shape.radius_xy() + player_radius * 0.65;
                    dx * dx + dy * dy <= reach * reach
                }
            };
            if within && b_top <= player_z + step_up && b_top >= player_z - 0.18 {
                best = Some(best.map_or(b_top, |v| v.max(b_top)));
            }
        }
        best
    }

    /// Push the player's cylinder out of every rigid body it still overlaps (static hitboxes such as
    /// NPCs and turrets, and crates that could not be pushed any further), sliding along walls and
    /// through portals with [`try_move`]. The player's velocity into each body is removed.
    /// A box blocks its footprint turned with the body ([`circle_box_contact_xy`]); spheres and
    /// cylinders block a circle. Bodies within two portal steps of the player's cell are looked at,
    /// and further when a box body's footprint reaches that far (up to eight steps).
    ///
    /// Bodies the player stands on or can step onto (top within `STEP_MAX`), debris, the carried
    /// body and bodies with `blocks_player == false` are ignored. Returns the corrected pose; when
    /// the push crosses a portal, `phys` (velocity, `z`, wall normal) is carried into the new chart.
    pub fn separate_player_from_bodies(
        &self,
        world: &World,
        pose: Pose,
        phys: &mut CharacterPhysics,
        radius: f32,
        height: f32,
    ) -> Pose {
        if (pose.cell as usize) >= world.len() || self.bodies.is_empty() {
            return pose;
        }
        let unfolded = unfold_player_bodies(world, pose.cell, &self.bodies, radius);
        let mut push = [0.0f32; 2];
        for b in &self.bodies {
            if b.is_debris || !b.blocks_player || Some(b.id) == self.carried_body {
                continue;
            }
            let Some(u) = player_body_cell(&unfolded, b, radius) else {
                continue;
            };
            let bh = b.shape.height();
            let b_xy = u.to_root.point([b.pose.x, b.pose.y]);
            let b_z = b.z + u.to_root.dz;
            let top = b_z + bh;
            // Standing on it, landing on it, stepping over it, or passing underneath it.
            if bh <= STEP_MAX || phys.z >= top - 0.14 || phys.z + height <= b_z {
                continue;
            }
            let (n, pen) = if let ColliderShape::Box { half_extents } = b.shape {
                // A box blocks its turned footprint, not a disc of its larger half size.
                let Some(contact) = circle_box_contact_xy(
                    [pose.x, pose.y],
                    radius,
                    b_xy,
                    u.to_root.yaw(b.pose.yaw),
                    [half_extents[0], half_extents[1]],
                ) else {
                    continue;
                };
                contact
            } else {
                let dx = pose.x - b_xy[0];
                let dy = pose.y - b_xy[1];
                let min_d = radius + b.shape.radius_xy();
                let d2 = dx * dx + dy * dy;
                if d2 >= min_d * min_d {
                    continue;
                }
                let dist = d2.sqrt();
                let n = if dist > 1e-4 { [dx / dist, dy / dist] } else { [-pose.yaw.cos(), -pose.yaw.sin()] };
                (n, min_d - dist)
            };
            push[0] += n[0] * pen;
            push[1] += n[1] * pen;
            let vn = phys.vel[0] * n[0] + phys.vel[1] * n[1];
            if vn < 0.0 {
                phys.vel[0] -= n[0] * vn;
                phys.vel[1] -= n[1] * vn;
            }
        }
        if push[0].abs() < 1e-6 && push[1].abs() < 1e-6 {
            return pose;
        }
        let mv = try_move(world, pose.cell, [pose.x, pose.y], push, MotionBody { radius, height });
        let mut out = pose;
        out.cell = mv.cell;
        out.x = mv.p[0];
        out.y = mv.p[1];
        if mv.cell != pose.cell || mv.xf != Xf::IDENTITY {
            out.yaw = mv.xf.yaw(pose.yaw);
            out.mirror ^= mv.xf.mirror;
            let v = mv.xf.dir([phys.vel[0], phys.vel[1]]);
            phys.vel[0] = v[0];
            phys.vel[1] = v[1];
            phys.z += mv.xf.dz;
            if let Some(wn) = phys.wall_normal {
                phys.wall_normal = Some(mv.xf.dir(wn));
            }
        }
        out
    }

    /// Sample all active force fields and dynamic crate floors for the player controller.
    pub fn sample_player_environment(
        &mut self,
        world: &World,
        player_pose: Pose,
        player_z: f32,
        player_radius: f32,
        player_height: f32,
        dt: f32,
    ) -> (CharacterEnv, Option<String>) {
        for f in &mut self.fields {
            if f.player_cooldown > 0.0 {
                f.player_cooldown = (f.player_cooldown - dt).max(0.0);
            }
        }
        let sample = sample_fields_at(
            world,
            &self.fields,
            player_pose.cell,
            [player_pose.x, player_pose.y, player_z],
            player_height,
            true,
        );
        let mut fired_pad_id = None;
        let jump_pad_launch = if let Some((fid, launch)) = sample.jump_pad_launch {
            if let Some(f) = self.fields.iter_mut().find(|f| f.id == fid) {
                f.player_cooldown = 0.28;
            }
            fired_pad_id = Some(fid);
            Some(launch)
        } else {
            None
        };
        let dynamic_floor_z = self.player_support_z(world, player_pose, player_z, player_radius, 0.24);
        (
            CharacterEnv {
                gravity_scale: sample.gravity_scale,
                field_accel: sample.accel,
                water_submersion: sample.water_submersion,
                jump_pad_launch,
                dynamic_floor_z,
            },
            fired_pad_id,
        )
    }

    /// Apply an instantaneous impulse to a rigid body (if dynamic), waking it immediately.
    pub fn apply_impulse(&mut self, id: BodyId, impulse: [f32; 3]) {
        if let Some(b) = self.body_mut(id) {
            let im = b.inv_mass();
            if im > 0.0 {
                b.wake();
                b.vel[0] += impulse[0] * im;
                b.vel[1] += impulse[1] * im;
                b.vel[2] += impulse[2] * im;
                b.tilt_pitch = (b.tilt_pitch + impulse[0] * im * 0.08).clamp(-0.35, 0.35);
                b.tilt_roll = (b.tilt_roll + impulse[1] * im * 0.08).clamp(-0.35, 0.35);
                if impulse[2] > 0.05 {
                    b.grounded = false;
                }
            }
        }
    }

    /// Unfold a radial explosion across Euclidean doorways & Non-Euclidean portals, pushing all bodies & player!
    #[allow(clippy::too_many_arguments, reason = "established public positional API that games call")]
    pub fn apply_radial_impulse(
        &mut self,
        world: &World,
        center_cell: CellId,
        center_pos: [f32; 3],
        radius: f32,
        force: f32,
        player_pose: Option<Pose>,
        player_z: f32,
    ) -> Vec<ExplosionHit> {
        let mut hits = Vec::new();
        if radius <= 0.01 || (center_cell as usize) >= world.len() {
            return hits;
        }
        let max_steps = (radius.ceil() as u32 + 2).min(8);
        let unfolded = unfold(world, center_cell, max_steps, 128, pass_sight);

        for body in &mut self.bodies {
            let Some(u) = unfolded.iter().find(|u| u.cell == body.pose.cell) else {
                continue;
            };
            let bc = body.center_xyz();
            let rp = u.to_root.point([bc[0], bc[1]]);
            let rz = bc[2] + u.to_root.dz;
            let dx = rp[0] - center_pos[0];
            let dy = rp[1] - center_pos[1];
            let dz = rz - center_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist >= radius {
                continue;
            }
            let falloff = (1.0 - dist / radius).powf(1.35);
            let inv_d = if dist > 1e-4 { 1.0 / dist } else { 0.0 };
            let dir_root =
                if dist > 1e-4 { [dx * inv_d, dy * inv_d, (dz * inv_d + 0.45).min(1.0)] } else { [0.0, 0.0, 1.0] };
            let from_root = u.to_root.inverse();
            let local_xy = from_root.dir([dir_root[0], dir_root[1]]);
            let imp = [
                local_xy[0] * force * falloff,
                local_xy[1] * force * falloff,
                dir_root[2] * force * falloff,
            ];
            let im = body.inv_mass();
            if im > 0.0 {
                body.wake();
                body.vel[0] += imp[0] * im;
                body.vel[1] += imp[1] * im;
                body.vel[2] += imp[2] * im;
                body.ang_vel_yaw += (local_xy[0] - local_xy[1]) * falloff * 3.2;
                body.tilt_pitch = (local_xy[0] * 0.25 * falloff).clamp(-0.35, 0.35);
                body.tilt_roll = (local_xy[1] * 0.25 * falloff).clamp(-0.35, 0.35);
                body.grounded = false;
            }
            hits.push(ExplosionHit {
                body_id: Some(body.id),
                actor_id: body.actor_id.clone(),
                is_player: false,
                distance: dist,
                falloff,
                impulse: imp,
            });
        }

        if let Some(pp) = player_pose
            && let Some(hit) = player_blast_hit(&unfolded, center_pos, radius, force, pp, player_z)
        {
            hits.push(hit);
        }
        hits
    }

    /// The hit a radial explosion (as in [`PhysicsWorld::apply_radial_impulse`]) deals a player
    /// standing at `pose` with feet at `z`, without touching any body. Used for every player
    /// after the first in local multiplayer.
    #[allow(clippy::too_many_arguments)]
    pub fn player_explosion_hit(
        &self,
        world: &World,
        center_cell: CellId,
        center_pos: [f32; 3],
        radius: f32,
        force: f32,
        pose: Pose,
        z: f32,
    ) -> Option<ExplosionHit> {
        if radius <= 0.01 || (center_cell as usize) >= world.len() {
            return None;
        }
        let max_steps = (radius.ceil() as u32 + 2).min(8);
        let unfolded = unfold(world, center_cell, max_steps, 128, pass_sight);
        player_blast_hit(&unfolded, center_pos, radius, force, pose, z)
    }

    /// Cast a 3D ray through portals against both world geometry (`march`) AND all rigid body hitboxes!
    pub fn cast_ray(
        &self,
        world: &World,
        start_cell: CellId,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        ignore_actor: Option<&str>,
    ) -> Option<PhysicsRayHit> {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len < 1e-8 || (start_cell as usize) >= world.len() {
            return None;
        }
        let d = [dir[0] / len, dir[1] / len, dir[2] / len];

        let world_hit = march(world, start_cell, origin, d, max_dist, 64);
        let mut best = if world_hit.surf != Surf::Miss {
            Some(PhysicsRayHit {
                cell: world_hit.cell,
                pos: world_hit.pos,
                normal: world_hit.n,
                dist: world_hit.t,
                surf: world_hit.surf,
                body_id: None,
                actor_id: None,
                mirrored: world_hit.mirrored,
                dir: world_hit.dir,
            })
        } else {
            None
        };
        let mut best_t = best.as_ref().map(|h| h.dist).unwrap_or(max_dist);

        let mut cell = start_cell;
        let mut o = origin;
        let mut rd = d;
        let mut t_total = 0.0f32;
        let mut mirrored = false;

        for _ in 0..64 {
            if t_total >= best_t || (cell as usize) >= world.len() {
                break;
            }
            let tx = if rd[0] > 1e-9 {
                (1.0 - o[0]) / rd[0]
            } else if rd[0] < -1e-9 {
                -o[0] / rd[0]
            } else {
                1e9
            };
            let ty = if rd[1] > 1e-9 {
                (1.0 - o[1]) / rd[1]
            } else if rd[1] < -1e-9 {
                -o[1] / rd[1]
            } else {
                1e9
            };
            let (t_exit, exit_e) = if tx < ty {
                (tx.max(0.0), if rd[0] > 0.0 { 0u8 } else { 2u8 })
            } else {
                (ty.max(0.0), if rd[1] > 0.0 { 1u8 } else { 3u8 })
            };
            let seg_limit = t_exit.min(best_t - t_total);

            for b in &self.bodies {
                if b.pose.cell != cell || b.is_debris {
                    continue;
                }
                if let Some(ign) = ignore_actor
                    && b.actor_id.as_deref() == Some(ign)
                {
                    continue;
                }
                if let Some((ht, hn)) = ray_body_intersect(o, rd, b, seg_limit) {
                    let abs_t = t_total + ht;
                    if abs_t < best_t {
                        best_t = abs_t;
                        best = Some(PhysicsRayHit {
                            cell,
                            pos: [o[0] + rd[0] * ht, o[1] + rd[1] * ht, o[2] + rd[2] * ht],
                            normal: hn,
                            dist: abs_t,
                            surf: Surf::Prop,
                            body_id: Some(b.id),
                            actor_id: b.actor_id.clone(),
                            mirrored,
                            dir: rd,
                        });
                    }
                }
            }

            if t_total + t_exit >= best_t {
                break;
            }
            let edge = &world.cell(cell).edges[exit_e as usize];
            if !edge.linked() || !edge.kind.see_through() {
                break;
            }
            let p_edge = [o[0] + rd[0] * t_exit, o[1] + rd[1] * t_exit];
            let x = xf_of(exit_e, edge);
            let nxy = snap_to_edge(x.point(p_edge), edge.to_edge);
            let ndxy = x.dir([rd[0], rd[1]]);
            o = [nxy[0], nxy[1], o[2] + rd[2] * t_exit + edge.dz];
            rd = [ndxy[0], ndxy[1], rd[2]];
            t_total += t_exit;
            mirrored ^= edge.flip;
            cell = edge.to;
        }

        best
    }

    /// Advance all dynamic rigid bodies, force fields, 3D stacking & cross-portal collisions,
    /// constraints, swept projectiles, debris expiry, and trigger volumes by `dt`.
    #[allow(clippy::too_many_arguments, reason = "established public positional API that games call")]
    pub fn step(
        &mut self,
        world: &World,
        player_pose: Pose,
        player_z: f32,
        player_vel: [f32; 3],
        player_radius: f32,
        player_height: f32,
        dt: f32,
    ) -> Vec<PhysicsEvent> {
        let player = PlayerProbe {
            pose: player_pose,
            z: player_z,
            vel: player_vel,
            radius: player_radius,
            height: player_height,
            targetable: true,
        };
        self.step_players(world, &[player], dt)
    }

    /// [`PhysicsWorld::step`] for any number of players (local multiplayer): every player pushes
    /// bodies (in slice order), projectiles hit the first player along their path
    /// ([`PhysicsEvent::ProjectileHitPlayer::player`] is the index in `players`; projectiles of
    /// players never hit players), and a trigger counts as entered while any player is inside.
    /// A player whose [`PlayerProbe::targetable`] is `false` (down) does none of these.
    pub fn step_players(&mut self, world: &World, players: &[PlayerProbe], dt: f32) -> Vec<PhysicsEvent> {
        let mut events = Vec::new();
        if world.is_empty() || !dt.is_finite() || dt <= 1e-6 {
            return events;
        }
        let dt = dt.clamp(0.0, 0.1);

        // 0. Expire timed shatter debris shards
        let mut expired = Vec::new();
        for b in &mut self.bodies {
            if let Some(ref mut life) = b.lifetime {
                *life -= dt;
                if *life <= 0.0 {
                    expired.push(b.id);
                }
            }
        }
        // `remove_body` also drops constraints, the carry grip, and wakes bodies stacked on top.
        for id in expired {
            self.remove_body(id);
        }

        // 1. Integrate every dynamic rigid body with force fields, buoyancy, surface physics & CCD sub-stepping
        let gravity = self.gravity;
        let fields_snapshot = &self.fields;
        for body in &mut self.bodies {
            if body.inv_mass() == 0.0 || (body.pose.cell as usize) >= world.len() {
                continue;
            }
            let sample = sample_fields_at(
                world,
                fields_snapshot,
                body.pose.cell,
                [body.pose.x, body.pose.y, body.z],
                body.shape.height(),
                false,
            );
            let field_active = sample.water_submersion > 0.05
                || sample.jump_pad_launch.is_some()
                || sample.in_gravity_zone
                || (sample.accel[0].abs() + sample.accel[1].abs() + sample.accel[2].abs()) > 0.05;
            if body.sleeping && !field_active {
                // Keep visual wobble smoothly decaying while sleeping
                body.tilt_pitch *= (1.0 - 8.0 * dt).clamp(0.0, 1.0);
                body.tilt_roll *= (1.0 - 8.0 * dt).clamp(0.0, 1.0);
                continue;
            }
            if body.sleeping && field_active {
                body.wake();
                events.push(PhysicsEvent::BodyWoke { body_id: body.id });
            }
            step_rigid_body(world, body, gravity, &sample, dt, &mut events);
        }

        // 2. Player pushing dynamic rigid bodies (portal-unfolded around each player!)
        for p in players {
            let (player_pose, player_z, player_vel) = (p.pose, p.z, p.vel);
            let (player_radius, player_height) = (p.radius, p.height);
            if !p.targetable || (player_pose.cell as usize) >= world.len() {
                continue;
            }
            let unfolded = unfold_player_bodies(world, player_pose.cell, &self.bodies, player_radius);
            for body in &mut self.bodies {
                if !body.can_be_pushed || body.inv_mass() == 0.0 || Some(body.id) == self.carried_body {
                    continue;
                }
                let Some(u) = player_body_cell(&unfolded, body, player_radius) else {
                    continue;
                };
                let b_root_xy = u.to_root.point([body.pose.x, body.pose.y]);
                let b_root_z = body.z + u.to_root.dz;
                let bh = body.shape.height();
                // Don't horizontally push a crate the player is cleanly standing on top of!
                if player_z >= b_root_z + bh - 0.14 || player_z + player_height < b_root_z {
                    continue;
                }
                // Direction from the player to the body and how far they overlap.
                let contact = if let ColliderShape::Box { half_extents } = body.shape {
                    circle_box_contact_xy(
                        [player_pose.x, player_pose.y],
                        player_radius,
                        b_root_xy,
                        u.to_root.yaw(body.pose.yaw),
                        [half_extents[0], half_extents[1]],
                    )
                    .map(|(n, depth)| (-n[0], -n[1], depth))
                } else {
                    let dx = b_root_xy[0] - player_pose.x;
                    let dy = b_root_xy[1] - player_pose.y;
                    let min_d = player_radius + body.shape.radius_xy();
                    let d2 = dx * dx + dy * dy;
                    (d2 < min_d * min_d).then(|| {
                        let dist = d2.sqrt().max(1e-4);
                        (dx / dist, dy / dist, min_d - dist)
                    })
                };
                if let Some((nx, ny, pen)) = contact {
                    let from_root = u.to_root.inverse();
                    let ldir = from_root.dir([nx, ny]);
                    if body.sleeping {
                        body.wake();
                        events.push(PhysicsEvent::BodyWoke { body_id: body.id });
                    }
                    body.pose.x += ldir[0] * pen * 0.75;
                    body.pose.y += ldir[1] * pen * 0.75;
                    let p_speed = (player_vel[0] * nx + player_vel[1] * ny).max(0.8);
                    body.vel[0] += ldir[0] * p_speed * 0.65;
                    body.vel[1] += ldir[1] * p_speed * 0.65;
                    body.tilt_pitch = (ldir[0] * 0.14).clamp(-0.3, 0.3);
                    body.tilt_roll = (ldir[1] * 0.14).clamp(-0.3, 0.3);
                    resolve_body_portal_crossings(world, body, &mut events);
                }
            }
        }

        // 3. 4-iteration 3D Stacking & Cross-Portal Body-vs-Body Solver
        let n = self.bodies.len();
        for iter in 0..4 {
            for i in 0..n {
                for j in (i + 1)..n {
                    let (left, right) = self.bodies.split_at_mut(j);
                    let a = &mut left[i];
                    let b = &mut right[0];
                    if a.is_debris && b.is_debris {
                        continue;
                    }
                    let inv_sum = a.inv_mass() + b.inv_mass();
                    // Static hitboxes are always flagged asleep but can be moved by gameplay
                    // (NPCs, stalkers), so a pair with one of them is never skipped as "both asleep".
                    let a_kinematic = a.inv_mass() == 0.0;
                    let b_kinematic = b.inv_mass() == 0.0;
                    if inv_sum <= 0.0 || (a.sleeping && b.sleeping && !a_kinematic && !b_kinematic) {
                        continue;
                    }
                    if (a.pose.cell as usize) >= world.len() || (b.pose.cell as usize) >= world.len() {
                        continue;
                    }

                    // Determine transform `b_to_a` (Identity if same cell, or 1-hop open portal transform!)
                    let b_to_a: Xf = if a.pose.cell == b.pose.cell {
                        Xf::IDENTITY
                    } else if let Some(xf) = direct_portal_xf(world, b.pose.cell, a.pose.cell) {
                        xf
                    } else {
                        continue;
                    };

                    let b_in_a_xy = b_to_a.point([b.pose.x, b.pose.y]);
                    let b_in_a_z = b.z + b_to_a.dz;
                    let ha = a.shape.height();
                    let hb = b.shape.height();

                    // Vertical overlap test
                    let z_overlap = (a.z + ha).min(b_in_a_z + hb) - a.z.max(b_in_a_z);
                    if z_overlap <= 0.0 {
                        continue;
                    }

                    // Horizontal circle/box overlap test
                    let dx = b_in_a_xy[0] - a.pose.x;
                    let dy = b_in_a_xy[1] - a.pose.y;
                    let min_d = a.shape.radius_xy() + b.shape.radius_xy();
                    let d2 = dx * dx + dy * dy;
                    if d2 >= min_d * min_d {
                        continue;
                    }

                    let dist = d2.sqrt().max(1e-4);
                    let xy_pen = min_d - dist;
                    let ima = a.inv_mass();
                    let imb = b.inv_mass();
                    // A kinematic hitbox pushing sideways into a sleeping body wakes it.
                    let side_contact = z_overlap >= xy_pen * 0.85 + 0.06;
                    if (a_kinematic || b_kinematic) && side_contact && xy_pen > 0.005 {
                        for body in [&mut *a, &mut *b] {
                            if body.sleeping && body.inv_mass() > 0.0 {
                                body.wake();
                                events.push(PhysicsEvent::BodyWoke { body_id: body.id });
                            }
                        }
                    }
                    let share_a = ima / inv_sum;
                    let share_b = imb / inv_sum;

                    // Decide whether this is a vertical stacking contact or a side collision!
                    if z_overlap < xy_pen * 0.85 + 0.06 {
                        // Vertical 3D Stacking Contact (B rests on A, or A rests on B!)
                        let b_above = (b_in_a_z + hb * 0.5) >= (a.z + ha * 0.5);
                        let nz = if b_above { 1.0 } else { -1.0 };
                        // When the lower body is grounded on the floor/stack, the floor provides infinite upward support!
                        let eff_ima = if b_above && a.grounded && a.vel[2] <= 0.02 { 0.0 } else { ima };
                        let eff_imb = if !b_above && b.grounded && b.vel[2] <= 0.02 { 0.0 } else { imb };
                        let eff_inv_sum = eff_ima + eff_imb;
                        if eff_inv_sum > 1e-6 {
                            let z_share_a = eff_ima / eff_inv_sum;
                            let z_share_b = eff_imb / eff_inv_sum;
                            let bias = z_overlap;
                            a.z -= nz * bias * z_share_a;
                            b.z += nz * bias * z_share_b;

                            let rvz = b.vel[2] - a.vel[2];
                            let vn = rvz * nz;
                            if vn < 0.0 {
                                // Low restitution for stable stacking when impact speed is modest
                                let e = if -vn < 0.65 { 0.0 } else { a.restitution.min(b.restitution) * 0.55 };
                                let j_imp = -(1.0 + e) * vn / eff_inv_sum;
                                a.vel[2] -= nz * j_imp * eff_ima;
                                b.vel[2] += nz * j_imp * eff_imb;

                                if iter == 0 && -vn > 0.75 {
                                    if a.sleeping {
                                        a.wake();
                                        events.push(PhysicsEvent::BodyWoke { body_id: a.id });
                                    }
                                    if b.sleeping {
                                        b.wake();
                                        events.push(PhysicsEvent::BodyWoke { body_id: b.id });
                                    }
                                    events.push(PhysicsEvent::BodyImpact {
                                        body_a: a.id,
                                        body_b: Some(b.id),
                                        impact_speed: -vn,
                                        cell: a.pose.cell,
                                        pos: [a.pose.x, a.pose.y, if b_above { a.z + ha } else { a.z }],
                                    });
                                }
                            }

                            // Transfer tangential resting friction & mark upper body grounded!
                            if b_above && b.vel[2].abs() < 0.25 {
                                b.grounded = true;
                                let b_vel_a = b_to_a.dir([b.vel[0], b.vel[1]]);
                                let rel_vx = b_vel_a[0] - a.vel[0];
                                let rel_vy = b_vel_a[1] - a.vel[1];
                                let fric = 0.28 * a.friction.min(b.friction);
                                let a_to_b = b_to_a.inverse();
                                let d_b = a_to_b.dir([rel_vx * fric, rel_vy * fric]);
                                b.vel[0] -= d_b[0];
                                b.vel[1] -= d_b[1];
                            } else if !b_above && a.vel[2].abs() < 0.25 {
                                a.grounded = true;
                                let b_vel_a = b_to_a.dir([b.vel[0], b.vel[1]]);
                                let rel_vx = a.vel[0] - b_vel_a[0];
                                let rel_vy = a.vel[1] - b_vel_a[1];
                                let fric = 0.28 * a.friction.min(b.friction);
                                a.vel[0] -= rel_vx * fric;
                                a.vel[1] -= rel_vy * fric;
                            }
                        }
                    } else {
                        // Horizontal elastic impulse + tangential friction + yaw torque (cross-portal aware!)
                        let nx = dx / dist;
                        let ny = dy / dist;
                        let a_to_b = b_to_a.inverse();
                        let nb = a_to_b.dir([nx, ny]);

                        a.pose.x -= nx * xy_pen * share_a;
                        a.pose.y -= ny * xy_pen * share_a;
                        b.pose.x += nb[0] * xy_pen * share_b;
                        b.pose.y += nb[1] * xy_pen * share_b;

                        let b_vel_a = b_to_a.dir([b.vel[0], b.vel[1]]);
                        let rvx = b_vel_a[0] - a.vel[0];
                        let rvy = b_vel_a[1] - a.vel[1];
                        let vn = rvx * nx + rvy * ny;
                        if vn < 0.0 {
                            if -vn > 0.25 {
                                if a.sleeping {
                                    a.wake();
                                    events.push(PhysicsEvent::BodyWoke { body_id: a.id });
                                }
                                if b.sleeping {
                                    b.wake();
                                    events.push(PhysicsEvent::BodyWoke { body_id: b.id });
                                }
                            }
                            let e = a.restitution.max(b.restitution);
                            let j_imp = -(1.0 + e) * vn / inv_sum;
                            a.vel[0] -= nx * j_imp * ima;
                            a.vel[1] -= ny * j_imp * ima;
                            b.vel[0] += nb[0] * j_imp * imb;
                            b.vel[1] += nb[1] * j_imp * imb;

                            // Tangential friction & spin torque
                            let tx = -ny;
                            let ty = nx;
                            let vt = rvx * tx + rvy * ty;
                            let mu = (a.friction * b.friction).sqrt().clamp(0.05, 0.85);
                            let jt = (-vt * mu / inv_sum).clamp(-j_imp.abs() * mu, j_imp.abs() * mu);
                            let tb = a_to_b.dir([tx, ty]);
                            a.vel[0] -= tx * jt * ima;
                            a.vel[1] -= ty * jt * ima;
                            b.vel[0] += tb[0] * jt * imb;
                            b.vel[1] += tb[1] * jt * imb;
                            a.ang_vel_yaw += vt * 0.45 * ima.min(1.0);
                            let m_sign = if b_to_a.mirror { -1.0 } else { 1.0 };
                            b.ang_vel_yaw -= vt * 0.45 * imb.min(1.0) * m_sign;

                            if iter == 0 && -vn > 0.65 {
                                events.push(PhysicsEvent::BodyImpact {
                                    body_a: a.id,
                                    body_b: Some(b.id),
                                    impact_speed: -vn,
                                    cell: a.pose.cell,
                                    pos: [
                                        0.5 * (a.pose.x + b_in_a_xy[0]),
                                        0.5 * (a.pose.y + b_in_a_xy[1]),
                                        a.z + ha * 0.5,
                                    ],
                                });
                            }
                        }
                        resolve_body_portal_crossings(world, a, &mut events);
                        resolve_body_portal_crossings(world, b, &mut events);
                    }
                }
            }
        }

        // 4. Solve portal-aware physics constraints (2 iterations for stiff ropes/springs/rails/motors)
        if !self.constraints.is_empty() {
            for _ in 0..2 {
                let broken = solve_constraints(world, &mut self.bodies, &mut self.constraints, dt * 0.5);
                for (cid, name) in broken {
                    events.push(PhysicsEvent::ConstraintBroken { constraint_id: cid, name });
                }
            }
            for body in &mut self.bodies {
                if body.inv_mass() > 0.0 && !body.sleeping && (body.pose.cell as usize) < world.len() {
                    resolve_body_portal_crossings(world, body, &mut events);
                }
            }
        }

        // 5. Put settled grounded bodies to sleep (saving CPU and preventing micro-jitter in stacks)
        for body in &mut self.bodies {
            if body.inv_mass() == 0.0 || Some(body.id) == self.carried_body || body.in_water {
                continue;
            }
            let spd2 = body.vel[0] * body.vel[0] + body.vel[1] * body.vel[1] + body.vel[2] * body.vel[2];
            if body.grounded && spd2 < 0.0025 && body.ang_vel_yaw.abs() < 0.05 {
                body.sleep_timer += dt;
                if body.sleep_timer > 0.65 {
                    body.vel = [0.0; 3];
                    body.ang_vel_yaw = 0.0;
                    body.sleeping = true;
                }
            } else {
                body.sleep_timer = 0.0;
                body.sleeping = false;
            }
        }

        // 6. Step swept portal-crossing projectiles
        let mut keep = Vec::with_capacity(self.projectiles.len());
        let projectiles = std::mem::take(&mut self.projectiles);
        for mut proj in projectiles {
            proj.lifetime -= dt;
            if proj.lifetime <= 0.0 || (proj.pose.cell as usize) >= world.len() {
                continue;
            }
            proj.vel[2] -= self.gravity * proj.gravity_scale * dt;
            let step_vec = [proj.vel[0] * dt, proj.vel[1] * dt, proj.vel[2] * dt];
            let step_len = (step_vec[0] * step_vec[0] + step_vec[1] * step_vec[1] + step_vec[2] * step_vec[2]).sqrt();
            if step_len < 1e-6 {
                keep.push(proj);
                continue;
            }
            let dir = [step_vec[0] / step_len, step_vec[1] / step_len, step_vec[2] / step_len];
            let ignore = if proj.owner_id.is_empty() { None } else { Some(proj.owner_id.as_str()) };

            // Swept test against the players (through portals), resolved against the first
            // world/body hit along the same step so walls still shield them. The nearest
            // player along the path is hit (ties: the lowest index).
            let mut player_hit: Option<(usize, f32, [f32; 3])> = None;
            if !is_player_owner(&proj.owner_id) {
                for (pi, p) in players.iter().enumerate() {
                    if !p.targetable {
                        continue;
                    }
                    if let Some((frac, ppos)) =
                        sweep_projectile_vs_player(world, &proj, step_vec, p.pose, p.z, p.radius, p.height)
                        && player_hit.is_none_or(|(_, best, _)| frac < best)
                    {
                        player_hit = Some((pi, frac, ppos));
                    }
                }
            }

            let ray_hit = self.cast_ray(
                world,
                proj.pose.cell,
                [proj.pose.x, proj.pose.y, proj.z],
                dir,
                step_len + proj.radius,
                ignore,
            );

            if let Some((pi, frac, ppos)) = player_hit
                && ray_hit.as_ref().is_none_or(|h| frac * step_len <= h.dist)
            {
                events.push(PhysicsEvent::ProjectileHitPlayer {
                    projectile_id: proj.id,
                    owner_id: proj.owner_id.clone(),
                    damage: proj.damage,
                    cell: players[pi].pose.cell,
                    pos: ppos,
                    player: pi,
                });
                continue;
            }

            if let Some(hit) = ray_hit {
                if let Some(bid) = hit.body_id {
                    let im_scale = 0.45 * (proj.damage / 25.0).clamp(0.4, 3.0);
                    // `hit.dir` is the bolt's direction in the struck body's own chart.
                    self.apply_impulse(
                        bid,
                        [hit.dir[0] * im_scale, hit.dir[1] * im_scale, hit.dir[2] * im_scale + 0.15],
                    );
                    events.push(PhysicsEvent::ProjectileHitBody {
                        projectile_id: proj.id,
                        owner_id: proj.owner_id.clone(),
                        body_id: bid,
                        actor_id: hit.actor_id,
                        cell: hit.cell,
                        pos: hit.pos,
                        damage: proj.damage,
                        explosion_radius: proj.explosion_radius,
                        explosion_force: proj.explosion_force,
                        explosion_damage: proj.explosion_damage,
                        explosion_splash_damage: proj.explosion_splash_damage,
                    });
                    continue;
                } else if proj.bounces_left > 0 {
                    proj.bounces_left -= 1;
                    // The ray may have crossed portals before the hit: carry the velocity into the
                    // hit cell's chart (where `hit.normal` lives) before reflecting it.
                    let speed =
                        (proj.vel[0] * proj.vel[0] + proj.vel[1] * proj.vel[1] + proj.vel[2] * proj.vel[2]).sqrt();
                    proj.vel = [hit.dir[0] * speed, hit.dir[1] * speed, hit.dir[2] * speed];
                    let vn = proj.vel[0] * hit.normal[0] + proj.vel[1] * hit.normal[1] + proj.vel[2] * hit.normal[2];
                    let e = proj.restitution.clamp(0.2, 0.95);
                    proj.vel[0] -= (1.0 + e) * vn * hit.normal[0];
                    proj.vel[1] -= (1.0 + e) * vn * hit.normal[1];
                    proj.vel[2] -= (1.0 + e) * vn * hit.normal[2];
                    proj.pose.cell = hit.cell;
                    proj.pose.x = (hit.pos[0] + hit.normal[0] * 0.02).clamp(0.01, 0.99);
                    proj.pose.y = (hit.pos[1] + hit.normal[1] * 0.02).clamp(0.01, 0.99);
                    proj.pose.yaw = proj.vel[1].atan2(proj.vel[0]);
                    proj.z = hit.pos[2] + hit.normal[2] * 0.02;
                    proj.pose.mirror ^= hit.mirrored;
                    events.push(PhysicsEvent::ProjectileBounced {
                        projectile_id: proj.id,
                        cell: hit.cell,
                        pos: hit.pos,
                        normal: hit.normal,
                    });
                    keep.push(proj);
                    continue;
                } else {
                    events.push(PhysicsEvent::ProjectileHitWorld {
                        projectile_id: proj.id,
                        owner_id: proj.owner_id.clone(),
                        cell: hit.cell,
                        pos: hit.pos,
                        normal: hit.normal,
                        damage: proj.damage,
                        explosion_radius: proj.explosion_radius,
                        explosion_force: proj.explosion_force,
                        explosion_damage: proj.explosion_damage,
                        explosion_splash_damage: proj.explosion_splash_damage,
                    });
                    continue;
                }
            }

            proj.pose.x += step_vec[0];
            proj.pose.y += step_vec[1];
            proj.z += step_vec[2];
            for _ in 0..4 {
                let Some(e) = exit_edge([proj.pose.x, proj.pose.y]) else {
                    break;
                };
                let edge = &world.cell(proj.pose.cell).edges[e as usize];
                if !edge.linked() {
                    break;
                }
                let x = xf_of(e, edge);
                let np = x.point([proj.pose.x, proj.pose.y]);
                let nv = x.dir([proj.vel[0], proj.vel[1]]);
                proj.pose.x = np[0];
                proj.pose.y = np[1];
                proj.pose.yaw = x.yaw(proj.pose.yaw);
                proj.pose.mirror ^= edge.flip;
                proj.z += edge.dz;
                proj.vel[0] = nv[0];
                proj.vel[1] = nv[1];
                proj.pose.cell = edge.to;
            }
            keep.push(proj);
        }
        self.projectiles = keep;

        // 7. Evaluate portal-aware spatial TriggerVolumes against the players (inside while
        // any player who takes part is inside)
        let in_world = |p: &&PlayerProbe| (p.pose.cell as usize) < world.len();
        let around: Vec<(Pose, Vec<manifold_core::topo::Unfolded>)> = if self.triggers.is_empty() {
            Vec::new()
        } else {
            players
                .iter()
                .filter(in_world)
                .filter(|p| p.targetable)
                .map(|p| (p.pose, unfold(world, p.pose.cell, 2, 16, pass_sight)))
                .collect()
        };
        if !self.triggers.is_empty() && players.iter().any(|p| in_world(&p)) {
            for trig in &mut self.triggers {
                let inside = around.iter().any(|(player_pose, unfolded)| {
                    unfolded.iter().find(|u| u.cell == trig.cell).is_some_and(|u| {
                        let tp = u.to_root.point(trig.pos);
                        let dx = tp[0] - player_pose.x;
                        let dy = tp[1] - player_pose.y;
                        dx * dx + dy * dy <= trig.radius * trig.radius
                    })
                });
                if inside && !trig.player_inside {
                    trig.player_inside = true;
                    if !trig.once || trig.fired_count == 0 {
                        trig.fired_count += 1;
                        events.push(PhysicsEvent::TriggerEntered {
                            trigger_id: trig.id.clone(),
                            event_tag: trig.event_tag.clone(),
                            cell: trig.cell,
                        });
                    }
                } else if !inside && trig.player_inside {
                    trig.player_inside = false;
                    events.push(PhysicsEvent::TriggerExited {
                        trigger_id: trig.id.clone(),
                        event_tag: trig.event_tag.clone(),
                        cell: trig.cell,
                    });
                }
            }
        }

        events
    }
}

/// Look up direct 1-hop open portal transform from `from_cell` to `to_cell` (for cross-portal collisions!).
fn direct_portal_xf(world: &World, from_cell: CellId, to_cell: CellId) -> Option<Xf> {
    let c = world.cell(from_cell);
    for e in 0..4u8 {
        let edge = &c.edges[e as usize];
        if edge.linked() && edge.kind.see_through() && edge.to == to_cell {
            return Some(xf_of(e, edge));
        }
    }
    None
}

fn step_rigid_body(
    world: &World,
    body: &mut RigidBody,
    gravity: f32,
    field: &FieldSample,
    dt: f32,
    events: &mut Vec<PhysicsEvent>,
) {
    let rad = body.shape.radius_xy().max(0.04);
    let height = body.shape.height().max(0.08);

    // Jump Pad instantaneous boost
    if let Some((ref fid, launch)) = field.jump_pad_launch
        && body.vel[2] < launch[2] * 0.75
    {
        body.vel = launch;
        body.grounded = false;
        body.wake();
        events.push(PhysicsEvent::JumpPadLaunched { field_id: fid.clone(), body_id: Some(body.id) });
    }

    // Force-field continuous acceleration (wind, vortex) + local gravity scale
    let eff_grav = gravity * body.gravity_scale * field.gravity_scale;
    body.vel[0] += field.accel[0] * dt;
    body.vel[1] += field.accel[1] * dt;
    body.vel[2] += (field.accel[2] - eff_grav) * dt;

    // Water buoyancy (Archimedes upthrust + hydrodynamic drag + splash event)
    let was_in_water = body.in_water;
    body.in_water = field.water_submersion > 0.12;
    if body.in_water {
        if !was_in_water {
            events.push(PhysicsEvent::BodyEnteredWater {
                body_id: body.id,
                cell: body.pose.cell,
                pos: [body.pose.x, body.pose.y, body.z],
            });
        }
        let upthrust = gravity * body.buoyancy * field.water_submersion;
        body.vel[2] += upthrust * dt;
        // Hydrodynamic drag damps velocity smoothly in water
        let w_damp = (1.0 - 3.8 * field.water_submersion * dt).clamp(0.45, 1.0);
        body.vel[0] *= w_damp;
        body.vel[1] *= w_damp;
        body.vel[2] *= w_damp;
        body.ang_vel_yaw *= w_damp;
        body.grounded = false;
    }

    // Air damping & tilt wobble spring decay
    let damp = (1.0 - body.linear_damping * dt).clamp(0.5, 1.0);
    body.vel[0] *= damp;
    body.vel[1] *= damp;
    body.pose.yaw += body.ang_vel_yaw * dt;
    body.ang_vel_yaw *= (1.0 - 2.5 * dt).clamp(0.0, 1.0);
    let wobble_decay = (1.0 - 7.5 * dt).clamp(0.0, 1.0);
    body.tilt_pitch *= wobble_decay;
    body.tilt_roll *= wobble_decay;

    // Continuous Collision Detection (CCD) sub-stepping scaled by full 3D speed
    let speed_3d = (body.vel[0] * body.vel[0] + body.vel[1] * body.vel[1] + body.vel[2] * body.vel[2]).sqrt();
    let steps = ((speed_3d * dt / (rad * 0.40)).ceil() as usize).clamp(1, 16);
    let sub_dt = dt / steps as f32;

    for _ in 0..steps {
        body.pose.x += body.vel[0] * sub_dt;
        body.pose.y += body.vel[1] * sub_dt;
        body.z += body.vel[2] * sub_dt;

        resolve_body_portal_crossings(world, body, events);

        let c = world.cell(body.pose.cell);
        let floor_mat_phys = surface_physics(c.floor_mat);

        // Floor & Ceiling planes with material-driven friction, restitution & trampoline boost!
        let floor_z = c.floor.at(body.pose.x, body.pose.y);
        if body.z < floor_z {
            let impact = -body.vel[2];
            body.z = floor_z;
            let eff_rest = body.restitution.max(floor_mat_phys.restitution);
            if floor_mat_phys.is_bouncy {
                body.vel[2] = (impact * eff_rest).max(floor_mat_phys.bounce_boost * 0.85);
                body.grounded = false;
                body.tilt_pitch = (body.vel[0] * 0.08).clamp(-0.3, 0.3);
                events.push(PhysicsEvent::BodyImpact {
                    body_a: body.id,
                    body_b: None,
                    impact_speed: impact.max(2.0),
                    cell: body.pose.cell,
                    pos: [body.pose.x, body.pose.y, body.z],
                });
            } else if impact > 0.35 && eff_rest > 0.18 {
                body.vel[2] = impact * eff_rest;
                body.grounded = false;
                if impact > 0.85 {
                    body.tilt_pitch = (body.vel[0] * 0.06).clamp(-0.28, 0.28);
                    body.tilt_roll = (body.vel[1] * 0.06).clamp(-0.28, 0.28);
                    events.push(PhysicsEvent::BodyImpact {
                        body_a: body.id,
                        body_b: None,
                        impact_speed: impact,
                        cell: body.pose.cell,
                        pos: [body.pose.x, body.pose.y, body.z],
                    });
                }
            } else {
                body.vel[2] = 0.0;
                body.grounded = true;
            }
            // Material-driven Coulomb ground friction (ice slides cleanly; rubber/mud grips tightly!)
            let mu = (body.friction * floor_mat_phys.friction).clamp(0.04, 1.5);
            let fric = (1.0 - mu * 8.5 * sub_dt).clamp(0.0, 1.0);
            body.vel[0] *= fric;
            body.vel[1] *= fric;
        } else if body.z > floor_z + 0.015 {
            body.grounded = false;
        }

        if c.ceil_mat != mat::SKY {
            let ceil_z = c.ceil.at(body.pose.x, body.pose.y);
            if body.z + height > ceil_z {
                body.z = (ceil_z - height).max(floor_z);
                if body.vel[2] > 0.0 {
                    body.vel[2] = -body.vel[2] * body.restitution;
                }
            }
        }

        // Resolve cylinder/box against all solid AABBs in the cell (walls, pillars, props)
        let boxes = cell_boxes(c);
        for b in boxes.as_slice() {
            if body.z + height <= b.lo[2] || body.z >= b.hi[2] {
                continue;
            }
            let cx = body.pose.x.clamp(b.lo[0], b.hi[0]);
            let cy = body.pose.y.clamp(b.lo[1], b.hi[1]);
            let dx = body.pose.x - cx;
            let dy = body.pose.y - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < rad * rad {
                // Allow rigid bodies to rest cleanly on top of static props/slabs!
                let top_pen = b.hi[2] - body.z;
                if top_pen > 0.0 && top_pen < 0.14 && body.vel[2] <= 0.1 {
                    body.z = b.hi[2];
                    body.vel[2] = 0.0;
                    body.grounded = true;
                    continue;
                }
                let (nx, ny, pen) = if d2 > 1e-8 {
                    let d = d2.sqrt();
                    (dx / d, dy / d, rad - d)
                } else {
                    let dl = (body.pose.x - b.lo[0]).abs();
                    let dr = (b.hi[0] - body.pose.x).abs();
                    let db = (body.pose.y - b.lo[1]).abs();
                    let dt_y = (b.hi[1] - body.pose.y).abs();
                    let m = dl.min(dr).min(db).min(dt_y);
                    if m == dl {
                        (-1.0, 0.0, dl + rad)
                    } else if m == dr {
                        (1.0, 0.0, dr + rad)
                    } else if m == db {
                        (0.0, -1.0, db + rad)
                    } else {
                        (0.0, 1.0, dt_y + rad)
                    }
                };
                body.pose.x += nx * pen;
                body.pose.y += ny * pen;
                let vn = body.vel[0] * nx + body.vel[1] * ny;
                if vn < 0.0 {
                    let e = body.restitution;
                    body.vel[0] -= (1.0 + e) * vn * nx;
                    body.vel[1] -= (1.0 + e) * vn * ny;
                    let vt = body.vel[0] * (-ny) + body.vel[1] * nx;
                    body.ang_vel_yaw += vt * 0.35;
                    if -vn > 0.75 {
                        body.tilt_pitch = (nx * 0.2).clamp(-0.3, 0.3);
                        body.tilt_roll = (ny * 0.2).clamp(-0.3, 0.3);
                        events.push(PhysicsEvent::BodyImpact {
                            body_a: body.id,
                            body_b: None,
                            impact_speed: -vn,
                            cell: body.pose.cell,
                            pos: [body.pose.x, body.pose.y, body.z + height * 0.5],
                        });
                    }
                }
            }
        }
    }

    if body.grounded && (body.vel[0] * body.vel[0] + body.vel[1] * body.vel[1]) < 1e-4 {
        body.vel[0] = 0.0;
        body.vel[1] = 0.0;
    }
}

fn resolve_body_portal_crossings(world: &World, body: &mut RigidBody, events: &mut Vec<PhysicsEvent>) {
    let height = body.shape.height().max(0.08);
    for _ in 0..4 {
        let Some(e) = exit_edge([body.pose.x, body.pose.y]) else {
            break;
        };
        let c = world.cell(body.pose.cell);
        let edge = &c.edges[e as usize];
        let (_, f) = edge_coords(e, [body.pose.x, body.pose.y]);
        // The arrival side of a one-way portal (`no_return`) stops a body like a wall.
        if !edge.walk_through() || edge_blocks(c, e, f, body.z + 0.02, body.z + height - 0.02) {
            let s = snap_to_edge([body.pose.x, body.pose.y], e);
            body.pose.x = s[0].clamp(0.06, 0.94);
            body.pose.y = s[1].clamp(0.06, 0.94);
            if e == 0 || e == 2 {
                body.vel[0] = -body.vel[0] * body.restitution;
            } else {
                body.vel[1] = -body.vel[1] * body.restitution;
            }
            break;
        }
        let x = xf_of(e, edge);
        let np = x.point([body.pose.x, body.pose.y]);
        let nv = x.dir([body.vel[0], body.vel[1]]);
        body.pose.x = np[0];
        body.pose.y = np[1];
        body.pose.yaw = x.yaw(body.pose.yaw);
        body.vel[0] = nv[0];
        body.vel[1] = nv[1];
        body.z += edge.dz;
        if edge.flip {
            body.pose.mirror = !body.pose.mirror;
            body.ang_vel_yaw = -body.ang_vel_yaw;
            events.push(PhysicsEvent::BodyPortalMirrored { body_id: body.id, mirrored: body.pose.mirror });
        }
        body.pose.cell = edge.to;
    }
}

fn ray_body_intersect(o: [f32; 3], d: [f32; 3], b: &RigidBody, t_max: f32) -> Option<(f32, [f32; 3])> {
    let rad = b.shape.radius_xy();
    let h = b.shape.height();
    let lo = [b.pose.x - rad, b.pose.y - rad, b.z];
    let hi = [b.pose.x + rad, b.pose.y + rad, b.z + h];

    let mut t_near = f32::NEG_INFINITY;
    let mut t_far = f32::INFINITY;
    let mut axis = 0usize;
    for i in 0..3 {
        if d[i].abs() < 1e-9 {
            if o[i] < lo[i] || o[i] > hi[i] {
                return None;
            }
        } else {
            let inv = 1.0 / d[i];
            let (mut t1, mut t2) = ((lo[i] - o[i]) * inv, (hi[i] - o[i]) * inv);
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            if t1 > t_near {
                t_near = t1;
                axis = i;
            }
            t_far = t_far.min(t2);
        }
    }
    if t_near > t_far || t_far < 0.0 || t_near >= t_max {
        return None;
    }
    let t = t_near.max(0.0);
    let mut n = [0.0; 3];
    n[axis] = if d[axis] > 0.0 { -1.0 } else { 1.0 };
    Some((t, n))
}

/// The player part of a radial explosion over the blast's `unfolded` neighbourhood.
fn player_blast_hit(
    unfolded: &[manifold_core::topo::Unfolded],
    center_pos: [f32; 3],
    radius: f32,
    force: f32,
    pp: Pose,
    player_z: f32,
) -> Option<ExplosionHit> {
    let u = unfolded.iter().find(|u| u.cell == pp.cell)?;
    let rp = u.to_root.point([pp.x, pp.y]);
    let rz = player_z + 0.45 + u.to_root.dz;
    let dx = rp[0] - center_pos[0];
    let dy = rp[1] - center_pos[1];
    let dz = rz - center_pos[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(dist < radius) {
        return None;
    }
    let falloff = (1.0 - dist / radius).powf(1.35);
    let inv_d = if dist > 1e-4 { 1.0 / dist } else { 0.0 };
    let from_root = u.to_root.inverse();
    let local_xy = from_root.dir([dx * inv_d, dy * inv_d]);
    let imp = [
        local_xy[0] * force * falloff * 0.65,
        local_xy[1] * force * falloff * 0.65,
        (0.35 + dz * inv_d).clamp(0.2, 1.0) * force * falloff * 0.55,
    ];
    Some(ExplosionHit {
        body_id: None,
        actor_id: Some("player".into()),
        is_player: true,
        distance: dist,
        falloff,
        impulse: imp,
    })
}

/// Swept projectile-vs-player test for one step: the player's cylinder (radius padded by the
/// projectile radius and a small margin) is found in the projectile's unfolded neighbourhood,
/// so a player just across a portal is hit too. Returns the fraction of `step_vec` at which the
/// projectile enters the cylinder and the hit point in the player's own chart.
fn sweep_projectile_vs_player(
    world: &World,
    proj: &Projectile,
    step_vec: [f32; 3],
    player_pose: Pose,
    player_z: f32,
    player_radius: f32,
    player_height: f32,
) -> Option<(f32, [f32; 3])> {
    if (player_pose.cell as usize) >= world.len() || (proj.pose.cell as usize) >= world.len() {
        return None;
    }
    let unfolded = unfold(world, proj.pose.cell, 1, 8, pass_sight);
    let u = unfolded.iter().find(|u| u.cell == player_pose.cell)?;
    let p = u.to_root.point([player_pose.x, player_pose.y]);
    let pz = player_z + u.to_root.dz;
    let o = [proj.pose.x, proj.pose.y, proj.z];
    let r = player_radius + proj.radius + 0.08;
    let rel = [o[0] - p[0], o[1] - p[1]];
    let a = step_vec[0] * step_vec[0] + step_vec[1] * step_vec[1];
    let b = 2.0 * (rel[0] * step_vec[0] + rel[1] * step_vec[1]);
    let c = rel[0] * rel[0] + rel[1] * rel[1] - r * r;
    let t = if c <= 0.0 {
        0.0
    } else if a < 1e-12 {
        return None;
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let t0 = (-b - disc.sqrt()) / (2.0 * a);
        if !(0.0..=1.0).contains(&t0) {
            return None;
        }
        t0
    };
    let z = o[2] + step_vec[2] * t;
    if z < pz - proj.radius || z > pz + player_height + proj.radius {
        return None;
    }
    let hit_root = [o[0] + step_vec[0] * t, o[1] + step_vec[1] * t];
    let local = u.to_root.inverse().point(hit_root);
    Some((t, [local[0], local[1], z - u.to_root.dz]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::builder::WorldBuilder;
    use manifold_core::consts::BODY_R;
    use manifold_core::world::{EdgeKind, LevelMeta};

    /// A root cell whose four neighbours each lead on through their three other edges to three
    /// cells of their own: 1 + 4 + 12 = 17 distinct cells within two portal steps.
    #[test]
    fn plain_branch_lists_all_seventeen_cells() {
        let mut b = WorldBuilder::new();
        let room = |b: &mut WorldBuilder| {
            b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0)
        };
        let root = room(&mut b);
        for e in 0..4u8 {
            let n = room(&mut b);
            b.link(root, e, n, (e + 2) % 4, EdgeKind::Open);
            for f in (0..4u8).filter(|&f| f != (e + 2) % 4) {
                let leaf = room(&mut b);
                b.link(n, f, leaf, (f + 2) % 4, EdgeKind::Open);
            }
        }
        let world = b.finish(LevelMeta { spawn: Pose::new(root, 0.5, 0.5, 0.0), ..LevelMeta::default() });
        assert_eq!(world.len(), 17);
        let small = RigidBody::static_hitbox(
            0,
            None,
            Pose::new(root, 0.5, 0.5, 0.0),
            0.0,
            ColliderShape::Cylinder { radius: 0.34, height: 1.0 },
        );
        let unfolded = unfold_player_bodies(&world, root, &[small], BODY_R);
        assert!(unfolded.iter().all(|u| u.depth <= 2));
        assert_eq!(unfolded.len(), 17, "every cell two portal steps can reach");
    }

    #[test]
    fn nan_mass_and_nan_dt_never_poison_rigid_bodies() {
        let mut b = WorldBuilder::new();
        let cell = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(cell, 0.5, 0.5, 0.0), ..LevelMeta::default() });

        let mut bad = RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(cell, 0.3, 0.5, 0.0),
            0.2,
            ColliderShape::Sphere { radius: 0.12 },
            1.0,
            0.2,
        );
        bad.mass = f32::NAN;
        assert_eq!(bad.inv_mass(), 0.0);
        bad.mass = f32::INFINITY;
        assert_eq!(bad.inv_mass(), 0.0);
        bad.mass = f32::NAN;

        let mut dyn_body = RigidBody::dynamic_prop(
            0,
            None,
            Pose::new(cell, 0.6, 0.5, 0.0),
            0.3,
            ColliderShape::Sphere { radius: 0.12 },
            2.0,
            0.2,
        );
        dyn_body.vel = [1.0, -0.5, 0.25];

        let mut pw = PhysicsWorld::new();
        let bad_id = pw.add_body(bad);
        let dyn_id = pw.add_body(dyn_body.clone());

        let evs = pw.step(&world, world.meta.spawn, 0.0, [0.0; 3], BODY_R, 0.92, f32::NAN);
        assert!(evs.is_empty());
        let after_nan = pw.body(dyn_id).unwrap();
        assert_eq!(after_nan.pose, dyn_body.pose);
        assert_eq!(after_nan.z, dyn_body.z);
        assert_eq!(after_nan.vel, dyn_body.vel);

        let _ = pw.step_players(&world, &[], 1.0 / 60.0);
        for id in [bad_id, dyn_id] {
            let body = pw.body(id).unwrap();
            assert!(body.pose.x.is_finite() && body.pose.y.is_finite() && body.z.is_finite());
            assert!(body.vel.iter().all(|v| v.is_finite()) && body.ang_vel_yaw.is_finite());
        }
    }

    #[test]
    fn grounded_dynamic_body_under_kinematic_body_is_not_pushed_underground() {
        let mut b = WorldBuilder::new();
        let cell = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(cell, 0.2, 0.2, 0.0), ..LevelMeta::default() });

        for dynamic_first in [true, false] {
            let mut pw = PhysicsWorld::new();
            let mut crate_body = RigidBody::dynamic_prop(
                0,
                None,
                Pose::new(cell, 0.5, 0.5, 0.0),
                0.0,
                ColliderShape::Box { half_extents: [0.18, 0.18, 0.18] },
                10.0,
                0.1,
            );
            crate_body.grounded = true;
            let overhead = RigidBody::static_hitbox(
                0,
                None,
                Pose::new(cell, 0.5, 0.5, 0.0),
                0.30,
                ColliderShape::Box { half_extents: [0.18, 0.18, 0.25] },
            );

            let crate_id = if dynamic_first {
                let id = pw.add_body(crate_body);
                pw.add_body(overhead);
                id
            } else {
                pw.add_body(overhead);
                pw.add_body(crate_body)
            };

            for _ in 0..10 {
                pw.step_players(&world, &[], 1.0 / 60.0);
            }
            let z = pw.body(crate_id).unwrap().z;
            assert!(z >= -1e-4 && z.is_finite(), "pushed below floor (dynamic_first={dynamic_first}): z={z}");
        }
    }

    #[test]
    fn cross_portal_friction_spin_flips_sign_across_mirror_portal() {
        let run_pair = |flip: bool| -> (f32, f32) {
            let mut b = WorldBuilder::new();
            let left = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
            let right = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0).at(0, 0);
            b.link_ex(left, 0, right, 2, EdgeKind::Open, flip, 0.0);
            let world = b.finish(LevelMeta { spawn: Pose::new(left, 0.5, 0.5, 0.0), ..LevelMeta::default() });

            let mut body_a = RigidBody::dynamic_prop(
                0,
                None,
                Pose::new(left, 0.90, 0.50, 0.0),
                0.2,
                ColliderShape::Cylinder { radius: 0.18, height: 0.5 },
                2.0,
                0.5,
            );
            body_a.gravity_scale = 0.0;
            body_a.linear_damping = 0.0;
            body_a.friction = 0.8;

            let mut body_b = RigidBody::dynamic_prop(
                0,
                None,
                Pose::new(right, 0.10, 0.50, 0.0),
                0.2,
                ColliderShape::Cylinder { radius: 0.18, height: 0.5 },
                2.0,
                0.5,
            );
            body_b.gravity_scale = 0.0;
            body_b.linear_damping = 0.0;
            body_b.friction = 0.8;
            body_b.vel = [-1.0, if flip { -2.0 } else { 2.0 }, 0.0];

            let mut pw = PhysicsWorld::new();
            let id_a = pw.add_body(body_a);
            let id_b = pw.add_body(body_b);
            pw.step_players(&world, &[], 0.01);
            (pw.body(id_a).unwrap().ang_vel_yaw, pw.body(id_b).unwrap().ang_vel_yaw)
        };

        let (plain_a, plain_b) = run_pair(false);
        let (mirror_a, mirror_b) = run_pair(true);
        assert!(plain_a > 0.1 && (plain_a - mirror_a).abs() < 1e-4, "body a spin mismatch: {plain_a} vs {mirror_a}");
        assert!(plain_b < -0.1, "expected negative spin in plain portal, got {plain_b}");
        assert!(mirror_b > 0.1, "expected flipped positive spin across mirror portal, got {mirror_b}");
        assert!((plain_b + mirror_b).abs() < 1e-4, "mirror portal spin must negate: {plain_b} vs {mirror_b}");
    }
}
