//! Portal-aware 3D vertical & horizontal character dynamics:
//! jumping, coyote time, wall-jumping, double-jumping, crouch power-sliding,
//! material-driven ice/mud/trampoline surface physics, swimming buoyancy, low-G zones,
//! dynamic rigid-body standing, walkable prop stepping, and seamless portal/lift crossing.

use crate::materials::surface_physics;
use manifold_core::consts::{BODY_H, BODY_H_CROUCH, BODY_R, CELL_METERS, STEP_MAX, mat};
use manifold_core::march::snap_to_edge;
use manifold_core::motion::centre_crosses_no_return;
use manifold_core::solid::{Tag, cell_boxes, edge_blocks};
use manifold_core::topo::{V2, Xf, edge_coords, exit_edge, xf_of};
use manifold_core::world::{CellId, EdgeKind, Pose, World};
use serde::{Deserialize, Serialize};

/// Standard Earth gravity converted into cell units (`9.81 m/s^2 / 2.0 m/cell = 4.905 cells/s^2`).
pub const DEFAULT_GRAVITY: f32 = 9.81 / CELL_METERS;

/// Default character upward jump velocity in cell units (`~0.61` cell = `1.22m` peak jump apex).
pub const DEFAULT_JUMP_SPEED: f32 = 2.45;

/// Default minimum speed along a wall (cells per second) to start and keep wall-running.
pub const DEFAULT_WALL_RUN_MIN_SPEED: f32 = 1.6;

/// Default fraction of gravity that still acts while wall-running.
pub const DEFAULT_WALL_RUN_GRAVITY_SCALE: f32 = 0.1;

/// Default longest wall-run (seconds) on one wall per airtime.
pub const DEFAULT_WALL_RUN_MAX_TIME: f32 = 1.4;

fn default_one() -> f32 {
    1.0
}

fn default_friction() -> f32 {
    0.72
}

fn default_true() -> bool {
    true
}

fn default_wall_run_min_speed() -> f32 {
    DEFAULT_WALL_RUN_MIN_SPEED
}

fn default_wall_run_gravity_scale() -> f32 {
    DEFAULT_WALL_RUN_GRAVITY_SCALE
}

fn default_wall_run_max_time() -> f32 {
    DEFAULT_WALL_RUN_MAX_TIME
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CharacterPhysics {
    /// Current feet elevation `z` in the current cell's local vertical chart.
    pub z: f32,
    /// Full 3D linear velocity `[vx, vy, vz]` in the current cell's local chart.
    pub vel: [f32; 3],
    pub grounded: bool,
    pub gravity: f32,
    pub jump_speed: f32,
    pub air_control: f32,
    pub coyote_timer: f32,
    pub jump_buffer_timer: f32,
    /// Outward 2D normal of the most recently touched wall (for wall-jumping).
    #[serde(default)]
    pub wall_normal: Option<[f32; 2]>,
    #[serde(default)]
    pub wall_contact_timer: f32,
    #[serde(default = "default_true")]
    pub double_jump_available: bool,
    /// Active crouch power-slide countdown in seconds.
    #[serde(default)]
    pub slide_timer: f32,
    #[serde(default)]
    pub in_water: bool,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
    #[serde(default = "default_friction")]
    pub surface_friction: f32,
    /// Optional dynamic rigid body currently held with the gravity-grabber.
    #[serde(default)]
    pub carrying_body: Option<u32>,
    /// Opt-in wall-running (default `false`; with it off nothing below is read and the movement is
    /// bit-identical to a build without wall-running). Airborne, next to a wall and moving along it
    /// faster than `wall_run_min_speed`, the character keeps its height (gravity is scaled by
    /// `wall_run_gravity_scale`) for up to `wall_run_max_time` seconds per wall and airtime. It ends
    /// on losing contact, slowing down, timing out or landing, and the existing wall-jump leaves it.
    #[serde(default)]
    pub wall_run_enabled: bool,
    /// Minimum speed along the wall (cells per second) to start a run; a run in progress continues
    /// down to 60 % of it.
    #[serde(default = "default_wall_run_min_speed")]
    pub wall_run_min_speed: f32,
    /// Fraction of gravity applied while wall-running (`0.0` = hovers).
    #[serde(default = "default_wall_run_gravity_scale")]
    pub wall_run_gravity_scale: f32,
    /// Seconds a wall can be run on per airtime; runs on the same wall share the budget.
    #[serde(default = "default_wall_run_max_time")]
    pub wall_run_max_time: f32,
    /// True while wall-running (read-only state).
    #[serde(default)]
    pub wall_running: bool,
    /// Which side the wall is on while wall-running, as the player sees it: `+1.0` right, `-1.0`
    /// left (mirrored charts are accounted for); `0.0` when not wall-running.
    #[serde(default)]
    pub wall_run_side: f32,
    /// Normal of the wall the run budget refers to (chart-local, carried across portals); `None`
    /// until the first run of an airtime, reset on landing.
    #[serde(default)]
    pub wall_run_wall: Option<[f32; 2]>,
    /// Seconds of wall-running left on `wall_run_wall`.
    #[serde(default)]
    pub wall_run_left: f32,
}

impl Default for CharacterPhysics {
    fn default() -> Self {
        Self {
            z: 0.0,
            vel: [0.0; 3],
            grounded: true,
            gravity: DEFAULT_GRAVITY,
            jump_speed: DEFAULT_JUMP_SPEED,
            air_control: 0.45,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            wall_normal: None,
            wall_contact_timer: 0.0,
            double_jump_available: true,
            slide_timer: 0.0,
            in_water: false,
            gravity_scale: 1.0,
            surface_friction: 0.72,
            carrying_body: None,
            wall_run_enabled: false,
            wall_run_min_speed: DEFAULT_WALL_RUN_MIN_SPEED,
            wall_run_gravity_scale: DEFAULT_WALL_RUN_GRAVITY_SCALE,
            wall_run_max_time: DEFAULT_WALL_RUN_MAX_TIME,
            wall_running: false,
            wall_run_side: 0.0,
            wall_run_wall: None,
            wall_run_left: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CharacterMoveCmd {
    /// Desired horizontal velocity `[vx, vy]` in cell units/sec (already scaled by walk/sprint/crouch speed).
    pub wish_vel_xy: [f32; 2],
    pub jump_pressed: bool,
    pub crouched: bool,
    pub radius: f32,
}

/// External physics environment sampled from [`crate::PhysicsWorld`] (force fields + dynamic rigid body floors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterEnv {
    pub gravity_scale: f32,
    pub field_accel: [f32; 3],
    pub water_submersion: f32,
    pub jump_pad_launch: Option<[f32; 3]>,
    pub dynamic_floor_z: Option<f32>,
}

impl Default for CharacterEnv {
    fn default() -> Self {
        Self {
            gravity_scale: 1.0,
            field_accel: [0.0; 3],
            water_submersion: 0.0,
            jump_pad_launch: None,
            dynamic_floor_z: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CharacterStepResult {
    pub pose: Pose,
    pub xf: Xf,
    pub jumped: bool,
    pub wall_jumped: bool,
    pub double_jumped: bool,
    pub jump_pad_boosted: bool,
    pub in_water: bool,
    pub surface_mat: u8,
    pub landed_impact_speed: f32,
    pub blocked_xy: bool,
    pub hit_ceiling: bool,
    pub touched_exit: Option<(CellId, u8)>,
    pub crossed_mirror: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ProbeHit {
    Clear,
    Solid,
    Exit(CellId, u8),
}

const RIM_8: [V2; 8] = [
    [1.0, 0.0],
    [0.70710677, 0.70710677],
    [0.0, 1.0],
    [-0.70710677, 0.70710677],
    [-1.0, 0.0],
    [-0.70710677, -0.70710677],
    [0.0, -1.0],
    [0.70710677, -0.70710677],
];

const CARDINAL_4: [V2; 4] = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];

/// Compute the highest walkable support surface `z` directly beneath `(cell, p)` at or below `feet + step_up`.
pub fn support_floor_at(world: &World, cell: CellId, p: V2, feet: f32, step_up: f32) -> f32 {
    if (cell as usize) >= world.len() {
        return 0.0;
    }
    let c = world.cell(cell);
    let mut best = c.floor.at(p[0], p[1]);
    let boxes = cell_boxes(c);
    for b in boxes.as_slice() {
        if matches!(b.tag, Tag::Prop { .. } | Tag::Slab { .. })
            && p[0] >= b.lo[0]
            && p[0] <= b.hi[0]
            && p[1] >= b.lo[1]
            && p[1] <= b.hi[1]
            && b.hi[2] <= feet + step_up
            && b.hi[2] > best
        {
            best = b.hi[2];
        }
    }
    best
}

/// Compute lowest solid ceiling clearance above `(cell, p)` (`+1000` for open-sky cells).
pub fn ceiling_limit_at(world: &World, cell: CellId, p: V2, feet: f32) -> f32 {
    if (cell as usize) >= world.len() {
        return 1.0e3;
    }
    let c = world.cell(cell);
    let mut top = if c.ceil_mat == mat::SKY { 1.0e3 } else { c.ceil.at(p[0], p[1]) };
    let boxes = cell_boxes(c);
    for b in boxes.as_slice() {
        if p[0] >= b.lo[0]
            && p[0] <= b.hi[0]
            && p[1] >= b.lo[1]
            && p[1] <= b.hi[1]
            && b.lo[2] > feet + 0.15
            && b.lo[2] < top
        {
            top = b.lo[2];
        }
    }
    top
}

fn probe_3d(world: &World, cell: CellId, q: V2, feet: f32, height: f32, step_allow: f32) -> ProbeHit {
    let (mut cell, mut q, mut feet) = (cell, q, feet);
    for _ in 0..4 {
        let c = world.cell(cell);
        let Some(e) = exit_edge(q) else {
            let floor = c.floor.at(q[0], q[1]);
            if floor - feet > step_allow {
                return ProbeHit::Solid;
            }
            let eff_base = feet.max(floor);
            if c.ceil_mat != mat::SKY && c.ceil.at(q[0], q[1]) < eff_base + height {
                return ProbeHit::Solid;
            }
            let boxes = cell_boxes(c);
            for b in boxes.as_slice() {
                if q[0] >= b.lo[0]
                    && q[0] <= b.hi[0]
                    && q[1] >= b.lo[1]
                    && q[1] <= b.hi[1]
                    && (eff_base + step_allow) < b.hi[2]
                    && (eff_base + height) > b.lo[2]
                {
                    return match b.tag {
                        Tag::ExitPanel { edge } => ProbeHit::Exit(cell, edge),
                        _ => ProbeHit::Solid,
                    };
                }
            }
            return ProbeHit::Clear;
        };
        let edge = &c.edges[e as usize];
        let (_, f) = edge_coords(e, q);
        if edge.kind == EdgeKind::Exit {
            return ProbeHit::Exit(cell, e);
        }
        if !edge.linked() || edge_blocks(c, e, f, feet + step_allow, feet + height) {
            return ProbeHit::Solid;
        }
        let x = xf_of(e, edge);
        q = x.point(q);
        feet += edge.dz;
        cell = edge.to;
    }
    ProbeHit::Solid
}

fn cylinder_probe_3d(
    world: &World,
    cell: CellId,
    p: V2,
    feet: f32,
    radius: f32,
    height: f32,
    step_allow: f32,
) -> ProbeHit {
    let mut worst = probe_3d(world, cell, p, feet, height, step_allow);
    if worst != ProbeHit::Clear {
        return worst;
    }
    for r in RIM_8 {
        match probe_3d(world, cell, [p[0] + r[0] * radius, p[1] + r[1] * radius], feet, height, step_allow) {
            ProbeHit::Clear => {}
            ProbeHit::Exit(c, e) => worst = ProbeHit::Exit(c, e),
            ProbeHit::Solid => {
                if worst == ProbeHit::Clear {
                    worst = ProbeHit::Solid;
                }
            }
        }
    }
    worst
}

/// Probe the 4 cardinal directions right outside the player's cylinder to detect an adjacent wall normal for wall-jumping.
fn detect_nearby_wall_normal(
    world: &World,
    cell: CellId,
    p: V2,
    feet: f32,
    radius: f32,
    height: f32,
) -> Option<[f32; 2]> {
    let probe_dist = radius + 0.08;
    for dir in CARDINAL_4 {
        let q = [p[0] + dir[0] * probe_dist, p[1] + dir[1] * probe_dist];
        if probe_3d(world, cell, q, feet + 0.15, height - 0.15, 0.08) == ProbeHit::Solid {
            return Some([-dir[0], -dir[1]]);
        }
    }
    None
}

/// Start, continue or end a wall-run for this frame (see [`CharacterPhysics::wall_run_enabled`]).
///
/// `fresh_wall` is the wall normal found touching the character this frame (chart-local, pointing
/// from the wall towards the character). The side reported in `wall_run_side` is the side the wall
/// appears on to the player: the right of the direction of travel in a normal chart, the left in a
/// mirrored one.
fn update_wall_run(
    phys: &mut CharacterPhysics,
    fresh_wall: Option<[f32; 2]>,
    wall_jumped: bool,
    in_water: bool,
    mirrored: bool,
    dt: f32,
) {
    let end = |phys: &mut CharacterPhysics| {
        phys.wall_running = false;
        phys.wall_run_side = 0.0;
    };
    if phys.grounded || in_water || wall_jumped {
        end(phys);
        return;
    }
    let Some(wn) = fresh_wall else {
        end(phys);
        return;
    };
    let tangent = [-wn[1], wn[0]];
    let along = phys.vel[0] * tangent[0] + phys.vel[1] * tangent[1];
    let speed = along.abs();
    let same_wall = |w: [f32; 2]| w[0] * wn[0] + w[1] * wn[1] > 0.7;
    if phys.wall_running {
        let held = phys.wall_run_wall.is_some_and(same_wall);
        phys.wall_run_left -= dt;
        if !held || speed < phys.wall_run_min_speed * 0.6 || phys.wall_run_left <= 0.0 {
            end(phys);
            return;
        }
    } else {
        if speed < phys.wall_run_min_speed {
            return;
        }
        match phys.wall_run_wall {
            Some(w) if same_wall(w) => {
                if phys.wall_run_left <= 0.0 {
                    return; // this wall's budget is spent for this airtime
                }
            }
            _ => {
                phys.wall_run_wall = Some(wn);
                phys.wall_run_left = phys.wall_run_max_time;
            }
        }
        phys.wall_running = true;
        // Neither a hard fall nor the rest of a jump carries into the run: it starts gently.
        phys.vel[2] = phys.vel[2].clamp(-0.6, 0.5);
    }
    // Side as seen by the player: right of the travel direction, mirrored charts swap it.
    let dir = if along >= 0.0 { tangent } else { [-tangent[0], -tangent[1]] };
    let to_wall = [-wn[0], -wn[1]];
    let screen_right = if mirrored { [-dir[1], dir[0]] } else { [dir[1], -dir[0]] };
    let side = to_wall[0] * screen_right[0] + to_wall[1] * screen_right[1];
    phys.wall_run_side = if side >= 0.0 { 1.0 } else { -1.0 };
}

/// Step full 3D portal-aware character movement using default Earth gravity & no external force fields.
pub fn step_character_physics(
    world: &World,
    pose: Pose,
    phys: &mut CharacterPhysics,
    cmd: &CharacterMoveCmd,
    dt: f32,
) -> CharacterStepResult {
    step_character_physics_ex(world, pose, phys, cmd, &CharacterEnv::default(), dt)
}

/// Full 3D portal-aware character movement with surface material friction, ice sliding, trampoline bounce pads,
/// wall-jumping, air double-jumping, crouch power-sliding, water buoyancy/swimming, low-G zones, and crate standing.
///
/// The character's centre never crosses the arrival side of a one-way portal
/// ([`manifold_core::world::Edge::no_return`]): it stops and slides along that edge as along a
/// wall (and can wall-jump off it), while its rim may reach through the opening.
pub fn step_character_physics_ex(
    world: &World,
    mut pose: Pose,
    phys: &mut CharacterPhysics,
    cmd: &CharacterMoveCmd,
    env: &CharacterEnv,
    dt: f32,
) -> CharacterStepResult {
    if !dt.is_finite()
        || dt <= 1e-6
        || !pose.x.is_finite()
        || !pose.y.is_finite()
        || (pose.cell as usize) >= world.len()
    {
        let valid_cell = (pose.cell as usize) < world.len();
        return CharacterStepResult {
            pose,
            xf: Xf::IDENTITY,
            jumped: false,
            wall_jumped: false,
            double_jumped: false,
            jump_pad_boosted: false,
            in_water: valid_cell && phys.in_water,
            surface_mat: if valid_cell { world.cell(pose.cell).floor_mat } else { mat::CONCRETE },
            landed_impact_speed: 0.0,
            blocked_xy: false,
            hit_ceiling: false,
            touched_exit: None,
            crossed_mirror: false,
        };
    }
    let dt = dt.clamp(0.0, 0.1);
    let radius = if cmd.radius > 0.01 { cmd.radius } else { BODY_R };
    let height = if cmd.crouched { BODY_H_CROUCH } else { BODY_H };

    let surface_mat = world.cell(pose.cell).floor_mat;
    let mat_phys = surface_physics(surface_mat);
    let in_water = env.water_submersion > 0.15
        || (mat_phys.is_liquid && phys.z <= world.cell(pose.cell).floor.at(pose.x, pose.y) + 0.35);
    phys.in_water = in_water;
    phys.gravity_scale = env.gravity_scale;
    phys.surface_friction = mat_phys.friction;

    // 1. Coyote time, wall-contact timer, crouch power-slide & jump input buffering
    let mut fresh_wall: Option<[f32; 2]> = None;
    if phys.grounded {
        phys.coyote_timer = 0.10;
        phys.double_jump_available = true;
        phys.wall_contact_timer = 0.0;
        phys.wall_normal = None;
        phys.wall_running = false;
        phys.wall_run_side = 0.0;
        phys.wall_run_wall = None;
    } else {
        phys.coyote_timer = (phys.coyote_timer - dt).max(0.0);
        phys.wall_contact_timer = (phys.wall_contact_timer - dt).max(0.0);
        if phys.wall_contact_timer <= 0.0 {
            phys.wall_normal = None;
        }
        // Refresh wall contact while airborne next to a solid wall
        if let Some(wn) = detect_nearby_wall_normal(world, pose.cell, [pose.x, pose.y], phys.z, radius, height) {
            phys.wall_normal = Some(wn);
            phys.wall_contact_timer = 0.16;
            fresh_wall = Some(wn);
        }
    }

    // Trigger crouch power-slide when crouching at sprint speed on solid ground
    let horiz_speed = (phys.vel[0] * phys.vel[0] + phys.vel[1] * phys.vel[1]).sqrt();
    if cmd.crouched && phys.grounded && !in_water && horiz_speed > 2.2 && phys.slide_timer <= 0.0 {
        phys.slide_timer = 0.48;
        let boost = 1.24;
        phys.vel[0] *= boost;
        phys.vel[1] *= boost;
    } else if !cmd.crouched || !phys.grounded {
        phys.slide_timer = (phys.slide_timer - dt * 2.5).max(0.0);
    } else {
        phys.slide_timer = (phys.slide_timer - dt).max(0.0);
    }

    if cmd.jump_pressed {
        phys.jump_buffer_timer = 0.12;
    } else {
        phys.jump_buffer_timer = (phys.jump_buffer_timer - dt).max(0.0);
    }

    let mut jumped = false;
    let mut wall_jumped = false;
    let mut double_jumped = false;
    let mut jump_pad_boosted = false;

    // Jump Pad instantaneous launch takes precedence over normal jump
    if let Some(launch) = env.jump_pad_launch {
        phys.vel = launch;
        phys.grounded = false;
        phys.coyote_timer = 0.0;
        phys.jump_buffer_timer = 0.0;
        phys.double_jump_available = true;
        jump_pad_boosted = true;
    } else if phys.jump_buffer_timer > 0.0 && phys.coyote_timer > 0.0 {
        // Standard grounded / coyote jump
        phys.vel[2] = phys.jump_speed;
        phys.grounded = false;
        phys.coyote_timer = 0.0;
        phys.jump_buffer_timer = 0.0;
        jumped = true;
    } else if cmd.jump_pressed && in_water {
        // Swim upward stroke in water
        phys.vel[2] = 1.95;
        phys.grounded = false;
        phys.jump_buffer_timer = 0.0;
        jumped = true;
    } else if cmd.jump_pressed
        && !phys.grounded
        && phys.wall_contact_timer > 0.0
        && let Some(wn) = phys.wall_normal
    {
        // Parkour wall-jump kick-off!
        phys.vel[0] = wn[0] * 2.35 + cmd.wish_vel_xy[0] * 0.25;
        phys.vel[1] = wn[1] * 2.35 + cmd.wish_vel_xy[1] * 0.25;
        phys.vel[2] = phys.jump_speed * 0.96;
        phys.wall_contact_timer = 0.0;
        phys.wall_normal = None;
        phys.double_jump_available = true;
        phys.jump_buffer_timer = 0.0;
        wall_jumped = true;
        phys.wall_running = false;
        phys.wall_run_side = 0.0;
    } else if cmd.jump_pressed && !phys.grounded && phys.double_jump_available {
        // Mid-air double-jump!
        phys.vel[2] = phys.jump_speed * 0.88;
        phys.double_jump_available = false;
        phys.jump_buffer_timer = 0.0;
        double_jumped = true;
    }

    // 2. Horizontal acceleration (material-driven friction: ice drifting, crouch sliding, water drag, air control)
    let wish_scale = if in_water {
        0.65
    } else if mat_phys.drag > 0.5 && phys.grounded {
        (1.0 / (1.0 + mat_phys.drag * 0.18)).clamp(0.55, 1.0)
    } else {
        1.0
    };
    let target_vx = cmd.wish_vel_xy[0] * wish_scale;
    let target_vy = cmd.wish_vel_xy[1] * wish_scale;

    let blend = if in_water {
        (dt * 5.2).min(1.0)
    } else if phys.slide_timer > 0.0 {
        (dt * 1.9).min(1.0)
    } else if phys.grounded {
        // Low friction on ice (`0.09` -> slow traction & long momentum slide); crisp traction on concrete/rubber!
        let rate = 18.0 * (mat_phys.friction / 0.72).clamp(0.08, 1.5);
        (dt * rate).min(1.0)
    } else {
        (dt * 6.5 * phys.air_control).min(1.0)
    };
    phys.vel[0] += (target_vx - phys.vel[0]) * blend + env.field_accel[0] * dt;
    phys.vel[1] += (target_vy - phys.vel[1]) * blend + env.field_accel[1] * dt;

    // 2b. Opt-in wall-running: decide whether the character runs along the wall it touches.
    if phys.wall_run_enabled {
        update_wall_run(phys, fresh_wall, wall_jumped, in_water, pose.mirror, dt);
    } else if phys.wall_running {
        // The option was switched off during a run: end it.
        phys.wall_running = false;
        phys.wall_run_side = 0.0;
    }

    // 3. Sub-stepped 3D horizontal movement across portals
    let step_allow = if phys.grounded { STEP_MAX } else { 0.08 };
    let delta_xy = [phys.vel[0] * dt, phys.vel[1] * dt];
    let dist_xy = (delta_xy[0] * delta_xy[0] + delta_xy[1] * delta_xy[1]).sqrt();
    let substeps = ((dist_xy / (radius * 0.40)).ceil() as usize).clamp(1, 32);
    let mut sub_xy = [delta_xy[0] / substeps as f32, delta_xy[1] / substeps as f32];

    let mut total_xf = Xf::IDENTITY;
    let mut blocked_xy = false;
    let mut touched_exit = None;
    let prev_mirror = pose.mirror;

    for _ in 0..substeps {
        let tries = [[sub_xy[0], sub_xy[1]], [sub_xy[0], 0.0], [0.0, sub_xy[1]]];
        let mut did_move = false;
        for (ti, t) in tries.iter().enumerate() {
            if t[0].abs() < 1e-9 && t[1].abs() < 1e-9 {
                continue;
            }
            let q = [pose.x + t[0], pose.y + t[1]];
            // The centre may not cross the arrival side of a one-way portal (as in `try_move`):
            // the move is refused and the axis-split tries slide along the edge as along a wall.
            if centre_crosses_no_return(world, pose.cell, q) {
                blocked_xy = true;
                continue;
            }
            match cylinder_probe_3d(world, pose.cell, q, phys.z, radius, height, step_allow) {
                ProbeHit::Clear => {
                    pose.x = q[0];
                    pose.y = q[1];
                    did_move = true;
                    if ti == 1 {
                        if !phys.grounded && sub_xy[1].abs() > 1e-5 {
                            phys.wall_normal = Some([0.0, -sub_xy[1].signum()]);
                            phys.wall_contact_timer = 0.16;
                        }
                        phys.vel[1] = 0.0;
                        blocked_xy = true;
                    } else if ti == 2 {
                        if !phys.grounded && sub_xy[0].abs() > 1e-5 {
                            phys.wall_normal = Some([-sub_xy[0].signum(), 0.0]);
                            phys.wall_contact_timer = 0.16;
                        }
                        phys.vel[0] = 0.0;
                        blocked_xy = true;
                    }
                    break;
                }
                ProbeHit::Exit(ec, ee) => {
                    touched_exit = Some((ec, ee));
                    blocked_xy = true;
                }
                ProbeHit::Solid => blocked_xy = true,
            }
        }
        if !did_move {
            continue;
        }
        // Portal crossing transform for position, velocity, yaw, mirror state, wall normal, and vertical lift `dz`!
        while let Some(e) = exit_edge([pose.x, pose.y]) {
            let edge = &world.cell(pose.cell).edges[e as usize];
            if !edge.linked() {
                let s = snap_to_edge([pose.x, pose.y], e);
                pose.x = s[0];
                pose.y = s[1];
                break;
            }
            let x = xf_of(e, edge);
            let np = x.point([pose.x, pose.y]);
            pose.x = np[0];
            pose.y = np[1];
            pose.yaw = x.yaw(pose.yaw);
            pose.mirror ^= x.mirror;
            phys.z += edge.dz;
            let nvel = x.dir([phys.vel[0], phys.vel[1]]);
            phys.vel[0] = nvel[0];
            phys.vel[1] = nvel[1];
            if let Some(wn) = phys.wall_normal {
                phys.wall_normal = Some(x.dir(wn));
            }
            if let Some(wn) = phys.wall_run_wall {
                phys.wall_run_wall = Some(x.dir(wn));
            }
            sub_xy = x.dir(sub_xy);
            total_xf = total_xf.then(&x);
            pose.cell = edge.to;
        }
    }

    // 4. Vertical gravity integration, buoyancy, trampoline bounce, dynamic crate support, floor landing & ceiling clamp
    let static_floor_z = support_floor_at(world, pose.cell, [pose.x, pose.y], phys.z, step_allow);
    let floor_z = match env.dynamic_floor_z {
        Some(dz) if dz <= phys.z + step_allow => static_floor_z.max(dz),
        _ => static_floor_z,
    };
    let ceil_z = ceiling_limit_at(world, pose.cell, [pose.x, pose.y], phys.z);
    let post_mat = surface_physics(world.cell(pose.cell).floor_mat);

    let was_grounded = phys.grounded;
    let mut landed_impact_speed = 0.0f32;
    let mut hit_ceiling = false;

    // External vertical acceleration (wind updrafts, vortex, etc.)
    phys.vel[2] += env.field_accel[2] * dt;

    // In-water Archimedes buoyancy & vertical damping
    if in_water {
        let buoy = env.water_submersion.max(0.55) * phys.gravity * 0.85;
        phys.vel[2] += (buoy - phys.gravity * env.gravity_scale) * dt;
        phys.vel[2] *= (1.0 - 3.6 * dt).clamp(0.4, 1.0);
    }

    if !phys.grounded
        || phys.vel[2] > 0.0
        || phys.z > floor_z + 0.025
        || env.gravity_scale < 0.0
        || env.field_accel[2] > 0.25
    {
        if !in_water {
            if phys.wall_running {
                phys.vel[2] -= phys.gravity * env.gravity_scale * phys.wall_run_gravity_scale * dt;
            } else {
                phys.vel[2] -= phys.gravity * env.gravity_scale * dt;
            }
            // Gentle wall-slide friction when descending along a wall, except over a void cell or
            // below the kill plane, where it would let a player slide down a cliff unhurt.
            if phys.wall_contact_timer > 0.0
                && phys.vel[2] < -1.2
                && !world.is_void_cell(pose.cell)
                && !world.below_kill_plane(phys.z)
            {
                phys.vel[2] = -1.2;
            }
        }
        phys.z += phys.vel[2] * dt;

        // Ceiling head-bonk check
        if phys.z + height > ceil_z {
            phys.z = (ceil_z - height).max(floor_z);
            if phys.vel[2] > 0.0 {
                phys.vel[2] = 0.0;
                hit_ceiling = true;
            }
        }

        // Floor landing check (with trampoline auto-bounce!)
        if phys.z <= floor_z {
            if !was_grounded && phys.vel[2] < -0.5 {
                landed_impact_speed = -phys.vel[2];
            }
            phys.z = floor_z;
            if post_mat.is_bouncy && !cmd.crouched {
                let bounce_v = (landed_impact_speed * post_mat.restitution).max(post_mat.bounce_boost);
                phys.vel[2] = bounce_v;
                phys.grounded = false;
                phys.double_jump_available = true;
                jump_pad_boosted = true;
            } else {
                phys.vel[2] = 0.0;
                phys.grounded = true;
            }
        } else {
            phys.grounded = false;
        }
    } else if post_mat.is_bouncy && !cmd.crouched {
        // Stepping directly onto a trampoline pad launches immediately!
        phys.z = floor_z;
        phys.vel[2] = post_mat.bounce_boost;
        phys.grounded = false;
        phys.double_jump_available = true;
        jump_pad_boosted = true;
    } else {
        // Smoothly follow ramps / stairs / walkable prop tops while grounded
        phys.z = floor_z;
        phys.vel[2] = 0.0;
        phys.grounded = true;
    }

    if phys.wall_run_enabled && phys.grounded {
        // Landing ends the run and gives the next airtime a fresh budget.
        phys.wall_running = false;
        phys.wall_run_side = 0.0;
        phys.wall_run_wall = None;
    }

    CharacterStepResult {
        pose,
        xf: total_xf,
        jumped,
        wall_jumped,
        double_jumped,
        jump_pad_boosted,
        in_water,
        surface_mat: world.cell(pose.cell).floor_mat,
        landed_impact_speed,
        blocked_xy,
        hit_ceiling,
        touched_exit,
        crossed_mirror: pose.mirror != prev_mirror,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::builder::WorldBuilder;
    use manifold_core::world::LevelMeta;

    #[test]
    fn non_finite_dt_leaves_character_state_unchanged() {
        let mut b = WorldBuilder::new();
        let room = b.euclidean_room(2, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
        let world = b.finish(LevelMeta { spawn: Pose::new(room.at(0, 0), 0.5, 0.5, 0.25), ..LevelMeta::default() });
        let pose = world.meta.spawn;
        let mut phys =
            CharacterPhysics { z: 0.4, vel: [1.2, -0.5, 0.8], grounded: false, ..CharacterPhysics::default() };
        let before_phys = phys.clone();
        let cmd = CharacterMoveCmd { wish_vel_xy: [2.0, 1.0], jump_pressed: true, crouched: false, radius: BODY_R };

        let res = step_character_physics(&world, pose, &mut phys, &cmd, f32::NAN);

        assert_eq!(res.pose, pose);
        assert!(res.pose.x.is_finite() && res.pose.y.is_finite() && res.pose.yaw.is_finite());
        assert_eq!(phys, before_phys);
        assert!(phys.z.is_finite() && phys.vel.iter().all(|v| v.is_finite()));

        let mut nan_pose = pose;
        nan_pose.x = f32::NAN;
        let res_nan_pose = step_character_physics(&world, nan_pose, &mut phys, &cmd, 1.0 / 60.0);
        assert!(res_nan_pose.pose.x.is_nan());
        assert_eq!(phys, before_phys);
    }
}
