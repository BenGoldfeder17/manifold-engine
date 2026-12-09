//! Portal-aware 3D vertical & horizontal character dynamics (jumping, gravity, coyote time, ledge/prop stepping).

use manifold_core::consts::{BODY_H, BODY_H_CROUCH, BODY_R, CELL_METERS, STEP_MAX, mat};
use manifold_core::march::snap_to_edge;
use manifold_core::solid::{Tag, cell_boxes, edge_blocks};
use manifold_core::topo::{V2, Xf, edge_coords, exit_edge, xf_of};
use manifold_core::world::{CellId, EdgeKind, Pose, World};
use serde::{Deserialize, Serialize};

/// Standard Earth gravity converted into cell units (`9.81 m/s^2 / 2.0 m/cell = 4.905 cells/s^2`).
pub const DEFAULT_GRAVITY: f32 = 9.81 / CELL_METERS;

/// Default character upward jump velocity in cell units (`~0.61` cell = `1.22m` peak jump apex).
pub const DEFAULT_JUMP_SPEED: f32 = 2.45;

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

#[derive(Clone, Debug, PartialEq)]
pub struct CharacterStepResult {
    pub pose: Pose,
    pub xf: Xf,
    pub jumped: bool,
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
    let mut top = if c.ceil_mat == mat::SKY {
        1.0e3
    } else {
        c.ceil.at(p[0], p[1])
    };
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

fn probe_3d(
    world: &World,
    cell: CellId,
    q: V2,
    feet: f32,
    height: f32,
    step_allow: f32,
) -> ProbeHit {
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
        match probe_3d(
            world,
            cell,
            [p[0] + r[0] * radius, p[1] + r[1] * radius],
            feet,
            height,
            step_allow,
        ) {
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

/// Step full 3D portal-aware character movement with gravity, jumping, coyote time, prop stepping, and portal transforms.
pub fn step_character_physics(
    world: &World,
    mut pose: Pose,
    phys: &mut CharacterPhysics,
    cmd: &CharacterMoveCmd,
    dt: f32,
) -> CharacterStepResult {
    let dt = dt.clamp(0.0, 0.1);
    let radius = if cmd.radius > 0.01 { cmd.radius } else { BODY_R };
    let height = if cmd.crouched { BODY_H_CROUCH } else { BODY_H };

    if (pose.cell as usize) >= world.len() {
        return CharacterStepResult {
            pose,
            xf: Xf::IDENTITY,
            jumped: false,
            landed_impact_speed: 0.0,
            blocked_xy: false,
            hit_ceiling: false,
            touched_exit: None,
            crossed_mirror: false,
        };
    }

    // 1. Coyote time & jump input buffering
    if phys.grounded {
        phys.coyote_timer = 0.10;
    } else {
        phys.coyote_timer = (phys.coyote_timer - dt).max(0.0);
    }
    if cmd.jump_pressed {
        phys.jump_buffer_timer = 0.12;
    } else {
        phys.jump_buffer_timer = (phys.jump_buffer_timer - dt).max(0.0);
    }

    let mut jumped = false;
    if phys.jump_buffer_timer > 0.0 && phys.coyote_timer > 0.0 {
        phys.vel[2] = phys.jump_speed;
        phys.grounded = false;
        phys.coyote_timer = 0.0;
        phys.jump_buffer_timer = 0.0;
        jumped = true;
    }

    // 2. Horizontal acceleration (crisp on ground, responsive air control when airborne)
    let blend = if phys.grounded {
        (dt * 18.0).min(1.0)
    } else {
        (dt * 6.5 * phys.air_control).min(1.0)
    };
    phys.vel[0] += (cmd.wish_vel_xy[0] - phys.vel[0]) * blend;
    phys.vel[1] += (cmd.wish_vel_xy[1] - phys.vel[1]) * blend;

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
            match cylinder_probe_3d(world, pose.cell, q, phys.z, radius, height, step_allow) {
                ProbeHit::Clear => {
                    pose.x = q[0];
                    pose.y = q[1];
                    did_move = true;
                    if ti == 1 {
                        phys.vel[1] = 0.0;
                        blocked_xy = true;
                    } else if ti == 2 {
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
        // Portal crossing transform for position, velocity, yaw, mirror state, and vertical lift `dz`!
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
            sub_xy = x.dir(sub_xy);
            total_xf = total_xf.then(&x);
            pose.cell = edge.to;
        }
    }

    // 4. Vertical gravity integration, floor landing & ceiling clamp
    let floor_z = support_floor_at(world, pose.cell, [pose.x, pose.y], phys.z, step_allow);
    let ceil_z = ceiling_limit_at(world, pose.cell, [pose.x, pose.y], phys.z);

    let was_grounded = phys.grounded;
    let mut landed_impact_speed = 0.0f32;
    let mut hit_ceiling = false;

    if !phys.grounded || phys.vel[2] > 0.0 || phys.z > floor_z + 0.025 {
        phys.vel[2] -= phys.gravity * dt;
        phys.z += phys.vel[2] * dt;

        // Ceiling head-bonk check
        if phys.z + height > ceil_z {
            phys.z = (ceil_z - height).max(floor_z);
            if phys.vel[2] > 0.0 {
                phys.vel[2] = 0.0;
                hit_ceiling = true;
            }
        }

        // Floor landing check
        if phys.z <= floor_z {
            if !was_grounded && phys.vel[2] < -0.5 {
                landed_impact_speed = -phys.vel[2];
            }
            phys.z = floor_z;
            phys.vel[2] = 0.0;
            phys.grounded = true;
        } else {
            phys.grounded = false;
        }
    } else {
        // Smoothly follow ramps / stairs / walkable prop tops while grounded
        phys.z = floor_z;
        phys.vel[2] = 0.0;
        phys.grounded = true;
    }

    CharacterStepResult {
        pose,
        xf: total_xf,
        jumped,
        landed_impact_speed,
        blocked_xy,
        hit_ceiling,
        touched_exit,
        crossed_mirror: pose.mirror != prev_mirror,
    }
}
