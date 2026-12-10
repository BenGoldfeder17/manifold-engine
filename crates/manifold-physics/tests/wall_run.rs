//! Opt-in wall-running (issue 28): airborne next to a wall, moving along it above a minimum
//! speed, the character keeps height for a limited time.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_physics::{CharacterMoveCmd, CharacterPhysics, step_character_physics};

const DT: f32 = 1.0 / 60.0;
const R: f32 = 0.18;

/// A straight 12-cell corridor, one cell wide, open sky: long walls to the north and south.
fn corridor() -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(12, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta::default())
}

/// Jump at frame 0 while sprinting east right next to the south wall; returns
/// `(frames airborne, x travelled before landing, samples every 10 frames)`.
fn jump_along_the_south_wall(world: &World, phys: &mut CharacterPhysics) -> (usize, f32, Vec<[u32; 3]>) {
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    phys.vel = [3.15, 0.0, 0.0];
    let mut samples = Vec::new();
    let mut air = 0usize;
    for i in 0..600 {
        let cmd = CharacterMoveCmd {
            wish_vel_xy: [3.15, 0.0],
            jump_pressed: i == 0,
            radius: R,
            ..CharacterMoveCmd::default()
        };
        pose = step_character_physics(world, pose, phys, &cmd, DT).pose;
        if i % 10 == 0 {
            samples.push([
                (pose.cell as f32 + pose.x).to_bits(),
                pose.y.to_bits(),
                phys.z.to_bits(),
            ]);
        }
        if phys.grounded && i > 3 {
            break;
        }
        air += 1;
    }
    (air, pose.cell as f32 + pose.x, samples)
}


/// Trajectory of the scripted jump with the option off, recorded on the engine before wall-running
/// existed (x travelled = cell + x, y, z as `f32` bits, every 10 frames).
const BASELINE: [[u32; 3]; 7] = [
    [0x3f0d70a4, 0x3e8a3d71, 0x3d21ac2c],
    [0x3f89eb86, 0x3e8a3d71, 0x3eb7ee87],
    [0x3fcd1eba, 0x3e8a3d71, 0x3f0af27e],
    [0x400828f7, 0x3e8a3d71, 0x3f170c71],
    [0x4029c291, 0x3e8a3d71, 0x3f004518],
    [0x404b5c2b, 0x3e8a3d71, 0x3e9d96e0],
    [0x406cf5c5, 0x3e8a3d71, 0x3ddcc1e7],
];

#[test]
fn with_the_option_off_the_trajectory_is_bit_identical_to_the_recorded_one() {
    let w = corridor();
    let mut phys = CharacterPhysics::default();
    assert!(!phys.wall_run_enabled, "off by default");
    let (air, _, samples) = jump_along_the_south_wall(&w, &mut phys);
    assert_eq!(air, 66);
    assert_eq!(samples, BASELINE.to_vec());
    assert!(!phys.wall_running);
}

#[test]
fn with_the_option_on_a_jump_along_a_wall_travels_clearly_farther() {
    let w = corridor();
    let mut off = CharacterPhysics::default();
    let (air_off, x_off, _) = jump_along_the_south_wall(&w, &mut off);
    let mut on = CharacterPhysics {
        wall_run_enabled: true,
        ..CharacterPhysics::default()
    };
    let (air_on, x_on, _) = jump_along_the_south_wall(&w, &mut on);
    assert!(air_on > air_off + 30, "airborne {air_on} vs {air_off} frames");
    assert!(x_on > x_off + 1.5, "travelled {x_on} vs {x_off}");
}

/// Run `frames` of the scripted jump with the option on; returns the state after them.
fn run_frames(world: &World, pose: Pose, phys: &mut CharacterPhysics, wish: [f32; 2], frames: usize) -> Pose {
    let mut pose = pose;
    let was_grounded = phys.grounded;
    for i in 0..frames {
        let cmd = CharacterMoveCmd {
            wish_vel_xy: wish,
            jump_pressed: i == 0 && was_grounded,
            radius: R,
            ..CharacterMoveCmd::default()
        };
        pose = step_character_physics(world, pose, phys, &cmd, DT).pose;
    }
    pose
}

fn runner() -> CharacterPhysics {
    CharacterPhysics {
        wall_run_enabled: true,
        vel: [3.15, 0.0, 0.0],
        ..CharacterPhysics::default()
    }
}

#[test]
fn the_side_of_the_wall_is_reported_for_walls_on_the_right_and_the_left() {
    let w = corridor();
    // Heading east: the south wall is on the right, the north wall on the left.
    let mut p = runner();
    run_frames(&w, Pose::new(0, 0.5, 0.27, 0.0), &mut p, [3.15, 0.0], 12);
    assert!(p.wall_running && p.wall_run_side > 0.0, "south wall: right, side {}", p.wall_run_side);
    let mut p = runner();
    run_frames(&w, Pose::new(0, 0.5, 0.73, 0.0), &mut p, [3.15, 0.0], 12);
    assert!(p.wall_running && p.wall_run_side < 0.0, "north wall: left, side {}", p.wall_run_side);
}

#[test]
fn in_a_mirrored_chart_the_screen_side_is_swapped() {
    let w = corridor();
    let mut p = runner();
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    pose.mirror = true;
    run_frames(&w, pose, &mut p, [3.15, 0.0], 12);
    assert!(p.wall_running);
    assert!(p.wall_run_side < 0.0, "mirrored: the south wall appears on the left, side {}", p.wall_run_side);
}

#[test]
fn the_run_ends_on_timeout_and_cannot_be_chained_on_the_same_wall() {
    let w = corridor();
    let mut p = CharacterPhysics {
        wall_run_max_time: 0.5,
        ..runner()
    };
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 12);
    assert!(p.wall_running);
    // After the time budget it ends although contact and speed remain, and it does not restart.
    for _ in 0..40 {
        pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 1);
        if p.grounded {
            break;
        }
    }
    let mut restarted = false;
    for _ in 0..60 {
        if p.grounded {
            break;
        }
        pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 1);
        restarted |= p.wall_running;
    }
    assert!(!restarted, "no second run on the same wall in the same airtime");
}

#[test]
fn the_run_ends_when_the_character_slows_down() {
    let w = corridor();
    let mut p = runner();
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 8);
    assert!(p.wall_running);
    for _ in 0..90 {
        pose = run_frames(&w, pose, &mut p, [0.0, 0.0], 1);
    }
    assert!(!p.wall_running, "stopped pushing: the run ended");
    let _ = pose;
}

#[test]
fn landing_ends_the_run_and_restores_the_budget() {
    let w = corridor();
    let mut p = runner();
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    for _ in 0..400 {
        pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 1);
        if p.grounded && !p.wall_running {
            break;
        }
    }
    assert!(p.grounded && !p.wall_running);
    assert!(p.wall_run_wall.is_none(), "budget reset on landing");
}

#[test]
fn a_wall_jump_leaves_the_wall_and_ends_the_run() {
    let w = corridor();
    let mut p = runner();
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 10);
    assert!(p.wall_running);
    let cmd = CharacterMoveCmd {
        wish_vel_xy: [3.15, 0.0],
        jump_pressed: true,
        radius: R,
        ..CharacterMoveCmd::default()
    };
    let r = step_character_physics(&w, pose, &mut p, &cmd, DT);
    assert!(r.wall_jumped);
    assert!(!p.wall_running);
    assert!(p.vel[1] > 1.0, "kicked off the south wall, towards +y: {:?}", p.vel);
}

/// Strip A (3 x 1) whose east edge is glued to the south edge of strip B (1 x 6): a quarter turn,
/// A's south wall continues as B's east wall.
fn bent_corridor(flip: bool) -> World {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(3, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let c = b.euclidean_room(1, 6, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link_ex(a.at(2, 0), 0, c.at(0, 0), 3, manifold_core::world::EdgeKind::Open, flip, 0.0);
    b.finish(LevelMeta::default())
}

#[test]
fn the_run_survives_a_rotated_portal_and_keeps_its_side() {
    let w = bent_corridor(false);
    let mut p = runner();
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    let mut crossed_while_running = false;
    for _ in 0..200 {
        pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 1);
        if pose.cell == 3 {
            crossed_while_running = p.wall_running;
            break;
        }
    }
    assert!(crossed_while_running, "still wall-running after the portal, cell {}", pose.cell);
    assert!(p.wall_run_side > 0.0, "the wall stays on the right, side {}", p.wall_run_side);
    let n = p.wall_run_wall.expect("latched wall");
    assert!(n[0].abs() > 0.9 && n[1].abs() < 0.1, "normal turned with the chart: {n:?}");
}


#[test]
fn turning_the_option_off_during_a_run_ends_it() {
    let w = corridor();
    let mut p = runner();
    let mut pose = Pose::new(0, 0.5, 0.27, 0.0);
    pose = run_frames(&w, pose, &mut p, [3.15, 0.0], 10);
    assert!(p.wall_running);
    p.wall_run_enabled = false;
    run_frames(&w, pose, &mut p, [3.15, 0.0], 1);
    assert!(!p.wall_running && p.wall_run_side == 0.0, "run cleared when the option is off");
}
