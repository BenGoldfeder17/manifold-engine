//! Wall-running through `GameSession`: the camera leans away from the wall, also in mirrored
//! charts, and nothing changes while the option is off (issue 28).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

/// A 12-cell corridor; the player starts at `(0.5, y)` heading east.
fn session(y: f32, mirror: bool, wall_run: bool) -> GameSession {
    let mut b = WorldBuilder::new();
    b.euclidean_room(12, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let mut spawn = Pose::new(0, 0.5, y, 0.0);
    spawn.mirror = mirror;
    let w = b.finish(LevelMeta {
        spawn,
        ..LevelMeta::default()
    });
    let mut s = GameSession::new(w, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.player.phys.wall_run_enabled = wall_run;
    s.player.phys.vel = [3.15, 0.0, 0.0];
    s
}

fn run(s: &mut GameSession, frames: usize) {
    for i in 0..frames {
        let input = PlayerInput {
            move_forward: 1.0,
            sprint: true,
            jump: i == 0,
            ..PlayerInput::default()
        };
        s.step(&input, DT);
    }
}

fn roll(s: &GameSession) -> f32 {
    s.player.camera(&s.world).roll
}

#[test]
fn the_camera_leans_left_for_a_wall_on_the_right_and_right_for_a_wall_on_the_left() {
    // South wall = on the right when heading east: the view rolls positive (leans away, left).
    let mut s = session(0.27, false, true);
    run(&mut s, 30);
    assert!(s.player.phys.wall_running);
    assert!(roll(&s) > 0.05, "right wall: roll {}", roll(&s));
    assert!(roll(&s) <= manifold_gameplay::CharacterController::WALL_LEAN_MAX + 0.02);
    // North wall = on the left.
    let mut s = session(0.73, false, true);
    run(&mut s, 30);
    assert!(s.player.phys.wall_running);
    assert!(roll(&s) < -0.05, "left wall: roll {}", roll(&s));
}

#[test]
fn in_a_mirrored_chart_the_lean_follows_the_screen_side() {
    // Same chart position and heading, but mirrored: the south wall appears on the left.
    let mut s = session(0.27, true, true);
    run(&mut s, 30);
    assert!(s.player.phys.wall_running);
    assert!(roll(&s) < -0.05, "mirrored: roll {}", roll(&s));
    assert!(s.player.camera(&s.world).mirror);
}

#[test]
fn the_lean_eases_back_to_level_after_the_run() {
    let mut s = session(0.27, false, true);
    run(&mut s, 30);
    assert!(roll(&s) > 0.05);
    // Land and stand still: the lean decays to zero (the grounded view bob is a different term).
    let idle = PlayerInput::default();
    for _ in 0..400 {
        s.step(&idle, DT);
    }
    assert!(s.player.phys.grounded && !s.player.phys.wall_running);
    assert_eq!(s.player.wall_lean, 0.0);
}

#[test]
fn with_the_option_off_there_is_no_lean_and_no_wall_run() {
    let mut s = session(0.27, false, false);
    run(&mut s, 30);
    assert!(!s.player.phys.wall_running);
    assert_eq!(s.player.wall_lean, 0.0);
    assert_eq!(roll(&s), 0.0, "airborne roll is exactly the old value (0)");
}
