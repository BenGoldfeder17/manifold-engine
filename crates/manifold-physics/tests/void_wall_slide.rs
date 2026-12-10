//! The wall-slide cap (`vel[2] = -1.2` next to a wall) must not let a player slide down a cliff
//! over a void cell or below the kill plane (issue 36).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{flag, mat};
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use manifold_physics::{CharacterMoveCmd, CharacterPhysics, step_character_physics};

/// An island (floor 0) whose east edge opens onto a deep room (floor -8): a cliff face.
fn cliff_world(void: bool, kill_z: Option<f32>) -> (World, u32) {
    let mut b = WorldBuilder::new();
    let island = b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let pit = b.euclidean_room(1, 1, -8.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link(island.at(0, 0), 0, pit.at(0, 0), 2, EdgeKind::Open);
    if void {
        b.cell_mut(pit.at(0, 0)).flags |= flag::VOID;
    }
    let w = b.finish(LevelMeta {
        kill_z,
        ..LevelMeta::default()
    });
    (w, pit.at(0, 0))
}

/// Vertical speed after one step of a character falling next to the cliff face, 1 m below the lip.
fn fall_speed_next_to_cliff(world: &World, pit: u32) -> f32 {
    let mut phys = CharacterPhysics {
        z: -1.0,
        vel: [0.0, 0.0, -3.0],
        grounded: false,
        ..CharacterPhysics::default()
    };
    // x = 0.2: the probe just outside the body reaches into the island cell, whose floor is a cliff.
    let pose = Pose::new(pit, 0.2, 0.5, 0.0);
    let cmd = CharacterMoveCmd {
        radius: 0.18,
        ..CharacterMoveCmd::default()
    };
    step_character_physics(world, pose, &mut phys, &cmd, 1.0 / 60.0);
    phys.vel[2]
}

#[test]
fn the_wall_slide_cap_still_applies_on_an_ordinary_cliff() {
    let (w, pit) = cliff_world(false, None);
    let v = fall_speed_next_to_cliff(&w, pit);
    assert!((v + 1.2).abs() < 1e-4, "existing behaviour: capped at -1.2, got {v}");
}

#[test]
fn no_wall_slide_over_a_void_cell() {
    let (w, pit) = cliff_world(true, None);
    let v = fall_speed_next_to_cliff(&w, pit);
    assert!(v < -3.0, "falls freely over a void cell, got {v}");
}

#[test]
fn no_wall_slide_below_the_kill_plane() {
    let (w, pit) = cliff_world(false, Some(-0.5));
    let v = fall_speed_next_to_cliff(&w, pit);
    assert!(v < -3.0, "falls freely below the kill plane, got {v}");
    // Above the plane the cap is unchanged.
    let (w, pit) = cliff_world(false, Some(-5.0));
    let v = fall_speed_next_to_cliff(&w, pit);
    assert!((v + 1.2).abs() < 1e-4, "above the plane: capped, got {v}");
}
