//! `motion::centre_crosses_no_return` is public: the test every walking or rolling body (the
//! player controller, rigid bodies, `try_move`) uses to stop at the arrival side of a one-way
//! portal.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::motion::centre_crosses_no_return;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose, World};

fn room(b: &mut WorldBuilder, w: u32) -> Patch {
    b.euclidean_room(w, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

/// Rooms A and B (3x1 each), with a one-way portal from A's east end into B's west end.
fn one_way_rooms() -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let a = room(&mut b, 3);
    let bp = room(&mut b, 3);
    b.link_one_way(a.at(2, 0), 0, bp.at(0, 0), 2, EdgeKind::Door, false, 0.0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(a.at(1, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    (world, a, bp)
}

#[test]
fn centre_crosses_no_return_is_public_and_safe() {
    let (world, a, bp) = one_way_rooms();
    assert!(world.cell(bp.at(0, 0)).edges[2].no_return, "B's west edge is the arrival side");

    // Just past the arrival edge (B's west edge) into A: refused.
    assert!(centre_crosses_no_return(&world, bp.at(0, 0), [-0.01, 0.5]));
    // From B's middle cell, through B's first cell and past the arrival edge (the crossings are
    // followed); stopping short of it in B's first cell is allowed.
    assert!(centre_crosses_no_return(&world, bp.at(1, 0), [-1.2, 0.5]));
    assert!(!centre_crosses_no_return(&world, bp.at(1, 0), [-0.6, 0.5]));

    // Just past the departure edge (A's east edge) into B: allowed.
    assert!(!centre_crosses_no_return(&world, a.at(2, 0), [1.01, 0.5]));
    // Inside a cell, and across an ordinary two-way edge inside a room: allowed.
    assert!(!centre_crosses_no_return(&world, bp.at(0, 0), [0.02, 0.5]));
    assert!(!centre_crosses_no_return(&world, bp.at(0, 0), [1.2, 0.5]));
    // Past a plain wall (unlinked): not a no-return crossing.
    assert!(!centre_crosses_no_return(&world, bp.at(0, 0), [0.5, -0.2]));

    // A cell outside the world is no crossing and no panic.
    assert!(!centre_crosses_no_return(&world, world.len() as u32, [-0.5, 0.5]));
    assert!(!centre_crosses_no_return(&world, u32::MAX, [0.5, 0.5]));
}
