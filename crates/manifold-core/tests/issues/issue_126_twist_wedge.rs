//! Issue #126: the wedge between two twisted terrain planes (`set_floor_heights` fits one plane
//! per cell, so neighbours differ towards the ends of a shared edge) is the entered cell's floor
//! for rays, not a riser. Real steps and wedges taller than `TWIST_RISER_MAX` stay risers.

use manifold_core::Patch;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{TWIST_RISER_MAX, mat};
use manifold_core::march::{Surf, entry_below_floor, march};
use manifold_core::solid::entry_floor_continues;
use manifold_core::world::{EdgeKind, LevelMeta, Plane, World};

/// A 2 x 1 open-sky patch whose north-east corner is raised by `lift`: the west cell stays flat,
/// the east cell's plane is twisted against it (0 at the shared edge's midpoint, `lift / 4` above
/// the west floor at its north end and as much below at its south end).
fn twisted_pair(lift: f32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 1, 0.0, 8.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    b.set_floor_heights(&p, &[0.0, 0.0, 0.0, 0.0, 0.0, lift]).unwrap();
    (b.finish(LevelMeta::default()), p)
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

#[test]
fn twist_wedge_is_floor_not_riser() {
    let (world, p) = twisted_pair(0.4);
    let (west, east) = (p.at(0, 0), p.at(1, 0));
    assert!(entry_floor_continues(&world, east, 2));
    assert!(entry_floor_continues(&world, west, 0));
    // A shallow ray along y = 0.9 crosses the shared edge 0.034 above the west floor and 0.046
    // below the east plane (0.08 there).
    let d = unit([1.0, 0.0, -0.02]);
    let hit = march(&world, west, [0.2, 0.9, 0.05], d, 20.0, 16);
    assert_eq!(hit.surf, Surf::Floor, "{hit:?}");
    assert_eq!(hit.cell, east);
    assert_eq!(hit.index, 255);
    assert!(hit.pos[0].abs() < 1.0e-5, "the hit stays on the entry edge: {hit:?}");
    assert!((hit.t - 0.8 / d[0]).abs() < 1.0e-4, "{hit:?}");
    // The east cell's floor normal: up, leaning against its slopes (+0.2, +0.2).
    assert!(hit.n[2] > 0.9 && hit.n[0] < -0.1 && hit.n[1] < -0.1, "{:?}", hit.n);
    // At the south end the east plane is lower: the ray enters above it and lands further in.
    let south = march(&world, west, [0.2, 0.1, 0.05], d, 20.0, 16);
    assert_eq!((south.surf, south.cell), (Surf::Floor, east), "{south:?}");
    assert!(south.pos[0] > 0.05, "{south:?}");
}

#[test]
fn a_real_step_is_still_a_riser() {
    for step in [0.1, 0.5] {
        let mut b = WorldBuilder::new();
        let p = b.euclidean_room(2, 1, 0.0, 8.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
        b.cell_mut(p.at(1, 0)).floor = Plane::flat(step);
        let world = b.finish(LevelMeta::default());
        assert!(!entry_floor_continues(&world, p.at(1, 0), 2), "step {step}");
        let hit = march(&world, p.at(0, 0), [0.2, 0.5, 0.05], unit([1.0, 0.0, -0.02]), 20.0, 16);
        assert_eq!(hit.surf, Surf::Riser, "step {step}: {hit:?}");
        assert_eq!((hit.cell, hit.index), (p.at(1, 0), 2), "step {step}");
        assert_eq!(hit.n, [-1.0, 0.0, 0.0], "step {step}");
    }
}

#[test]
fn a_wedge_taller_than_the_limit_is_still_a_riser() {
    // Lift 1.6: the east plane is 0.36 above the west floor at y = 0.95 and 0.08 at y = 0.6.
    let (world, p) = twisted_pair(1.6);
    let (west, east) = (p.at(0, 0), p.at(1, 0));
    let d = unit([1.0, 0.0, -0.01]);
    let tall = march(&world, west, [0.2, 0.95, 0.02], d, 20.0, 16);
    assert_eq!((tall.surf, tall.cell, tall.index), (Surf::Riser, east, 2), "{tall:?}");
    let low = march(&world, west, [0.2, 0.6, 0.02], d, 20.0, 16);
    assert_eq!((low.surf, low.cell, low.index), (Surf::Floor, east, 255), "{low:?}");
    assert_eq!(entry_below_floor(&world, east, 2, TWIST_RISER_MAX).0, Surf::Floor);
    assert_eq!(entry_below_floor(&world, east, 2, TWIST_RISER_MAX + 0.01).0, Surf::Riser);
}

#[test]
fn only_open_two_way_edges_continue_a_floor() {
    let (mut world, p) = twisted_pair(0.4);
    let (west, east) = (p.at(0, 0), p.at(1, 0));
    // The outer (unlinked) edges never do.
    assert!(!entry_floor_continues(&world, east, 0));
    assert!(!entry_floor_continues(&world, east, 7));
    assert!(!entry_floor_continues(&world, 99, 2));
    // A doorway on the edge keeps its riser (the sill is a real step in the wall).
    world.cells[east as usize].edges[2].kind = EdgeKind::Door;
    world.cells[west as usize].edges[0].kind = EdgeKind::Door;
    assert!(!entry_floor_continues(&world, east, 2));
}
