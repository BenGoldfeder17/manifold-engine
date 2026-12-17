//! Issue #94: a rising ray at or above a sky ceiling (a "lid") becomes sky right there, as
//! AGENTS.md section 2 says, also when it enters the cell above the lid from a taller neighbour.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::follow::{CAMERA_CLEARANCE, walk_segment};
use manifold_core::march::{Surf, clear_line, march};
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Plane, World};

/// Two cells joined east-west (`c0` edge 0 to `c1` edge 2) with the given ceilings.
fn pair(ceil0: (u8, f32), ceil1: (u8, f32)) -> (World, CellId, CellId) {
    let mut b = WorldBuilder::new();
    let c0 = b.add_cell();
    let c1 = b.add_cell();
    b.cell_mut(c0).ceil_mat = ceil0.0;
    b.cell_mut(c0).ceil = Plane::flat(ceil0.1);
    b.cell_mut(c1).ceil_mat = ceil1.0;
    b.cell_mut(c1).ceil = Plane::flat(ceil1.1);
    b.link(c0, 0, c1, 2, EdgeKind::Open);
    (b.finish(LevelMeta::default()), c0, c1)
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

#[test]
fn rising_ray_that_starts_above_its_lid_is_sky_at_once() {
    let (world, c0, _) = pair((mat::SKY, 1.4), (mat::CEIL_TILE, 3.0));
    let hit = march(&world, c0, [0.5, 0.5, 2.0], unit([10.0, 0.0, 1.0]), 10.0, 16);
    assert_eq!(hit.surf, Surf::Sky, "{hit:?}");
    assert_eq!(hit.cell, c0);
    assert_eq!(hit.t, 0.0);
}

#[test]
fn level_and_falling_rays_above_a_lid_are_not_stopped() {
    let (world, c0, c1) = pair((mat::SKY, 1.4), (mat::CEIL_TILE, 3.0));
    for dz in [0.0, -1.0] {
        let hit = march(&world, c0, [0.5, 0.5, 2.0], unit([10.0, 0.0, dz]), 10.0, 16);
        assert_eq!(hit.surf, Surf::Wall, "dz {dz}: {hit:?}");
        assert_eq!(hit.cell, c1, "dz {dz}");
        assert!(hit.t > 0.5, "dz {dz}: {hit:?}");
    }
}

#[test]
fn rising_ray_entering_a_lower_lid_from_a_taller_cell_is_sky_on_the_edge() {
    // The stepped (terrain-following) lid of the issue: lids at 3.0 and 1.4.
    let (world, c0, c1) = pair((mat::SKY, 3.0), (mat::SKY, 1.4));
    let d = unit([1.0, 0.0, 1.0]);
    let hit = march(&world, c0, [0.5, 0.5, 1.0], d, 60.0, 64);
    assert_eq!(hit.surf, Surf::Sky, "{hit:?}");
    assert_eq!(hit.cell, c1, "the lower lid's cell ends the ray");
    let edge_t = 0.5 / d[0];
    assert!((hit.t - edge_t).abs() < 1.0e-4, "t {} should be the edge distance {edge_t}", hit.t);
    assert!((hit.pos[2] - 1.5).abs() < 1.0e-4, "{hit:?}");
}

#[test]
fn ordinary_ceiling_neighbour_still_shows_a_soffit() {
    let (world, c0, c1) = pair((mat::SKY, 3.0), (mat::CEIL_TILE, 1.4));
    let hit = march(&world, c0, [0.5, 0.5, 1.0], unit([1.0, 0.0, 1.0]), 60.0, 64);
    assert_eq!(hit.surf, Surf::Soffit, "{hit:?}");
    assert_eq!(hit.cell, c1);
}

#[test]
fn sight_lines_follow_the_lid_rule() {
    let (world, c0, _) = pair((mat::SKY, 3.0), (mat::SKY, 1.4));
    // Below both lids: clear.
    assert!(clear_line(&world, c0, [0.5, 0.5, 0.5], [1.5, 0.5, 0.9]));
    // Rising into the lower lid's cell above its lid: ended by the sky.
    assert!(!clear_line(&world, c0, [0.5, 0.5, 1.0], [1.5, 0.5, 2.0]));
    // Falling from above the lower lid into the cell: never stopped by a lid.
    assert!(clear_line(&world, c0, [0.5, 0.5, 2.5], [1.5, 0.5, 1.0]));
}

#[test]
fn a_rising_camera_boom_is_pulled_in_by_a_lower_lid() {
    // A follow camera's legs stop at sky lids like at any ceiling: a boom that rises past the
    // lower lid ends `CAMERA_CLEARANCE` (along the lid's normal) before the edge where it enters.
    let (world, c0, c1) = pair((mat::SKY, 3.0), (mat::SKY, 1.4));
    let d = unit([1.0, 0.0, 1.0]);
    let leg = walk_segment(&world, c0, [0.5, 0.5, 1.0], d, 3.0, CAMERA_CLEARANCE).unwrap();
    assert!(leg.blocked, "{leg:?}");
    assert_eq!(leg.cell, c0);
    let want = 0.5 / d[0] - CAMERA_CLEARANCE / d[2];
    assert!((leg.reach - want).abs() < 1.0e-4, "reach {} should be {want}", leg.reach);
    // Below the lower lid the boom passes into the next cell.
    let low = walk_segment(&world, c0, [0.5, 0.5, 0.5], unit([1.0, 0.0, 0.2]), 0.8, CAMERA_CLEARANCE).unwrap();
    assert!(!low.blocked && low.cell == c1, "{low:?}");
}

/// A lid is hit by a ray that rises relative to its plane, not only by an absolutely rising one:
/// under a lid that slopes down along the ray a level (or even slightly falling) ray ends in
/// sky, and above such a lid a level ray ends in sky at once.
#[test]
fn a_sloped_lid_stops_level_and_falling_rays_that_it_descends_toward() {
    let (mut world, c0, _) = pair((mat::SKY, 1.4), (mat::SKY, 1.4));
    // Lid 1 cell high over the cell centre, falling 1 per cell toward +x.
    world.cells[c0 as usize].ceil = Plane { z: 1.0, gx: -1.0, gy: 0.0 };
    for dz in [0.0, -0.05] {
        let hit = march(&world, c0, [0.1, 0.5, 0.82], unit([1.0, 0.0, dz]), 10.0, 16);
        assert_eq!(hit.surf, Surf::Sky, "dz {dz}: {hit:?}");
        assert!(hit.t > 0.0, "dz {dz}: the lid is above the eye, so the ray flies a while first: {hit:?}");
    }
    // A level ray that starts above the sloped lid is sky at t = 0.
    let hit = march(&world, c0, [0.5, 0.5, 4.0], unit([1.0, 0.0, 0.0]), 10.0, 16);
    assert_eq!((hit.surf, hit.t), (Surf::Sky, 0.0), "{hit:?}");
    // The same level ray under a flat lid is not stopped by it.
    let (flat, f0, _) = pair((mat::SKY, 3.0), (mat::SKY, 3.0));
    let hit = march(&flat, f0, [0.1, 0.5, 0.82], unit([1.0, 0.0, 0.0]), 10.0, 16);
    assert_ne!(hit.surf, Surf::Sky, "{hit:?}");
}
