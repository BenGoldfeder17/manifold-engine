//! Terrain risers take the higher cell's `wall_mat` (issue #127): the rule the docs state, pinned
//! on the CPU ray walk (the shader gives risers `cell_wall_mat` of the hit cell), and the builder
//! helper that copies floor materials into `wall_mat`.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::march::{Surf, march};
use manifold_core::world::{LevelMeta, Plane, Pose, World};

fn finish(b: WorldBuilder, p: &Patch) -> World {
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

#[test]
fn a_riser_is_reported_in_the_higher_cell() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 1, 0.0, 3.0, mat::GRASS_TURF, mat::PLASTER, mat::SKY, true, 1);
    let (low, high) = (p.at(0, 0), p.at(1, 0));
    b.cell_mut(high).floor = Plane::flat(0.2);
    b.cell_mut(low).wall_mat = mat::CONCRETE;
    b.cell_mut(high).wall_mat = mat::ASPHALT;
    let w = finish(b, &p);
    // A level ray from the low cell, below the step's top, heading east.
    let hit = march(&w, low, [0.5, 0.5, 0.1], [1.0, 0.0, 0.0], 10.0, 16);
    assert_eq!(hit.surf, Surf::Riser, "{hit:?}");
    assert_eq!(hit.cell, high, "the riser belongs to the cell whose floor is the top of the step");
    assert_eq!(w.cell(hit.cell).wall_mat, mat::ASPHALT, "so it is drawn with that cell's wall_mat");
    // Above the step the same ray passes on.
    let over = march(&w, low, [0.5, 0.5, 0.3], [1.0, 0.0, 0.0], 10.0, 16);
    assert_ne!(over.surf, Surf::Riser, "{over:?}");
}

#[test]
fn match_wall_mats_to_floor_copies_floor_materials() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 2, 0.0, 3.0, mat::GRASS_TURF, mat::PLASTER, mat::SKY, true, 1);
    let other = b.euclidean_room(1, 1, 0.0, 1.4, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 2);
    b.cell_mut(p.at(1, 0)).floor_mat = mat::ASPHALT;
    b.cell_mut(p.at(2, 0)).floor_mat = mat::SKY;
    b.cell_mut(p.at(0, 1)).wall_mat = mat::GRASS_TURF;
    // Four of the six cells change: one already matches, one has a sky floor.
    assert_eq!(b.match_wall_mats_to_floor(&p), 4);
    for y in 0..2 {
        for x in 0..3 {
            let c = b.cell(p.at(x, y));
            if (x, y) == (2, 0) {
                assert_eq!(c.wall_mat, mat::PLASTER, "a sky floor is skipped");
            } else {
                assert_eq!(c.wall_mat, c.floor_mat, "cell ({x}, {y})");
            }
        }
    }
    assert_eq!(b.cell(other.at(0, 0)).wall_mat, mat::PLASTER, "cells outside the patch are untouched");
    assert_eq!(b.match_wall_mats_to_floor(&p), 0, "a second call changes nothing");
    let past = Patch { base: p.base, w: 100, h: 100 };
    assert_eq!(b.match_wall_mats_to_floor(&past), 0, "a patch past the builder changes nothing");
}
