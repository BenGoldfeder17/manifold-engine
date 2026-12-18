//! Issue #100, review follow-up: the border noise of a floor splat layer is seeded by the layer's
//! material, not its slot, so a material that sits in layer 0 of one cell and layer 1 of its
//! neighbour keeps one weight across their shared edge.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose, World};

fn weight_of(m: u8, lw: [(u8, f32); 3]) -> f32 {
    lw.iter().filter(|e| e.0 == m).map(|e| e.1).sum()
}

/// Largest difference of material `m`'s weight along the edge between cells `a` (its east edge)
/// and `c` (its west edge).
fn worst_jump(w: &World, m: u8, a: u32, c: u32) -> f32 {
    (0..=200)
        .map(|k| {
            let y = k as f32 / 200.0;
            let left = weight_of(m, w.floor_material_weights(a, [1.0, y]).unwrap());
            let right = weight_of(m, w.floor_material_weights(c, [0.0, y]).unwrap());
            (left - right).abs()
        })
        .fold(0.0f32, f32::max)
}

fn two_cells(paints: &[(u8, [f32; 6])]) -> (World, u32, u32) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(2, 1, 0.0, 4.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 2);
    for (m, wts) in paints {
        b.paint_floor_splat(&p, *m, wts).unwrap();
    }
    let w = b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (w, p.at(0, 0), p.at(1, 0))
}

#[test]
fn same_material_in_different_layer_slots_meets_at_the_edge() {
    // Grass: cell (1,0) wholly grass (no splat), cell (0,0) grass in layer 0. Sand's 0.5 contour
    // crosses the shared edge, so sand is layer 1 on the left and layer 0 on the right.
    let (w, a, c) = two_cells(&[
        (mat::GRASS_TURF, [0.6, 1.0, 1.0, 0.6, 1.0, 1.0]),
        (mat::DESERT_SAND, [0.3, 0.3, 0.3, 0.7, 0.7, 0.7]),
    ]);
    assert_eq!(w.cells[a as usize].floor_splat.unwrap().mats, [mat::GRASS_TURF, mat::DESERT_SAND]);
    assert_eq!(w.cells[c as usize].floor_splat.unwrap().mats[0], mat::DESERT_SAND);
    for m in [mat::DESERT_SAND, mat::GRASS_TURF] {
        let jump = worst_jump(&w, m, a, c);
        assert!(jump < 1e-3, "material {m} jumps by {jump} at the shared edge");
    }
}

#[test]
fn the_edge_is_continuous_whatever_slot_each_side_uses_and_with_height_blending() {
    for blend in [0.0, 1.0] {
        for flip in [false, true] {
            let mut b = WorldBuilder::new();
            let p = b.euclidean_room(2, 1, 0.0, 4.0, mat::CONCRETE, mat::CONCRETE, mat::SKY, true, 2);
            let (first, second) =
                if flip { (mat::DESERT_SAND, mat::GRASS_TURF) } else { (mat::GRASS_TURF, mat::DESERT_SAND) };
            b.paint_floor_splat(&p, first, &[0.6, 1.0, 1.0, 0.6, 1.0, 1.0]).unwrap();
            b.paint_floor_splat(&p, second, &[0.3, 0.3, 0.3, 0.7, 0.7, 0.7]).unwrap();
            b.set_floor_height_blend(&p, blend).unwrap();
            let w = b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
            let (a, c) = (p.at(0, 0), p.at(1, 0));
            for m in [first, second] {
                let jump = worst_jump(&w, m, a, c);
                assert!(jump < 1e-3, "flip {flip} blend {blend}: material {m} jumps by {jump}");
            }
        }
    }
}
