//! Regression: corner ambient must not depend on cell numbering.

use manifold_core::consts::mat;
use manifold_core::world::{EdgeKind, Light};
use manifold_core::{CellId, LevelMeta, World, WorldBuilder};
use manifold_light::{BakeConfig, bake};

/// Corridor lit-cell | middle | open-sky cell; `sky_first` controls which source gets the lower id.
fn corridor(sky_first: bool) -> (World, CellId) {
    let mut b = WorldBuilder::new();
    let (lit, sky) = if sky_first {
        let s = b.add_cell();
        let l = b.add_cell();
        (l, s)
    } else {
        let l = b.add_cell();
        let s = b.add_cell();
        (l, s)
    };
    let mid = b.add_cell();
    b.cell_mut(lit).light = Light::On;
    b.cell_mut(sky).ceil_mat = mat::SKY;
    b.link(lit, 0, mid, 2, EdgeKind::Open);
    b.link(mid, 0, sky, 2, EdgeKind::Open);
    (b.finish(LevelMeta::default()), mid)
}

#[test]
fn ambient_takes_the_brightest_source_regardless_of_cell_order() {
    let cfg = BakeConfig::default();
    let (w1, m1) = corridor(false);
    let (w2, m2) = corridor(true);
    let a1 = bake(&w1, &cfg).ambient[m1 as usize];
    let a2 = bake(&w2, &cfg).ambient[m2 as usize];
    for k in 0..4 {
        assert!((a1[k] - a2[k]).abs() < 1e-6, "corner {k}: {a1:?} vs {a2:?}");
    }
}
