//! `WorldBuilder::set_ceil_heights` (issue #128): ceiling planes and sky lids fitted from a
//! corner height field, the ceiling twin of `set_floor_heights`.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::validate;
use manifold_core::world::{LevelMeta, Plane, Pose, World};

fn room(w: u32, h: u32, ceil_z: f32, open_sky: bool) -> (WorldBuilder, Patch) {
    let mut b = WorldBuilder::new();
    let ceil_mat = if open_sky { mat::SKY } else { mat::CEIL_TILE };
    let p = b.euclidean_room(w, h, 0.0, ceil_z, mat::CONCRETE, mat::PLASTER, ceil_mat, open_sky, 2);
    (b, p)
}

fn finish(b: WorldBuilder, p: &Patch) -> World {
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn field(w: u32, h: u32, f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
    (0..=h).flat_map(|j| (0..=w).map(move |i| (i, j))).map(|(i, j)| f(i as f32, j as f32)).collect()
}

#[test]
fn plane_from_corners_is_exact_for_planar_quads() {
    let want = Plane::sloped(1.5, 0.25, -0.5);
    let got = Plane::from_corners(want.at(0.0, 0.0), want.at(1.0, 0.0), want.at(0.0, 1.0), want.at(1.0, 1.0));
    assert!((got.z - want.z).abs() < 1e-6 && (got.gx - want.gx).abs() < 1e-6 && (got.gy - want.gy).abs() < 1e-6);
    // A twisted quad: edge midpoints are the means of their two corners.
    let (sw, se, nw, ne) = (0.0, 1.0, 0.5, 3.0);
    let t = Plane::from_corners(sw, se, nw, ne);
    for (x, y, mid) in [
        (0.5, 0.0, (sw + se) / 2.0),
        (0.5, 1.0, (nw + ne) / 2.0),
        (0.0, 0.5, (sw + nw) / 2.0),
        (1.0, 0.5, (se + ne) / 2.0),
    ] {
        assert!((t.at(x, y) - mid).abs() < 1e-6, "midpoint ({x}, {y})");
    }
}

#[test]
fn a_planar_field_gives_exact_continuous_ceilings() {
    let (mut b, p) = room(4, 3, 2.0, false);
    let f = |x: f32, y: f32| 2.0 + 0.25 * x - 0.1 * y;
    let floors_before: Vec<Plane> = (0..12).map(|i| b.cell(p.base + i).floor).collect();
    b.set_ceil_heights(&p, &field(4, 3, f)).unwrap();
    for y in 0..3u32 {
        for x in 0..4u32 {
            let c = b.cell(p.at(x, y));
            for (px, py) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.3, 0.8)] {
                let want = f(x as f32 + px, y as f32 + py);
                assert!((c.ceil.at(px, py) - want).abs() < 1e-5, "cell ({x}, {y}) at ({px}, {py})");
            }
            assert_eq!(c.ceil_mat, mat::CEIL_TILE, "ceil_mat untouched");
        }
    }
    let floors_after: Vec<Plane> = (0..12).map(|i| b.cell(p.base + i).floor).collect();
    assert_eq!(floors_before, floors_after, "floors are not moved");
    let report = validate(&finish(b, &p));
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

#[test]
fn twisted_quads_agree_at_edge_midpoints() {
    let (mut b, p) = room(3, 3, 4.0, true);
    let f = |x: f32, y: f32| 4.0 + 0.3 * x * y + 0.2 * (x * 1.7).sin();
    b.set_ceil_heights(&p, &field(3, 3, f)).unwrap();
    for y in 0..3u32 {
        for x in 0..2u32 {
            let (a, c) = (b.cell(p.at(x, y)).ceil, b.cell(p.at(x + 1, y)).ceil);
            assert!((a.at(1.0, 0.5) - c.at(0.0, 0.5)).abs() < 1e-5, "east edge of ({x}, {y})");
        }
    }
    for y in 0..2u32 {
        for x in 0..3u32 {
            let (a, c) = (b.cell(p.at(x, y)).ceil, b.cell(p.at(x, y + 1)).ceil);
            assert!((a.at(0.5, 1.0) - c.at(0.5, 0.0)).abs() < 1e-5, "north edge of ({x}, {y})");
        }
    }
}

#[test]
fn errors_change_nothing() {
    let (mut b, p) = room(2, 2, 2.0, false);
    let before = b.cells.clone();
    let good = field(2, 2, |_, _| 2.5);

    let e = b.set_ceil_heights(&p, &good[..8]).unwrap_err();
    assert!(e.starts_with("set_ceil_heights: 8 heights for a 2x2 patch"), "{e}");
    let mut nan = good.clone();
    nan[4] = f32::NAN;
    let e = b.set_ceil_heights(&p, &nan).unwrap_err();
    assert!(e.contains("corner (1, 1) is NaN"), "{e}");
    let past = Patch { base: p.base, w: 2, h: 3 };
    let e = b.set_ceil_heights(&past, &field(2, 3, |_, _| 2.5)).unwrap_err();
    assert!(e.contains("reaches past the builder's 4 cells"), "{e}");
    // The north row of corners dips to 0.2 above the floor: the whole call is refused, including
    // the south cells, which would be fine on their own.
    let mut low = good.clone();
    low[6..9].fill(0.2);
    let e = b.set_ceil_heights(&p, &low).unwrap_err();
    assert!(e.starts_with("set_ceil_heights: cell") && e.contains("at least 0.3 are needed"), "{e}");
    assert_eq!(b.cells, before, "a refused call changed a cell");

    b.set_ceil_heights(&p, &good).unwrap();
    assert!(b.cells.iter().all(|c| c.ceil == Plane::flat(2.5)));
}

#[test]
fn sky_lids_have_no_clearance_limit() {
    let (mut b, p) = room(2, 1, 3.0, true);
    // A sky lid that slopes down to the ground at the east side.
    b.set_ceil_heights(&p, &field(2, 1, |x, _| 3.0 - 1.5 * x)).unwrap();
    assert_eq!(b.cell(p.at(1, 0)).ceil, Plane::sloped(0.75, -1.5, 0.0));
    assert_eq!(b.cell(p.at(1, 0)).ceil_mat, mat::SKY);
    // The floor twin still reports its own name and sees the new ceilings.
    let (mut b, p) = room(1, 1, 1.0, false);
    let e = b.set_floor_heights(&p, &[0.9; 4]).unwrap_err();
    assert!(e.starts_with("set_floor_heights: cell 0 (patch (0, 0)) would have 0.100 cells under its ceiling"), "{e}");
}
