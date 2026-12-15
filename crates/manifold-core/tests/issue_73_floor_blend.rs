//! Floor blends and terrain helpers (issue #73): a second floor material on one side of a
//! straight line through a cell, packed into the GPU cell record and read back exactly as the
//! shader reads it; corner height fields fitted to per-cell floor planes; and road bands painted
//! along a polyline, with blend lines on the cells the band's edge crosses.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cell, unpack_floor_blend_t};
use manifold_core::world::{FloorBlend, LevelMeta, Plane, Pose, World};
use manifold_core::{Rng, validate};

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The definition in `FloorBlend`'s doc: signed distance `d` of cell-local `p` from the line.
fn signed_d(b: &FloorBlend, p: [f32; 2]) -> f32 {
    (p[0] - 0.5) * b.angle.cos() + (p[1] - 0.5) * b.angle.sin() - b.offset
}

/// One-cell world whose cell carries `blend`.
fn one_cell(blend: Option<FloorBlend>) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(1, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 1);
    b.cell_mut(r.at(0, 0)).floor_blend = blend;
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

#[test]
fn pack_matches_definition() {
    let bake = LightBake::flat(1, 0.3);
    let plain = pack_cell(&one_cell(None), &bake, 0);
    assert_eq!(plain.floor_blend[..3], [0; 3], "a cell without a blend packs to zeros");
    let mut rng = Rng::new(73);
    let mut checked = 0;
    for &angle in &[0.0f32, 0.7, std::f32::consts::FRAC_PI_2, 2.5, -1.2, std::f32::consts::PI] {
        for &offset in &[0.0f32, 0.2, -0.35] {
            for &width in &[0.0f32, 0.05, 0.25, 0.5] {
                let blend = FloorBlend { mat: mat::GRASS_TURF, angle, offset, width };
                assert!(blend.check().is_ok(), "{blend:?}");
                let g = pack_cell(&one_cell(Some(blend)), &bake, 0);
                // Only the blend words (x..z) change; uv_origin in w stays untouched.
                let mut rest = g;
                rest.floor_blend[..3].fill(0);
                assert_eq!(rest, plain, "{blend:?} changed other words of the record");
                assert_eq!(g.floor_blend[0] & 0xFF, mat::GRASS_TURF as u32);
                assert_ne!(g.floor_blend[0] & 0x100, 0, "enabled bit");
                assert_eq!(g.floor_blend[0] & 0xFF00_FE00, 0, "reserved bits of x");
                assert_eq!(g.floor_blend[3], plain.floor_blend[3], "uv_origin w unchanged");
                for _ in 0..100 {
                    let p = [rng.f32(), rng.f32()];
                    let d = signed_d(&blend, p);
                    let t = unpack_floor_blend_t(&g, p);
                    assert!((0.0..=1.0).contains(&t), "{blend:?} at {p:?}: t = {t}");
                    if d.abs() > 1.0e-3 {
                        assert_eq!(t > 0.5, d > 0.0, "{blend:?} at {p:?}: side (d = {d}, t = {t})");
                    }
                    let want = if width > 0.0 {
                        smoothstep(-0.5 * width, 0.5 * width, d)
                    } else if d > 0.0 {
                        1.0
                    } else {
                        0.0
                    };
                    if width > 0.0 || d.abs() > 1.0e-3 {
                        assert!((t - want).abs() <= 0.01, "{blend:?} at {p:?}: t = {t}, definition {want}");
                    }
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 6 * 3 * 4 * 100);

    // Blends that fail `check` pack to all zeros and are drawn without a blend.
    let ok = FloorBlend { mat: mat::GRASS_TURF, angle: 0.3, offset: 0.1, width: 0.2 };
    let bad = [
        FloorBlend { width: 0.6, ..ok },
        FloorBlend { width: -0.1, ..ok },
        FloorBlend { width: f32::NAN, ..ok },
        FloorBlend { angle: f32::NAN, ..ok },
        FloorBlend { offset: f32::INFINITY, ..ok },
        FloorBlend { angle: f32::NEG_INFINITY, ..ok },
    ];
    for blend in bad {
        assert!(blend.check().is_err(), "{blend:?} passes check");
        let g = pack_cell(&one_cell(Some(blend)), &bake, 0);
        assert_eq!(g.floor_blend[..3], [0; 3], "{blend:?} packs to non-zero words");
        assert_eq!(unpack_floor_blend_t(&g, [0.9, 0.5]), 0.0);
    }
    // `width` may be left out in data; it defaults to a sharp edge.
    let parsed: FloorBlend = serde_json::from_str(r#"{"mat": 29, "angle": 1.0, "offset": 0.0}"#).unwrap();
    assert_eq!(parsed, FloorBlend { mat: 29, angle: 1.0, offset: 0.0, width: 0.0 });
}

#[test]
fn cells_without_blends_serialize_as_before() {
    let w = one_cell(None);
    let json = serde_json::to_string(&w.cells[0]).unwrap();
    assert!(!json.contains("floor_blend"), "{json}");
    let back: manifold_core::world::Cell = serde_json::from_str(&json).unwrap();
    assert_eq!(back, w.cells[0]);
    let blend = FloorBlend { mat: mat::ASPHALT, angle: 0.5, offset: -0.1, width: 0.05 };
    let w = one_cell(Some(blend));
    let back: manifold_core::world::Cell = serde_json::from_str(&serde_json::to_string(&w.cells[0]).unwrap()).unwrap();
    assert_eq!(back.floor_blend, Some(blend));
}

/// A `w x h` room with a high ceiling; returns the builder and its patch.
fn room(w: u32, h: u32, ceil_z: f32, open_sky: bool) -> (WorldBuilder, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, ceil_z, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, open_sky, 2);
    (b, p)
}

fn finish(b: WorldBuilder, p: &Patch) -> World {
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

#[test]
fn set_floor_heights_fits_planes() {
    let (mut b, p) = room(4, 4, 2.0, false);
    let h = |i: u32, j: u32| 0.1 + 0.05 * i as f32 - 0.03 * j as f32;
    let heights: Vec<f32> = (0..5u32).flat_map(|j| (0..5u32).map(move |i| h(i, j))).collect();
    b.set_floor_heights(&p, &heights).expect("planar heights fit");
    for y in 0..4 {
        for x in 0..4 {
            let f = b.cell(p.at(x, y)).floor;
            for (cx, cy) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
                let got = f.at(cx as f32, cy as f32);
                let want = h(x + cx, y + cy);
                assert!((got - want).abs() <= 1.0e-5, "cell ({x},{y}) corner ({cx},{cy}): {got} vs {want}");
            }
        }
    }
    let world = finish(b.clone(), &p);
    let rep = validate(&world);
    assert!(rep.ok(), "{:?}", rep.errors);

    // Twisted quads: edge midpoints of neighbouring cells still agree.
    let mut rng = Rng::new(7);
    let bumpy: Vec<f32> = (0..25).map(|_| rng.range_f32(-0.1, 0.1)).collect();
    b.set_floor_heights(&p, &bumpy).expect("bumpy heights fit");
    for y in 0..4 {
        for x in 0..4 {
            let f = b.cell(p.at(x, y)).floor;
            if x + 1 < 4 {
                let g = b.cell(p.at(x + 1, y)).floor;
                assert!((f.at(1.0, 0.5) - g.at(0.0, 0.5)).abs() <= 1.0e-5, "east midpoint of ({x},{y})");
            }
            if y + 1 < 4 {
                let g = b.cell(p.at(x, y + 1)).floor;
                assert!((f.at(0.5, 1.0) - g.at(0.5, 0.0)).abs() <= 1.0e-5, "north midpoint of ({x},{y})");
            }
        }
    }

    // Bad input is an error and changes nothing.
    let before: Vec<Plane> = p.cells().map(|c| b.cell(c).floor).collect();
    let floors = |b: &WorldBuilder| p.cells().map(|c| b.cell(c).floor).collect::<Vec<Plane>>();
    assert!(b.set_floor_heights(&p, &heights[..24]).is_err(), "wrong length");
    assert!(b.set_floor_heights(&p, &[0.0; 26]).is_err(), "wrong length");
    let mut nan = heights.clone();
    nan[12] = f32::NAN;
    assert!(b.set_floor_heights(&p, &nan).is_err(), "non-finite height");
    // Cell (2, 2) lifted to 1.8 leaves 0.2 under its 2.0 ceiling.
    let mut crush = heights.clone();
    for (i, j) in [(2, 2), (3, 2), (2, 3), (3, 3)] {
        crush[j * 5 + i] = 1.8;
    }
    let err = b.set_floor_heights(&p, &crush).expect_err("crushed clearance");
    assert!(err.contains("clearance") || err.contains("ceiling"), "{err}");
    assert_eq!(floors(&b), before, "a failed call changed floors");
    let outside = Patch { base: p.base + 10, w: 4, h: 4 };
    assert!(b.set_floor_heights(&outside, &heights).is_err(), "patch past the builder's cells");
    assert_eq!(floors(&b), before);

    // Sky cells have no ceiling to crush.
    let (mut sky, sp) = room(4, 4, 2.0, true);
    sky.set_floor_heights(&sp, &crush).expect("open sky has no clearance limit");
}

/// True distance of patch point `p` from the quarter circle of radius 6 about the origin (every
/// patch point lies in the quarter's angular range, so it is `| |p| - 6 |`).
fn arc_dist(p: [f32; 2]) -> f32 {
    ((p[0] * p[0] + p[1] * p[1]).sqrt() - 6.0).abs()
}

#[test]
fn paint_floor_band_follows_a_curve() {
    const HW: f32 = 1.5;
    let (mut b, p) = room(12, 12, 2.0, true);
    let line: Vec<[f32; 2]> = (0..=48)
        .map(|k| {
            let a = k as f32 / 48.0 * std::f32::consts::FRAC_PI_2;
            [6.0 * a.cos(), 6.0 * a.sin()]
        })
        .collect();
    let changed = b.paint_floor_band(&p, &line, HW, mat::ASPHALT);
    let (mut inside, mut edge, mut outside, mut blended) = (0, 0, 0, 0);
    let mut differs = 0;
    for y in 0..12 {
        for x in 0..12 {
            let c = b.cell(p.at(x, y));
            if c.floor_mat != mat::CONCRETE || c.floor_blend.is_some() {
                differs += 1;
            }
            // Range of the true distance over the cell's square, from a dense sample.
            let (mut lo, mut hi) = (f32::MAX, 0.0f32);
            for k in 0..33 * 33 {
                let q = [x as f32 + (k % 33) as f32 / 32.0, y as f32 + (k / 33) as f32 / 32.0];
                lo = lo.min(arc_dist(q));
                hi = hi.max(arc_dist(q));
            }
            let at = (x, y);
            if hi <= HW - 0.05 {
                inside += 1;
                assert_eq!((c.floor_mat, c.floor_blend), (mat::ASPHALT, None), "cell {at:?} is inside the band");
            } else if lo >= HW + 0.05 {
                outside += 1;
                assert_eq!((c.floor_mat, c.floor_blend), (mat::CONCRETE, None), "cell {at:?} is outside the band");
            } else if lo < HW - 0.05 && hi > HW + 0.05 {
                edge += 1;
                assert!(c.floor_blend.is_some(), "the band's edge crosses cell {at:?}, which has no blend");
            }
            if let Some(fb) = c.floor_blend {
                blended += 1;
                assert_eq!(c.floor_mat, mat::CONCRETE, "cell {at:?} keeps its own material under a blend");
                assert_eq!((fb.mat, fb.width), (mat::ASPHALT, 0.05), "cell {at:?}");
                assert!(fb.check().is_ok(), "cell {at:?}: {fb:?}");
                // The band edge nearest the cell's centre, and the blend line's distance from it.
                let centre = [x as f32 + 0.5, y as f32 + 0.5];
                let r = (centre[0] * centre[0] + centre[1] * centre[1]).sqrt();
                let edge_r = if (r - (6.0 - HW)).abs() < (r - (6.0 + HW)).abs() { 6.0 - HW } else { 6.0 + HW };
                let e = [centre[0] / r * edge_r - x as f32, centre[1] / r * edge_r - y as f32];
                let off_line = signed_d(&fb, e).abs();
                assert!(off_line <= 0.06, "cell {at:?}: blend line is {off_line} from the band edge at {e:?} ({fb:?})");
                // The blend material is on the band's side.
                let inside_centre = arc_dist(centre) < HW;
                if (arc_dist(centre) - HW).abs() > 0.06 {
                    assert_eq!(
                        signed_d(&fb, [0.5, 0.5]) > 0.0,
                        inside_centre,
                        "cell {at:?}: blend on the wrong side ({fb:?})"
                    );
                }
            }
        }
    }
    assert!(inside >= 12 && edge >= 12 && outside >= 40, "inside {inside}, edge {edge}, outside {outside}");
    assert_eq!(changed, differs, "returned count");
    assert!(blended >= edge);

    // Bad input paints nothing.
    let snapshot = b.cells.clone();
    let (mut fresh, fp) = room(12, 12, 2.0, true);
    let clean = fresh.cells.clone();
    assert_eq!(fresh.paint_floor_band(&fp, &[], HW, mat::ASPHALT), 0, "empty line");
    assert_eq!(fresh.paint_floor_band(&fp, &line, f32::NAN, mat::ASPHALT), 0, "NaN half width");
    assert_eq!(fresh.paint_floor_band(&fp, &line, 0.0, mat::ASPHALT), 0, "zero half width");
    assert_eq!(fresh.paint_floor_band(&fp, &line, -1.0, mat::ASPHALT), 0, "negative half width");
    assert_eq!(fresh.paint_floor_band(&fp, &line, f32::INFINITY, mat::ASPHALT), 0, "infinite half width");
    assert_eq!(fresh.paint_floor_band(&fp, &[[1.0, 1.0], [f32::NAN, 2.0]], HW, mat::ASPHALT), 0, "non-finite point");
    let outside_patch = Patch { base: fp.base + 1, w: 12, h: 12 };
    assert_eq!(fresh.paint_floor_band(&outside_patch, &line, HW, mat::ASPHALT), 0, "patch past the builder's cells");
    assert_eq!(fresh.cells, clean);
    assert_eq!(b.cells, snapshot);

    // The painted world still validates, and packs every blend.
    let world = finish(b, &p);
    let rep = validate(&world);
    assert!(rep.ok(), "{:?}", rep.errors);
    let bake = LightBake::flat(world.len(), 0.3);
    for (id, c) in world.cells.iter().enumerate() {
        let g = pack_cell(&world, &bake, id as u32);
        assert_eq!(g.floor_blend[0] & 0x100 != 0, c.floor_blend.is_some(), "cell {id}");
    }
}
