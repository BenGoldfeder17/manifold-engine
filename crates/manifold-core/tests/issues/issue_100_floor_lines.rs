//! Line layers of floor splats (issue #100): a splat's second layer may be a straight line
//! layer (`FloorLine`): the edge of a road painted over splat terrain, or a strip narrower than
//! a cell with two soft edges (`WorldBuilder::paint_floor_strip`, for trails and creek beds).
//! Roads and splats keep each other in either painting order, and the floor material query
//! answers what the packed words give.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cell, unpack_floor_weights};
use manifold_core::world::{Cell, FloorBlend, FloorLine, FloorSplat, LevelMeta, Pose, World};
use manifold_core::{Rng, validate};

fn room(w: u32, h: u32) -> (WorldBuilder, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 2);
    (b, p)
}

fn finish(b: WorldBuilder, p: &Patch) -> World {
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn one_cell(splat: FloorSplat) -> World {
    let (mut b, p) = room(1, 1);
    b.cell_mut(p.at(0, 0)).floor_splat = Some(splat);
    finish(b, &p)
}

/// Signed distance of cell-local `p` from a line, as `FloorLine`'s doc defines it.
fn line_d(l: &FloorLine, p: [f32; 2]) -> f32 {
    (p[0] - 0.5) * l.angle.cos() + (p[1] - 0.5) * l.angle.sin() - l.offset
}

/// Weight of material `m` in a weight list.
fn weight_of(lw: [(u8, f32); 3], m: u8) -> f32 {
    lw.iter().filter(|e| e.0 == m).map(|e| e.1).sum()
}

/// Distance from patch point `p` to the polyline `line`.
fn poly_dist(line: &[[f32; 2]], p: [f32; 2]) -> f32 {
    line.windows(2)
        .map(|s| {
            let (a, b) = (s[0], s[1]);
            let ab = [b[0] - a[0], b[1] - a[1]];
            let l2 = ab[0] * ab[0] + ab[1] * ab[1];
            let t = if l2 > 0.0 { (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
            ((p[0] - a[0] - ab[0] * t).powi(2) + (p[1] - a[1] - ab[1] * t).powi(2)).sqrt()
        })
        .fold(f32::MAX, f32::min)
}

/// The material drawn at patch point `p` (cell and cell-local point from the patch layout).
fn mat_at(w: &World, patch: &Patch, p: [f32; 2]) -> u8 {
    let (x, y) = ((p[0].floor() as u32).min(patch.w - 1), (p[1].floor() as u32).min(patch.h - 1));
    w.floor_material_at(patch.at(x, y), [p[0] - x as f32, p[1] - y as f32]).unwrap()
}

#[test]
fn a_line_layer_packs_into_the_splat_words() {
    let bake = LightBake::flat(1, 0.3);
    let strip = FloorLine::strip(0.4, 0.1, 0.2, 0.06);
    let s = FloorSplat::new(mat::GRASS_TURF, [255, 128, 0, 7]).with_line(mat::ASPHALT, strip);
    assert!(s.layer_used(0) && s.layer_used(1));
    assert_eq!(s.check(), Ok(()));
    let g = pack_cell(&one_cell(s), &bake, 0);
    let x = g.floor_blend[0];
    assert_eq!(x & 0x300, 0x200, "splat bit set, corner bit of layer 1 clear");
    assert_eq!((x & 0xFF, x >> 24), (mat::GRASS_TURF as u32, mat::ASPHALT as u32));
    assert_eq!(g.floor_blend[1].to_le_bytes(), [255, 128, 0, 7], "layer 0 keeps its corner weights");
    // A second corner layer still sets bit 8, as before.
    let corners = FloorSplat::new(mat::GRASS_TURF, [255, 128, 0, 7]).with_second(mat::ASPHALT, [1, 2, 3, 4]);
    let gc = pack_cell(&one_cell(corners), &bake, 0);
    assert_eq!((gc.floor_blend[0] & 0x300, gc.floor_blend[2]), (0x300, u32::from_le_bytes([1, 2, 3, 4])));
    // Layer 0 weighs the same with and without the line layer on top.
    let no_line = pack_cell(&one_cell(FloorSplat::new(mat::GRASS_TURF, [255, 128, 0, 7])), &bake, 0);

    let mut rng = Rng::new(1001);
    let (mut inside, mut outside, mut soft) = (0, 0, 0);
    for _ in 0..4000 {
        let p = [rng.f32(), rng.f32()];
        let lw = unpack_floor_weights(&g, p);
        assert!(((lw[0].1 + lw[1].1 + lw[2].1) - 1.0).abs() < 1e-5, "{lw:?}");
        let tb = lw[2].1;
        let ta = unpack_floor_weights(&no_line, p)[1].1;
        assert!((lw[1].1 - ta * (1.0 - tb)).abs() < 1e-5, "layer 0 under the line at {p:?}: {lw:?}");
        // The stored values are quantised (1/63 of a cell for the half width), so judge points
        // 0.02 clear of the soft bands.
        let d = line_d(&strip, p).abs();
        if d < strip.half_width - strip.soft / 2.0 - 0.02 {
            assert!(tb > 0.999, "inside the strip at {p:?}: {tb}");
            inside += 1;
        } else if d > strip.half_width + strip.soft / 2.0 + 0.02 {
            assert!(tb < 0.001, "outside the strip at {p:?}: {tb}");
            outside += 1;
        } else if (d - strip.half_width).abs() < 0.004 {
            assert!(tb > 0.15 && tb < 0.85, "on the strip's edge at {p:?}: {tb}");
            soft += 1;
        }
    }
    assert!(inside > 300 && outside > 1000 && soft > 20, "{inside} inside, {outside} outside, {soft} on the edges");

    // A half-plane line with a sharp edge covers the side d > 0.
    let edge = FloorLine::edge(-2.3, -0.15, 0.0);
    let c: Cell = one_cell(FloorSplat::from_line(mat::ASPHALT, edge)).cells[0].clone();
    for _ in 0..2000 {
        let p = [rng.f32(), rng.f32()];
        let d = line_d(&edge, p);
        if d.abs() > 0.01 {
            let want = if d > 0.0 { mat::ASPHALT } else { mat::CONCRETE };
            assert_eq!(c.floor_material_at(p), want, "at {p:?} (d = {d})");
        }
    }
}

#[test]
fn line_layers_are_checked_and_serialized() {
    let ok = FloorSplat::from_line(mat::ASPHALT, FloorLine::strip(1.0, 0.0, 0.3, 0.1));
    for (bad, msg) in [
        (FloorLine::strip(1.0, 0.0, 1.5, 0.1), "cell 0: floor splat: line half_width 1.5 is outside 0..=1"),
        (FloorLine::strip(1.0, 0.0, 0.3, 0.6), "cell 0: floor splat: line soft 0.6 is outside 0..=0.5"),
        (FloorLine::edge(1.0, f32::NAN, 0.1), "cell 0: floor splat: line offset is NaN"),
        (FloorLine::edge(f32::INFINITY, 0.0, 0.1), "cell 0: floor splat: line angle is inf"),
    ] {
        let s = ok.with_line(mat::ASPHALT, bad);
        assert!(s.check().is_err(), "{bad:?}");
        let r = validate(&one_cell(s));
        assert!(r.errors.iter().any(|e| e == msg), "{msg}: {:?}", r.errors);
        // The GPU draws a splat that fails its check as none.
        assert_eq!(pack_cell(&one_cell(s), &LightBake::flat(1, 0.3), 0).floor_blend[..3], [0; 3]);
    }
    assert!(validate(&one_cell(ok)).errors.is_empty());

    let back: FloorSplat = serde_json::from_str(&serde_json::to_string(&ok).unwrap()).unwrap();
    assert_eq!(back, ok);
    let plain = FloorSplat::new(mat::GRASS_TURF, [1, 2, 3, 4]);
    assert!(!serde_json::to_string(&plain).unwrap().contains("line"), "a splat without a line writes none");
    // A line layer may leave out its half width and soft band in data (an edge with a sharp border).
    let parsed: FloorLine = serde_json::from_str(r#"{"angle": 0.5, "offset": -0.1}"#).unwrap();
    assert_eq!(parsed, FloorLine::edge(0.5, -0.1, 0.0));
}

/// A grass field over a 6x4 patch: weight rising from 0 at x = 1 to 1 at x = 4.
fn grass_field() -> Vec<f32> {
    (0..=4).flat_map(|_| (0..=6).map(|i| ((i as f32 - 1.0) / 3.0).clamp(0.0, 1.0))).collect()
}

/// A road along y = 2.5 across the patch, 0.65 cells either side: row 2 lies wholly on it and
/// its edges cross rows 1 and 3.
const ROAD: [[f32; 2]; 2] = [[-1.0, 2.5], [7.0, 2.5]];
const ROAD_HALF: f32 = 0.65;

#[test]
fn a_road_painted_over_splats_shows_and_covers_them() {
    let (mut b, p) = room(6, 4);
    b.paint_floor_splat(&p, mat::GRASS_TURF, &grass_field()).unwrap();
    let terrain = finish(b.clone(), &p);
    let changed = b.paint_floor_band(&p, &ROAD, ROAD_HALF, mat::ASPHALT);
    let w = finish(b.clone(), &p);
    let bake = LightBake::flat(w.len(), 0.3);
    let (mut lines, mut covered) = (0, 0);
    for y in 0..4 {
        for x in 0..6 {
            let c = w.cell(p.at(x, y));
            if y == 2 {
                // Wholly on the road: asphalt, with no splat left over it.
                assert_eq!((c.floor_mat, c.floor_blend, c.floor_splat), (mat::ASPHALT, None, None), "cell ({x}, {y})");
                covered += 1;
            } else if y == 1 || y == 3 {
                // Edge cells: those with a splat take the edge as its line layer, on top.
                let had_splat = terrain.cell(p.at(x, y)).floor_splat.is_some();
                if had_splat {
                    let s = c.floor_splat.expect("the splat stays");
                    assert_eq!((s.mats[1], s.line.is_some(), c.floor_blend), (mat::ASPHALT, true, None), "({x}, {y})");
                    assert_eq!(s.mats[0], mat::GRASS_TURF, "the terrain layer stays under the road ({x}, {y})");
                    let g = pack_cell(&w, &bake, p.at(x, y));
                    assert_eq!(g.floor_blend[0] & 0x300, 0x200, "({x}, {y}) packs a line layer");
                    lines += 1;
                } else {
                    assert!(c.floor_blend.is_some() && c.floor_splat.is_none(), "({x}, {y}) keeps a plain blend");
                }
            }
        }
    }
    assert!(lines >= 4 && covered == 6, "{lines} line layers, {covered} covered cells");
    assert_eq!(changed, 6 + 12, "every road cell and every edge cell changed");

    // What is drawn: asphalt wherever the band is (0.05 clear of its soft edge), and elsewhere
    // exactly what the terrain showed before the road.
    let mut rng = Rng::new(100);
    let (mut on, mut off) = (0, 0);
    for _ in 0..20_000 {
        let q = [rng.f32() * 6.0, rng.f32() * 4.0];
        let d = poly_dist(&ROAD, q);
        if d < ROAD_HALF - 0.05 {
            assert_eq!(mat_at(&w, &p, q), mat::ASPHALT, "on the road at {q:?}");
            on += 1;
        } else if d > ROAD_HALF + 0.05 {
            assert_eq!(mat_at(&w, &p, q), mat_at(&terrain, &p, q), "beside the road at {q:?}");
            off += 1;
        }
    }
    assert!(on > 5000 && off > 8000, "{on} points on the road, {off} beside it");
    assert!(validate(&w).errors.is_empty() && validate(&w).warnings.iter().all(|s| !s.contains("floor splat")));
}

#[test]
fn a_splat_painted_after_a_road_keeps_its_edges() {
    let (mut b, p) = room(6, 4);
    b.paint_floor_band(&p, &ROAD, ROAD_HALF, mat::ASPHALT);
    let road = finish(b.clone(), &p);
    let blends: Vec<(u32, FloorBlend)> =
        (0..road.len() as u32).filter_map(|id| road.cell(id).floor_blend.map(|fb| (id, fb))).collect();
    assert_eq!(blends.len(), 12);
    b.paint_floor_splat(&p, mat::GRASS_TURF, &grass_field()).unwrap();
    let w = finish(b, &p);
    let mut kept = 0;
    for (id, fb) in blends {
        let (c, x) = (w.cell(id), p.xy(id).0);
        match x {
            // The field is 0 here: nothing changes.
            0 => assert_eq!(c, road.cell(id), "cell {id}"),
            // Partly painted: the road's edge became the line layer, with the blend's line and
            // width, on top of the new grass layer.
            1..=3 => {
                let s = c.floor_splat.expect("a partly painted cell has a splat");
                let line = Some(FloorLine::edge(fb.angle, fb.offset, fb.width));
                assert_eq!((s.mats, s.line, c.floor_blend), ([mat::GRASS_TURF, mat::ASPHALT], line, None), "{id}");
                kept += 1;
            }
            // All four corners 1: wholly grass, the edge included (later paint covers it).
            _ => assert_eq!((c.floor_mat, c.floor_blend, c.floor_splat), (mat::GRASS_TURF, None, None), "cell {id}"),
        }
    }
    assert_eq!(kept, 6, "edge cells that took a terrain layer");
    // There the road's edge still shows asphalt on the road side.
    let mut rng = Rng::new(5);
    let mut on = 0;
    for _ in 0..20_000 {
        let q = [rng.f32() * 4.0, rng.f32() * 4.0];
        let d = poly_dist(&ROAD, q);
        if d < ROAD_HALF - 0.05 && !(2.0..3.0).contains(&q[1]) {
            assert_eq!(mat_at(&w, &p, q), mat::ASPHALT, "on the road's edge at {q:?}");
            on += 1;
        }
    }
    assert!(on > 800, "{on}");
}

#[test]
fn corner_layers_go_under_a_line_layer() {
    let (mut b, p) = room(1, 1);
    let line = FloorLine::strip(0.0, 0.0, 0.15, 0.05);
    b.cell_mut(p.at(0, 0)).floor_splat = Some(FloorSplat::from_line(mat::ASPHALT, line));
    b.paint_floor_splat(&p, mat::GRASS_TURF, &[0.0, 1.0, 0.0, 1.0]).unwrap();
    let s = b.cell(p.at(0, 0)).floor_splat.unwrap();
    assert_eq!((s.mats, s.weights[0], s.line), ([mat::GRASS_TURF, mat::ASPHALT], [255, 255, 0, 0], Some(line)));
    // Another material takes the one corner layer; the line stays on top.
    b.paint_floor_splat(&p, mat::GRANITE, &[0.5; 4]).unwrap();
    let s = b.cell(p.at(0, 0)).floor_splat.unwrap();
    assert_eq!((s.mats, s.weights[0], s.line), ([mat::GRANITE, mat::ASPHALT], [128; 4], Some(line)));
    // An all-zero field takes the corner layer back and leaves the line.
    b.paint_floor_splat(&p, mat::GRANITE, &[0.0; 4]).unwrap();
    let s = b.cell(p.at(0, 0)).floor_splat.unwrap();
    assert_eq!((s.layer_used(0), s.line), (false, Some(line)));
    // A field of ones makes the cell wholly that material.
    b.paint_floor_splat(&p, mat::GRANITE, &[1.0; 4]).unwrap();
    let c = b.cell(p.at(0, 0));
    assert_eq!((c.floor_mat, c.floor_splat), (mat::GRANITE, None));
    // A second corner layer gives way to a line: the lighter of the two is dropped.
    b.cell_mut(p.at(0, 0)).floor_splat =
        Some(FloorSplat::new(mat::GRASS_TURF, [10; 4]).with_second(mat::COBBLESTONE, [200; 4]));
    b.paint_floor_strip(&p, &[[0.0, 0.5], [1.0, 0.5]], 0.1, 0.05, mat::ASPHALT).unwrap();
    let s = b.cell(p.at(0, 0)).floor_splat.unwrap();
    assert_eq!((s.mats, s.weights[0]), ([mat::COBBLESTONE, mat::ASPHALT], [200; 4]));
    assert_eq!(s.line, Some(FloorLine::strip(std::f32::consts::FRAC_PI_2, 0.0, 0.1, 0.05)));
}

/// A creek bed winding across a 6x4 patch (bends of about 4 cells' radius).
fn creek() -> Vec<[f32; 2]> {
    (0..=32).map(|k| k as f32 / 32.0 * 7.0 - 0.5).map(|x| [x, 2.0 + 0.5 * (x * 0.7).sin()]).collect()
}

/// Length along a shared edge where the two cells disagree about showing material `m` (more
/// or less than half), sampled at 400 points: how far a border steps at the edge.
fn edge_step(w: &World, a: (u32, [f32; 2]), b: (u32, [f32; 2]), along: [f32; 2], m: u8) -> f32 {
    let n = 400;
    let shows = |cell: u32, p: [f32; 2], t: f32| {
        let q = [p[0] + along[0] * t, p[1] + along[1] * t];
        weight_of(w.floor_material_weights(cell, q).unwrap(), m) > 0.5
    };
    (0..n)
        .filter(|&k| {
            let t = (k as f32 + 0.5) / n as f32;
            shows(a.0, a.1, t) != shows(b.0, b.1, t)
        })
        .count() as f32
        / n as f32
}

#[test]
fn a_strip_narrower_than_a_cell_has_two_soft_edges() {
    let (mut b, p) = room(6, 4);
    b.paint_floor_splat(&p, mat::GRASS_TURF, &grass_field()).unwrap();
    let terrain = finish(b.clone(), &p);
    let line = creek();
    let (hw, soft) = (0.2, 0.06);
    let changed = b.paint_floor_strip(&p, &line, hw, soft, mat::COBBLESTONE).unwrap();
    let w = finish(b.clone(), &p);
    assert!(changed >= 8, "{changed} cells changed");
    assert_eq!(
        b.paint_floor_strip(&p, &line, hw, soft, mat::COBBLESTONE).unwrap(),
        0,
        "painting again changes nothing"
    );
    // A strip this narrow covers no cell wholly: every cell keeps its floor_mat.
    assert!(w.cells.iter().zip(&terrain.cells).all(|(c, t)| c.floor_mat == t.floor_mat));

    // Along the line the strip shows; a little beyond its edges the terrain shows as before (the
    // strip is straight within a cell, so it stands off the curve by up to the chord's sagitta,
    // about 0.06 cells for these bends).
    let mut rng = Rng::new(31);
    let (mut on, mut off) = (0, 0);
    for _ in 0..40_000 {
        let q = [rng.f32() * 6.0, rng.f32() * 4.0];
        let d = poly_dist(&line, q);
        if d < hw - soft / 2.0 - 0.07 {
            assert_eq!(mat_at(&w, &p, q), mat::COBBLESTONE, "in the creek bed at {q:?} (d = {d})");
            on += 1;
        } else if d > hw + soft / 2.0 + 0.07 {
            assert_eq!(mat_at(&w, &p, q), mat_at(&terrain, &p, q), "beside the creek at {q:?} (d = {d})");
            off += 1;
        }
    }
    assert!(on > 800 && off > 20_000, "{on} on, {off} off");

    // Both edges inside one cell: across some cell, terrain - strip - terrain.
    let both = (0..6).any(|x| {
        (0..4).any(|y| {
            let col: Vec<bool> = (0..=40)
                .map(|k| w.floor_material_at(p.at(x, y), [0.5, k as f32 / 40.0]).unwrap() == mat::COBBLESTONE)
                .collect();
            let first = col.iter().position(|&s| s);
            let last = col.iter().rposition(|&s| s);
            matches!((first, last), (Some(a), Some(b)) if a > 0 && b < 40)
        })
    });
    assert!(both, "no cell shows the strip with ground on both sides");

    // No step at shared edges: on both sides of every edge the strip covers the same stretch,
    // give or take a hair (neighbouring chords meet on the line at slightly different angles).
    let (mut worst, mut crossed) = (0.0f32, 0);
    for y in 0..4 {
        for x in 0..6 {
            let mut steps = Vec::new();
            if x + 1 < 6 {
                steps.push(edge_step(
                    &w,
                    (p.at(x, y), [1.0, 0.0]),
                    (p.at(x + 1, y), [0.0, 0.0]),
                    [0.0, 1.0],
                    mat::COBBLESTONE,
                ));
            }
            if y + 1 < 4 {
                steps.push(edge_step(
                    &w,
                    (p.at(x, y), [0.0, 1.0]),
                    (p.at(x, y + 1), [0.0, 0.0]),
                    [1.0, 0.0],
                    mat::COBBLESTONE,
                ));
            }
            for s in steps {
                worst = worst.max(s);
            }
            crossed += (x + 1 < 6
                && (0..=20).any(|k| w.floor_material_at(p.at(x, y), [1.0, k as f32 / 20.0]) == Some(mat::COBBLESTONE)))
                as u32;
        }
    }
    println!("largest step of the strip at a shared edge: {worst:.4} cells ({crossed} east edges crossed)");
    assert!(crossed >= 5, "the strip crosses {crossed} east edges");
    assert!(worst <= 0.03, "a step of {worst} cells at a shared edge");
    assert!(validate(&w).errors.is_empty());
}

#[test]
fn a_straight_strip_is_exact_and_a_wide_one_covers_cells() {
    let (mut b, p) = room(4, 3);
    // Along y = 1.5: the middle row's cells hold both edges.
    b.paint_floor_strip(&p, &[[-1.0, 1.5], [5.0, 1.5]], 0.25, 0.0, mat::ASPHALT).unwrap();
    let w = finish(b, &p);
    for x in 0..4 {
        let c = p.at(x, 1);
        for (y, want) in [
            (0.2, mat::CONCRETE),
            (0.27, mat::ASPHALT),
            (0.5, mat::ASPHALT),
            (0.73, mat::ASPHALT),
            (0.8, mat::CONCRETE),
        ] {
            assert_eq!(w.floor_material_at(c, [0.3, y]), Some(want), "cell ({x}, 1) at y {y}");
        }
        assert!(w.cell(p.at(x, 0)).floor_splat.is_none() && w.cell(p.at(x, 2)).floor_splat.is_none());
    }
    // 0.9 either side of y = 1.5 holds the middle row wholly: its cells become the material.
    let (mut b, p) = room(4, 3);
    b.paint_floor_strip(&p, &[[-1.0, 1.5], [5.0, 1.5]], 0.9, 0.1, mat::ASPHALT).unwrap();
    for x in 0..4 {
        let c = b.cell(p.at(x, 1));
        assert_eq!((c.floor_mat, c.floor_splat), (mat::ASPHALT, None));
        let s = b.cell(p.at(x, 0)).floor_splat.expect("the row below holds an edge");
        assert_eq!((s.mats[1], s.line.map(|l| l.half_width)), (mat::ASPHALT, Some(0.9)));
    }
}

#[test]
fn paint_floor_strip_refuses_bad_input() {
    let (mut b, p) = room(2, 2);
    let before = b.cells.clone();
    let ok = [[0.0, 0.5], [2.0, 1.5]];
    for (line, hw, soft, want) in [
        (&ok[..], 0.0, 0.1, "half_width 0 is outside"),
        (&ok[..], 1.5, 0.1, "half_width 1.5 is outside"),
        (&ok[..], f32::NAN, 0.1, "half_width NaN is outside"),
        (&ok[..], 0.3, 0.7, "soft 0.7 is outside"),
        (&[[0.5, 0.5], [0.5, 0.5]][..], 0.3, 0.1, "at least two distinct points"),
        (&[][..], 0.3, 0.1, "at least two distinct points"),
        (&[[0.0, f32::NAN], [1.0, 1.0]][..], 0.3, 0.1, "point 0 of the line"),
    ] {
        let e = b.paint_floor_strip(&p, line, hw, soft, mat::ASPHALT).unwrap_err();
        assert!(e.starts_with("paint_floor_strip: ") && e.contains(want), "{e}");
    }
    let past = Patch { base: p.base, w: 2, h: 3 };
    let e = b.paint_floor_strip(&past, &ok, 0.3, 0.1, mat::ASPHALT).unwrap_err();
    assert!(e.contains("reaches past the builder's 4 cells"), "{e}");
    assert_eq!(b.cells, before);
    assert!(b.paint_floor_strip(&p, &ok, 0.3, 0.1, mat::ASPHALT).unwrap() > 0);
}

#[test]
fn world_floor_queries_answer_none_outside_the_world() {
    let w = one_cell(FloorSplat::new(mat::GRASS_TURF, [255; 4]));
    assert_eq!(w.floor_material_at(0, [0.5, 0.5]), Some(mat::GRASS_TURF));
    assert_eq!(w.floor_material_at(1, [0.5, 0.5]), None);
    assert_eq!(w.floor_material_weights(7, [0.5, 0.5]), None);
}
