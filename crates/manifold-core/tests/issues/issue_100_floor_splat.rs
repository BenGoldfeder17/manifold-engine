//! Floor splats and the floor material query (issue #100): per-corner material weights packed
//! into the GPU cell record, borders that follow the corner field instead of the cell grid and
//! are continuous across cells, `floor_material_at` for blends and splats, and
//! `WorldBuilder::paint_floor_splat`.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cell, unpack_floor_blend_t, unpack_floor_mat_at, unpack_floor_weights};
use manifold_core::world::{Cell, FloorBlend, FloorSplat, LevelMeta, Pose, World};
use manifold_core::{Rng, validate};

fn room(w: u32, h: u32) -> (WorldBuilder, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 2);
    (b, p)
}

fn finish(b: WorldBuilder, p: &Patch) -> World {
    b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn one_cell(splat: Option<FloorSplat>, blend: Option<FloorBlend>) -> World {
    let (mut b, p) = room(1, 1);
    b.cell_mut(p.at(0, 0)).floor_splat = splat;
    b.cell_mut(p.at(0, 0)).floor_blend = blend;
    finish(b, &p)
}

fn total(w: [(u8, f32); 3]) -> f32 {
    w[0].1 + w[1].1 + w[2].1
}

#[test]
fn packing_uses_only_the_blend_words() {
    let bake = LightBake::flat(1, 0.3);
    let plain = pack_cell(&one_cell(None, None), &bake, 0);
    assert_eq!(plain.floor_blend[..3], [0; 3]);
    let s = FloorSplat::new(mat::GRASS_TURF, [255, 128, 0, 7])
        .with_second(mat::ASPHALT, [1, 2, 3, 4])
        .with_border(1.0, 1.0);
    let g = pack_cell(&one_cell(Some(s), None), &bake, 0);
    let mut rest = g;
    rest.floor_blend[..3].fill(0);
    assert_eq!(rest, plain, "a splat changed other words of the record");
    let x = g.floor_blend[0];
    assert_eq!(x & 0xFF, mat::GRASS_TURF as u32);
    assert_eq!(x & 0x300, 0x300, "enabled and splat bits");
    assert_eq!((x >> 10) & 0x3F, 63, "noise");
    assert_eq!((x >> 16) & 0xFF, 255, "sharpness");
    assert_eq!(x >> 24, mat::ASPHALT as u32);
    assert_eq!(g.floor_blend[1].to_le_bytes(), [255, 128, 0, 7]);
    assert_eq!(g.floor_blend[2].to_le_bytes(), [1, 2, 3, 4]);

    // A floor blend still packs as before (bit 9 and the other reserved bits stay 0) ...
    let blend = FloorBlend { mat: mat::GRASS_TURF, angle: 0.4, offset: 0.1, width: 0.2 };
    let gb = pack_cell(&one_cell(None, Some(blend)), &bake, 0);
    assert_eq!(gb.floor_blend[0] & 0xFF00_FE00, 0);
    // ... a valid splat replaces it, and a splat that fails its check leaves the blend drawn.
    assert_eq!(pack_cell(&one_cell(Some(s), Some(blend)), &bake, 0), g);
    for bad in [s.with_border(1.5, 0.0), s.with_border(0.5, -0.1), s.with_border(f32::NAN, 0.0)] {
        assert!(bad.check().is_err(), "{bad:?}");
        assert_eq!(pack_cell(&one_cell(Some(bad), Some(blend)), &bake, 0), gb);
        assert_eq!(pack_cell(&one_cell(Some(bad), None), &bake, 0), plain);
    }
    // The line-blend reader sees no line in a splat cell.
    assert_eq!(unpack_floor_blend_t(&g, [0.9, 0.5]), 0.0);
}

#[test]
fn cells_without_splats_serialize_as_before() {
    let w = one_cell(None, None);
    let json = serde_json::to_string(&w.cells[0]).unwrap();
    assert!(!json.contains("floor_splat"), "{json}");
    assert_eq!(serde_json::from_str::<Cell>(&json).unwrap(), w.cells[0]);
    let s = FloorSplat::new(mat::GRASS_TURF, [255, 0, 0, 255]).with_second(mat::ASPHALT, [0, 9, 0, 0]);
    let w = one_cell(Some(s), None);
    let back: Cell = serde_json::from_str(&serde_json::to_string(&w.cells[0]).unwrap()).unwrap();
    assert_eq!(back.floor_splat, Some(s));
    // The border settings may be left out in data.
    let parsed: FloorSplat =
        serde_json::from_str(r#"{"mats": [29, 0], "weights": [[255, 255, 0, 0], [0, 0, 0, 0]]}"#).unwrap();
    assert_eq!(parsed, FloorSplat::new(29, [255, 255, 0, 0]));
}

#[test]
fn weights_follow_the_corner_field() {
    let bake = LightBake::flat(1, 0.3);
    // East corners wholly grass, west corners none, no noise, a hard border: grass east of x = 0.5.
    let s = FloorSplat::new(mat::GRASS_TURF, [255, 255, 0, 0]).with_border(1.0, 0.0);
    let w = one_cell(Some(s), None);
    let g = pack_cell(&w, &bake, 0);
    let mut rng = Rng::new(100);
    for _ in 0..2000 {
        let p = [rng.f32(), rng.f32()];
        let lw = unpack_floor_weights(&g, p);
        assert_eq!((lw[0].0, lw[1].0), (mat::CONCRETE, mat::GRASS_TURF));
        assert!((total(lw) - 1.0).abs() < 1e-5 && lw.iter().all(|e| (0.0..=1.0).contains(&e.1)), "{lw:?}");
        assert_eq!(lw[2].1, 0.0, "the unused layer has no weight");
        if (p[0] - 0.5).abs() > 0.01 {
            assert_eq!(lw[1].1 > 0.5, p[0] > 0.5, "at {p:?}: {lw:?}");
            let want = if p[0] > 0.5 { mat::GRASS_TURF } else { mat::CONCRETE };
            assert_eq!(unpack_floor_mat_at(&g, p), want);
            // The cell and the world answer as the packed record does.
            assert_eq!(w.cells[0].floor_material_weights(p), lw);
            assert_eq!(w.floor_material_at(0, p), Some(want));
        }
    }
    // A diagonal field (only the north-east corner painted) gives a border across the cell that
    // is neither a cell edge nor a straight line: the contour x * y = 0.5.
    let s = FloorSplat::new(mat::GRASS_TURF, [0, 255, 0, 0]).with_border(1.0, 0.0);
    let c = one_cell(Some(s), None).cells[0].clone();
    for (p, want) in [
        ([0.9, 0.9], mat::GRASS_TURF),
        ([0.9, 0.5], mat::CONCRETE),
        ([0.6, 0.9], mat::GRASS_TURF),
    ] {
        assert_eq!(c.floor_material_at(p), want, "at {p:?}");
    }
    // A soft splat mixes across the cell: half and half on the centre line.
    let soft = FloorSplat::new(mat::GRASS_TURF, [255, 255, 0, 0]).with_border(0.0, 0.0);
    let c = one_cell(Some(soft), None).cells[0].clone();
    let mid = c.floor_material_weights([0.5, 0.3]);
    assert!((mid[1].1 - 0.5).abs() < 1e-3, "{mid:?}");
    let q = c.floor_material_weights([0.25, 0.3]);
    assert!(q[1].1 > 0.1 && q[1].1 < 0.2, "smoothstep(0.25) = 0.156: {q:?}");
}

#[test]
fn two_layers_stack() {
    // Grass on the east half, asphalt on the north half, on top.
    let s = FloorSplat::new(mat::GRASS_TURF, [255, 255, 0, 0])
        .with_second(mat::ASPHALT, [0, 255, 255, 0])
        .with_border(1.0, 0.0);
    let c = one_cell(Some(s), None).cells[0].clone();
    for (p, want) in [
        ([0.2, 0.2], mat::CONCRETE),
        ([0.8, 0.2], mat::GRASS_TURF),
        ([0.2, 0.8], mat::ASPHALT),
        ([0.8, 0.8], mat::ASPHALT),
    ] {
        let lw = c.floor_material_weights(p);
        assert_eq!(c.floor_material_at(p), want, "at {p:?}: {lw:?}");
        assert!((total(lw) - 1.0).abs() < 1e-5);
        assert!(lw.iter().any(|e| e.0 == want && e.1 > 0.999), "at {p:?}: {lw:?}");
    }
}

#[test]
fn noise_bends_the_border_but_keeps_cells_joined() {
    // A 2x1 patch whose corner weights rise from west to east; the middle corners are shared.
    let (mut b, p) = room(2, 1);
    let sharp = |w: [u8; 4]| FloorSplat::new(mat::GRASS_TURF, w).with_border(0.9, 1.0);
    b.cell_mut(p.at(0, 0)).floor_splat = Some(sharp([153, 153, 0, 0]));
    b.cell_mut(p.at(1, 0)).floor_splat = Some(sharp([255, 255, 153, 153]));
    let w = finish(b, &p);
    let (a, c) = (p.at(0, 0), p.at(1, 0));
    // The same weights on both sides of the shared edge, and exact agreement with the plain
    // neighbours a painted patch has: weight 0 on the west edge, weight 1 on the east edge.
    let mut varied = false;
    let mut first = None;
    for k in 0..=100 {
        let y = k as f32 / 100.0;
        let (l, r) = (w.floor_material_weights(a, [1.0, y]).unwrap(), w.floor_material_weights(c, [0.0, y]).unwrap());
        assert!((l[1].1 - r[1].1).abs() < 1e-4, "y = {y}: {l:?} against {r:?}");
        varied |= *first.get_or_insert(l[1].1) != l[1].1;
        assert_eq!(w.floor_material_weights(a, [0.0, y]).unwrap()[1].1, 0.0);
        assert_eq!(w.floor_material_weights(c, [1.0, y]).unwrap()[1].1, 1.0);
    }
    assert!(varied, "the noise does not reach the shared edge");
    // The border (the weight's half crossing along x) wanders with y, and without noise it does not.
    let crossing = |w: &World, y: f32| {
        (0..2000).map(|k| k as f32 / 1000.0).find(|&x| {
            let (cell, lx) = if x < 1.0 { (a, x) } else { (c, x - 1.0) };
            w.floor_material_weights(cell, [lx, y]).unwrap()[1].1 > 0.5
        })
    };
    let xs: Vec<f32> = (0..40).map(|k| crossing(&w, (k as f32 + 0.5) / 40.0).unwrap()).collect();
    let (lo, hi) = xs.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    assert!(hi - lo > 0.1, "the border is straight: x from {lo} to {hi}");
    assert!(xs.iter().all(|&x| x > 0.0 && x < 2.0));
    let mut still = w.clone();
    for cell in &mut still.cells {
        cell.floor_splat = cell.floor_splat.map(|s| s.with_border(0.9, 0.0));
    }
    let xs: Vec<f32> = (0..40).map(|k| crossing(&still, (k as f32 + 0.5) / 40.0).unwrap()).collect();
    assert!(xs.iter().all(|&x| (x - xs[0]).abs() < 2e-3), "{xs:?}");
}

#[test]
fn floor_material_at_reads_floor_blends_too() {
    let blend = FloorBlend { mat: mat::GRASS_TURF, angle: 0.6, offset: 0.05, width: 0.2 };
    let w = one_cell(None, Some(blend));
    let g = pack_cell(&w, &LightBake::flat(1, 0.3), 0);
    let mut rng = Rng::new(7);
    let mut sides = [0, 0];
    for _ in 0..1000 {
        let p = [rng.f32(), rng.f32()];
        let t = unpack_floor_blend_t(&g, p);
        let lw = w.floor_material_weights(0, p).unwrap();
        assert_eq!(lw, [(mat::CONCRETE, 1.0 - t), (mat::GRASS_TURF, t), (mat::CONCRETE, 0.0)]);
        let want = if t > 0.5 { mat::GRASS_TURF } else { mat::CONCRETE };
        assert_eq!(w.floor_material_at(0, p), Some(want));
        sides[(t > 0.5) as usize] += 1;
    }
    assert!(sides[0] > 100 && sides[1] > 100, "{sides:?}");
    // A plain cell answers its floor_mat.
    let plain = one_cell(None, None);
    assert_eq!(plain.floor_material_weights(0, [0.3, 0.3]).unwrap()[0], (mat::CONCRETE, 1.0));
    assert_eq!(plain.floor_material_at(0, [0.3, 0.3]), Some(mat::CONCRETE));
}

fn field(w: u32, h: u32, f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
    (0..=h).flat_map(|j| (0..=w).map(move |i| (i, j))).map(|(i, j)| f(i as f32, j as f32)).collect()
}

#[test]
fn paint_floor_splat_paints_a_field() {
    // (A floor blend in a painted cell becomes the splat's line layer: issue_100_floor_lines.rs.)
    let (mut b, p) = room(4, 3);
    // Grass east of a slanted line: weight 1 at corners with x - 0.5 y >= 2, 0 at x - 0.5 y <= 1.
    let grass = field(4, 3, |x, y| (x - 0.5 * y - 1.0).clamp(0.0, 1.0));
    let changed = b.paint_floor_splat(&p, mat::GRASS_TURF, &grass).unwrap();
    let mut counts = [0; 3];
    for y in 0..3u32 {
        for x in 0..4u32 {
            let c = b.cell(p.at(x, y));
            let corner = |i: u32, j: u32| grass[(j * 5 + i) as usize];
            let ws = [corner(x + 1, y), corner(x + 1, y + 1), corner(x, y + 1), corner(x, y)];
            if ws.iter().all(|&v| v == 1.0) {
                counts[0] += 1;
                assert_eq!((c.floor_mat, c.floor_splat), (mat::GRASS_TURF, None), "cell ({x}, {y})");
            } else if ws.iter().all(|&v| v == 0.0) {
                counts[1] += 1;
                assert_eq!((c.floor_mat, c.floor_splat), (mat::CONCRETE, None), "cell ({x}, {y})");
            } else {
                counts[2] += 1;
                let s = c.floor_splat.expect("a border cell has a splat");
                assert_eq!(c.floor_mat, mat::CONCRETE);
                assert_eq!(s.mats[0], mat::GRASS_TURF);
                assert_eq!(s.weights[0], ws.map(|v| (v * 255.0).round() as u8), "cell ({x}, {y})");
                assert!(!s.layer_used(1));
                assert_eq!(c.floor_blend, None);
            }
        }
    }
    assert!(counts.iter().all(|&n| n >= 2), "{counts:?}");
    assert_eq!(changed, counts[0] + counts[2]);
    assert_eq!(b.paint_floor_splat(&p, mat::GRASS_TURF, &grass).unwrap(), 0, "painting again changes nothing");

    // Neighbours share corner weights, so the drawn material is continuous across every edge.
    let w = finish(b.clone(), &p);
    for y in 0..3u32 {
        for x in 0..3u32 {
            for k in 0..=20 {
                let t = k as f32 / 20.0;
                let (l, r) = (
                    w.floor_material_weights(p.at(x, y), [1.0, t]).unwrap(),
                    w.floor_material_weights(p.at(x + 1, y), [0.0, t]).unwrap(),
                );
                let grass_of =
                    |lw: [(u8, f32); 3]| lw.iter().filter(|e| e.0 == mat::GRASS_TURF).map(|e| e.1).sum::<f32>();
                assert!((grass_of(l) - grass_of(r)).abs() < 1e-4, "east edge of ({x}, {y}) at {t}: {l:?} / {r:?}");
            }
        }
    }
    assert!(validate(&w).errors.is_empty());

    // A second material goes on top; repainting the first keeps both.
    let road = field(4, 3, |_, y| (1.5 - (y - 1.5).abs()).clamp(0.0, 1.0) * 0.8);
    b.paint_floor_splat(&p, mat::ASPHALT, &road).unwrap();
    let s = b.cell(p.at(1, 1)).floor_splat.unwrap();
    assert_eq!((s.mats, s.layer_used(0), s.layer_used(1)), ([mat::GRASS_TURF, mat::ASPHALT], true, true));
    let plain = b.cell(p.at(0, 1)).floor_splat.unwrap();
    assert_eq!((plain.mats[0], plain.layer_used(1)), (mat::ASPHALT, false), "a cell without grass has one layer");
    b.paint_floor_splat(&p, mat::GRASS_TURF, &grass).unwrap();
    let again = b.cell(p.at(1, 1)).floor_splat.unwrap();
    assert!(
        again.layer_used(0)
            && again.layer_used(1)
            && again.mats.contains(&mat::GRASS_TURF)
            && again.mats.contains(&mat::ASPHALT)
    );
    // A third material drops the lighter layer and lies on top.
    b.paint_floor_splat(&p, mat::GRANITE, &field(4, 3, |_, _| 0.5)).unwrap();
    let third = b.cell(p.at(1, 1)).floor_splat.unwrap();
    assert_eq!(third.mats[1], mat::GRANITE);
    assert_eq!(third.weights[1], [128; 4]);
    // An all-zero field takes a material's layers back.
    b.paint_floor_splat(&p, mat::GRANITE, &field(4, 3, |_, _| 0.0)).unwrap();
    assert!(b.cells.iter().all(|c| c.floor_splat.is_none_or(|s| !s.mats.contains(&mat::GRANITE) || !s.layer_used(1))));
    assert!(b.cells.iter().all(|c| c.floor_splat.is_none_or(|s| s.layer_used(0))), "no empty splats are left");
}

#[test]
fn paint_floor_splat_refuses_bad_input() {
    let (mut b, p) = room(2, 2);
    let before = b.cells.clone();
    let good = vec![0.5; 9];
    let e = b.paint_floor_splat(&p, mat::GRASS_TURF, &good[..8]).unwrap_err();
    assert!(e.starts_with("paint_floor_splat: 8 weights for a 2x2 patch"), "{e}");
    for bad in [f32::NAN, 1.5, -0.1] {
        let mut ws = good.clone();
        ws[5] = bad;
        let e = b.paint_floor_splat(&p, mat::GRASS_TURF, &ws).unwrap_err();
        assert!(e.contains("corner (2, 1)") && e.contains("outside 0..=1"), "{e}");
    }
    let past = Patch { base: p.base, w: 2, h: 3 };
    let e = b.paint_floor_splat(&past, mat::GRASS_TURF, &[0.5; 12]).unwrap_err();
    assert!(e.contains("reaches past the builder's 4 cells"), "{e}");
    assert_eq!(b.cells, before);
    assert_eq!(b.paint_floor_splat(&p, mat::GRASS_TURF, &good).unwrap(), 4);
}

#[test]
fn validate_reports_bad_and_doubled_splats() {
    let bad = FloorSplat::new(mat::GRASS_TURF, [255, 0, 0, 0]).with_border(2.0, 0.5);
    let r = validate(&one_cell(Some(bad), None));
    assert!(r.errors.iter().any(|e| e == "cell 0: floor splat: sharpness 2 is outside 0..=1"), "{:?}", r.errors);
    let ok = FloorSplat::new(mat::GRASS_TURF, [255, 0, 0, 0]);
    let blend = FloorBlend { mat: mat::ASPHALT, angle: 0.0, offset: 0.0, width: 0.1 };
    let r = validate(&one_cell(Some(ok), Some(blend)));
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(r.warnings.iter().any(|w| w.contains("both a floor splat and a floor blend")), "{:?}", r.warnings);
    assert!(validate(&one_cell(Some(ok), None)).warnings.iter().all(|w| !w.contains("floor splat")));
}
