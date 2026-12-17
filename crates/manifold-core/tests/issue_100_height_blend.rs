//! Height-based blending of floor splats (issue #100): `FloorSplat::height_blend` moves each
//! corner layer's weight by how much higher its material's procedural height
//! (`splat::floor_material_height`) stands than what lies under it, before the border is drawn.
//! Off by default (bit for bit what a splat without it draws), packed into bits 24-31 of
//! `GpuCell::floor_blend.w`, read back exactly by the floor material query, continuous across
//! cells, and set over a patch with `WorldBuilder::set_floor_height_blend`.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cell, pack_uv_origin, unpack_floor_weights};
use manifold_core::splat::floor_material_height;
use manifold_core::world::{Cell, FloorLine, FloorSplat, LevelMeta, Pose, World};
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

/// The texture-space point of cell-local `p` (what the shader's `cell_world_uv` gives).
fn tex(c: &Cell, p: [f32; 2]) -> [f32; 2] {
    c.uv_origin.apply(p)
}

#[test]
fn off_by_default_and_packed_in_the_top_byte_of_w() {
    let s = FloorSplat::new(mat::GRASS_TURF, [255, 128, 0, 7]);
    assert_eq!(s.height_blend, 0.0);
    assert_eq!(FloorSplat::DEFAULT_HEIGHT_BLEND, 0.0);
    let bake = LightBake::flat(1, 0.3);
    let w = one_cell(s);
    let plain = pack_cell(&w, &bake, 0);
    assert_eq!(plain.floor_blend[3], pack_uv_origin(&w.cells[0].uv_origin), "no strength bits without height blending");

    // Only bits 24-31 of w change, to round(strength * 255).
    for (strength, byte) in [(1.0, 255u32), (0.5, 128), (0.25, 64), (0.002, 1)] {
        let g = pack_cell(&one_cell(s.with_height_blend(strength)), &bake, 0);
        assert_eq!(g.floor_blend[3] >> 24, byte, "strength {strength}");
        let mut rest = g;
        rest.floor_blend[3] &= 0x00FF_FFFF;
        assert_eq!(rest, plain, "strength {strength} changed another word of the record");
    }

    // A strength outside 0..=1 fails the check: the splat is not drawn and validate reports it.
    for bad in [1.5, -0.1, f32::NAN, f32::INFINITY] {
        let b = s.with_height_blend(bad);
        assert!(b.check().is_err(), "{bad}");
        let g = pack_cell(&one_cell(b), &bake, 0);
        assert_eq!(g.floor_blend, [0, 0, 0, pack_uv_origin(&w.cells[0].uv_origin)], "{bad}");
    }
    let r = validate(&one_cell(s.with_height_blend(1.5)));
    assert!(r.errors.iter().any(|e| e == "cell 0: floor splat: height_blend 1.5 is outside 0..=1"), "{:?}", r.errors);
    assert!(validate(&one_cell(s.with_height_blend(1.0))).errors.is_empty());
}

#[test]
fn serialized_only_when_set() {
    let s = FloorSplat::new(mat::GRASS_TURF, [255, 0, 0, 255]);
    let json = serde_json::to_string(&s).unwrap();
    assert!(!json.contains("height_blend"), "{json}");
    let parsed: FloorSplat =
        serde_json::from_str(r#"{"mats": [29, 0], "weights": [[255, 255, 0, 0], [0, 0, 0, 0]]}"#).unwrap();
    assert_eq!(parsed.height_blend, 0.0);
    let h = s.with_height_blend(0.7);
    let json = serde_json::to_string(&h).unwrap();
    assert!(json.contains("\"height_blend\":0.7"), "{json}");
    assert_eq!(serde_json::from_str::<FloorSplat>(&json).unwrap(), h);
}

#[test]
fn material_heights_are_per_material_fields_in_0_to_1() {
    let mut rng = Rng::new(31);
    let (mut lo, mut hi, mut differ) = (f32::MAX, f32::MIN, 0);
    for _ in 0..4000 {
        let w = [rng.f32() * 256.0, rng.f32() * 256.0];
        let (g, c) = (floor_material_height(mat::GRASS_TURF, w), floor_material_height(mat::CONCRETE, w));
        (lo, hi) = (lo.min(g.min(c)), hi.max(g.max(c)));
        differ += ((g - c).abs() > 0.05) as u32;
        // Continuous (a millimetre away changes little) and repeating every 256 cells.
        let near = floor_material_height(mat::GRASS_TURF, [w[0] + 5e-4, w[1]]);
        assert!((near - g).abs() < 0.02, "{w:?}: {g} then {near}");
        let wrapped = floor_material_height(mat::GRASS_TURF, [w[0] + 256.0, w[1] - 256.0]);
        assert!((wrapped - g).abs() < 1e-3, "{w:?}: {g} against {wrapped}");
    }
    assert!(lo >= 0.0 && hi <= 1.0 && hi - lo > 0.5, "heights from {lo} to {hi}");
    assert!(differ > 2000, "two materials share their heights at {} of 4000 points", 4000 - differ);
}

/// Uniform corner weights just above one half, no noise and a hard border: without height
/// blending the layer covers the whole cell.
fn half_and_half(mat: u8) -> FloorSplat {
    FloorSplat::new(mat, [128; 4]).with_border(1.0, 0.0)
}

#[test]
fn the_higher_material_shows_where_the_field_is_one_half() {
    let flat = one_cell(half_and_half(mat::GRASS_TURF));
    let w = one_cell(half_and_half(mat::GRASS_TURF).with_height_blend(1.0));
    let c = &w.cells[0];
    let mut rng = Rng::new(100);
    let (mut grass, mut concrete) = (0, 0);
    for _ in 0..4000 {
        let p = [rng.f32(), rng.f32()];
        assert_eq!(flat.floor_material_at(0, p), Some(mat::GRASS_TURF));
        let (hg, hc) =
            (floor_material_height(mat::GRASS_TURF, tex(c, p)), floor_material_height(mat::CONCRETE, tex(c, p)));
        let lw = c.floor_material_weights(p);
        assert!((lw.iter().map(|e| e.1).sum::<f32>() - 1.0).abs() < 1e-5, "{lw:?}");
        assert!(lw.iter().all(|e| (0.0..=1.0).contains(&e.1)), "{lw:?}");
        if (hg - hc).abs() > 0.01 {
            let want = if hg > hc { mat::GRASS_TURF } else { mat::CONCRETE };
            assert_eq!(c.floor_material_at(p), want, "at {p:?}: grass {hg}, concrete {hc}");
            grass += (want == mat::GRASS_TURF) as u32;
            concrete += (want == mat::CONCRETE) as u32;
        }
    }
    assert!(grass > 1000 && concrete > 1000, "{grass} grass, {concrete} concrete");
}

#[test]
fn the_second_layer_compares_with_what_lies_under_it() {
    // Grass rising from west to east (itself height-blended), asphalt at one half everywhere on
    // top: asphalt shows where it stands higher than whichever of grass and concrete is below.
    let grass = FloorSplat::new(mat::GRASS_TURF, [255, 255, 0, 0]).with_border(1.0, 0.0).with_height_blend(1.0);
    let lower = one_cell(grass);
    let w = one_cell(grass.with_second(mat::ASPHALT, [128; 4]));
    let c = &w.cells[0];
    let mut rng = Rng::new(5);
    let mut seen = [[0u32; 2]; 2];
    for _ in 0..6000 {
        let p = [rng.f32(), rng.f32()];
        // Layer 0's weight there, from the same splat without the second layer.
        let ta = lower.cells[0].floor_material_weights(p)[1].1;
        if ta > 0.01 && ta < 0.99 {
            continue;
        }
        let on_grass = ta > 0.5;
        let under = if on_grass { mat::GRASS_TURF } else { mat::CONCRETE };
        let ha = floor_material_height(mat::ASPHALT, tex(c, p));
        let hu = floor_material_height(under, tex(c, p));
        if (ha - hu).abs() > 0.01 {
            let want = if ha > hu { mat::ASPHALT } else { under };
            assert_eq!(c.floor_material_at(p), want, "at {p:?}: asphalt {ha}, {under} {hu}");
            seen[on_grass as usize][(want == mat::ASPHALT) as usize] += 1;
        }
    }
    assert!(seen.iter().flatten().all(|&n| n > 300), "{seen:?}");
}

#[test]
fn line_layers_ignore_it() {
    let s = FloorSplat::new(mat::GRASS_TURF, [200, 60, 30, 128])
        .with_line(mat::ASPHALT, FloorLine::strip(0.4, 0.05, 0.2, 0.1));
    let (off, on) = (one_cell(s), one_cell(s.with_height_blend(1.0)));
    let mut rng = Rng::new(9);
    let mut moved = 0;
    for _ in 0..2000 {
        let p = [rng.f32(), rng.f32()];
        let (a, b) = (off.cells[0].floor_material_weights(p), on.cells[0].floor_material_weights(p));
        assert_eq!(a[2], b[2], "the line layer moved at {p:?}");
        moved += (a[1].1 != b[1].1) as u32;
    }
    assert!(moved > 200, "the corner layer under the line moved at only {moved} points");
}

/// A 3x1 patch whose grass weight rises from 0 (west edge) to 1 (east edge).
fn ramp(strength: f32) -> (World, Patch) {
    let (mut b, p) = room(3, 1);
    b.paint_floor_splat(&p, mat::GRASS_TURF, &[0.0, 0.4, 0.6, 1.0, 0.0, 0.4, 0.6, 1.0]).unwrap();
    assert_eq!(b.set_floor_height_blend(&p, strength).unwrap(), if strength > 0.0 { 3 } else { 0 });
    (finish(b, &p), p)
}

#[test]
fn strength_scales_the_effect_and_zero_is_exact() {
    let (base, p) = ramp(0.0);
    let mut rng = Rng::new(77);
    let pts: Vec<(u32, [f32; 2])> = (0..6000).map(|_| (rng.next_u32() % 3, [rng.f32(), rng.f32()])).collect();
    let mut prev = 0;
    for strength in [0.0, 0.25, 0.5, 1.0] {
        let (w, _) = ramp(strength);
        let mut changed = 0;
        for &(x, q) in &pts {
            let cell = p.at(x, 0);
            let (a, b) = (base.floor_material_weights(cell, q).unwrap(), w.floor_material_weights(cell, q).unwrap());
            if strength == 0.0 {
                assert_eq!(a, b, "strength 0 changed the weights at {q:?}");
            }
            changed += (base.floor_material_at(cell, q) != w.floor_material_at(cell, q)) as u32;
        }
        println!("strength {strength}: {changed} of {} points change material", pts.len());
        assert!(strength == 0.0 || changed > prev, "strength {strength}: {changed} points change (before: {prev})");
        prev = changed;
    }
    assert!(prev > 600, "full strength changes the material at only {prev} points");
}

#[test]
fn cells_stay_joined_and_painted_edges_stay_put() {
    let (w, p) = ramp(1.0);
    let grass_of = |lw: [(u8, f32); 3]| lw.iter().filter(|e| e.0 == mat::GRASS_TURF).map(|e| e.1).sum::<f32>();
    for x in 0..2 {
        for k in 0..=200 {
            let y = k as f32 / 200.0;
            let (l, r) = (
                w.floor_material_weights(p.at(x, 0), [1.0, y]).unwrap(),
                w.floor_material_weights(p.at(x + 1, 0), [0.0, y]).unwrap(),
            );
            assert!((grass_of(l) - grass_of(r)).abs() < 1e-4, "edge {x} at y = {y}: {l:?} against {r:?}");
        }
    }
    // Where the corner field is 0 or 1 the heights move nothing: the patch still meets plain
    // concrete on its west edge and plain grass on its east edge.
    for k in 0..=200 {
        let y = k as f32 / 200.0;
        assert_eq!(grass_of(w.floor_material_weights(p.at(0, 0), [0.0, y]).unwrap()), 0.0);
        assert_eq!(grass_of(w.floor_material_weights(p.at(2, 0), [1.0, y]).unwrap()), 1.0);
    }
}

#[test]
fn the_query_reads_the_packed_record() {
    let s = FloorSplat::new(mat::GRASS_TURF, [230, 140, 20, 90])
        .with_second(mat::ASPHALT, [10, 150, 200, 60])
        .with_height_blend(0.6);
    let (mut b, p) = room(1, 1);
    b.cell_mut(p.at(0, 0)).floor_splat = Some(s);
    b.cell_mut(p.at(0, 0)).uv_origin.x = 37;
    let w = finish(b, &p);
    let g = pack_cell(&w, &LightBake::flat(1, 0.3), 0);
    let mut rng = Rng::new(3);
    for _ in 0..2000 {
        let q = [rng.f32(), rng.f32()];
        assert_eq!(w.floor_material_weights(0, q).unwrap(), unpack_floor_weights(&g, q), "at {q:?}");
    }
}

#[test]
fn set_floor_height_blend_sets_every_splat_of_a_patch() {
    let (mut b, p) = room(3, 2);
    b.paint_floor_splat(&p, mat::GRASS_TURF, &[0.0, 0.5, 1.0, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.5, 1.0, 1.0]).unwrap();
    let splats = b.cells.iter().filter(|c| c.floor_splat.is_some()).count();
    assert!(splats == 4 && b.cells.iter().any(|c| c.floor_splat.is_none()), "{splats} splats");
    let before = b.cells.clone();
    for bad in [f32::NAN, 1.5, -0.1] {
        let e = b.set_floor_height_blend(&p, bad).unwrap_err();
        assert!(e.contains("outside 0..=1"), "{e}");
    }
    let past = Patch { base: p.base, w: 3, h: 3 };
    let e = b.set_floor_height_blend(&past, 0.5).unwrap_err();
    assert!(e.contains("reaches past the builder's 6 cells"), "{e}");
    assert_eq!(b.cells, before, "a refused call changed the builder");

    assert_eq!(b.set_floor_height_blend(&p, 0.8).unwrap(), 4);
    assert_eq!(b.set_floor_height_blend(&p, 0.8).unwrap(), 0, "setting it again changes nothing");
    for (c, old) in b.cells.iter().zip(&before) {
        match (c.floor_splat, old.floor_splat) {
            (Some(s), Some(o)) => assert_eq!(s, o.with_height_blend(0.8)),
            (None, None) => assert_eq!(c, old),
            other => panic!("{other:?}"),
        }
    }
    // Painting again keeps the strength of the splats it repaints.
    b.paint_floor_splat(&p, mat::ASPHALT, &[0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5]).unwrap();
    let kept = b.cells.iter().filter_map(|c| c.floor_splat).filter(|s| s.height_blend == 0.8).count();
    assert!(kept >= 4, "{kept} splats kept their strength");
}
