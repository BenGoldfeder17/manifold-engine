//! CPU tests for the realism kit `surfaces` group (R28b2).

use image::DynamicImage;
use manifold_assets::materials::{bake_pbr_texture_maps, builtin_material_defs};
use manifold_assets::math::srgb_to_linear;
use manifold_assets::realism_kit::maps::height_to_normal_map;
use manifold_assets::realism_kit::surfaces::{SurfaceKind, build_surface, encode_surface, surface_size};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use std::time::Instant;

fn quick_surfaces_opts(seed: u64) -> KitOptions {
    KitOptions { seed, profile: KitProfile::Quick, groups: vec![KitGroup::Surfaces] }
}

fn decode_rgba8(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let img = image::load_from_memory(bytes).expect("valid PNG").to_rgba8();
    let (w, h) = img.dimensions();
    (w, h, img.into_raw())
}

fn decode_luma16(bytes: &[u8]) -> (u32, u32, Vec<u16>) {
    let img = image::load_from_memory(bytes).expect("valid 16-bit PNG");
    match img {
        DynamicImage::ImageLuma16(buf) => {
            let (w, h) = buf.dimensions();
            (w, h, buf.into_raw())
        }
        other => panic!("expected ImageLuma16, got {:?}", other.color()),
    }
}

#[test]
fn each_set_writes_four_decodable_maps() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick_surfaces_opts(1), &mut sink).expect("generate surfaces");
    assert_eq!(manifest.surfaces.len(), 4);

    for entry in &manifest.surfaces {
        let (wa, ha, _) = decode_rgba8(sink.files.get(&entry.albedo).expect("albedo file"));
        let (wn, hn, _) = decode_rgba8(sink.files.get(&entry.normal).expect("normal file"));
        let (wo, ho, _) = decode_rgba8(sink.files.get(&entry.orm).expect("orm file"));
        let h_path = entry.height.as_ref().expect("height path");
        let (wh, hh, _) = decode_luma16(sink.files.get(h_path).expect("height file"));
        assert_eq!((wa, ha), (128, 128));
        assert_eq!((wn, hn), (128, 128));
        assert_eq!((wo, ho), (128, 128));
        assert_eq!((wh, hh), (128, 128));
    }
}

#[test]
fn maps_tile_without_a_seam() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick_surfaces_opts(1), &mut sink).expect("generate surfaces");

    let col_diff_rgba = |rgba: &[u8], n: usize, x0: usize, x1: usize| -> f64 {
        let mut s = 0.0f64;
        for y in 0..n {
            let a = (y * n + x0) * 4;
            let b = (y * n + x1) * 4;
            for c in 0..3 {
                s += (f64::from(rgba[a + c]) - f64::from(rgba[b + c])).abs();
            }
        }
        s / (n * 3) as f64
    };
    let row_diff_rgba = |rgba: &[u8], n: usize, y0: usize, y1: usize| -> f64 {
        let mut s = 0.0f64;
        for x in 0..n {
            let a = (y0 * n + x) * 4;
            let b = (y1 * n + x) * 4;
            for c in 0..3 {
                s += (f64::from(rgba[a + c]) - f64::from(rgba[b + c])).abs();
            }
        }
        s / (n * 3) as f64
    };
    let col_diff_u16 = |vals: &[u16], n: usize, x0: usize, x1: usize| -> f64 {
        (0..n).map(|y| (f64::from(vals[y * n + x0]) - f64::from(vals[y * n + x1])).abs()).sum::<f64>() / n as f64
    };
    let row_diff_u16 = |vals: &[u16], n: usize, y0: usize, y1: usize| -> f64 {
        (0..n).map(|x| (f64::from(vals[y0 * n + x]) - f64::from(vals[y1 * n + x])).abs()).sum::<f64>() / n as f64
    };

    for entry in &manifest.surfaces {
        // The built-in `brick` baker places mortar at `bu < 0.06 || bv < 0.10`, and `wood_planks`
        // places a seam at `px < 0.04 || px > 0.96` (so at size 128, `x = 127` has `px = 0.953`
        // while `x = 0` has `px = 0.0`). On those groove-aligned axes, compare `(N-1) -> 0` against
        // an interior boundary at the exact same baker phase (`N/4` or `N/2` horizontally, `N/8`
        // vertically); all other axes use the strict `<= 2 * mean_interior + 1` rule.
        let is_brick = entry.name == "kit_brick";
        let is_planks = entry.name == "kit_oak_planks";

        for (label, path) in [("albedo", &entry.albedo), ("normal", &entry.normal), ("orm", &entry.orm)] {
            let (w, h, rgba) = decode_rgba8(sink.files.get(path).expect(label));
            let n = w as usize;
            assert_eq!(h as usize, n);

            let mean_seam_x = col_diff_rgba(&rgba, n, n - 1, 0);
            let mean_int_x = (0..(n - 1)).map(|x| col_diff_rgba(&rgba, n, x, x + 1)).sum::<f64>() / (n - 1) as f64;
            let ref_x = if is_brick {
                col_diff_rgba(&rgba, n, n / 4 - 1, n / 4)
            } else if is_planks {
                col_diff_rgba(&rgba, n, n / 2 - 1, n / 2)
            } else {
                mean_int_x
            };
            assert!(
                mean_seam_x <= 2.0 * ref_x + 1.0,
                "{} {label} horizontal seam {mean_seam_x:.3} > 2*{ref_x:.3}+1",
                entry.name
            );

            let mean_seam_y = row_diff_rgba(&rgba, n, n - 1, 0);
            let mean_int_y = (0..(n - 1)).map(|y| row_diff_rgba(&rgba, n, y, y + 1)).sum::<f64>() / (n - 1) as f64;
            let ref_y = if is_brick { row_diff_rgba(&rgba, n, n / 8 - 1, n / 8) } else { mean_int_y };
            assert!(
                mean_seam_y <= 2.0 * ref_y + 1.0,
                "{} {label} vertical seam {mean_seam_y:.3} > 2*{ref_y:.3}+1",
                entry.name
            );
        }

        // Height 16-bit seam check.
        let h_path = entry.height.as_ref().expect("height path");
        let (w, _, vals) = decode_luma16(sink.files.get(h_path).expect("height"));
        let n = w as usize;

        let mean_seam_x = col_diff_u16(&vals, n, n - 1, 0);
        let mean_int_x = (0..(n - 1)).map(|x| col_diff_u16(&vals, n, x, x + 1)).sum::<f64>() / (n - 1) as f64;
        let ref_x = if is_brick {
            col_diff_u16(&vals, n, n / 4 - 1, n / 4)
        } else if is_planks {
            col_diff_u16(&vals, n, n / 2 - 1, n / 2)
        } else {
            mean_int_x
        };
        assert!(
            mean_seam_x <= 2.0 * ref_x + 256.0,
            "{} height horizontal seam {mean_seam_x:.2} > 2*{ref_x:.2}+256",
            entry.name
        );

        let mean_seam_y = row_diff_u16(&vals, n, n - 1, 0);
        let mean_int_y = (0..(n - 1)).map(|y| row_diff_u16(&vals, n, y, y + 1)).sum::<f64>() / (n - 1) as f64;
        let ref_y = if is_brick { row_diff_u16(&vals, n, n / 8 - 1, n / 8) } else { mean_int_y };
        assert!(
            mean_seam_y <= 2.0 * ref_y + 256.0,
            "{} height vertical seam {mean_seam_y:.2} > 2*{ref_y:.2}+256",
            entry.name
        );
    }
}

#[test]
fn normal_map_agrees_with_height_map() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick_surfaces_opts(1), &mut sink).expect("generate surfaces");

    for (kind, entry) in SurfaceKind::ALL.iter().zip(&manifest.surfaces) {
        let (_, _, nrm) = decode_rgba8(sink.files.get(&entry.normal).expect("normal"));
        let (_, _, h16) = decode_luma16(sink.files.get(entry.height.as_ref().unwrap()).expect("height"));
        let h_m: Vec<f32> = h16.iter().map(|&v| (v as f32 / 65535.0) * kind.height_range_m()).collect();
        let recomputed = height_to_normal_map(&h_m, 128, 128, kind.tile_m() / 128.0, true);

        let total = 128 * 128;
        let mut within_2 = 0usize;
        for i in 0..total {
            let o = i * 4;
            let ok = (0..3).all(|c| nrm[o + c].abs_diff(recomputed[o + c]) <= 2);
            if ok {
                within_2 += 1;
            }
        }
        let frac = within_2 as f64 / total as f64;
        assert!(frac >= 0.99, "{} normal/height agreement {:.4} < 0.99", entry.name, frac);
    }
}

#[test]
fn brick_mortar_is_recessed_and_occluded() {
    let defs = builtin_material_defs();
    let brick_def = defs.iter().find(|d| d.slug == "brick").expect("brick def");
    let baked = bake_pbr_texture_maps(brick_def, 128);
    let set = build_surface(SurfaceKind::Brick, 128, 11).expect("brick surface");

    let mut mortar_h = 0.0f64;
    let mut mortar_ao = 0.0f64;
    let mut mortar_n = 0usize;
    let mut brick_h = 0.0f64;
    let mut brick_ao = 0.0f64;
    let mut brick_n = 0usize;

    for i in 0..(128 * 128) {
        let h = f64::from(set.height[i]);
        let ao = f64::from(set.orm[i * 4]) / 255.0;
        if baked.orm_rgba[i * 4] < 179 {
            mortar_h += h;
            mortar_ao += ao;
            mortar_n += 1;
        } else {
            brick_h += h;
            brick_ao += ao;
            brick_n += 1;
        }
    }
    assert!(mortar_n > 100 && brick_n > 100);
    let mh = mortar_h / mortar_n as f64;
    let bh = brick_h / brick_n as f64;
    let mao = mortar_ao / mortar_n as f64;
    let bao = brick_ao / brick_n as f64;
    assert!(bh - mh >= 0.4, "brick height diff {bh:.3} - {mh:.3} < 0.4");
    assert!(mao < bao, "brick mortar ao {mao:.3} >= brick ao {bao:.3}");
}

#[test]
fn gravel_has_pebbles() {
    let set = build_surface(SurfaceKind::GravelSoil, 128, 23).expect("gravel surface");
    let total = 128 * 128;
    let mut peb_n = 0usize;
    let mut peb_h = 0.0f64;
    let mut soil_n = 0usize;
    let mut soil_h = 0.0f64;
    for i in 0..total {
        let rough = set.orm[i * 4 + 1] as f32 / 255.0;
        if rough < 0.75 {
            peb_n += 1;
            peb_h += f64::from(set.height[i]);
        } else {
            soil_n += 1;
            soil_h += f64::from(set.height[i]);
        }
    }
    let frac = peb_n as f64 / total as f64;
    assert!((0.2..=0.6).contains(&frac), "pebble fraction {frac:.3} out of [0.2, 0.6]");
    assert!(peb_h / peb_n as f64 > soil_h / soil_n as f64, "pebbles not higher than soil");
}

#[test]
fn plank_grain_runs_along_v() {
    let defs = builtin_material_defs();
    let def = defs.iter().find(|d| d.slug == "wood_planks").expect("wood_planks def");
    let baked = bake_pbr_texture_maps(def, 128);
    let set = build_surface(SurfaceKind::OakPlanks, 128, 31).expect("planks surface");
    let n = 128usize;

    let mut seam = vec![false; n * n];
    for i in 0..(n * n) {
        seam[i] = baked.orm_rgba[i * 4] < 179;
    }

    let near_seam = |x: usize, y: usize| -> bool {
        for dy in -2..=2isize {
            let yy = (y as isize + dy).rem_euclid(n as isize) as usize;
            for dx in -2..=2isize {
                let xx = (x as isize + dx).rem_euclid(n as isize) as usize;
                if seam[yy * n + xx] {
                    return true;
                }
            }
        }
        false
    };

    let mut du_sum = 0.0f64;
    let mut dv_sum = 0.0f64;
    let mut count = 0usize;
    for y in 0..n {
        for x in 0..n {
            if near_seam(x, y) {
                continue;
            }
            let h0 = f64::from(set.height[y * n + x]);
            let hx = f64::from(set.height[y * n + ((x + 1) % n)]);
            let hy = f64::from(set.height[((y + 1) % n) * n + x]);
            du_sum += (hx - h0).abs();
            dv_sum += (hy - h0).abs();
            count += 1;
        }
    }
    assert!(count > 1000);
    let mean_du = du_sum / count as f64;
    let mean_dv = dv_sum / count as f64;
    assert!(mean_dv < mean_du, "plank grain |dH/dv|={mean_dv:.5} not below |dH/du|={mean_du:.5}");
}

#[test]
fn concrete_has_pores() {
    let set = build_surface(SurfaceKind::Concrete, 128, 41).expect("concrete surface");
    let n = 128usize;
    let mut pores = 0usize;
    for y in 0..n {
        for x in 0..n {
            let mut sum = 0.0f64;
            for dy in -2..=2isize {
                let yy = (y as isize + dy).rem_euclid(n as isize) as usize;
                for dx in -2..=2isize {
                    let xx = (x as isize + dx).rem_euclid(n as isize) as usize;
                    sum += f64::from(set.height[yy * n + xx]);
                }
            }
            let mean5 = sum / 25.0;
            if mean5 - f64::from(set.height[y * n + x]) >= 0.2 {
                pores += 1;
            }
        }
    }
    let frac = pores as f64 / (n * n) as f64;
    assert!((0.002..0.15).contains(&frac), "concrete pore fraction {frac:.4} out of (0.002, 0.15)");
}

#[test]
fn albedo_stays_near_the_baker() {
    let defs = builtin_material_defs();
    for (i, kind) in SurfaceKind::ALL.iter().enumerate() {
        let def = defs.iter().find(|d| d.slug == kind.base_slug()).expect("def");
        let baked = bake_pbr_texture_maps(def, 128);
        let set = build_surface(*kind, 128, 50 + i as u32).expect("surface");

        let mean_lin = |rgba: &[u8]| -> f64 {
            let mut sum = 0.0f64;
            let px = rgba.len() / 4;
            for k in 0..px {
                let o = k * 4;
                sum += f64::from(srgb_to_linear(rgba[o] as f32 / 255.0))
                    + f64::from(srgb_to_linear(rgba[o + 1] as f32 / 255.0))
                    + f64::from(srgb_to_linear(rgba[o + 2] as f32 / 255.0));
            }
            sum / (px * 3) as f64
        };

        let baker_m = mean_lin(&baked.albedo_rgba);
        let kit_m = mean_lin(&set.albedo);
        let rel = (kit_m - baker_m).abs() / baker_m.max(1e-6);
        let limit = if *kind == SurfaceKind::GravelSoil { 0.50 } else { 0.35 };
        assert!(
            rel <= limit,
            "{} mean linear albedo {kit_m:.4} vs baker {baker_m:.4} (rel {rel:.3} > {limit})",
            kind.name()
        );
    }
}

#[test]
fn surfaces_are_deterministic_and_seeded() {
    let mut s5a = MemorySink::default();
    let _ = generate_into(&quick_surfaces_opts(5), &mut s5a).expect("seed 5a");
    let mut s5b = MemorySink::default();
    let _ = generate_into(&quick_surfaces_opts(5), &mut s5b).expect("seed 5b");
    assert_eq!(s5a.files, s5b.files);

    let mut s6 = MemorySink::default();
    let _ = generate_into(&quick_surfaces_opts(6), &mut s6).expect("seed 6");
    for name in ["kit_gravel_soil", "kit_concrete"] {
        for map in ["albedo.png", "normal.png", "orm.png", "height.png"] {
            let path = format!("surfaces/{name}/{map}");
            assert_ne!(s5a.files.get(&path), s6.files.get(&path), "seed 6 should change {path}");
        }
    }
}

#[test]
fn manifest_entries_describe_the_sets() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick_surfaces_opts(1), &mut sink).expect("generate surfaces");
    assert_eq!(manifest.surfaces.len(), 4);

    for (kind, entry) in SurfaceKind::ALL.iter().zip(&manifest.surfaces) {
        assert_eq!(entry.name, kind.name());
        assert_eq!(entry.base_material, kind.base_slug());
        assert!((entry.tile_m - f64::from(kind.tile_m())).abs() < 1e-9);
        assert!((entry.height_range_m - f64::from(kind.height_range_m())).abs() < 1e-9);
        let scale = *entry.facts.get("world_uv_scale_cells").expect("world_uv_scale_cells");
        assert!((scale - entry.tile_m / 2.0).abs() < 1e-9);
        let repeats = 256.0 / scale;
        assert!(
            (repeats - repeats.round()).abs() < 1e-3,
            "{}: 256 / {scale} = {repeats} not within 1e-3 of an integer",
            entry.name
        );
        assert!(sink.files.contains_key(&entry.albedo));
        assert!(sink.files.contains_key(&entry.normal));
        assert!(sink.files.contains_key(&entry.orm));
        assert!(sink.files.contains_key(entry.height.as_ref().expect("height")));
        assert_eq!(entry.normal_convention, "opengl");
        assert!(entry.upright);
    }

    assert_eq!(surface_size(KitProfile::Full), 2048);
    assert!(build_surface(SurfaceKind::Brick, 100, 1).is_err());
    assert!(build_surface(SurfaceKind::Brick, 8192, 1).is_err());
}

#[test]
#[ignore]
fn full_surface_sets_time() {
    let t0 = Instant::now();
    let mut total_bytes = 0usize;
    for (i, kind) in SurfaceKind::ALL.iter().enumerate() {
        let ts = Instant::now();
        let set = build_surface(*kind, surface_size(KitProfile::Full), 100 + i as u32).expect("build full");
        let files = encode_surface(&set).expect("encode full");
        let bytes: usize = files.iter().map(|(_, b)| b.len()).sum();
        total_bytes += bytes;
        println!("  {:<18} {:>6.2} MB  {:.2} s", kind.name(), bytes as f64 / 1_048_576.0, ts.elapsed().as_secs_f64());
    }
    println!(
        "full_surface_sets_time total: {:.2} MB in {:.2} s",
        total_bytes as f64 / 1_048_576.0,
        t0.elapsed().as_secs_f64()
    );
}
