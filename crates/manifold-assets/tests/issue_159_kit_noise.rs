//! Issue #159: cellular and gradient noise, anisotropic fBm, non-square normal maps, edge-aware
//! blur, table-driven sRGB conversion, and occlusion applied once by the surface baker.

use manifold_assets::materials::{bake_pbr_texture_maps, builtin_material_defs};
use manifold_assets::math::{linear_to_srgb, linear_to_srgb_u8, srgb_to_linear, srgb_u8_to_linear};
use manifold_assets::realism_kit::KitProfile;
use manifold_assets::realism_kit::maps::{height_to_normal_map, height_to_normal_map_xy};
use manifold_assets::realism_kit::noise::{
    BlurEdge, box_blur, box_blur_wrap, fbm2_gradient_periodic_xy, fbm2_periodic_xy, gradient_noise2_periodic_xy,
    gradient_noise3, value_noise2_periodic_xy, worley2_periodic, worley3,
};
use manifold_assets::realism_kit::rock::{RockParams, build_rock};
use manifold_assets::realism_kit::surfaces::{SurfaceKind, build_surface};
use manifold_core::Rng;

/// Brute-force nearest and second-nearest feature distance over a wide neighbourhood, with the
/// feature points recovered from the noise itself at `jitter` (a point is where `f1 == 0`).
fn points_2d(period_u: u32, period_v: u32, jitter: f32, seed: u32) -> Vec<[f32; 2]> {
    // Find each cell's point by a fine search inside the cell for the minimum of f1.
    let mut pts = Vec::new();
    for cy in 0..period_v {
        for cx in 0..period_u {
            let mut best = (f32::INFINITY, [0.0f32; 2]);
            let steps = 64;
            for sy in 0..steps {
                for sx in 0..steps {
                    let px = cx as f32 + (sx as f32 + 0.5) / steps as f32;
                    let py = cy as f32 + (sy as f32 + 0.5) / steps as f32;
                    let w =
                        worley2_periodic(px / period_u as f32, py / period_v as f32, period_u, period_v, jitter, seed);
                    if w.f1 < best.0 {
                        best = (w.f1, [px, py]);
                    }
                }
            }
            pts.push(best.1);
        }
    }
    pts
}

#[test]
fn worley2_is_exact_against_a_brute_force_search() {
    let (pu, pv, seed) = (5u32, 4u32, 77u32);
    let pts = points_2d(pu, pv, 1.0, seed);
    assert_eq!(pts.len(), 20);
    let mut rng = Rng::new(1);
    let tol = 0.03; // the points are located to 1/64 of a cell
    for _ in 0..4000 {
        let (u, v) = (rng.f32(), rng.f32());
        let (x, y) = (u * pu as f32, v * pv as f32);
        let mut d: Vec<f32> = Vec::new();
        for p in &pts {
            for iy in -2..=2 {
                for ix in -2..=2 {
                    let dx = p[0] + (ix * pu as i32) as f32 - x;
                    let dy = p[1] + (iy * pv as i32) as f32 - y;
                    d.push((dx * dx + dy * dy).sqrt());
                }
            }
        }
        d.sort_by(|a, b| a.total_cmp(b));
        let w = worley2_periodic(u, v, pu, pv, 1.0, seed);
        assert!((w.f1 - d[0]).abs() < tol, "f1 {} vs brute {} at ({u}, {v})", w.f1, d[0]);
        assert!((w.f2 - d[1]).abs() < tol, "f2 {} vs brute {} at ({u}, {v})", w.f2, d[1]);
    }
}

#[test]
fn worley2_is_ordered_bounded_seeded_and_tiles() {
    let mut rng = Rng::new(2);
    let (pu, pv) = (7u32, 3u32);
    let mut differs = 0;
    for _ in 0..5000 {
        let (u, v) = (rng.f32(), rng.f32());
        let w = worley2_periodic(u, v, pu, pv, 0.9, 11);
        assert!(w.f1.is_finite() && w.f2.is_finite());
        assert!(w.f1 >= 0.0 && w.f1 <= w.f2, "f1 {} f2 {}", w.f1, w.f2);
        assert!(w.f1 <= std::f32::consts::SQRT_2 + 1e-5);
        assert!(w.edge() >= 0.0);
        assert_eq!(w, worley2_periodic(u, v, pu, pv, 0.9, 11), "deterministic");
        // Whole tiles away is the same sample (up to the float error of `u + 1.0`).
        let far = worley2_periodic(u + 1.0, v - 2.0, pu, pv, 0.9, 11);
        assert!((w.f1 - far.f1).abs() < 1e-4 && (w.f2 - far.f2).abs() < 1e-4, "{w:?} vs {far:?}");
        if w != worley2_periodic(u, v, pu, pv, 0.9, 12) {
            differs += 1;
        }
    }
    assert!(differs > 4900, "a different seed must give a different pattern ({differs}/5000)");

    // Continuous across both seams: distances are 1-Lipschitz in lattice units.
    let e = 1.0e-4f32;
    for i in 0..200 {
        let t = (i as f32 + 0.5) / 200.0;
        let (a, b) = (worley2_periodic(e, t, pu, pv, 1.0, 5), worley2_periodic(1.0 - e, t, pu, pv, 1.0, 5));
        assert!((a.f1 - b.f1).abs() <= 2.0 * e * pu as f32 + 1e-4, "u seam at v={t}: {} vs {}", a.f1, b.f1);
        assert!((a.f2 - b.f2).abs() <= 2.0 * e * pu as f32 + 1e-4);
        let (a, b) = (worley2_periodic(t, e, pu, pv, 1.0, 5), worley2_periodic(t, 1.0 - e, pu, pv, 1.0, 5));
        assert!((a.f1 - b.f1).abs() <= 2.0 * e * pv as f32 + 1e-4, "v seam at u={t}: {} vs {}", a.f1, b.f1);
    }
}

#[test]
fn worley2_cell_ids_are_constant_per_cell_and_shared_across_the_seam() {
    // With no jitter the cells are the lattice squares.
    let (pu, pv) = (4u32, 6u32);
    let mut ids = std::collections::BTreeSet::new();
    for cy in 0..pv {
        for cx in 0..pu {
            let at = |ox: f32, oy: f32| {
                worley2_periodic((cx as f32 + ox) / pu as f32, (cy as f32 + oy) / pv as f32, pu, pv, 0.0, 9)
            };
            let centre = at(0.5, 0.5);
            assert!(centre.f1 < 1e-5, "jitter 0 puts the point on the cell centre (f1 {})", centre.f1);
            assert!((centre.f2 - 1.0).abs() < 1e-5, "next point is one cell away (f2 {})", centre.f2);
            for (ox, oy) in [(0.1, 0.1), (0.9, 0.2), (0.3, 0.85), (0.6, 0.6)] {
                assert_eq!(at(ox, oy).cell_id, centre.cell_id);
            }
            let corner = at(0.001, 0.001);
            assert!((corner.f1 - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01);
            ids.insert(centre.cell_id);
        }
    }
    assert_eq!(ids.len(), (pu * pv) as usize, "every cell has its own id");

    // The cell that straddles the u seam has one id on both sides of it.
    let (per, seed) = (5u32, 31u32);
    let mut straddling = 0;
    for i in 0..400 {
        let v = (i as f32 + 0.5) / 400.0;
        let left = worley2_periodic(1.0e-5, v, per, per, 1.0, seed);
        let right = worley2_periodic(1.0 - 1.0e-5, v, per, per, 1.0, seed);
        // Skip the few samples that sit on a cell border, where the nearest point is ambiguous.
        if left.edge() > 0.01 && right.edge() > 0.01 {
            assert_eq!(left.cell_id, right.cell_id, "v = {v}");
            straddling += 1;
        }
    }
    assert!(straddling > 300);
}

#[test]
fn worley3_is_ordered_bounded_and_matches_a_wide_search() {
    let mut rng = Rng::new(3);
    for _ in 0..3000 {
        let p = [
            rng.range_f32(-20.0, 20.0),
            rng.range_f32(-20.0, 20.0),
            rng.range_f32(-20.0, 20.0),
        ];
        let w = worley3(p, 1.0, 4);
        assert!(w.f1 >= 0.0 && w.f1 <= w.f2 && w.f2.is_finite());
        assert!(w.f1 <= 3.0f32.sqrt() + 1e-5);
        assert_eq!(w, worley3(p, 1.0, 4));
        // Stepping a little moves the distances by no more than the step.
        let q = [p[0] + 0.01, p[1] - 0.01, p[2] + 0.01];
        let w2 = worley3(q, 1.0, 4);
        assert!((w.f1 - w2.f1).abs() <= 0.0175 && (w.f2 - w2.f2).abs() <= 0.0175, "{w:?} vs {w2:?}");
    }
    let centre = worley3([2.5, -3.5, 7.5], 0.0, 1);
    assert!(centre.f1 < 1e-5 && (centre.f2 - 1.0).abs() < 1e-5);
    assert_ne!(worley3([0.3, 0.4, 0.5], 1.0, 1), worley3([0.3, 0.4, 0.5], 1.0, 2));
}

#[test]
fn gradient_noise_is_bounded_zero_on_the_lattice_and_tiles() {
    let (pu, pv) = (6u32, 9u32);
    let mut rng = Rng::new(4);
    let (mut lo, mut hi, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
    for _ in 0..40_000 {
        let (u, v) = (rng.f32(), rng.f32());
        let n = gradient_noise2_periodic_xy(u, v, pu, pv, 21);
        assert!((-1.0..=1.0).contains(&n), "2-D gradient noise {n} out of range");
        // Whole tiles away is the same sample (up to the float error of `u + 3.0`).
        assert!((n - gradient_noise2_periodic_xy(u + 3.0, v - 1.0, pu, pv, 21)).abs() < 1e-4);
        lo = lo.min(n);
        hi = hi.max(n);
        sum += f64::from(n);

        let p = [
            rng.range_f32(-30.0, 30.0),
            rng.range_f32(-30.0, 30.0),
            rng.range_f32(-30.0, 30.0),
        ];
        let n3 = gradient_noise3(p, 21);
        assert!((-1.0..=1.0).contains(&n3), "3-D gradient noise {n3} out of range");
    }
    assert!(lo < -0.6 && hi > 0.6, "2-D gradient noise uses its range ({lo}..{hi})");
    assert!((sum / 40_000.0).abs() < 0.02, "2-D gradient noise is centred on zero");

    for y in 0..=pv {
        for x in 0..=pu {
            assert_eq!(gradient_noise2_periodic_xy(x as f32 / pu as f32, y as f32 / pv as f32, pu, pv, 3), 0.0);
        }
    }
    for p in [[0.0, 0.0, 0.0], [3.0, -2.0, 7.0], [-11.0, 4.0, 0.0]] {
        assert_eq!(gradient_noise3(p, 8), 0.0);
    }

    // Continuous across the seams (slope is at most a few units per lattice cell).
    let e = 1.0e-4f32;
    for i in 0..200 {
        let t = (i as f32 + 0.5) / 200.0;
        let a = gradient_noise2_periodic_xy(e, t, pu, pv, 5) - gradient_noise2_periodic_xy(1.0 - e, t, pu, pv, 5);
        let b = gradient_noise2_periodic_xy(t, e, pu, pv, 5) - gradient_noise2_periodic_xy(t, 1.0 - e, pu, pv, 5);
        assert!(a.abs() < 0.02 && b.abs() < 0.02, "seam jump {a} / {b} at {t}");
    }
    assert_ne!(gradient_noise2_periodic_xy(0.37, 0.61, pu, pv, 1), gradient_noise2_periodic_xy(0.37, 0.61, pu, pv, 2));
    assert_ne!(gradient_noise3([0.3, 0.6, 0.2], 1), gradient_noise3([0.3, 0.6, 0.2], 2));
}

#[test]
fn fbm_xy_tiles_for_any_whole_lacunarity_and_is_anisotropic() {
    type Fbm = fn(f32, f32, u32, u32, u32, u32, f32, u32) -> f32;
    for (name, f) in [
        ("value", fbm2_periodic_xy as Fbm),
        ("gradient", fbm2_gradient_periodic_xy as Fbm),
    ] {
        for lac in [1u32, 2, 3] {
            let e = 2.0e-5f32;
            for i in 0..100 {
                let t = (i as f32 + 0.5) / 100.0;
                let du = f(e, t, 4, 3, 4, lac, 0.5, 9) - f(1.0 - e, t, 4, 3, 4, lac, 0.5, 9);
                let dv = f(t, e, 4, 3, 4, lac, 0.5, 9) - f(t, 1.0 - e, 4, 3, 4, lac, 0.5, 9);
                assert!(du.abs() < 0.05 && dv.abs() < 0.05, "{name} lacunarity {lac}: seam jump {du} / {dv}");
                let shifted = f(t + 1.0, 1.3, 4, 3, 4, lac, 0.5, 9);
                assert!((f(t, 0.3, 4, 3, 4, lac, 0.5, 9) - shifted).abs() < 1e-3, "{name} lacunarity {lac}");
            }
        }

        // Many periods along u, few along v: the field changes much faster along u.
        let (mut gu, mut gv) = (0.0f64, 0.0f64);
        let mut rng = Rng::new(6);
        let h = 1.0e-3f32;
        for _ in 0..4000 {
            let (u, v) = (rng.range_f32(0.01, 0.99), rng.range_f32(0.01, 0.99));
            let c = f(u, v, 64, 2, 3, 2, 0.5, 3);
            gu += f64::from((f(u + h, v, 64, 2, 3, 2, 0.5, 3) - c).abs());
            gv += f64::from((f(u, v + h, 64, 2, 3, 2, 0.5, 3) - c).abs());
        }
        assert!(gu > 8.0 * gv, "{name}: mean |d/du| {gu} should far exceed mean |d/dv| {gv}");

        // Bounded by the geometric series of the gains; zero octaves give zero.
        for _ in 0..2000 {
            let n = f(rng.f32(), rng.f32(), 5, 7, 5, 3, 0.5, 1);
            assert!(n.abs() <= 1.0 + 0.5 + 0.25 + 0.125 + 0.0625 + 1e-5);
        }
        assert_eq!(f(0.2, 0.7, 5, 7, 0, 2, 0.5, 1), 0.0);
        // Huge periods and lacunarity do not overflow or panic.
        assert!(f(0.2, 0.7, u32::MAX, u32::MAX, 40, u32::MAX, 0.9, 1).is_finite());
    }

    // The value variant is the octave sum the oak-plank baker used to write out by hand.
    let (u, v, seed) = (0.413f32, 0.762f32, 1234u32);
    let (mut sum, mut amp) = (0.0f32, 1.0f32);
    for k in 0..3u32 {
        let nv = value_noise2_periodic_xy(u, v, 192u32 << k, 6u32 << k, seed.wrapping_add(k));
        sum += amp * (2.0 * nv - 1.0);
        amp *= 0.5;
    }
    assert_eq!(fbm2_periodic_xy(u, v, 192, 6, 3, 2, 0.5, seed), sum);
}

#[test]
fn normal_map_xy_matches_square_and_scales_each_axis_alone() {
    let (w, h) = (48u32, 32u32);
    let mut rng = Rng::new(7);
    let field: Vec<f32> = (0..w * h).map(|_| rng.range_f32(0.0, 0.004)).collect();
    for wrap in [true, false] {
        assert_eq!(
            height_to_normal_map_xy(&field, w, h, 0.002, 0.002, wrap),
            height_to_normal_map(&field, w, h, 0.002, wrap)
        );
    }

    // A ramp rising to the right: only texel_u_m changes its slope.
    let ramp: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 * 0.001).collect();
    let texel = |m: &[u8]| -> [u8; 4] {
        let o = ((h / 2 * w + w / 2) * 4) as usize;
        [m[o], m[o + 1], m[o + 2], m[o + 3]]
    };
    let base = texel(&height_to_normal_map_xy(&ramp, w, h, 0.004, 0.004, false));
    let narrow_u = texel(&height_to_normal_map_xy(&ramp, w, h, 0.002, 0.004, false));
    let narrow_v = texel(&height_to_normal_map_xy(&ramp, w, h, 0.004, 0.002, false));
    assert_eq!(base[1], 128, "a ramp along u has no v slope");
    assert!(base[0] < 128, "the normal leans away from the rise (x = {})", base[0]);
    assert!(narrow_u[0] < base[0] - 10, "halving texel_u_m steepens x: {} vs {}", narrow_u[0], base[0]);
    assert_eq!(narrow_v, base, "texel_v_m does not touch a ramp along u");
    // slope = 0.001 / texel_u_m: 0.25 and 0.5.
    let x_of = |slope: f32| ((-slope / (slope * slope + 1.0).sqrt() * 0.5 + 0.5) * 255.0).round() as u8;
    assert_eq!(base[0], x_of(0.25));
    assert_eq!(narrow_u[0], x_of(0.5));

    // And the same along v (row 0 is the top, so a field rising downwards leans the normal up).
    let ramp_v: Vec<f32> = (0..w * h).map(|i| (i / w) as f32 * 0.001).collect();
    let a = texel(&height_to_normal_map_xy(&ramp_v, w, h, 0.004, 0.004, false));
    let b = texel(&height_to_normal_map_xy(&ramp_v, w, h, 0.004, 0.002, false));
    assert_eq!(a[0], 128);
    assert!(a[1] > 128 && b[1] > a[1] + 10, "halving texel_v_m steepens y: {} vs {}", b[1], a[1]);
}

#[test]
fn box_blur_matches_the_wrapping_blur_and_supports_clamp_and_rectangles() {
    let mut rng = Rng::new(8);
    let n = 37u32;
    let src: Vec<f32> = (0..n * n).map(|_| rng.f32()).collect();
    for (r, passes) in [(1u32, 1u32), (3, 2), (20, 3), (50, 1)] {
        let (mut a, mut b) = (src.clone(), src.clone());
        box_blur_wrap(&mut a, n, r, passes);
        box_blur(&mut b, n, n, r, passes, BlurEdge::Wrap);
        assert_eq!(a, b, "radius {r}, {passes} passes");
    }

    // Rectangular buffers, both edge modes: the wrapping blur keeps the mean, a constant field
    // stays constant, and one pass equals a direct window average.
    let (w, h) = (23u32, 9u32);
    let rect: Vec<f32> = (0..w * h).map(|_| rng.f32()).collect();
    let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    let mut wrapped = rect.clone();
    box_blur(&mut wrapped, w, h, 2, 2, BlurEdge::Wrap);
    assert!((mean(&wrapped) - mean(&rect)).abs() < 1e-6);
    assert_ne!(wrapped, rect);

    for edge in [BlurEdge::Wrap, BlurEdge::Clamp] {
        let mut flat = vec![0.375f32; (w * h) as usize];
        box_blur(&mut flat, w, h, 4, 3, edge);
        assert!(flat.iter().all(|&v| (v - 0.375).abs() < 1e-6), "{edge:?} keeps a constant field");

        let r = 2i32;
        let mut got = rect.clone();
        box_blur(&mut got, w, h, r as u32, 1, edge);
        let at = |x: i32, y: i32| -> f64 {
            let (xx, yy) = match edge {
                BlurEdge::Wrap => (x.rem_euclid(w as i32), y.rem_euclid(h as i32)),
                BlurEdge::Clamp => (x.clamp(0, w as i32 - 1), y.clamp(0, h as i32 - 1)),
            };
            f64::from(rect[(yy * w as i32 + xx) as usize])
        };
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let mut s = 0.0f64;
                for dy in -r..=r {
                    for dx in -r..=r {
                        s += at(x + dx, y + dy);
                    }
                }
                let want = s / f64::from((2 * r + 1) * (2 * r + 1));
                let have = f64::from(got[(y * w as i32 + x) as usize]);
                assert!((have - want).abs() < 2e-6, "{edge:?} at ({x}, {y}): {have} vs {want}");
            }
        }
    }

    // Clamp does not pull the far edge in: a bright left column stays out of the right column.
    let mut step = vec![0.0f32; (w * h) as usize];
    for y in 0..h {
        step[(y * w) as usize] = 1.0;
    }
    let (mut clamped, mut wrapped) = (step.clone(), step);
    box_blur(&mut clamped, w, h, 3, 1, BlurEdge::Clamp);
    box_blur(&mut wrapped, w, h, 3, 1, BlurEdge::Wrap);
    assert_eq!(clamped[(w - 1) as usize], 0.0);
    assert!(wrapped[(w - 1) as usize] > 0.1);

    // Degenerate arguments leave the buffer alone.
    let mut same = rect.clone();
    box_blur(&mut same, w, h, 0, 3, BlurEdge::Clamp);
    box_blur(&mut same, w, h, 3, 0, BlurEdge::Clamp);
    assert_eq!(same, rect);
    box_blur(&mut [], 0, 5, 2, 1, BlurEdge::Wrap);
}

#[test]
fn srgb_byte_conversions_match_the_exact_functions() {
    for b in 0..=255u8 {
        let lin = srgb_u8_to_linear(b);
        assert_eq!(lin, srgb_to_linear(b as f32 / 255.0), "byte {b}");
        assert_eq!(linear_to_srgb_u8(lin), b, "round trip of byte {b}");
    }
    let mut rng = Rng::new(10);
    for _ in 0..20_000 {
        let v = rng.f32();
        let exact = linear_to_srgb(v) * 255.0;
        let got = f32::from(linear_to_srgb_u8(v));
        // The same byte as rounding, except within float error of a .5 tie.
        assert!((got - exact).abs() <= 0.5 + 1e-3, "{v}: byte {got} vs exact {exact}");
    }
    assert_eq!(linear_to_srgb_u8(-1.0), 0);
    assert_eq!(linear_to_srgb_u8(7.0), 255);
    assert_eq!(linear_to_srgb_u8(f32::NAN), 0);
}

#[test]
fn surface_albedo_carries_no_occlusion() {
    let defs = builtin_material_defs();
    let mut occluded_total = 0usize;
    for (kind, seed) in [(SurfaceKind::Brick, 51u32), (SurfaceKind::OakPlanks, 52)] {
        let def = defs.iter().find(|d| d.slug == kind.base_slug()).expect("built-in def");
        let baked = bake_pbr_texture_maps(def, 128);
        let set = build_surface(kind, 128, seed).expect("surface");
        let mut occluded = 0usize;
        for i in 0..(128 * 128) {
            let o = i * 4;
            if set.orm[o] < 250 {
                occluded += 1;
            }
            for c in 0..3 {
                let (kit, base) = (i32::from(set.albedo[o + c]), i32::from(baked.albedo_rgba[o + c]));
                assert!(
                    (kit - base).abs() <= 1,
                    "{}: texel {i} channel {c} is {kit}, the base colour is {base} (occlusion {})",
                    kind.name(),
                    set.orm[o]
                );
            }
            assert_eq!(set.albedo[o + 3], 255);
        }
        assert!(occluded > 200, "{}: the ORM map still carries occlusion ({occluded} texels)", kind.name());
        occluded_total += occluded;
    }
    assert!(occluded_total > 0);
}

#[test]
fn rock_albedo_carries_no_occlusion() {
    // Occlusion and albedo used to move together (cavities were darkened in both maps). With
    // occlusion in ORM only, the albedo of the most and least occluded texels is the same on
    // average.
    let rock = build_rock(&RockParams::rock_a(KitProfile::Quick, 17)).expect("build rock");
    let lum = |o: usize| -> f64 {
        let m = &rock.maps.maps[0];
        f64::from(srgb_u8_to_linear(m[o]) + srgb_u8_to_linear(m[o + 1]) + srgb_u8_to_linear(m[o + 2])) / 3.0
    };
    let mut texels: Vec<(u8, f64)> = Vec::new();
    for (idx, &cov) in rock.maps.coverage.iter().enumerate() {
        if cov != 0 {
            texels.push((rock.maps.maps[2][idx * 4], lum(idx * 4)));
        }
    }
    texels.sort_by_key(|t| t.0);
    let fifth = texels.len() / 5;
    let mean = |s: &[(u8, f64)]| s.iter().map(|t| t.1).sum::<f64>() / s.len() as f64;
    let (dark, bright) = (mean(&texels[..fifth]), mean(&texels[texels.len() - fifth..]));
    assert!(texels[fifth].0 + 20 < texels[texels.len() - fifth].0, "the rock ORM map has an occlusion range");
    let rel = (bright - dark).abs() / bright;
    assert!(rel < 0.04, "albedo of occluded texels {dark:.4} vs open texels {bright:.4} (rel {rel:.3})");
}
