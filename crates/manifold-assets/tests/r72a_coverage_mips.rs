//! R72a: CPU tests for coverage-preserving physical alpha mips and `CutoutAlpha`.

use manifold_assets::MESH_TEX_SIZE;
use manifold_assets::bvh::NO_MESH_TEX;
use manifold_assets::mesh_texture::{
    COVERAGE_REFERENCE_CUTOFF, CutoutAlpha, LARGE_MESH_TEX_SIZE, MeshTexClass, bleed_transparent_texels,
    coverage_remap, cutout_alpha_planes, layer_mip_chain, mip_chain, reduce_large_layer,
};
use manifold_core::Rng;
use std::time::Instant;

/// Deterministic foliage card (~32% coverage): a dense inner core (~12% of the card), a lacy
/// outer crown ring (~41% of the card) of fine jittered leaves with ~44% local density and soft
/// edges (so plain mip averaging drops below 0.5 by level 4), and ~47% open alpha-0 sky.
fn leaf_texture(size: u32, seed: u64) -> Vec<u8> {
    let grid = 32usize;
    let mut rng = Rng::new(seed);
    let mut jitter = vec![([0.5f32, 0.5f32], 0.36f32, [48u8, 130, 40]); grid * grid];
    for cell in &mut jitter {
        let jx = 0.25 + rng.f32() * 0.50;
        let jy = 0.25 + rng.f32() * 0.50;
        let rad = 0.29 + rng.f32() * 0.15;
        let g = (112.0 + rng.f32() * 68.0) as u8;
        *cell = ([jx, jy], rad, [44, g, 38]);
    }
    let side = size as usize;
    let inv = 1.0 / size as f32;
    let mut out = vec![0u8; side * side * 4];
    for y in 0..side {
        let fy = (y as f32 + 0.5) * inv;
        let uy = fy * 2.0 - 1.0;
        for x in 0..side {
            let fx = (x as f32 + 0.5) * inv;
            let ux = fx * 2.0 - 1.0;
            let r_crown = (ux * ux + uy * uy).sqrt();
            let (alpha, col) = if r_crown <= 0.38 {
                let edge = ((0.38 - r_crown) / 0.03).clamp(0.0, 1.0);
                (edge, [42u8, 120, 36])
            } else if r_crown <= 0.78 {
                let gx = (fx * grid as f32).floor() as usize;
                let gy = (fy * grid as f32).floor() as usize;
                let lx = fx * grid as f32 - gx as f32;
                let ly = fy * grid as f32 - gy as f32;
                let (c, rad, rgb) = jitter[(gy % grid) * grid + (gx % grid)];
                let d = ((lx - c[0]).powi(2) + (ly - c[1]).powi(2)).sqrt();
                let a = ((rad * 1.15 - d) / (rad * 0.30)).clamp(0.0, 1.0);
                (a, rgb)
            } else {
                (0.0, [48, 128, 40])
            };
            let o = (y * side + x) * 4;
            out[o] = col[0];
            out[o + 1] = col[1];
            out[o + 2] = col[2];
            out[o + 3] = (alpha * 255.0).round() as u8;
        }
    }
    out
}

fn random_mixed_layer(size: u32, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let n = (size as usize) * (size as usize);
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let o = i * 4;
        out[o] = (rng.next_u32() & 0xFF) as u8;
        out[o + 1] = (rng.next_u32() & 0xFF) as u8;
        out[o + 2] = (rng.next_u32() & 0xFF) as u8;
        let pick = rng.next_u32() % 5;
        out[o + 3] = match pick {
            0 => 0,
            1 => 255,
            _ => (rng.next_u32() & 0xFF) as u8,
        };
    }
    out
}

fn coverage_rgba(rgba: &[u8], cutoff: u8) -> f64 {
    let chunks = rgba.as_chunks::<4>().0;
    let covered = chunks.iter().filter(|p| p[3] >= cutoff).count();
    covered as f64 / chunks.len() as f64
}

#[test]
fn stylised_chain_unchanged() {
    let sizes = [1u32, 2, 64, 256];
    for i in 0..20u64 {
        let size = sizes[(i as usize) % sizes.len()];
        let data = random_mixed_layer(size, 0x72A0_0001 + i);
        let expected0 = bleed_transparent_texels(&data, size).unwrap_or_else(|| data.clone());
        let mut expected = vec![expected0.clone()];
        expected.extend(mip_chain(&expected0, size));
        assert_eq!(layer_mip_chain(&data, size, false), expected, "stylised mismatch on layer {i} (size {size})");
    }
}

#[test]
fn opaque_layers_identical_in_both_models() {
    let mut rng = Rng::new(0x72A0_0999);
    for size in [1u32, 4, 64, 256] {
        let n = (size * size) as usize;
        let mut data = vec![0u8; n * 4];
        for i in 0..n {
            data[i * 4] = (rng.next_u32() & 0xFF) as u8;
            data[i * 4 + 1] = (rng.next_u32() & 0xFF) as u8;
            data[i * 4 + 2] = (rng.next_u32() & 0xFF) as u8;
            data[i * 4 + 3] = 255;
        }
        assert_eq!(
            layer_mip_chain(&data, size, true),
            layer_mip_chain(&data, size, false),
            "opaque layer of size {size} must be identical in both models"
        );
    }
}

#[test]
fn coverage_is_preserved_per_level() {
    let leaf = leaf_texture(256, 0x72A0_1EAF);
    let cov0 = coverage_rgba(&leaf, COVERAGE_REFERENCE_CUTOFF);
    assert!((0.20..=0.50).contains(&cov0), "expected leaf coverage ~35%, got {cov0:.3}");

    let phys = layer_mip_chain(&leaf, 256, true);
    let styl = layer_mip_chain(&leaf, 256, false);

    for (lvl, (p, s)) in phys.iter().zip(&styl).enumerate().skip(1) {
        let n_l = (p.len() / 4) as f64;
        let cp = coverage_rgba(p, COVERAGE_REFERENCE_CUTOFF);
        let cs = coverage_rgba(s, COVERAGE_REFERENCE_CUTOFF);
        println!(
            "R72a level {lvl} (n={n_l:.0}): cov0={cov0:.4}, phys={cp:.4} (err={:.4}), styl={cs:.4}",
            (cp - cov0).abs()
        );
        if n_l >= 16.0 {
            let tol = (1.0 / n_l).max(0.02);
            assert!(
                (cp - cov0).abs() <= tol,
                "level {lvl}: physical coverage {cp:.4} drifted from {cov0:.4} by {:.4} (> {tol:.4})",
                (cp - cov0).abs()
            );
        }
    }
    let styl_l4 = coverage_rgba(&styl[4], COVERAGE_REFERENCE_CUTOFF);
    assert!(
        cov0 - styl_l4 >= 0.10,
        "expected plain-average chain to lose >= 10 pts by level 4 (cov0={cov0:.4}, styl_l4={styl_l4:.4})"
    );
}

#[test]
fn remap_is_monotone_and_keeps_the_ends() {
    for t in 1u8..=255u8 {
        assert_eq!(coverage_remap(0, t), 0, "t={t}: 0 must map to 0");
        assert_eq!(coverage_remap(255, t), 255, "t={t}: 255 must map to 255");
        let mut prev = 0u8;
        for a in 0u8..=255u8 {
            let r = coverage_remap(a, t);
            assert!(r >= prev, "non-monotone at t={t}, a={a}: {r} < {prev}");
            assert_eq!(a >= t, r >= COVERAGE_REFERENCE_CUTOFF, "threshold invariant failed at t={t}, a={a}: remap={r}");
            prev = r;
        }
    }
}

#[test]
fn colour_and_level0_untouched() {
    let leaf = leaf_texture(256, 0x72A0_C010);
    let phys = layer_mip_chain(&leaf, 256, true);
    let styl = layer_mip_chain(&leaf, 256, false);
    assert_eq!(phys.len(), styl.len());
    assert_eq!(phys[0], styl[0], "level 0 must be identical byte for byte");
    for (lvl, (p, s)) in phys.iter().zip(&styl).enumerate().skip(1) {
        assert_eq!(p.len(), s.len());
        for (px, (cp, cs)) in p.as_chunks::<4>().0.iter().zip(s.as_chunks::<4>().0).enumerate() {
            assert_eq!(&cp[..3], &cs[..3], "level {lvl} texel {px}: colour bytes differed");
        }
    }
}

#[test]
fn planes_match_the_upload_bytes() {
    let mut layers = vec![(256u32, leaf_texture(256, 0x72A0_ABCD))];
    for i in 0..10u64 {
        let size = match i % 3 {
            0 => 64,
            1 => 128,
            _ => 256,
        };
        layers.push((size, random_mixed_layer(size, 0x72A0_5500 + i)));
    }
    for (idx, (size, data)) in layers.iter().enumerate() {
        let upload = layer_mip_chain(data, *size, true);
        let planes = cutout_alpha_planes(data, *size);
        assert_eq!(planes.len(), upload.len(), "layer {idx}: plane count mismatch");
        for (lvl, (plane, rgba)) in planes.iter().zip(&upload).enumerate() {
            let upload_alpha: Vec<u8> = rgba.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
            assert_eq!(plane, &upload_alpha, "layer {idx} level {lvl}: cutout_alpha_planes differed from upload alpha");
        }
    }
    // Wrong-sized buffer yields all-255 planes of the right sizes.
    let bad = cutout_alpha_planes(&[0u8; 17], 16);
    assert_eq!(bad.len(), 5);
    for (lvl, p) in bad.iter().enumerate() {
        let side = (16usize >> lvl).max(1);
        assert_eq!(p.len(), side * side);
        assert!(p.iter().all(|&a| a == 255));
    }
}

#[test]
fn cutout_alpha_reads_like_the_gpu() {
    let small = vec![
        leaf_texture(MESH_TEX_SIZE, 0x72A0_0010),
        random_mixed_layer(MESH_TEX_SIZE, 0x72A0_0011),
    ];
    let large = vec![leaf_texture(LARGE_MESH_TEX_SIZE, 0x72A0_0020)];

    for large_size in [LARGE_MESH_TEX_SIZE, MESH_TEX_SIZE] {
        let ca = CutoutAlpha::build(&small, &large, large_size);
        assert_eq!(ca.large_size, large_size);

        // At large_size 256, level 0 equals reduce_large_layer's alpha.
        if large_size == MESH_TEX_SIZE {
            let reduced = reduce_large_layer(&large[0], MESH_TEX_SIZE);
            let expected_a: Vec<u8> = reduced.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
            assert_eq!(ca.large[0][0], expected_a, "reduced large level 0 alpha mismatch");
        }

        let mut rng = Rng::new(0x72A0_9999 ^ large_size as u64);
        let words = [
            MeshTexClass::Standard.word(0),
            MeshTexClass::Standard.word(1),
            MeshTexClass::Large.word(0),
        ];
        for _ in 0..1000 {
            let w = words[(rng.next_u32() as usize) % words.len()];
            let u = rng.f32() * 6.0 - 3.0;
            let v = rng.f32() * 6.0 - 3.0;
            let level = rng.next_u32() % 14;
            let got = ca.alpha_at(w, [u, v], level).expect("valid layer");

            let (planes, base) = if w == MeshTexClass::Large.word(0) {
                (&ca.large[0], large_size)
            } else {
                (&ca.small[w as usize], MESH_TEX_SIZE)
            };
            let lv = (level as usize).min(planes.len() - 1);
            let side = (base >> (lv as u32)).max(1) as i32;
            let tx = (((u - u.floor()) * side as f32).floor() as i32).clamp(0, side - 1) as usize;
            let ty = (((v - v.floor()) * side as f32).floor() as i32).clamp(0, side - 1) as usize;
            let expect = planes[lv][ty * side as usize + tx];
            assert_eq!(got, expect, "alpha_at mismatch for word={w:#x} uv=({u},{v}) level={level}");
        }

        // Invalid words return None.
        assert_eq!(ca.alpha_at(NO_MESH_TEX, [0.5, 0.5], 0), None);
        assert_eq!(ca.alpha_at(MeshTexClass::Standard.word(99), [0.5, 0.5], 0), None);
        assert_eq!(ca.alpha_at(MeshTexClass::Large.word(99), [0.5, 0.5], 0), None);
        assert_eq!(ca.alpha_at(MeshTexClass::Huge.word(0), [0.5, 0.5], 0), None);
        assert_eq!(ca.alpha_at(0x4000_0000, [0.5, 0.5], 0), None); // reserved class 01
    }
}

#[test]
fn other_cutoffs_are_reported() {
    let leaf = leaf_texture(256, 0x72A0_1EAF);
    let phys = layer_mip_chain(&leaf, 256, true);
    for cutoff in [26u8, 77, 179, 230] {
        let cov0 = coverage_rgba(&leaf, cutoff);
        let mut max_err_cutout = 0.0f64;
        let mut line = format!("R72a cutoff {cutoff} ({:.1}): cov0={cov0:.4}", cutoff as f64 / 255.0);
        for (lvl, p) in phys.iter().enumerate().skip(1) {
            let n_l = p.len() / 4;
            if n_l < 16 {
                continue;
            }
            let c = coverage_rgba(p, cutoff);
            let err = (c - cov0).abs();
            if lvl <= 4 {
                max_err_cutout = max_err_cutout.max(err);
            }
            line.push_str(&format!(" L{lvl}={c:.3}(Δ{err:.3})"));
        }
        println!("{line}");
        assert!(max_err_cutout < 0.25, "cutoff {cutoff}: L1..L4 coverage error {max_err_cutout:.4} >= 0.25");
    }
}

#[test]
fn deterministic() {
    let small: Vec<Vec<u8>> = (0..6u64).map(|i| leaf_texture(MESH_TEX_SIZE, 0x72A0_D000 + i)).collect();
    let large: Vec<Vec<u8>> = (0..4u64).map(|i| leaf_texture(LARGE_MESH_TEX_SIZE, 0x72A0_E000 + i)).collect();
    let a = CutoutAlpha::build_with_threads(&small, &large, LARGE_MESH_TEX_SIZE, 1);
    let b = CutoutAlpha::build_with_threads(&small, &large, LARGE_MESH_TEX_SIZE, 8);
    assert_eq!(a.small, b.small);
    assert_eq!(a.large, b.large);
    assert_eq!(layer_mip_chain(&small[0], MESH_TEX_SIZE, true), layer_mip_chain(&small[0], MESH_TEX_SIZE, true));
}

#[test]
#[ignore = "R72a CPU upload & CutoutAlpha::build timing; run in --release with -- --ignored --nocapture"]
fn r72a_cpu_timings() {
    let alpha_1024 = leaf_texture(LARGE_MESH_TEX_SIZE, 0x72A0_BEEF);
    let mut opaque_1024 = alpha_1024.clone();
    for p in opaque_1024.as_chunks_mut::<4>().0 {
        p[3] = 255;
    }

    // 32 alpha-bordered 1024 layers + 64 opaque 1024 layers: stylised (base) vs physical (head).
    let t0 = Instant::now();
    for _ in 0..32 {
        std::hint::black_box(layer_mip_chain(&alpha_1024, LARGE_MESH_TEX_SIZE, false));
    }
    let alpha_styl_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    for _ in 0..32 {
        std::hint::black_box(layer_mip_chain(&alpha_1024, LARGE_MESH_TEX_SIZE, true));
    }
    let alpha_phys_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    for _ in 0..64 {
        std::hint::black_box(layer_mip_chain(&opaque_1024, LARGE_MESH_TEX_SIZE, false));
    }
    let opq_styl_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    for _ in 0..64 {
        std::hint::black_box(layer_mip_chain(&opaque_1024, LARGE_MESH_TEX_SIZE, true));
    }
    let opq_phys_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let large_64: Vec<&[u8]> = vec![alpha_1024.as_slice(); 64];
    let empty: &[&[u8]] = &[];
    let t4 = Instant::now();
    let ca1 = CutoutAlpha::build_with_threads(empty, &large_64, LARGE_MESH_TEX_SIZE, 1);
    let ca_1t_ms = t4.elapsed().as_secs_f64() * 1000.0;

    let t5 = Instant::now();
    let ca_mt = CutoutAlpha::build(empty, &large_64, LARGE_MESH_TEX_SIZE);
    let ca_mt_ms = t5.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(ca1.large.len(), ca_mt.large.len());

    println!(
        "R72a timings: 32x1024 alpha styl={alpha_styl_ms:.1} ms phys={alpha_phys_ms:.1} ms ({:+.1}%) | \
         64x1024 opaque styl={opq_styl_ms:.1} ms phys={opq_phys_ms:.1} ms ({:+.1}%) | \
         CutoutAlpha::build 64x1024 1T={ca_1t_ms:.1} ms MT={ca_mt_ms:.1} ms",
        (alpha_phys_ms - alpha_styl_ms) / alpha_styl_ms * 100.0,
        (opq_phys_ms - opq_styl_ms) / opq_styl_ms * 100.0,
    );
}
