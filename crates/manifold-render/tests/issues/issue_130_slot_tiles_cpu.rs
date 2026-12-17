//! Issue #130, CPU side: the stochastic-tiling lattice (`override_slot_tiles`, the twin of
//! `slot_tiles` in `light_surface.wgsl`) is a partition of unity, continuous across its triangle
//! edges, and repeats every 256 cells like world-UV texture space itself; the macro tint moves
//! red and blue in opposite directions.

use manifold_render::reference::{override_macro_tint, override_slot_tiles};

/// A smooth one-period image blended the way the shader blends its three copies.
fn blended(w: [f32; 2], scale: f32, strength: f32, m: u32) -> f32 {
    let (offsets, weights) = override_slot_tiles(w, scale, strength, m);
    offsets
        .iter()
        .zip(weights)
        .map(|(o, wt)| {
            let (u, v) = (w[0] / scale + o[0], w[1] / scale + o[1]);
            wt * (0.5 + 0.25 * (std::f32::consts::TAU * u).sin() + 0.25 * (std::f32::consts::TAU * v).cos())
        })
        .sum()
}

#[test]
fn weights_are_a_partition_of_unity_and_offsets_scale_with_the_strength() {
    for i in 0..400u32 {
        let w = [(i * 37 % 257) as f32 * 0.731, (i * 91 % 263) as f32 * 0.517];
        for scale in [0.25f32, 1.0, 3.0, 4.0, 64.0] {
            let (offsets, weights) = override_slot_tiles(w, scale, 0.6, 12);
            assert!(weights.iter().all(|x| (0.0..=1.0).contains(x)), "{weights:?}");
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1.0e-5, "{weights:?}");
            assert!(offsets.iter().flatten().all(|o| (0.0..0.6).contains(o)), "{offsets:?}");
            // Strength 0 is plain tiling: every copy sits on the original.
            assert_eq!(override_slot_tiles(w, scale, 0.0, 12).0, [[0.0; 2]; 3]);
        }
    }
    // Different slots get different lattices.
    assert_ne!(override_slot_tiles([3.3, 4.4], 1.0, 1.0, 12).0, override_slot_tiles([3.3, 4.4], 1.0, 1.0, 13).0);
}

#[test]
fn the_blend_is_continuous_and_repeats_every_256_cells() {
    let eps = 2.0e-4f32;
    let mut worst = 0.0f32;
    for scale in [1.0f32, 2.0, 4.0] {
        for k in 0..600u32 {
            // Points on lattice lines and on the diagonals, where the triangle changes.
            let t = (k as f32 * 0.618_034).fract();
            let n = (k % 9) as f32 * scale;
            for (a, b) in [
                ([n - eps, n + t * scale], [n + eps, n + t * scale]),
                ([n + t * scale, n - eps], [n + t * scale, n + eps]),
                (
                    [n + t * scale - eps, n + (1.0 - t) * scale - eps],
                    [n + t * scale + eps, n + (1.0 - t) * scale + eps],
                ),
            ] {
                worst = worst.max((blended(a, scale, 1.0, 12) - blended(b, scale, 1.0, 12)).abs());
            }
        }
    }
    // A hard seam would jump by a large fraction of the image's 0..1 range.
    assert!(worst < 0.02, "the blend jumps by {worst} across a lattice edge");

    for scale in [1.0f32, 4.0, 32.0] {
        for k in 0..200u32 {
            let w = [(k * 13 % 251) as f32 + 0.37, (k * 29 % 241) as f32 + 0.71];
            let here = override_slot_tiles(w, scale, 1.0, 40);
            for shift in [[256.0, 0.0], [0.0, 256.0], [-256.0, 256.0]] {
                let there = override_slot_tiles([w[0] + shift[0], w[1] + shift[1]], scale, 1.0, 40);
                assert_eq!(here.0, there.0, "offsets differ one period away at {w:?}, scale {scale}");
                for (a, b) in here.1.iter().zip(there.1) {
                    assert!(
                        (a - b).abs() < 2.0e-3,
                        "weights differ one period away at {w:?}: {:?} {:?}",
                        here.1,
                        there.1
                    );
                }
            }
        }
    }
}

#[test]
fn the_macro_tint_moves_red_against_blue() {
    assert_eq!(override_macro_tint([10.0, 20.0], 0.0), [1.0, 1.0, 1.0]);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for k in 0..500u32 {
        let w = [(k * 7 % 256) as f32 + 0.5, (k * 11 % 256) as f32 + 0.25];
        let t = override_macro_tint(w, 1.0);
        assert!((t[0] - 1.0 + t[2] - 1.0).abs() < 1.0e-6, "red and blue are not opposite: {t:?}");
        assert!((t[1] - 1.0).abs() <= 0.1 * (t[0] - 1.0).abs() + 1.0e-6, "green moves too much: {t:?}");
        assert!((0.69..=1.31).contains(&t[0]), "{t:?}");
        lo = lo.min(t[0]);
        hi = hi.max(t[0]);
        // Half the hue is half the shift.
        let half = override_macro_tint(w, 0.5);
        assert!((half[0] - 1.0 - 0.5 * (t[0] - 1.0)).abs() < 1.0e-6);
    }
    assert!(lo < 0.9 && hi > 1.1, "the tint hardly varies: {lo}..{hi}");
}
