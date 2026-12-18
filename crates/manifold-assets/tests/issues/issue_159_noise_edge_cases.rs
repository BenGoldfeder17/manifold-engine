//! Issue #159 follow-up: blur windows wider than the buffer cost no more than narrow ones, and
//! the cellular and gradient noises stay finite and in range for non-finite coordinates.

use manifold_assets::realism_kit::noise::{
    BlurEdge, box_blur, box_blur_wrap, fbm2_gradient_periodic_xy, fbm2_periodic_xy, gradient_noise2_periodic_xy,
    gradient_noise3, worley2_periodic, worley3,
};
use manifold_core::Rng;

fn field(w: u32, h: u32, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..w * h).map(|_| rng.f32()).collect()
}

/// One blur pass computed texel by texel, with no sliding window.
fn direct_pass(src: &[f32], w: i64, h: i64, r: i64, edge: BlurEdge) -> Vec<f32> {
    let pick = |i: i64, n: i64| match edge {
        BlurEdge::Wrap => i.rem_euclid(n),
        BlurEdge::Clamp => i.clamp(0, n - 1),
    };
    let len = (2 * r + 1) as f64;
    let mut rows = vec![0.0f32; src.len()];
    for y in 0..h {
        for x in 0..w {
            let s: f64 = (-r..=r).map(|d| f64::from(src[(y * w + pick(x + d, w)) as usize])).sum();
            rows[(y * w + x) as usize] = (s / len) as f32;
        }
    }
    let mut out = vec![0.0f32; src.len()];
    for y in 0..h {
        for x in 0..w {
            let s: f64 = (-r..=r).map(|d| f64::from(rows[(pick(y + d, h) * w + x) as usize])).sum();
            out[(y * w + x) as usize] = (s / len) as f32;
        }
    }
    out
}

#[test]
fn windows_wider_than_the_buffer_match_a_direct_average() {
    let (w, h) = (23u32, 9u32);
    let src = field(w, h, 3);
    // Radii below, between and above the two sides, and exact multiples of them.
    for r in [8u32, 9, 12, 22, 23, 24, 46, 100, 207, 1000] {
        for edge in [BlurEdge::Wrap, BlurEdge::Clamp] {
            let mut got = src.clone();
            box_blur(&mut got, w, h, r, 1, edge);
            let want = direct_pass(&src, i64::from(w), i64::from(h), i64::from(r), edge);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!((a - b).abs() < 2e-6, "{edge:?} r {r} texel {i}: {a} vs {b}");
            }
        }
    }
    // A single row and a single column.
    for (w, h) in [(1u32, 7u32), (7, 1), (1, 1)] {
        let src = field(w, h, 4);
        for edge in [BlurEdge::Wrap, BlurEdge::Clamp] {
            let mut got = src.clone();
            box_blur(&mut got, w, h, 50, 1, edge);
            let want = direct_pass(&src, i64::from(w), i64::from(h), 50, edge);
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 2e-6), "{edge:?} {w}x{h}");
        }
    }
}

#[test]
fn the_wrapping_blur_still_matches_box_blur_wrap_for_wide_windows() {
    let n = 19u32;
    let src = field(n, n, 5);
    for r in [18u32, 19, 20, 57, 300] {
        let (mut a, mut b) = (src.clone(), src.clone());
        box_blur_wrap(&mut a, n, r, 2);
        box_blur(&mut b, n, n, r, 2, BlurEdge::Wrap);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6), "radius {r}");
    }
}

#[test]
fn the_largest_radius_returns_promptly_with_the_limit_values() {
    let (w, h) = (64u32, 48u32);
    let src = field(w, h, 6);
    let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / src.len() as f64;
    let started = std::time::Instant::now();

    // Wrapping: every window laps the buffer about 2^27 times, so every texel is the mean.
    let mut wrapped = src.clone();
    box_blur(&mut wrapped, w, h, u32::MAX, 3, BlurEdge::Wrap);
    assert!(wrapped.iter().all(|&v| (f64::from(v) - mean).abs() < 1e-5));

    // Clamping: every window is half the first texel and half the last, per axis, so every texel
    // is the average of the four corners.
    let mut clamped = src.clone();
    box_blur(&mut clamped, w, h, u32::MAX, 1, BlurEdge::Clamp);
    let at = |x: u32, y: u32| f64::from(src[(y * w + x) as usize]);
    let corners = (at(0, 0) + at(w - 1, 0) + at(0, h - 1) + at(w - 1, h - 1)) / 4.0;
    assert!(clamped.iter().all(|&v| (f64::from(v) - corners).abs() < 1e-5));

    // Looping over the window itself would be about 10^12 steps here.
    assert!(started.elapsed().as_secs() < 20, "took {:?}", started.elapsed());
}

#[test]
fn non_finite_coordinates_sample_as_zero() {
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    for &b in &bad {
        for (u, v, zu, zv) in [(b, 0.37, 0.0, 0.37), (0.61, b, 0.61, 0.0), (b, b, 0.0, 0.0)] {
            let w = worley2_periodic(u, v, 5, 3, 0.9, 11);
            assert_eq!(w, worley2_periodic(zu, zv, 5, 3, 0.9, 11));
            assert!(w.f1.is_finite() && w.f2.is_finite() && w.f1 <= w.f2 && w.f1 <= std::f32::consts::SQRT_2);
            assert!(w.edge().is_finite());

            let g = gradient_noise2_periodic_xy(u, v, 5, 3, 11);
            assert_eq!(g, gradient_noise2_periodic_xy(zu, zv, 5, 3, 11));
            assert!((-1.0..=1.0).contains(&g));
            assert!(fbm2_gradient_periodic_xy(u, v, 5, 3, 4, 2, 0.5, 11).is_finite());
            let f = fbm2_periodic_xy(u, v, 5, 3, 4, 2, 0.5, 11);
            assert_eq!(f, fbm2_periodic_xy(zu, zv, 5, 3, 4, 2, 0.5, 11));
            assert!(f.is_finite() && f.abs() <= 1.0 + 0.5 + 0.25 + 0.125);
            let n = manifold_assets::realism_kit::noise::value_noise2_periodic_xy(u, v, 5, 3, 11);
            assert!((0.0..1.0).contains(&n));
        }
        for axis in 0..3 {
            let mut p = [1.25f32, -7.5, 3.75];
            let mut zeroed = p;
            p[axis] = b;
            zeroed[axis] = 0.0;
            let w = worley3(p, 1.0, 4);
            assert_eq!(w, worley3(zeroed, 1.0, 4));
            assert!(w.f1.is_finite() && w.f2.is_finite() && w.f1 <= w.f2 && w.f1 <= 3.0f32.sqrt());
            let g = gradient_noise3(p, 4);
            assert_eq!(g, gradient_noise3(zeroed, 4));
            assert!((-1.0..=1.0).contains(&g));
        }
    }
    // Huge finite coordinates stay finite and in range too.
    for big in [1.0e9f32, -1.0e9, 3.0e38, -3.0e38] {
        let w = worley3([big, 0.5, big], 1.0, 4);
        assert!(w.f1.is_finite() && w.f2.is_finite() && w.f1 <= w.f2);
        assert!((-1.0..=1.0).contains(&gradient_noise3([big, big, 0.5], 4)));
        let w = worley2_periodic(big, -big, 4, 4, 1.0, 2);
        assert!(w.f1.is_finite() && w.f2.is_finite());
        assert!((-1.0..=1.0).contains(&gradient_noise2_periodic_xy(big, -big, 4, 4, 2)));
    }
}
