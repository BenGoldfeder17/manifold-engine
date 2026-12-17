//! Issue #172: `manifold_core::Rng` Gaussian and exponential draws.

use manifold_core::Rng;

const N: usize = 50_000;

#[test]
fn normal_and_exponential_repeat_per_seed_and_differ_between_seeds() {
    let draw = |seed: u64| {
        let mut rng = Rng::new(seed);
        let n: Vec<u32> = (0..64).map(|_| rng.normal().to_bits()).collect();
        let e: Vec<u32> = (0..64).map(|_| rng.exponential(1.5).to_bits()).collect();
        (n, e)
    };
    assert_eq!(draw(7), draw(7));
    let (a, b) = (draw(7), draw(8));
    assert_ne!(a.0, b.0);
    assert_ne!(a.1, b.1);
}

#[test]
fn normal_has_zero_mean_unit_variance_and_a_bell_shape() {
    let mut rng = Rng::new(0x172);
    let samples: Vec<f32> = (0..N).map(|_| rng.normal()).collect();
    assert!(samples.iter().all(|v| v.is_finite() && v.abs() < 6.0));
    let mean = samples.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
    let var = samples.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / N as f64;
    assert!(mean.abs() < 0.02, "mean {mean}");
    assert!((0.97..1.03).contains(&var), "variance {var}");
    let frac = |limit: f32| samples.iter().filter(|v| v.abs() < limit).count() as f64 / N as f64;
    assert!((frac(1.0) - 0.6827).abs() < 0.01, "within one sigma: {}", frac(1.0));
    assert!((frac(2.0) - 0.9545).abs() < 0.006, "within two sigma: {}", frac(2.0));
    let negative = samples.iter().filter(|v| **v < 0.0).count() as f64 / N as f64;
    assert!((negative - 0.5).abs() < 0.01, "negative share {negative}");
}

#[test]
fn normal_with_shifts_and_scales() {
    let mut rng = Rng::new(99);
    let samples: Vec<f64> = (0..N).map(|_| f64::from(rng.normal_with(10.0, 2.0))).collect();
    let mean = samples.iter().sum::<f64>() / N as f64;
    let sd = (samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / N as f64).sqrt();
    assert!((mean - 10.0).abs() < 0.04, "mean {mean}");
    assert!((sd - 2.0).abs() < 0.05, "standard deviation {sd}");

    // Same stream, same draws: `normal_with` is exactly `mean + std_dev * normal()`.
    let (mut a, mut b) = (Rng::new(5), Rng::new(5));
    for _ in 0..32 {
        assert_eq!(a.normal_with(-3.0, 0.25), -3.0 + 0.25 * b.normal());
    }
    assert_eq!(Rng::new(5).normal_with(4.0, 0.0), 4.0);
}

#[test]
fn exponential_has_mean_one_over_lambda() {
    let mut rng = Rng::new(0xE0);
    let samples: Vec<f32> = (0..N).map(|_| rng.exponential(2.0)).collect();
    assert!(samples.iter().all(|v| v.is_finite() && *v >= 0.0 && *v < 9.0));
    let mean = samples.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
    assert!((mean - 0.5).abs() < 0.02, "mean {mean}");
    // The median of an exponential is ln(2) / lambda.
    let below = samples.iter().filter(|v| **v < std::f32::consts::LN_2 / 2.0).count() as f64 / N as f64;
    assert!((below - 0.5).abs() < 0.01, "share below the median {below}");
}

#[test]
fn exponential_with_a_bad_rate_is_zero_and_still_draws_once() {
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut rng = Rng::new(3);
        let mut twin = rng;
        assert_eq!(rng.exponential(bad), 0.0, "rate {bad}");
        twin.next_u32();
        assert_eq!(rng, twin, "rate {bad}");
    }
}

#[test]
fn draw_counts_are_fixed() {
    let mut rng = Rng::new(1234);
    let mut twin = rng;
    for _ in 0..100 {
        rng.normal();
        twin.next_u32();
        twin.next_u32();
        assert_eq!(rng, twin);
        rng.exponential(0.3);
        twin.next_u32();
        assert_eq!(rng, twin);
    }
}

#[test]
fn uniform_stream_is_unchanged() {
    // Values of the generator as it was before the new helpers: SplitMix64 from seed 42.
    let mut rng = Rng::new(42);
    let mut state = 42u64 ^ 0x9E37_79B9_7F4A_7C15;
    for _ in 0..16 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let expect = (((z >> 32) as u32) >> 8) as f32 * (1.0 / 16_777_216.0);
        assert_eq!(rng.f32(), expect);
    }
    assert_eq!(std::mem::size_of::<Rng>(), 8);
}
