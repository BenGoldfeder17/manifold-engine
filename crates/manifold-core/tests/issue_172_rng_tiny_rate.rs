//! Issue #172 follow-up: `Rng::exponential` with a rate so small that `1 / lambda` overflows.

use manifold_core::Rng;

#[test]
fn a_tiny_rate_gives_a_long_finite_wait_not_zero() {
    let subnormal = f32::from_bits(1);
    for rate in [subnormal, f32::MIN_POSITIVE, 1.0e-38] {
        let mut rng = Rng::new(5);
        let mut twin = rng;
        let mut longest = 0.0f32;
        for _ in 0..256 {
            let x = rng.exponential(rate);
            // Same draw at rate 1: zero only when the unit draw itself is zero.
            let unit = twin.exponential(1.0);
            assert!(x.is_finite() && x >= 0.0 && x.is_sign_positive(), "rate {rate:e}: {x}");
            assert_eq!(x == 0.0, unit == 0.0, "rate {rate:e}: {x} for unit draw {unit}");
            assert!(x >= unit, "a lower rate never shortens the wait");
            longest = longest.max(x);
        }
        assert!(longest > 1.0e30, "rate {rate:e}: longest wait {longest:e}");
        assert_eq!(rng, twin, "one draw per call");
    }
    // The overflowing case is capped, not wrapped to zero.
    let mut rng = Rng::new(9);
    let capped = (0..64).filter(|_| rng.exponential(subnormal) == f32::MAX).count();
    assert!(capped > 32, "{capped} of 64 draws capped at f32::MAX");
}

#[test]
fn ordinary_rates_are_unchanged_by_the_cap() {
    let mut rng = Rng::new(77);
    let mut twin = rng;
    for _ in 0..1000 {
        let x = rng.exponential(2.5);
        let u = 1.0 - twin.f32();
        let want = -u.ln() / 2.5;
        assert_eq!(x, want.max(0.0));
        assert!(x.is_sign_positive());
    }
}
