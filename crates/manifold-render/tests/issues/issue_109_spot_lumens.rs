//! Issue #109 (review of PR 175): `LightUnits::Lumens` converts with the shape's divisor whatever
//! the cone, and its rustdoc (and AGENTS.md) say what share of the lumens a spot's beam carries and
//! what candela a beam of a given flux needs. These tests integrate the shader's spot falloff over
//! the sphere and check those formulas.

use manifold_render::{LightShape, light_flux_divisor};
use std::f64::consts::PI;

const SHADER: &str = include_str!("../../src/light_phys_lights.wgsl");

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The spot factor at cosine `x` from the axis, as `unified_light_irradiance` computes it.
fn spot(c: f64, x: f64) -> f64 {
    smoothstep(c, (c + 0.12).min(0.999), x)
}

/// `integral over the sphere of f(cos theta)` = `2 pi * integral_{-1}^{1} f(x) dx` (midpoint rule).
fn over_sphere(f: impl Fn(f64) -> f64) -> f64 {
    let n = 400_000;
    let dx = 2.0 / n as f64;
    2.0 * PI * (0..n).map(|i| f(-1.0 + (i as f64 + 0.5) * dx)).sum::<f64>() * dx
}

/// The documented beam flux per candela of a point or sphere spot: `pi (2 - c - c2)`.
fn doc_point_flux_per_cd(c: f64) -> f64 {
    let c2 = (c + 0.12).min(0.999);
    PI * (2.0 - c - c2)
}

/// The documented beam flux per candela of a rect or disc spot: `pi k`.
fn doc_area_flux_per_cd(c: f64) -> f64 {
    let c2 = (c + 0.12).min(0.999);
    let h = c2 - c;
    PI * (1.0 - c2 * c2 + h * (c + 0.7 * h))
}

#[test]
fn the_shader_falloff_is_the_one_the_docs_describe() {
    assert!(
        SHADER.contains("spot = smoothstep(spot_cos, min(spot_cos + 0.12, 0.999), sc);"),
        "the spot ramp changed: update the formulas in `LightUnits::Lumens`, AGENTS.md and this test"
    );
    assert!(
        SHADER.contains("emit_factor = select(max(raw_cos, 0.0), abs(raw_cos), two_sided);"),
        "the rect/disc emitter cosine changed: update the formulas"
    );
    let pi = std::f32::consts::PI;
    assert_eq!(light_flux_divisor(LightShape::Point, false), 4.0 * pi);
    assert_eq!(light_flux_divisor(LightShape::Sphere, false), 4.0 * pi);
    assert_eq!(light_flux_divisor(LightShape::Rect, false), pi);
    assert_eq!(light_flux_divisor(LightShape::Disc, false), pi);
    assert_eq!(light_flux_divisor(LightShape::Rect, true), 2.0 * pi);
}

#[test]
fn documented_beam_flux_matches_the_integrated_falloff() {
    for c in [0.5f64, 0.86, 0.95] {
        // Point or sphere: intensity 1 cd along the axis, times the spot factor.
        let point = over_sphere(|x| spot(c, x));
        let doc = doc_point_flux_per_cd(c);
        assert!((doc - point).abs() <= 0.02 * point, "point c={c}: doc {doc} vs integral {point}");
        // The share of a lumens light's flux in its beam: (2 - c - c2) / 4.
        let c2 = (c + 0.12).min(0.999);
        let share = point / f64::from(light_flux_divisor(LightShape::Point, false));
        assert!((share - (2.0 - c - c2) / 4.0).abs() <= 0.02 * share, "point share c={c}");
        if c <= 0.879 {
            let short = 2.0 * PI * (0.94 - c);
            assert!((short - point).abs() <= 0.02 * point, "point c={c}: 2 pi (0.94 - c) = {short} vs {point}");
        }

        // Rect or disc about its normal: Lambertian emitter times the spot factor; a two-sided one
        // lights its back face with |cos|, which the spot cuts off.
        let one_sided = over_sphere(|x| x.max(0.0) * spot(c, x));
        let two_sided = over_sphere(|x| x.abs() * spot(c, x));
        let doc = doc_area_flux_per_cd(c);
        assert!((doc - one_sided).abs() <= 0.02 * one_sided, "rect c={c}: doc {doc} vs integral {one_sided}");
        assert!((two_sided - one_sided).abs() <= 1.0e-9, "the spot cuts off the back face");
        let k = doc / PI;
        let share1 = one_sided / f64::from(light_flux_divisor(LightShape::Rect, false));
        let share2 = two_sided / f64::from(light_flux_divisor(LightShape::Rect, true));
        assert!((share1 - k).abs() <= 0.02 * k && (share2 - k / 2.0).abs() <= 0.01 * k, "rect shares c={c}");

        // The formula documented before the review, 2 pi (1 - c), is more than 2 % off.
        let old = 2.0 * PI * (1.0 - c);
        assert!((old - point).abs() > 0.02 * point, "c={c}");
    }
}
