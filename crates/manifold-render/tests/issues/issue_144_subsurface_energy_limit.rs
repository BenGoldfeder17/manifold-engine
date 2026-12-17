//! Issue #144 (review follow-up): the subsurface classes balance their energy under even light
//! only. Under one light a channel sends out `diffuse_ratio(cos)` times what a Lambert surface of
//! the same albedo would (the shaders and the reference integrator use the same curve), which is
//! above 1 at grazing light. AGENTS.md documents the numbers this test pins, and why the curve is
//! not clamped: a response with Lambert's mean over the hemisphere that differs from Lambert's
//! cosine must exceed it somewhere.

use manifold_assets::SubsurfaceClass;

/// `diffuse_response` integrated over the hemisphere, over pi (Lambert's cosine gives 1), by the
/// midpoint rule in the cosine: `2 * integral of response(x) dx` over `0..1`.
fn even_light_albedo(class: SubsurfaceClass) -> [f64; 3] {
    let n = 20_000;
    let mut sum = [0.0f64; 3];
    for i in 0..n {
        let x = (i as f32 + 0.5) / n as f32;
        let r = class.diffuse_response(x);
        for k in 0..3 {
            sum[k] += f64::from(r[k]);
        }
    }
    sum.map(|s| 2.0 * s / f64::from(n))
}

#[test]
fn subsurface_energy_balances_under_even_light_but_not_under_one_grazing_light() {
    // (class, documented peak per channel as the light grazes the surface, with the sun overhead)
    let cases = [
        (SubsurfaceClass::Skin, [2.71, 1.63, 1.40], [0.70, 0.81, 0.86]),
        (SubsurfaceClass::Wax, [3.90, 2.98, 2.35], [0.65, 0.69, 0.73]),
        (SubsurfaceClass::Marble, [2.22, 2.11, 2.03], [0.74, 0.75, 0.76]),
    ];
    for (class, peak, overhead) in cases {
        let even = even_light_albedo(class);
        let grazing = class.diffuse_ratio(0.0);
        let top = class.diffuse_ratio(1.0);
        println!("#144 {class:?}: even light {even:.4?}, grazing {grazing:.2?}, overhead {top:.2?}");
        for k in 0..3 {
            assert!((even[k] - 1.0).abs() < 1.0e-3, "{class:?} channel {k}: even light gives {}", even[k]);
            assert!((f64::from(grazing[k]) - peak[k]).abs() < 0.01, "{class:?} channel {k}: grazing {}", grazing[k]);
            assert!((f64::from(top[k]) - overhead[k]).abs() < 0.01, "{class:?} channel {k}: overhead {}", top[k]);
        }
    }
    // A white wax plate under a sun 10 degrees up sends out about twice the light it receives.
    let wax_low = SubsurfaceClass::Wax.diffuse_ratio(10.0f32.to_radians().sin());
    assert!((wax_low[0] - 2.09).abs() < 0.01, "wax red at 10 degrees: {}", wax_low[0]);
}
