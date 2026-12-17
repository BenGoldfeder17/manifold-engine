//! Issue #144 (review follow-up): where the subsurface classes balance their energy. Under one
//! light a channel sends out `diffuse_ratio(cos)` times what a Lambert surface of the same albedo
//! would (the shaders and the reference integrator use the same curve): less with the light
//! overhead, more below a cosine of about 0.6, most at grazing light. Over a sphere under one
//! light (every cosine in the same proportion) and under even light, which is the same integral,
//! it balances exactly; on a flat surface lit at one grazing angle it does not. AGENTS.md
//! documents the numbers this test pins, and why the curve is not capped at Lambert's cosine.

use manifold_assets::SubsurfaceClass;

const STEPS: usize = 20_000;

/// `2 * integral over 0..1 of f(cos) dcos` by the midpoint rule: what a sphere under one light, or
/// a surface under even light, sends out with the response `f`, over what a Lambert one does
/// (Lambert's `cos` gives 1).
fn sphere_ratio(f: impl Fn(f32) -> [f32; 3]) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    for i in 0..STEPS {
        let x = (i as f32 + 0.5) / STEPS as f32;
        let r = f(x);
        for k in 0..3 {
            sum[k] += f64::from(r[k]);
        }
    }
    sum.map(|s| 2.0 * s / STEPS as f64)
}

/// The cosine below which the class sends out more than Lambert, per channel.
fn crossover(class: SubsurfaceClass) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let (mut lo, mut hi) = (1.0e-4f32, 1.0f32);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if class.diffuse_ratio(mid)[k] > 1.0 { lo = mid } else { hi = mid }
        }
        out[k] = 0.5 * (lo + hi);
    }
    out
}

#[test]
fn subsurface_energy_balances_on_rounded_forms_and_not_on_flat_grazing_ones() {
    // (class, peak as the light grazes, with the light overhead, kept by a cap at Lambert's cosine)
    let cases = [
        (SubsurfaceClass::Skin, [2.71, 1.63, 1.40], [0.70, 0.81, 0.86], [0.885, 0.936, 0.954]),
        (SubsurfaceClass::Wax, [3.90, 2.98, 2.35], [0.65, 0.69, 0.73], [0.857, 0.877, 0.898]),
        (SubsurfaceClass::Marble, [2.22, 2.11, 2.03], [0.74, 0.75, 0.76], [0.903, 0.908, 0.912]),
    ];
    for (class, peak, overhead, capped_want) in cases {
        let sphere = sphere_ratio(|x| class.diffuse_response(x));
        let capped = sphere_ratio(|x| class.diffuse_response(x).map(|r| r.min(x)));
        let grazing = class.diffuse_ratio(0.0);
        let top = class.diffuse_ratio(1.0);
        let cross = crossover(class);
        println!(
            "#144 {class:?}: sphere / even light {sphere:.4?}, grazing {grazing:.2?}, overhead {top:.2?}, above Lambert below cos {cross:.3?}, capped at the cosine {capped:.3?}"
        );
        for k in 0..3 {
            assert!((sphere[k] - 1.0).abs() < 1.0e-3, "{class:?} channel {k}: a sphere gives {}", sphere[k]);
            assert!((f64::from(grazing[k]) - peak[k]).abs() < 0.01, "{class:?} channel {k}: grazing {}", grazing[k]);
            assert!((f64::from(top[k]) - overhead[k]).abs() < 0.01, "{class:?} channel {k}: overhead {}", top[k]);
            assert!((0.57..=0.65).contains(&cross[k]), "{class:?} channel {k}: crossover at cos {}", cross[k]);
            assert!(
                (capped[k] - capped_want[k]).abs() < 0.002,
                "{class:?} channel {k}: capped at the cosine keeps {}",
                capped[k]
            );
        }
    }
    // A flat white wax plate under a sun 10 degrees up sends out about twice the light it receives.
    let wax_low = SubsurfaceClass::Wax.diffuse_ratio(10.0f32.to_radians().sin());
    assert!((wax_low[0] - 2.09).abs() < 0.01, "wax red at 10 degrees: {}", wax_low[0]);
}
