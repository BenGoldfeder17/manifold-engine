//! Issue 113: reflections and near-field GI of physical `RayQuality::High` switch separately.

use crate::issue_113_scene::{config, default_sky, floor_pixels, scene};
use manifold_render::env::build_env_uniforms;
use manifold_render::test_support::physical_context_or_skip;
use manifold_render::{FrameScene, PhysicalOptions, RayQuality, RenderConfig, ShadingModel};

fn feature_bits(cfg: &RenderConfig) -> u32 {
    build_env_uniforms(&FrameScene::default(), cfg, true, None).flags[3]
}

#[test]
fn tier_and_overrides_resolve_to_feature_bits() {
    let _gpu = crate::gpu_lock();
    let cfg = |quality, reflections, near_field_gi| RenderConfig {
        quality,
        shading: ShadingModel::Physical,
        physical: PhysicalOptions { reflections, near_field_gi, ..PhysicalOptions::default() },
        ..RenderConfig::default()
    };
    // Bit 0 reflections, bit 1 near-field GI; bit 2 (sky reflection) is on from Low up.
    let tiers = [
        (RayQuality::Off, 0),
        (RayQuality::Low, 4),
        (RayQuality::High, 7),
        (RayQuality::Ultra, 7),
    ];
    for (quality, bits) in tiers {
        let c = cfg(quality, None, None);
        assert_eq!(feature_bits(&c), bits, "{quality:?} with no override");
        assert_eq!(c.traces_reflections(), bits & 1 != 0);
        assert_eq!(c.traces_near_field_gi(), bits & 2 != 0);
    }
    assert_eq!(feature_bits(&cfg(RayQuality::High, Some(false), None)), 6, "High without reflections");
    assert_eq!(feature_bits(&cfg(RayQuality::High, None, Some(false))), 5, "High without near-field GI");
    assert_eq!(feature_bits(&cfg(RayQuality::Ultra, Some(false), Some(false))), 4);
    assert_eq!(feature_bits(&cfg(RayQuality::Low, Some(true), None)), 5, "Low plus reflections");
    assert_eq!(feature_bits(&cfg(RayQuality::Low, Some(true), Some(true))), 7);
    assert_eq!(feature_bits(&cfg(RayQuality::Off, Some(true), Some(true))), 0, "Off traces nothing");

    // Stylised frames carry no feature bits, whatever the options say.
    let styl = RenderConfig { shading: ShadingModel::Stylised, ..cfg(RayQuality::High, Some(true), Some(true)) };
    assert_eq!(build_env_uniforms(&FrameScene::default(), &styl, false, None).flags, [0; 4]);
}

fn bits_equal(a: &[[f32; 4]], b: &[[f32; 4]]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits))
}

/// Pixels whose specular alpha reports a traced reflection ray (a hit distance of 0 or more).
fn traced_reflections(spec: &[[f32; 4]]) -> usize {
    spec.iter().filter(|p| p[3] >= 0.0).count()
}

#[test]
fn reflections_and_near_field_gi_switch_separately() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("reflections_and_near_field_gi_switch_separately") else { return };
    let s = scene(default_sky());
    let frames = 12;
    let opts = |reflections, near_field_gi| PhysicalOptions {
        reflections,
        near_field_gi,
        // The sky term of issue 114 is off so that "no reflection ray" means the same at each tier.
        sky_reflection: Some(false),
        ..PhysicalOptions::default()
    };
    let run = |quality, o: PhysicalOptions| s.light(&ctx, config(quality, o), s.yard_camera, frames);

    let (low, g) = run(RayQuality::Low, opts(None, None));
    let (high, _) = run(RayQuality::High, opts(None, None));
    let smooth = floor_pixels(&g, |c| s.is_yard(c) && !s.is_rough_column(c));
    assert!(smooth.len() > 500, "too few smooth floor pixels: {}", smooth.len());
    assert_eq!(traced_reflections(&low.spec), 0, "Low traces no reflection ray");
    let high_traced = traced_reflections(&high.spec);
    assert!(high_traced > smooth.len() / 2, "High traces reflections on the smooth floor: {high_traced}");
    assert!(!bits_equal(&low.diff, &high.diff), "High's near-field GI changes the diffuse target");

    // High with both features off is Low, bit for bit.
    let (high_off, _) = run(RayQuality::High, opts(Some(false), Some(false)));
    assert!(bits_equal(&high_off.diff, &low.diff), "High with both off: diffuse differs from Low");
    assert!(bits_equal(&high_off.spec, &low.spec), "High with both off: specular differs from Low");

    // Low with both features on is High, bit for bit.
    let (low_on, _) = run(RayQuality::Low, opts(Some(true), Some(true)));
    assert!(bits_equal(&low_on.diff, &high.diff), "Low with both on: diffuse differs from High");
    assert!(bits_equal(&low_on.spec, &high.spec), "Low with both on: specular differs from High");

    // The middle tier: reflections without near-field GI.
    let (refl_only, _) = run(RayQuality::High, opts(None, Some(false)));
    assert_eq!(traced_reflections(&refl_only.spec), high_traced, "reflections still trace");
    assert!(bits_equal(&refl_only.diff, &low.diff), "no near-field GI: diffuse is Low's probe lighting");
    assert!(bits_equal(&refl_only.spec, &high.spec), "no near-field GI: specular is High's");

    // And the other one: near-field GI without reflections.
    let (gi_only, _) = run(RayQuality::High, opts(Some(false), None));
    assert_eq!(traced_reflections(&gi_only.spec), 0, "reflections are off");
    assert!(bits_equal(&gi_only.diff, &high.diff), "near-field GI still traces: diffuse is High's");
}
