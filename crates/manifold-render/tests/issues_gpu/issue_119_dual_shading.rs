//! Issue 119: one game, both shading models. Physical fog has its own density, the renderer
//! says which model it draws with, and physical-only settings left set in stylised mode are
//! ignored without changing the frame.

use manifold_core::view::PostEffectsState;
use manifold_core::world::{HeightFog, SkyModel, SkySettings};
use manifold_render::env::build_env_uniforms;
use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{gpu_context_or_skip, renderer_for};
use manifold_render::{FrameScene, RenderConfig, Renderer, ShadingModel, UpscaleMode, physical_mode_support};

fn scene_with(density: Option<f32>, fog_density: f32) -> FrameScene<'static> {
    FrameScene {
        sky: SkySettings {
            enabled: true,
            height_fog: HeightFog { density, falloff: 0.5, ..HeightFog::default() },
            ..SkySettings::default()
        },
        fog_density,
        ..FrameScene::default()
    }
}

#[test]
fn physical_fog_takes_its_own_density() {
    let _gpu = crate::gpu_lock();
    let phys = RenderConfig { shading: ShadingModel::Physical, ..RenderConfig::default() };
    let styl = RenderConfig::default();

    // Without one, both models read `fog_density` (as before).
    let shared = scene_with(None, 0.03);
    assert_eq!(build_env_uniforms(&shared, &phys, true, None).fog[3], 0.03);
    assert_eq!(build_env_uniforms(&shared, &styl, false, None).fog[3], 0.03);

    // With one, physical uses it and stylised keeps `fog_density`.
    let own = scene_with(Some(0.004), 0.03);
    let p = build_env_uniforms(&own, &phys, true, None);
    let s = build_env_uniforms(&own, &styl, false, None);
    assert_eq!(p.fog[3], 0.004);
    assert_eq!(s.fog[3], 0.03);
    // Nothing else in the frame's uniforms moves.
    let p_shared = build_env_uniforms(&scene_with(None, 0.004), &phys, true, None);
    assert_eq!(bytemuck::bytes_of(&p), bytemuck::bytes_of(&p_shared));
    let s_shared = build_env_uniforms(&shared, &styl, false, None);
    assert_eq!(bytemuck::bytes_of(&s), bytemuck::bytes_of(&s_shared));

    // Negative is 0; a density that is not a number falls back to `fog_density`.
    assert_eq!(build_env_uniforms(&scene_with(Some(-1.0), 0.03), &phys, true, None).fog[3], 0.0);
    assert_eq!(build_env_uniforms(&scene_with(Some(f32::NAN), 0.03), &phys, true, None).fog[3], 0.03);
}

#[test]
fn the_renderer_reports_the_model_it_draws_with() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("the_renderer_reports_the_model_it_draws_with") else { return };
    let cfg = RenderConfig { output_size: (64, 36), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    assert_eq!(r.active_shading(), ShadingModel::Stylised);
    // Asked for but not prepared: frames are stylised, and the renderer says so.
    r.config.shading = ShadingModel::Physical;
    assert_eq!(r.active_shading(), ShadingModel::Stylised);
    if physical_mode_support(&ctx.adapter).is_err() {
        eprintln!("skipping the physical half: this adapter cannot run physical shading");
        return;
    }
    r.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags).expect("prepare");
    assert_eq!(r.active_shading(), ShadingModel::Physical);
    // Prepared but not asked for: stylised again.
    r.config.shading = ShadingModel::Stylised;
    assert_eq!(r.active_shading(), ShadingModel::Stylised);
}

#[test]
fn physical_only_settings_do_not_change_a_stylised_frame() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("physical_only_settings_do_not_change_a_stylised_frame") else { return };
    let cfg = RenderConfig { output_size: (96, 54), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let plain = fixture(FixtureId::CourtyardSun);
    // The same level as a game that also supports physical shading keeps it: a physical sky
    // model, its own fog density and the photographic post state's physical-only parts.
    let mut dual = fixture(FixtureId::CourtyardSun);
    dual.sky.model = SkyModel::Physical;
    dual.sky.turbidity = 4.0;
    dual.sky.height_fog = HeightFog { density: Some(0.5), falloff: 1.0, ..HeightFog::default() };
    let photo = PostEffectsState::photographic();
    dual.post.exposure_mode = photo.exposure_mode;
    dual.post.bloom_mode = photo.bloom_mode;

    let mut a = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut a, &plain);
    let mut b = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut b, &dual);
    let fa = render_fixture_with(&ctx, &mut a, &plain, 3);
    let fb = render_fixture_with(&ctx, &mut b, &dual, 3);
    assert_eq!(fa.resolved, fb.resolved, "the lit frame differs");
    assert_eq!(fa.rgba, fb.rgba, "the final image differs");
}
