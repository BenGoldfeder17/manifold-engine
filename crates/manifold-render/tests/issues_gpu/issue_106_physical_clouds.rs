//! Issue #106: the physical sky had no clouds.
//!
//! GPU half (the CPU halves are `src/clouds.rs` and `src/sky_cache_tests.rs`): a physical frame
//! looking up shows the cloud layer, and the scene under an overcast sky is dimmer.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta};
use manifold_core::{SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{FrameScene, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

const SIZE: u32 = 96;

fn luminance(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Mean and relative spread (standard deviation / mean) of the frame's luminance.
fn stats(px: &[[f32; 4]]) -> (f32, f32) {
    let n = px.len() as f32;
    let mean = px.iter().map(|p| luminance(*p)).sum::<f32>() / n;
    let var = px.iter().map(|p| (luminance(*p) - mean).powi(2)).sum::<f32>() / n;
    (mean, var.sqrt() / mean.max(1.0e-9))
}

#[test]
fn clouds_show_in_a_physical_frame() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("clouds_show_in_a_physical_frame") else { return };
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    let world =
        wb.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, fog_density: 0.0, ..LevelMeta::default() });
    let baked = bake(&world, &BakeConfig::default());
    let cells = pack_cells(&world, &baked);
    let cfg = RenderConfig {
        output_size: (SIZE, SIZE),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let shoot = |sky: SkySettings, pitch_deg: f32| -> Vec<[f32; 4]> {
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        // Yaw 180 degrees: the sun (azimuth 0) is behind the camera.
        let cam = Camera {
            cell: 4 * 8 + 4,
            pos: [0.5, 0.5, 0.8],
            yaw: std::f32::consts::PI,
            pitch: pitch_deg.to_radians(),
            ..Camera::default()
        };
        let _ = render_frames(&ctx, &mut r, 8, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
        let px = read_resolved_linear(&ctx, &r);
        assert_eq!(px.len(), (SIZE * SIZE) as usize);
        assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())), "the frame must be finite");
        px
    };
    for model in [SkyModel::Physical, SkyModel::Gradient] {
        let el = 40.0_f32.to_radians();
        let mut sky =
            SkySettings { enabled: true, model, sun_dir: [el.cos(), 0.0, el.sin()], ..SkySettings::default() };
        let clear = shoot(sky, 55.0);
        sky.clouds.coverage = 0.55;
        let cloudy = shoot(sky, 55.0);
        // Looking up: the clouds are in the frame (it differs from the clear frame by a large
        // part of its brightness) and give the sky more structure than the clear dome has.
        let (clear_mean, clear_spread) = stats(&clear);
        let (_, cloudy_spread) = stats(&cloudy);
        let changed = clear.iter().zip(&cloudy).map(|(a, b)| (luminance(*a) - luminance(*b)).abs()).sum::<f32>()
            / (clear.len() as f32)
            / clear_mean;
        assert!(changed > 0.25, "{model:?}: the cloudy frame differs from the clear one by {changed} of its mean");
        assert!(
            cloudy_spread > 1.05 * clear_spread,
            "{model:?}: clouds give the sky structure (spread {cloudy_spread} against {clear_spread})"
        );

        // Overcast: the ground, seen looking down, is lit by far less (the sun is behind cloud).
        sky.clouds.coverage = 0.0;
        let (open_ground, _) = stats(&shoot(sky, -60.0));
        sky.clouds.coverage = 1.0;
        let (overcast_ground, _) = stats(&shoot(sky, -60.0));
        assert!(
            overcast_ground < 0.6 * open_ground && overcast_ground > 0.0,
            "{model:?}: ground under overcast {overcast_ground} against open sky {open_ground}"
        );
    }
}
