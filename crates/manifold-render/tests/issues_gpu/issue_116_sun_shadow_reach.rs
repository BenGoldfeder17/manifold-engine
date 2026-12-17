//! Issue #116: the reach of physical sun shadow rays is a setting
//! (`RenderConfig::sun_shadow_reach`, `EnvUniforms.ranges.z`), so a game can make a low sun
//! cheaper. Covers the value that reaches the uniforms, what a shorter reach does to a far
//! occluder's shadow, and the measured walk cost of a 3-degree sun. The GPU tests skip without a
//! hardware GPU that supports physical shading.

use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, SkySettings, World};
use manifold_core::{Patch, WorldBuilder};
use manifold_render::env::build_env_uniforms;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GpuContext, MIN_SUN_SHADOW_REACH, PHYSICAL_PRIMARY_RANGE, QualityPreset, RayQuality,
    RenderConfig, SUN_SHADOW_REACH, ShadingModel, UpscaleMode,
};

const W: u32 = 256;
const H: u32 = 144;
const SURF_FLOOR: u32 = 2;

#[test]
fn sun_shadow_reach_reaches_the_uniforms_sanitised() {
    let _gpu = crate::gpu_lock();
    let scene = FrameScene::default();
    for (reach, want) in [
        (0.0, SUN_SHADOW_REACH),
        (32.0, 32.0),
        (1.0, MIN_SUN_SHADOW_REACH),
        (1000.0, SUN_SHADOW_REACH),
        (-3.0, SUN_SHADOW_REACH),
        (f32::NAN, SUN_SHADOW_REACH),
        (f32::INFINITY, SUN_SHADOW_REACH),
    ] {
        let cfg = RenderConfig { sun_shadow_reach: reach, shading: ShadingModel::Physical, ..RenderConfig::default() };
        assert_eq!(cfg.effective_sun_shadow_reach(), want, "reach {reach}");
        let env = build_env_uniforms(&scene, &cfg, true, None);
        assert_eq!(env.ranges[2], want, "reach {reach}: ranges.z");
        assert_eq!((env.ranges[0], env.ranges[1]), (PHYSICAL_PRIMARY_RANGE, 32.0), "the other ranges are untouched");
    }
    assert_eq!((SUN_SHADOW_REACH, MIN_SUN_SHADOW_REACH), (96.0, 4.0));
    assert_eq!(RenderConfig::default().sun_shadow_reach, 0.0);
}

/// A `w x h` open-sky field under a flat lid, open at the world's edge, with an optional wall
/// (of unlimited height, as every wall under open sky) across it between rows `wall_row` and
/// `wall_row + 1`.
fn field(w: u32, h: u32, lid: f32, wall_row: Option<u32>) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(w, h, 0.0, lid, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    if let Some(row) = wall_row {
        for x in 0..w {
            b.set_kind(p.at(x, row), 1, EdgeKind::Wall);
        }
    }
    assert_eq!(b.open_boundary(&p), (w * h) as usize);
    let spawn = Pose::new(p.at(w / 2, h - 2), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), p)
}

/// The sun low in the south (toward -y), `elevation_deg` above the horizon.
fn low_sun(elevation_deg: f32) -> SkySettings {
    let e = elevation_deg.to_radians();
    SkySettings {
        enabled: true,
        sun_dir: [0.0, -e.cos(), e.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    }
}

fn config(reach: f32, debug_view: DebugView) -> RenderConfig {
    RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view,
        shading: ShadingModel::Physical,
        sun_shadow_reach: reach,
        ..RenderConfig::default()
    }
}

/// Mean luminance of the floor pixels after 4 frames, and the mean sun-job walk iterations per
/// pixel of a walk-cost frame (the pixel's sun ray plus the sun rays of both secondary slots).
fn measure(ctx: &GpuContext, world: &World, cam: Camera, sky: SkySettings, reach: f32) -> (f64, f64) {
    let cells = pack_cells(world, &LightBake::flat(world.len(), 0.0));
    let scene = |reset| FrameScene {
        world: Some(world),
        camera: cam,
        sky,
        fog_density: 0.0,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    };

    let mut r = renderer_for(ctx, config(reach, DebugView::None));
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    for frame in 0..4 {
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(frame == 0));
    }
    let lin = read_resolved_linear(ctx, &r);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    let (mut sum, mut n) = (0.0f64, 0usize);
    for (px, s) in lin.iter().zip(&g.samples) {
        if s.surf == SURF_FLOOR {
            sum += f64::from(0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]);
            n += 1;
        }
    }
    assert!(n > (W * H / 4) as usize, "the view shows too little floor: {n} px");

    let mut wc = renderer_for(ctx, config(reach, DebugView::WalkCost));
    wc.set_probe_updates(false);
    wc.upload_cells(&ctx.device, &ctx.queue, &cells);
    let _ = wc.render_to_rgba8(&ctx.device, &ctx.queue, &scene(true));
    let rep = wc.read_walk_cost(&ctx.device, &ctx.queue);
    assert!(rep.pixels > 0, "no walk-cost frame");
    (sum / n as f64, rep.job_iterations[4] + rep.job_iterations[7] + rep.job_iterations[9])
}

#[test]
fn shorter_reach_drops_far_shadows_only() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("shorter_reach_drops_far_shadows_only") else { return };
    // A wall 40 rows up-sun of the camera: at 10 degrees its shadow covers the floor there.
    let (world, p) = field(12, 60, 30.0, Some(9));
    let cam = Camera {
        cell: p.at(6, 50),
        pos: [0.5, 0.5, 4.0],
        yaw: 0.0,
        pitch: -std::f32::consts::FRAC_PI_2,
        fov_y: 50.0_f32.to_radians(),
        ..Camera::default()
    };
    let sky = low_sun(10.0);
    let (lum_default, _) = measure(&ctx, &world, cam, sky, 0.0);
    let (lum_long, _) = measure(&ctx, &world, cam, sky, 64.0);
    let (lum_short, _) = measure(&ctx, &world, cam, sky, 24.0);
    eprintln!(
        "floor luminance 40 cells behind a wall: default {lum_default:.4}, reach 64 {lum_long:.4}, reach 24 {lum_short:.4}"
    );
    // Reach 64 still finds the wall; reach 24 runs out under open sky and is lit.
    assert!(lum_short > 1.0e-3, "reach 24 should light the floor: {lum_short}");
    assert!((lum_long - lum_default).abs() <= 0.05 * lum_short, "reach 64 changed the 40-cell shadow");
    assert!(lum_short > 3.0 * lum_default, "reach 24 should lose the 40-cell shadow: {lum_short} vs {lum_default}");
}

#[test]
fn shorter_reach_makes_a_low_sun_cheaper() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("shorter_reach_makes_a_low_sun_cheaper") else { return };
    // The issue's case: a 3-degree sun over a wide open field under a 17.85-cell lid. Nothing
    // blocks the sun, so the picture is the same and only the walk gets shorter.
    let (world, p) = field(40, 100, 17.85, None);
    let cam = Camera {
        cell: p.at(20, 90),
        pos: [0.5, 0.5, EYE],
        yaw: -std::f32::consts::FRAC_PI_2,
        pitch: -0.25,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let sky = low_sun(3.0);
    let (lum_default, cost_default) = measure(&ctx, &world, cam, sky, 0.0);
    let (lum_short, cost_short) = measure(&ctx, &world, cam, sky, 24.0);
    eprintln!(
        "3-degree sun, sun-ray walk iterations per pixel: {cost_default:.1} at the default 96-cell reach, {cost_short:.1} at reach 24; floor luminance {lum_default:.4} / {lum_short:.4}"
    );
    assert!(
        cost_short < 0.5 * cost_default,
        "reach 24 should at least halve the sun walk: {cost_short} vs {cost_default}"
    );
    assert!((lum_short - lum_default).abs() <= 0.1 * lum_default, "an unblocked sun must look the same");
}
