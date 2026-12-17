//! Issue 115 follow-up: `PhysicalOptions::probe_interval` takes a shorter interval set while
//! running at once, and skips no frame while the camera stands in a cell the probe cache has not
//! filled (a teleport without a history reset).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    FrameScene, GpuContext, PhysicalOptions, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};

const N: u32 = 24;

fn valley() -> (World, u32) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(N, N, 0.0, 6.0, mat::GRASS_TURF, mat::BRICK, mat::CEIL_TILE, true, 0);
    b.open_boundary(&patch);
    let base = patch.at(0, 0);
    let world = b.finish(LevelMeta {
        name: "issue 115 interval".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        spawn: Pose::new(patch.at(2, 2), 0.5, 0.5, 0.3),
        ..LevelMeta::default()
    });
    (world, base)
}

fn camera(cell: u32) -> Camera {
    Camera { cell, pos: [0.5, 0.5, EYE], yaw: 0.3, pitch: -0.05, ..Camera::default() }
}

fn renderer(ctx: &GpuContext, world: &World, physical: PhysicalOptions) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (64, 36),
        shading: ShadingModel::Physical,
        physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &bake(world, &BakeConfig::default())));
    r
}

/// Renders frame `i` from `cam` and says whether it traced probes.
fn frame(ctx: &GpuContext, r: &mut Renderer, world: &World, cam: Camera, i: u32) -> bool {
    let scene = FrameScene {
        world: Some(world),
        camera: cam,
        sky: world.meta.sky,
        post: manual_exposure(14.0),
        reset_history: i == 0,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    r.probe_stats().last_frame == i
}

/// Renders from `cam` until the interval has skipped a frame (the cache near `cam` is full) and
/// then until the next traced frame; returns the next frame number.
fn warm_until_traced(ctx: &GpuContext, r: &mut Renderer, world: &World, cam: Camera) -> u32 {
    let mut skipped = false;
    for i in 0..400 {
        let traced = frame(ctx, r, world, cam, i);
        skipped |= !traced;
        if skipped && traced {
            return i + 1;
        }
    }
    panic!("the interval never skipped a frame");
}

#[test]
fn a_teleport_into_cold_cells_traces_at_once() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_teleport_into_cold_cells_traces_at_once") else { return };
    let (world, base) = valley();
    // 64 cells a frame: the far corner gets a round-robin update about every 44 frames only.
    let options = PhysicalOptions { probe_cells_per_frame: 64, probe_interval: 4, ..PhysicalOptions::default() };
    let mut r = renderer(&ctx, &world, options);
    let (near, far) = (camera(base + 2 * N + 2), camera(base + (N - 3) * N + N - 3));
    let next = warm_until_traced(&ctx, &mut r, &world, near);
    // The very next frame is in the far corner, without a scene reset: it traces, and so does
    // every frame while the cache there fills.
    for i in next..next + 12 {
        assert!(frame(&ctx, &mut r, &world, far, i), "frame {i} after the teleport skipped the probe trace");
    }
}

#[test]
fn a_shorter_interval_applies_from_the_next_frame() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_shorter_interval_applies_from_the_next_frame") else { return };
    let (world, base) = valley();
    let options = PhysicalOptions { probe_cells_per_frame: 64, probe_interval: 8, ..PhysicalOptions::default() };
    let mut r = renderer(&ctx, &world, options);
    let cam = camera(base + 2 * N + 2);
    let next = warm_until_traced(&ctx, &mut r, &world, cam);
    // Seven frames would be skipped now; back to every frame.
    r.config.physical.probe_interval = 1;
    for i in next..next + 4 {
        assert!(frame(&ctx, &mut r, &world, cam, i), "frame {i} skipped with probe_interval 1");
    }
}
