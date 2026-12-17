//! Issue 115: physical mode's fixed per-frame cost (probes, denoiser) has budgets in
//! `RenderConfig::physical`, and a measurement of what they save.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_light::{BakeConfig, bake};
use manifold_render::probes::{PROBE_RAMP_FULL, ProbeSchedule};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    FrameScene, GpuContext, PassId, PhysicalOptions, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};

fn valley(n: u32) -> (World, Camera) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(n, n, 0.0, 6.0, mat::GRASS_TURF, mat::BRICK, mat::CEIL_TILE, true, 0);
    b.open_boundary(&patch);
    let sky = SkySettings { enabled: true, ..SkySettings::default() };
    let at = patch.at(n / 2, n / 2);
    let world = b.finish(LevelMeta {
        name: "issue 115 valley".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        spawn: Pose::new(at, 0.5, 0.5, 0.3),
        ..LevelMeta::default()
    });
    let camera = Camera { cell: at, pos: [0.5, 0.5, EYE], yaw: 0.3, pitch: -0.05, ..Camera::default() };
    (world, camera)
}

fn scene<'a>(world: &'a World, camera: Camera, reset: bool) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        sky: world.meta.sky,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    }
}

fn timed(
    ctx: &GpuContext,
    world: &World,
    camera: Camera,
    cfg: RenderConfig,
    frames: u32,
) -> (Renderer, Vec<(PassId, f64)>) {
    let cells = pack_cells(world, &bake(world, &BakeConfig::default()));
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.set_gpu_timing(true);
    let mut sums: Vec<(PassId, f64)> = Vec::new();
    let mut n = 0u32;
    for i in 0..frames {
        let s = scene(world, camera, i == 0);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
        if i >= frames / 2
            && let Some(pt) = r.gpu_pass_ms()
        {
            n += 1;
            for (id, ms) in pt.passes {
                match sums.iter_mut().find(|(k, _)| *k == id) {
                    Some(e) => e.1 += ms,
                    None => sums.push((id, ms)),
                }
            }
        }
    }
    for e in &mut sums {
        e.1 /= f64::from(n.max(1));
    }
    (r, sums)
}

fn has_timestamps(ctx: &GpuContext) -> bool {
    ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
}

fn report(label: &str, passes: &[(PassId, f64)]) -> f64 {
    let total: f64 = passes.iter().map(|p| p.1).sum();
    let parts: Vec<String> = passes.iter().map(|(id, ms)| format!("{id:?} {ms:.2}")).collect();
    eprintln!("issue 115 timing: {label}: total {total:.2} ms ({})", parts.join(", "));
    total
}

/// Prints the per-pass split used in the issue write-up (run with `--ignored --nocapture`).
#[test]
#[ignore = "measurement; prints GPU pass times"]
fn measure_fixed_cost() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("measure_fixed_cost") else { return };
    if !has_timestamps(&ctx) {
        eprintln!("skipping measure_fixed_cost: no TIMESTAMP_QUERY");
        return;
    }
    let (world, camera) = valley(112);
    let base = RenderConfig {
        quality: RayQuality::Off,
        upscale_mode: UpscaleMode::TsrRcas,
        output_size: (1280, 720),
        max_render_height: 360,
        ..RenderConfig::default()
    };
    let phys = RenderConfig { shading: ShadingModel::Physical, ..base };
    let frames = 240;
    let (_, styl) = timed(&ctx, &world, camera, base, frames);
    let styl_ms = report("stylised, rays off, 360 rows", &styl);
    let (_, full) = timed(&ctx, &world, camera, phys, frames);
    let full_ms = report("physical, default options", &full);
    let perf_cfg = RenderConfig { physical: PhysicalOptions::performance(), ..phys };
    let (_, perf) = timed(&ctx, &world, camera, perf_cfg, frames);
    let perf_ms = report("physical, PhysicalOptions::performance()", &perf);
    let frozen_cfg = RenderConfig {
        physical: PhysicalOptions { probe_cells_per_frame: 0, ..PhysicalOptions::performance() },
        ..phys
    };
    let (_, frozen) = timed(&ctx, &world, camera, frozen_cfg, frames);
    let frozen_ms = report("physical, performance() with probe updates stopped", &frozen);
    eprintln!(
        "issue 115 timing: physical overhead over stylised: default {:.2} ms, performance {:.2} ms, frozen {:.2} ms",
        full_ms - styl_ms,
        perf_ms - styl_ms,
        frozen_ms - styl_ms
    );
}

fn schedule_for(world: &World) -> ProbeSchedule {
    let cells = pack_cells(world, &bake(world, &BakeConfig::default()));
    let mut s = ProbeSchedule::default();
    s.reset(&cells);
    s
}

#[test]
fn default_budget_is_the_old_plan() {
    let _gpu = crate::gpu_lock();
    let (world, camera) = valley(40);
    let (mut a, mut b) = (schedule_for(&world), schedule_for(&world));
    let d = PhysicalOptions::default();
    assert_eq!((d.probe_cells_per_frame, d.probe_interval, d.denoise_iterations), (640, 1, None));
    for _ in 0..6 {
        let old = a.plan(camera.cell, u32::MAX);
        let new = b.plan_with(camera.cell, u32::MAX, 512, 128);
        assert_eq!(old, new);
        assert_eq!(old.cells.len(), 640);
        a.commit(&old);
        b.commit(&new);
    }
}

#[test]
fn a_smaller_budget_still_reaches_every_cell() {
    let _gpu = crate::gpu_lock();
    let (world, camera) = valley(40);
    let mut s = schedule_for(&world);
    let cells = s.cell_count();
    assert_eq!(cells, 1600);
    // 64 cells a frame: 52 near the camera and 12 walking round the level.
    let mut frames = 0;
    while s.updated_cells() < cells {
        let plan = s.plan_with(camera.cell, u32::MAX, 52, 12);
        assert!(plan.cells.len() <= 64, "plan of {} cells", plan.cells.len());
        assert!(plan.warming, "cells without data remain, so the plan is still warming");
        s.commit(&plan);
        frames += 1;
        assert!(frames <= 200, "the round robin never covered the level");
    }
    // Once the near cells are at the full ramp and nothing is empty, the plan stops warming.
    let mut warm = false;
    for _ in 0..PROBE_RAMP_FULL {
        let plan = s.plan_with(camera.cell, u32::MAX, 52, 12);
        warm = !plan.warming;
        s.commit(&plan);
    }
    assert!(warm, "near cells at the full ramp: not warming");

    // A budget of nothing plans nothing and does not move the round robin.
    let before = s.plan_with(camera.cell, u32::MAX, 0, 12).rr_first;
    assert!(s.plan_with(camera.cell, u32::MAX, 0, 0).cells.is_empty());
    let after = s.plan_with(camera.cell, u32::MAX, 0, 12).rr_first;
    assert_eq!(after, (before + 12) % cells);
}

fn small_config(physical: PhysicalOptions) -> RenderConfig {
    RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (64, 36),
        shading: ShadingModel::Physical,
        physical,
        ..RenderConfig::default()
    }
}

fn renderer(ctx: &GpuContext, world: &World, physical: PhysicalOptions) -> Renderer {
    let cells = pack_cells(world, &bake(world, &BakeConfig::default()));
    let mut r = renderer_for(ctx, small_config(physical));
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r
}

#[test]
fn probe_budget_limits_the_batch_and_still_converges() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("probe_budget_limits_the_batch_and_still_converges") else { return };
    let (world, camera) = valley(24);
    let options = PhysicalOptions { probe_cells_per_frame: 64, ..PhysicalOptions::default() };
    let mut r = renderer(&ctx, &world, options);
    let mut frames = 0;
    loop {
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, camera, frames == 0));
        frames += 1;
        let st = r.probe_stats();
        assert!(st.last_batch.len() <= 64, "frame {frames}: batch of {} cells", st.last_batch.len());
        assert_eq!(st.last_frame, frames - 1, "the budget alone skips no frame");
        if st.updated_cells == st.cells {
            break;
        }
        assert!(frames < 120, "probes never covered the level: {} of {}", st.updated_cells, st.cells);
    }
    assert!(frames > 576 / 64, "a 64-cell budget cannot cover 576 cells in {frames} frames");

    // The same level with the default budget is covered in one frame.
    let mut full = renderer(&ctx, &world, PhysicalOptions::default());
    let _ = full.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, camera, true));
    assert_eq!(full.probe_stats().updated_cells, 576);

    // A budget of 0 stops updates: nothing is ever folded.
    let mut frozen = renderer(&ctx, &world, PhysicalOptions { probe_cells_per_frame: 0, ..PhysicalOptions::default() });
    for i in 0..3 {
        let _ = frozen.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, camera, i == 0));
    }
    assert_eq!(frozen.probe_stats().updated_cells, 0);
}

#[test]
fn probe_interval_skips_frames_only_once_warm() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("probe_interval_skips_frames_only_once_warm") else { return };
    let (world, camera) = valley(8);
    let options = PhysicalOptions { probe_interval: 3, ..PhysicalOptions::default() };
    let mut r = renderer(&ctx, &world, options);
    let mut traced = Vec::new();
    for i in 0..60u32 {
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, camera, i == 0));
        if r.probe_stats().last_frame == i {
            traced.push(i);
        }
    }
    // While the cache fills (33 folds per cell) every frame traces; after that every third does.
    let ramp = u32::from(PROBE_RAMP_FULL);
    assert_eq!(&traced[..ramp as usize], (0..ramp).collect::<Vec<_>>().as_slice(), "warm-up traces every frame");
    let after: Vec<u32> = traced.iter().copied().filter(|&f| f > ramp).collect();
    assert!(after.len() >= 6, "the interval must keep tracing: {after:?}");
    assert!(after.windows(2).all(|w| w[1] - w[0] == 3), "every third frame once warm: {after:?}");

    // A scene reset traces at once, whatever the interval says.
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, camera, true));
    assert_eq!(r.probe_stats().last_frame, 60, "a reset frame traces");
}

#[test]
fn denoise_iterations_option_changes_the_filter() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("denoise_iterations_option_changes_the_filter") else { return };
    let (world, camera) = valley(8);
    let run = |iterations: Option<u32>| {
        let mut r =
            renderer(&ctx, &world, PhysicalOptions { denoise_iterations: iterations, ..PhysicalOptions::default() });
        let mut out = Vec::new();
        for i in 0..4 {
            out = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, camera, i == 0)).0;
        }
        out
    };
    let default = run(None);
    assert_eq!(default, run(Some(2)), "None keeps the denoiser's two passes");
    assert_eq!(run(Some(3)), run(Some(9)), "the count is clamped to 3");
    assert_ne!(default, run(Some(0)), "0 passes shows the accumulated, unfiltered light");
}
