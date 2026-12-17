//! Issue #93: in stylised shading a rising primary ray that runs out of its 60-cell range under
//! open sky is sky in the G-buffer (it was a miss, painted in the fog colour: a grey arc across
//! the sky of any open world wider than 60 cells), the CPU twins agree, and the range is a
//! setting (`RenderConfig::view_range`). The GPU tests skip without a hardware GPU.

use manifold_assets::MeshGpuFrame;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_core::{Patch, WorldBuilder};
use manifold_render::env::build_env_uniforms;
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, MIN_PRIMARY_RANGE, PARITY_RANGE, PHYSICAL_PRIMARY_RANGE,
    RayQuality, RenderConfig, Renderer, STYLISED_PRIMARY_RANGE, ShadingModel, UpscaleMode, create_headless_context,
    trace_primary_with_meshes,
};

const W: u32 = 320;
const H: u32 = 180;
const NORTH: f32 = std::f32::consts::FRAC_PI_2;
const SURF_MISS: u32 = 0;
const SURF_FLOOR: u32 = 2;
const SURF_SKY: u32 = 12;

fn gpu() -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(c) => Some(c),
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            None
        }
    }
}

/// A 40 x 100 open-sky field under one flat lid at 18 cells, open at the world's edge.
fn long_field() -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(40, 100, 0.0, 18.0, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    assert_eq!(b.open_boundary(&room), 4000);
    let spawn = Pose::new(room.at(20, 1), 0.5, 0.5, NORTH);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), room)
}

fn config(view_range: f32) -> RenderConfig {
    RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        view_range,
        ..RenderConfig::default()
    }
}

fn renderer(ctx: &GpuContext, world: &World, cfg: RenderConfig) -> Renderer {
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.5)));
    r
}

fn pixel_ray(cam: &Camera, px: u32, py: u32) -> [f32; 3] {
    let nx = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
    let ny = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
    cam.ray(nx, ny, W as f32 / H as f32)
}

#[test]
fn view_range_reaches_the_uniforms_sanitised() {
    let _gpu = crate::gpu_lock();
    let scene = FrameScene::default();
    for (physical, shading, default) in [
        (false, ShadingModel::Stylised, STYLISED_PRIMARY_RANGE),
        (true, ShadingModel::Physical, PHYSICAL_PRIMARY_RANGE),
    ] {
        for (view_range, want) in [
            (0.0, default),
            (30.0, 30.0),
            (3.0, MIN_PRIMARY_RANGE),
            (1.0e9, default),
            (-5.0, default),
            (f32::NAN, default),
            (f32::INFINITY, default),
        ] {
            let cfg = RenderConfig { view_range, shading, ..RenderConfig::default() };
            assert_eq!(cfg.primary_range(shading), want, "{shading:?} view_range {view_range}");
            let env = build_env_uniforms(&scene, &cfg, physical, None);
            assert_eq!(env.ranges[0], want, "{shading:?} view_range {view_range}: ranges.x");
            assert_eq!((env.ranges[1], env.ranges[2]), (32.0, 96.0), "the other ranges are untouched");
        }
    }
    assert_eq!((STYLISED_PRIMARY_RANGE, PHYSICAL_PRIMARY_RANGE, PARITY_RANGE), (60.0, 160.0, 60.0));
    assert_eq!(RenderConfig::default().view_range, 0.0);
}

#[test]
fn open_sky_beyond_the_range_is_sky_not_fog() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu() else { return };
    let (world, room) = long_field();
    let mut r = renderer(&ctx, &world, config(0.0));
    // Looking 10 degrees up along the field: the lid is more than 60 cells away along most rays.
    let cam = Camera {
        cell: room.at(20, 1),
        pos: [0.43, 0.37, EYE],
        yaw: NORTH,
        pitch: 10.0_f32.to_radians(),
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let scene = FrameScene {
        world: Some(&world),
        camera: cam,
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        fog_color: [0.5, 0.5, 0.5],
        fog_density: 0.01,
        reset_history: true,
        ..FrameScene::default()
    };
    r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");

    let no_meshes = MeshGpuFrame::default();
    let (mut rising, mut ran_out) = (0usize, 0usize);
    for py in 0..H {
        for px in 0..W {
            let d = pixel_ray(&cam, px, py);
            let s = g.at(px, py);
            let cpu = trace_primary_with_meshes::<&[u8]>(&world, &no_meshes, &[], cam.cell, cam.pos, d, PARITY_RANGE);
            let on_side = [s.pos[0], 1.0 - s.pos[0], s.pos[1], 1.0 - s.pos[1]].iter().any(|v| v.abs() < 1.0e-3);
            assert!(
                cpu.surf == s.surf
                    && (cpu.surf == SURF_MISS || (cpu.t - s.t).abs() < 0.05)
                    && (cpu.surf == SURF_MISS || cpu.cell == s.cell || on_side),
                "pixel ({px}, {py}): CPU twin surf {} cell {} t {}, G-buffer surf {} cell {} t {}",
                cpu.surf,
                cpu.cell,
                cpu.t,
                s.surf,
                s.cell,
                s.t
            );
            if d[2] >= 0.0 {
                rising += 1;
                assert_eq!(s.surf, SURF_SKY, "pixel ({px}, {py}) dir {d:?} is not sky: {s:?}");
                // Run-out sky: not on the lid, not on the world's edge.
                if s.index == 255 && s.pos[2] < 17.9 {
                    ran_out += 1;
                    assert!(s.t > PARITY_RANGE - 1.5 && s.t <= PARITY_RANGE, "pixel ({px}, {py}): t {}", s.t);
                }
            }
        }
    }
    eprintln!("{rising} rising pixels, all sky; {ran_out} of them ran out of range");
    assert!(ran_out > 1000, "the view has too few run-out rays to test the rule: {ran_out}");

    // `manifold agree` (stylised) uses the same rule.
    let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
    assert!(rep.agreement_ratio >= 0.995, "agree: {:.4}", rep.agreement_ratio);
}

#[test]
fn view_range_shortens_the_walk() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu() else { return };
    let (world, room) = long_field();
    // Looking slightly down: the floor is seen out to the range.
    let cam = Camera {
        cell: room.at(20, 1),
        pos: [0.43, 0.37, EYE],
        yaw: NORTH,
        pitch: -0.05,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let scene =
        FrameScene { world: Some(&world), camera: cam, fog_density: 0.0, reset_history: true, ..FrameScene::default() };
    let mut far_floor = [0.0f32; 2];
    for (k, view_range) in [0.0f32, 30.0].into_iter().enumerate() {
        let mut r = renderer(&ctx, &world, config(view_range));
        r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
        far_floor[k] = g.samples.iter().filter(|s| s.surf == SURF_FLOOR).map(|s| s.t).fold(0.0, f32::max);
        let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &world, cam);
        assert!(rep.agreement_ratio >= 0.995, "view_range {view_range}: agree {:.4}", rep.agreement_ratio);
    }
    eprintln!("farthest floor hit: {} cells by default, {} with view_range = 30", far_floor[0], far_floor[1]);
    assert!(far_floor[0] > 30.5 && far_floor[0] <= 60.0, "default range: {}", far_floor[0]);
    assert!(far_floor[1] > 25.0 && far_floor[1] <= 30.0, "view_range = 30: {}", far_floor[1]);
}
