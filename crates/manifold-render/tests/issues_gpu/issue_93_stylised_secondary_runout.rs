//! Issue #93 for secondary rays in stylised shading: a reflection or GI ray that runs out of its
//! range while level or rising in an open-sky cell sees the sky, as the primary rays and the
//! physical model do. Before, a reflection showed the fog colour there and a GI ray added nothing,
//! so a mirror or a matte floor under a lid higher than the ray's reach looked different from the
//! same floor under a low lid. Skips without a hardware GPU.

use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_core::{Patch, WorldBuilder};
use manifold_render::test_support::{gpu_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, UpscaleMode};

const W: u32 = 160;
const H: u32 = 90;
const SURF_FLOOR: u32 = 2;

/// A 40 x 40 open-sky field of `floor` under one flat lid, open at the world's edge.
fn field(lid: f32, floor: u8) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(40, 40, 0.0, lid, floor, mat::PLASTER, mat::CEIL_TILE, true, 0);
    assert_eq!(b.open_boundary(&p), 1600);
    let spawn = Pose::new(p.at(20, 20), 0.5, 0.5, 0.0);
    (b.finish(LevelMeta { spawn, ..LevelMeta::default() }), p)
}

/// Mean (r, g, b) of the light pass's raw diffuse (`spec == false`) or specular target over the
/// floor pixels, looking steeply down at the middle of the field.
fn floor_light(ctx: &GpuContext, lid: f32, floor: u8, quality: RayQuality, spec: bool) -> [f64; 3] {
    let (world, p) = field(lid, floor);
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    let cam = Camera {
        cell: p.at(20, 20),
        pos: [0.5, 0.5, EYE],
        yaw: 0.0,
        pitch: -1.2,
        fov_y: 50.0_f32.to_radians(),
        ..Camera::default()
    };
    let e = 50.0_f32.to_radians();
    let scene = FrameScene {
        world: Some(&world),
        camera: cam,
        sky: SkySettings { enabled: true, sun_dir: [0.0, -e.cos(), e.sin()], ..SkySettings::default() },
        // A fog colour no sky has: a reflection that shows it ran out as a miss.
        fog_color: [1.0, 0.0, 0.0],
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("G-buffer");
    let light = read_light_targets(ctx, &r);
    assert_eq!((light.width, light.height), (W, H));
    let target = if spec { &light.spec } else { &light.diff };
    let (mut sum, mut n) = ([0.0f64; 3], 0usize);
    for (s, px) in g.samples.iter().zip(target) {
        if s.surf == SURF_FLOOR {
            for k in 0..3 {
                sum[k] += f64::from(px[k]);
            }
            n += 1;
        }
    }
    assert!(n > (W * H / 2) as usize, "the view shows too little floor: {n} px");
    sum.map(|v| v / n as f64)
}

fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol * b[k].abs().max(1.0e-3))
}

#[test]
fn mirror_reflections_that_run_out_under_open_sky_show_the_sky() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("mirror_reflections_that_run_out_under_open_sky_show_the_sky") else {
        return;
    };
    // A reflection ray is walked 32 cells: rising at about 70 degrees it reaches a lid at 20 and
    // runs out below a lid at 40, 11 cells away horizontally (inside the field).
    let reached = floor_light(&ctx, 20.0, mat::MIRROR, RayQuality::High, true);
    let ran_out = floor_light(&ctx, 40.0, mat::MIRROR, RayQuality::High, true);
    eprintln!("mirror floor reflection: lid 20 {reached:?}, lid 40 {ran_out:?}");
    assert!(reached[2] > 0.05, "the mirror shows no sky: {reached:?}");
    assert!(close(ran_out, reached, 0.03), "a run-out reflection is not the sky: {ran_out:?} vs {reached:?}");
}

#[test]
fn gi_rays_that_run_out_under_open_sky_gather_the_sky() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("gi_rays_that_run_out_under_open_sky_gather_the_sky") else { return };
    // GI rays are walked 12 cells: under a lid at 3 most reach it, under a lid at 30 none do.
    let reached = floor_light(&ctx, 3.0, mat::CONCRETE, RayQuality::Ultra, false);
    let ran_out = floor_light(&ctx, 30.0, mat::CONCRETE, RayQuality::Ultra, false);
    let plain = floor_light(&ctx, 30.0, mat::CONCRETE, RayQuality::High, false);
    eprintln!("matte floor diffuse light: lid 3 {reached:?}, lid 30 {ran_out:?}, lid 30 without GI {plain:?}");
    assert!(ran_out[2] > plain[2] * 1.05, "GI gathered no sky under the high lid: {ran_out:?} vs {plain:?}");
    assert!(close(ran_out, reached, 0.03), "run-out GI rays do not gather the sky: {ran_out:?} vs {reached:?}");
}
