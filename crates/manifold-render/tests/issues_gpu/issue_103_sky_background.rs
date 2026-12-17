//! Issue #103: a moving sun must not rebuild the physical sky inside the frame.
//!
//! GPU half of the fix (the CPU half is `src/sky_cache_tests.rs`): with
//! `SkyUpdate::Background` the environment map is uploaded when the worker is done, not on the
//! frame that moved the sun, and a change of sun illuminance uploads nothing in either mode
//! (with a backdrop: once per 1/32 octave, made on the worker in `Background` mode).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta};
use manifold_core::{SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{
    FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, SkyUpdate, UpscaleMode,
};

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

fn build_open_courtyard() -> manifold_core::World {
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    wb.finish(LevelMeta {
        name: "issue_103_open_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        fog_density: 0.0,
        ..LevelMeta::default()
    })
}

fn renderer(ctx: &GpuContext, world: &manifold_core::World, size: (u32, u32), quality: RayQuality) -> Renderer {
    let cfg = RenderConfig {
        output_size: size,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    let baked = bake(world, &BakeConfig::default());
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &baked));
    r
}

fn physical_sky(el_deg: f32) -> SkySettings {
    SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(el_deg, 0.0),
        ..SkySettings::default()
    }
}

#[test]
fn background_sky_uploads_when_the_worker_is_done() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("background_sky_uploads_when_the_worker_is_done") else { return };
    let world = build_open_courtyard();
    let mut r = renderer(&ctx, &world, (64, 64), RayQuality::Low);
    assert_eq!(r.sky_update(), SkyUpdate::Blocking, "blocking is the default");
    r.set_sky_update(SkyUpdate::Background);
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };
    let step = |r: &mut Renderer, s: SkySettings| {
        let _ = render_frames(&ctx, r, 1, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky: s,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
    };

    let mut sky = physical_sky(35.0);
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 1, "the first build is blocking");

    // A lux change rescales the built sky: no build, no upload.
    sky.sun_illuminance_lux = 30_000.0;
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 1);
    assert!(!r.sky_update_pending());
    assert!((r.last_sky_frame().unwrap().sun_lux / 30_000.0 - 1.0).abs() < 0.2);

    // A 0.2 degree move starts a build; the frame itself uploads nothing and the sun is exact.
    sky.sun_dir = dir_from_el_az(35.2, 0.0);
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 1, "the moving frame must not upload");
    assert!(r.sky_update_pending());
    let sun = r.last_sky_frame().unwrap().sun_dir;
    assert!((sun[2] - sky.sun_dir[2]).abs() < 1.0e-6, "the direct sun follows on the same frame");

    assert!(r.wait_sky_update());
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 2, "the finished build uploads once");
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 2);
    assert!(!r.sky_update_pending());
}

#[test]
fn blocking_lux_change_does_not_upload() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("blocking_lux_change_does_not_upload") else { return };
    let world = build_open_courtyard();
    let mut r = renderer(&ctx, &world, (64, 64), RayQuality::Low);
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };
    let mut sky = physical_sky(35.0);
    for lux in [100_000.0f32, 60_000.0, 5_000.0, 0.25, 100_000.0] {
        sky.sun_illuminance_lux = lux;
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
    }
    assert_eq!(r.environment_upload_count(), 1);
}

fn hill_backdrop() -> manifold_core::world::Backdrop {
    let (w, h) = (64u32, 8u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let solid = y as f32 >= 3.0 + 2.0 * ((x as f32) * 0.3).sin();
            rgba.extend_from_slice(&[60, 80, 50, if solid { 255 } else { 0 }]);
        }
    }
    manifold_core::world::Backdrop::new(w, h, rgba, -0.05, 0.15).expect("valid backdrop")
}

// Review of #103: with a backdrop the composite holds the sky at one scale, so a lux change past
// a step needs a new composite. In Background mode it is made on the worker: the frame that
// changes the lux uploads nothing, the finished composite uploads once, and a change inside a
// step uploads nothing at all.
#[test]
fn backdrop_lux_change_uploads_once_per_step() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("backdrop_lux_change_uploads_once_per_step") else { return };
    let world = build_open_courtyard();
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };
    for update in [SkyUpdate::Background, SkyUpdate::Blocking] {
        let mut r = renderer(&ctx, &world, (64, 64), RayQuality::Low);
        r.set_sky_update(update);
        r.set_backdrop(Some(hill_backdrop()));
        let step = |r: &mut Renderer, s: SkySettings| {
            let _ = render_frames(&ctx, r, 1, |reset| FrameScene {
                camera: cam,
                world: Some(&world),
                sky: s,
                post: manual_exposure(14.0),
                reset_history: reset,
                ..FrameScene::default()
            });
        };
        let mut sky = physical_sky(35.0);
        step(&mut r, sky);
        assert_eq!(r.environment_upload_count(), 1, "{update:?}");
        sky.sun_illuminance_lux = 100_400.0;
        step(&mut r, sky);
        assert_eq!(r.environment_upload_count(), 1, "{update:?}: a change inside a step uploads nothing");
        sky.sun_illuminance_lux = 30_000.0;
        step(&mut r, sky);
        if update == SkyUpdate::Background {
            assert_eq!(r.environment_upload_count(), 1, "the frame that dims the sun does not upload");
            assert!(r.sky_update_pending());
            assert!(r.wait_sky_update());
            step(&mut r, sky);
        }
        assert_eq!(r.environment_upload_count(), 2, "{update:?}: one upload for the new composite");
        step(&mut r, sky);
        assert_eq!(r.environment_upload_count(), 2, "{update:?}");
        assert!(!r.sky_update_pending());
    }
}

/// Measured cost of a moving sun, per frame: `cargo test -p manifold-render --test issues_gpu
/// issue_103_sky_background -- --ignored --nocapture`.
#[test]
#[ignore]
fn moving_sun_frame_times() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("moving_sun_frame_times") else { return };
    let world = build_open_courtyard();
    let cam = Camera { cell: 4 * 8 + 4, pos: [0.5, 0.5, EYE], pitch: 20.0_f32.to_radians(), ..Camera::default() };
    let sweep = |update: SkyUpdate, step_deg: f32, lux_step: f32, backdrop: bool| -> (f64, f64, f64, u64) {
        let mut r = renderer(&ctx, &world, (1280, 720), RayQuality::High);
        r.set_sky_update(update);
        if backdrop {
            r.set_backdrop(Some(hill_backdrop()));
        }
        let mut ms = Vec::with_capacity(200);
        // Frames that uploaded a new environment map, and the others.
        let (mut swap_ms, mut calm_ms) = (Vec::new(), Vec::new());
        for i in 0..220 {
            let mut sky = physical_sky(30.0 + (i as f32) * step_deg);
            sky.sun_illuminance_lux = 100_000.0 - (i as f32) * lux_step;
            let uploads = r.environment_upload_count();
            let t0 = std::time::Instant::now();
            let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                camera: cam,
                world: Some(&world),
                sky,
                post: manual_exposure(14.0),
                reset_history: reset,
                ..FrameScene::default()
            });
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            if i >= 20 {
                let t = t0.elapsed().as_secs_f64() * 1000.0;
                ms.push(t);
                if r.environment_upload_count() > uploads { swap_ms.push(t) } else { calm_ms.push(t) }
            }
        }
        if update == SkyUpdate::Background && !swap_ms.is_empty() && !calm_ms.is_empty() {
            let mean = |v: &[f64]| v.iter().sum::<f64>() / (v.len() as f64);
            println!(
                "    background frames with an upload: {} at mean {:.2} ms, without: {} at mean {:.2} ms",
                swap_ms.len(),
                mean(&swap_ms),
                calm_ms.len(),
                mean(&calm_ms)
            );
        }
        ms.sort_by(f64::total_cmp);
        let mean = ms.iter().sum::<f64>() / (ms.len() as f64);
        (ms[ms.len() / 2], mean, ms[ms.len() - 1], r.environment_upload_count())
    };
    for (name, step, lux_step, backdrop) in [
        ("static sun", 0.0, 0.0, false),
        ("lux only", 0.0, 100.0, false),
        ("lux + backdrop", 0.0, 400.0, true),
        ("0.02 deg/frame", 0.02, 0.0, false),
        ("0.2 deg/frame", 0.2, 0.0, false),
    ] {
        let (bm, ba, bx, bu) = sweep(SkyUpdate::Blocking, step, lux_step, backdrop);
        let (gm, ga, gx, gu) = sweep(SkyUpdate::Background, step, lux_step, backdrop);
        println!(
            "issue 103 {name:>15}: blocking median {bm:6.2} mean {ba:6.2} max {bx:6.2} ms ({bu} uploads) | \
             background median {gm:6.2} mean {ga:6.2} max {gx:6.2} ms ({gu} uploads)"
        );
    }
}
