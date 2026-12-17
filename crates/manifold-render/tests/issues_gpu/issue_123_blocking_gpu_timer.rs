//! Issue 123: `Renderer::wait_gpu_pass_ms` returns the per-pass GPU timings of the frame just
//! rendered (the non-blocking `gpu_pass_ms` lags two frames, so a short headless shot never saw
//! most of its frames). GPU tests skip without a hardware GPU or without `TIMESTAMP_QUERY`.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_light::{BakeConfig, bake};
use manifold_render::{
    BackendPreference, FrameScene, GpuContext, PassId, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};

fn gpu_context_or_skip(name: &str) -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            manifold_render::test_support::gpu_unavailable(name, &err);
            None
        }
    }
}

fn room() -> (World, Camera) {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 1.8, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.5), ..LevelMeta::default() });
    let camera = Camera { cell: p.at(0, 0), pos: [0.5, 0.5, EYE], yaw: 0.5, pitch: -0.1, ..Camera::default() };
    (world, camera)
}

fn renderer(ctx: &GpuContext, world: &World) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (160, 90),
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &bake(world, &BakeConfig::default())));
    r
}

#[test]
fn every_frame_gets_its_own_timings() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("every_frame_gets_its_own_timings") else { return };
    let (world, camera) = room();
    let mut r = renderer(&ctx, &world);
    r.set_gpu_timing(true);
    assert!(r.wait_gpu_pass_ms(&ctx.device).is_none(), "no frame rendered yet");
    if !r.gpu_timing_supported() {
        eprintln!("skipping the timing half: adapter does not expose TIMESTAMP_QUERY");
        let scene = FrameScene { world: Some(&world), camera, reset_history: true, ..FrameScene::default() };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        assert!(r.wait_gpu_pass_ms(&ctx.device).is_none());
        return;
    }
    for i in 0..6u64 {
        let scene = FrameScene { world: Some(&world), camera, reset_history: i == 0, ..FrameScene::default() };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let t = r.wait_gpu_pass_ms(&ctx.device).unwrap_or_else(|| panic!("frame {i} was not timed"));
        assert_eq!(t.frame, i, "the timings are this frame's, not an older one's");
        assert!(t.passes.iter().any(|(id, _)| *id == PassId::Gbuffer), "frame {i}: {t:?}");
        assert!(t.traced_ms > 0.0 && t.traced_ms < 10_000.0, "frame {i}: {t:?}");
        // The non-blocking reader now has the same frame.
        assert_eq!(r.gpu_pass_ms().as_ref(), Some(&t));
        // Asking again without a new frame gives the same answer and does not block for ever.
        assert_eq!(r.wait_gpu_pass_ms(&ctx.device).as_ref(), Some(&t));
    }
}

#[test]
fn timing_off_returns_nothing_and_blocking_reads_change_no_pixel() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("timing_off_returns_nothing_and_blocking_reads_change_no_pixel") else {
        return;
    };
    let (world, camera) = room();
    let mut r_off = renderer(&ctx, &world);
    let mut r_on = renderer(&ctx, &world);
    r_on.set_gpu_timing(true);
    let mut timed = 0;
    for i in 0..3 {
        let scene = FrameScene { world: Some(&world), camera, reset_history: i == 0, ..FrameScene::default() };
        let off = r_off.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
        let on = r_on.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
        assert!(r_off.wait_gpu_pass_ms(&ctx.device).is_none(), "timing is off");
        timed += usize::from(r_on.wait_gpu_pass_ms(&ctx.device).is_some());
        assert_eq!(off, on, "frame {i}");
    }
    assert_eq!(timed, if r_on.gpu_timing_supported() { 3 } else { 0 });

    // Turning timing off again stops the answers.
    r_on.set_gpu_timing(false);
    let scene = FrameScene { world: Some(&world), camera, ..FrameScene::default() };
    let _ = r_on.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    assert!(r_on.wait_gpu_pass_ms(&ctx.device).is_none());
}

/// Mixing the two readers must not lose frames: a blocking read leaves both map buffers free.
#[test]
fn blocking_reads_drop_no_frame() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("blocking_reads_drop_no_frame") else { return };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping blocking_reads_drop_no_frame: adapter does not expose TIMESTAMP_QUERY");
        return;
    }
    let mut timer = manifold_render::GpuTimer::new(&ctx.device, &ctx.queue);
    timer.set_enabled(true);
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("issue-123-target"),
        size: wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    for frame in 0..8u64 {
        timer.begin_frame(&ctx.device);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("issue-123") });
        {
            let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("issue-123-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(PassId::Post, manifold_render::PassSpan::Whole),
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        timer.end_frame(&mut enc);
        ctx.queue.submit([enc.finish()]);
        // Every other frame is read at once; the rest are left to the non-blocking path.
        if frame % 2 == 0 {
            let t = timer.collect_blocking(&ctx.device).expect("timed frame");
            assert_eq!(t.frame, frame);
        }
    }
    assert_eq!(timer.dropped_frames(), 0);
    assert_eq!(timer.collect_blocking(&ctx.device).map(|t| t.frame), Some(7));
}
