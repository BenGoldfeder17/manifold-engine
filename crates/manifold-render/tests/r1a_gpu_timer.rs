//! Tests for optional GPU timestamp queries, GpuTimer, MsStats, PassSummary, and Upscaler timestamps (R1a).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose};
use manifold_light::{BakeConfig, bake};
use manifold_render::{
    BackendPreference, FrameScene, GpuContext, GpuTimer, MsStats, PassId, PassSpan, PassTimings, QualityPreset,
    RayQuality, RenderConfig, Renderer, TIMER_QUERY_COUNT, UpscaleMode, UpscaleTimestamps, create_headless_context,
    features_to_request, summarize_pass_timings,
};
use std::collections::BTreeSet;

fn gpu_context_or_skip(name: &str) -> Option<GpuContext> {
    match create_headless_context(BackendPreference::Auto) {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            eprintln!("skipping {name}: {err}");
            None
        }
    }
}

fn timestamp_context_or_skip(name: &str) -> Option<GpuContext> {
    let ctx = gpu_context_or_skip(name)?;
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping {name}: adapter does not expose TIMESTAMP_QUERY");
        return None;
    }
    Some(ctx)
}

#[test]
fn pass_ids_have_fixed_slots_names_and_sizes() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GpuTimer>();

    assert_eq!(PassId::ALL.len(), 9);
    assert!(2 * PassId::ALL.len() as u32 <= TIMER_QUERY_COUNT);
    let mut names = BTreeSet::new();
    for (i, id) in PassId::ALL.iter().enumerate() {
        assert_eq!(id.index(), i as u32);
        let n = id.name();
        assert_eq!(n, n.to_ascii_lowercase());
        assert!(names.insert(n), "duplicate pass name {n}");
        let want_out = matches!(id, PassId::Upscale | PassId::Bloom | PassId::Post);
        assert_eq!(id.is_output_size(), want_out, "{id:?}");
    }
}

#[test]
fn ticks_decode_to_milliseconds() {
    let mut ticks = [0u64; 18];
    let set = |ticks: &mut [u64; 18], written: &mut u64, id: PassId, b: u64, e: u64| {
        let i = id.index() as usize;
        ticks[2 * i] = b;
        ticks[2 * i + 1] = e;
        *written |= 3u64 << (2 * i);
    };
    let mut written = 0u64;
    set(&mut ticks, &mut written, PassId::Gbuffer, 1000, 1500);
    set(&mut ticks, &mut written, PassId::Light, 2000, 4000);
    set(&mut ticks, &mut written, PassId::Post, 5000, 5250);

    let pt = PassTimings::from_ticks(&ticks, written, 2.0, 42);
    assert_eq!(pt.frame, 42);
    assert_eq!(pt.passes.len(), 3);
    assert_eq!(pt.passes[0].0, PassId::Gbuffer);
    assert!((pt.passes[0].1 - 0.001).abs() < 1e-12);
    assert_eq!(pt.passes[1].0, PassId::Light);
    assert!((pt.passes[1].1 - 0.004).abs() < 1e-12);
    assert_eq!(pt.passes[2].0, PassId::Post);
    assert!((pt.passes[2].1 - 0.0005).abs() < 1e-12);
    assert!((pt.traced_ms - 0.005).abs() < 1e-12);
    assert!((pt.output_ms - 0.0005).abs() < 1e-12);
}

#[test]
fn incomplete_or_backwards_pairs_are_dropped() {
    let mut ticks = [0u64; 18];
    let mut written = 0u64;
    // Gbuffer: only begin bit written.
    ticks[0] = 100;
    ticks[1] = 200;
    written |= 1u64 << 0;
    // Probe: end < begin.
    let i_probe = PassId::Probe.index() as usize;
    ticks[2 * i_probe] = 500;
    ticks[2 * i_probe + 1] = 400;
    written |= 3u64 << (2 * i_probe);
    // Light: both ticks 0.
    let i_light = PassId::Light.index() as usize;
    ticks[2 * i_light] = 0;
    ticks[2 * i_light + 1] = 0;
    written |= 3u64 << (2 * i_light);
    // Resolve: > 10 s (period_ns = 1e6 -> 1 tick = 1 ms; 20,000 ticks = 20 s).
    let i_res = PassId::Resolve.index() as usize;
    ticks[2 * i_res] = 10;
    ticks[2 * i_res + 1] = 20_010;
    written |= 3u64 << (2 * i_res);
    // Post: valid (2 ms).
    let i_post = PassId::Post.index() as usize;
    ticks[2 * i_post] = 100;
    ticks[2 * i_post + 1] = 102;
    written |= 3u64 << (2 * i_post);

    let pt = PassTimings::from_ticks(&ticks, written, 1.0e6, 7);
    assert_eq!(pt.passes.len(), 1);
    assert_eq!(pt.passes[0].0, PassId::Post);
    assert!((pt.passes[0].1 - 2.0).abs() < 1e-12);
    assert_eq!(pt.traced_ms, 0.0);
    assert!((pt.output_ms - 2.0).abs() < 1e-12);
}

#[test]
fn stats_use_mean_of_middle_and_nearest_rank_p90() {
    assert_eq!(MsStats::of(&[]), MsStats { median: 0.0, p90: 0.0, count: 0 });
    let odd = MsStats::of(&[3.0, 1.0, 2.0]);
    assert_eq!(odd.median, 2.0);
    assert_eq!(odd.count, 3);
    let even = MsStats::of(&[4.0, 1.0, 3.0, 2.0]);
    assert_eq!(even.median, 2.5);
    assert_eq!(even.count, 4);
    let ten = MsStats::of(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
    assert_eq!(ten.p90, 9.0);
    let single = MsStats::of(&[4.25]);
    assert_eq!((single.median, single.p90, single.count), (4.25, 4.25, 1));
    let with_nan = MsStats::of(&[f64::NAN, 1.0, 3.0, f64::NAN]);
    assert_eq!((with_nan.median, with_nan.count), (2.0, 2));

    let s0 = PassTimings {
        passes: vec![(PassId::Gbuffer, 1.0), (PassId::Post, 0.5)],
        traced_ms: 1.0,
        output_ms: 0.5,
        frame: 0,
    };
    let s1 = PassTimings {
        passes: vec![(PassId::Gbuffer, 3.0), (PassId::Probe, 0.2), (PassId::Post, 1.5)],
        traced_ms: 3.2,
        output_ms: 1.5,
        frame: 1,
    };
    let s2 = PassTimings {
        passes: vec![(PassId::Gbuffer, 2.0), (PassId::Post, 1.0)],
        traced_ms: 2.0,
        output_ms: 1.0,
        frame: 2,
    };
    let sum = summarize_pass_timings(&[s0, s1, s2]);
    assert_eq!(sum.frames, 3);
    let ids: Vec<PassId> = sum.passes.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, vec![PassId::Gbuffer, PassId::Probe, PassId::Post]);
    assert_eq!(sum.passes[0].1.count, 3);
    assert_eq!(sum.passes[1].1.count, 1);
    assert_eq!(sum.passes[2].1.count, 3);
}

#[test]
fn features_to_request_keeps_only_offered_optional_features() {
    let offered = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::SHADER_F16;
    assert_eq!(features_to_request(offered, None), wgpu::Features::TIMESTAMP_QUERY);
    assert_eq!(features_to_request(wgpu::Features::empty(), None), wgpu::Features::empty());
    assert_eq!(features_to_request(offered, Some(" OFF ")), wgpu::Features::empty());
    assert_eq!(features_to_request(offered, Some("0")), wgpu::Features::empty());
    assert_eq!(features_to_request(offered, Some("false")), wgpu::Features::empty());
    assert_eq!(features_to_request(offered, Some("on")), wgpu::Features::TIMESTAMP_QUERY);
}

#[test]
fn timer_times_three_clear_passes() {
    let Some(ctx) = timestamp_context_or_skip("timer_times_three_clear_passes") else { return };
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r1a-clear-target"),
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut timer = GpuTimer::new(&ctx.device, &ctx.queue);
    timer.set_enabled(true);

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    for _ in 0..6 {
        timer.begin_frame(&ctx.device);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r1a-enc") });
        {
            let t: &GpuTimer = &timer;
            for id in [PassId::Gbuffer, PassId::Light, PassId::Post] {
                let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(id.name()),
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
                    timestamp_writes: t.render_writes(id, PassSpan::Whole),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
        }
        timer.end_frame(&mut enc);
        ctx.queue.submit([enc.finish()]);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }
    assert!(pollster::block_on(scope.pop()).is_none(), "validation error during timed passes");

    let latest = timer.latest().expect("latest timings present after 6 frames");
    assert_eq!(latest.frame, 3, "expected frame 3 read back in frame 5");
    assert_eq!(timer.dropped_frames(), 0);
    assert_eq!(timer.allocated_bytes(), 25_088);

    let expected = [PassId::Gbuffer, PassId::Light, PassId::Post];
    let got_ids: Vec<PassId> = latest.passes.iter().map(|(id, _)| *id).collect();
    for &id in &got_ids {
        assert!(expected.contains(&id), "unexpected pass id {id:?}");
    }
    assert!(got_ids.windows(2).all(|w| w[0] < w[1]), "passes out of order: {got_ids:?}");
    if matches!(ctx.info.backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12) {
        assert_eq!(got_ids, expected);
    }
    let mut traced_sum = 0.0;
    for &(id, ms) in &latest.passes {
        assert!(ms.is_finite() && (0.0..1000.0).contains(&ms), "{id:?}: {ms} ms");
        if !id.is_output_size() {
            traced_sum += ms;
        }
    }
    assert!((latest.traced_ms - traced_sum).abs() < 1e-9);
}

#[test]
fn untimed_frames_encode_nothing() {
    let Some(ctx) = timestamp_context_or_skip("untimed_frames_encode_nothing") else { return };
    let mut timer = GpuTimer::new(&ctx.device, &ctx.queue);
    timer.set_enabled(false);
    timer.begin_frame(&ctx.device);
    assert!(timer.render_writes(PassId::Gbuffer, PassSpan::Whole).is_none());
    assert!(timer.compute_writes(PassId::Probe, PassSpan::First).is_none());
    assert!(timer.upscale_writes().is_none());
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r1a-empty") });
    timer.end_frame(&mut enc);
    ctx.queue.submit([enc.finish()]);
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    assert_eq!(timer.allocated_bytes(), 0);
}

#[test]
fn renderer_timing_toggle_changes_no_pixel() {
    let Some(ctx) = gpu_context_or_skip("renderer_timing_toggle_changes_no_pixel") else { return };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 1.8, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(p.at(0, 0), 0.5, 0.5, 0.5), ..LevelMeta::default() });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);
    let camera = Camera { cell: p.at(0, 0), pos: [0.5, 0.5, EYE], yaw: 0.5, pitch: -0.1, ..Camera::default() };

    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (160, 90),
        ..RenderConfig::default()
    };
    let mut r_off = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    let mut r_on = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r_off.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r_on.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r_on.set_gpu_timing(true);

    let expected_supported = ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    assert_eq!(r_off.gpu_timing_supported(), expected_supported);
    assert_eq!(r_on.gpu_timing_supported(), expected_supported);

    let mut bytes_off = Vec::new();
    let mut bytes_on = Vec::new();
    for i in 0..2 {
        let scene = FrameScene { world: Some(&world), camera, reset_history: i == 0, ..FrameScene::default() };
        bytes_off = r_off.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
        bytes_on = r_on.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    }
    assert_eq!(bytes_off, bytes_on);
    assert!(r_off.gpu_pass_ms().is_none());
    assert!(r_on.gpu_pass_ms().is_none());
}

#[test]
fn upscaler_writes_its_two_timestamps() {
    let Some(ctx) = timestamp_context_or_skip("upscaler_writes_its_two_timestamps") else { return };
    let mut upscaler = manifold_upscale::Upscaler::new(&ctx.device, &ctx.queue, ctx.info.vendor, ctx.info.backend);

    let mk = |label, format| {
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 64, height: 36, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };
    let (color_tex, color_view) = mk("r1a-col", wgpu::TextureFormat::Rgba16Float);
    let (depth_tex, depth_view) = mk("r1a-depth", wgpu::TextureFormat::R32Float);
    let (motion_tex, motion_view) = mk("r1a-motion", wgpu::TextureFormat::Rg16Float);

    let qs = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("r1a-upscale-qs"),
        ty: wgpu::QueryType::Timestamp,
        count: 4,
    });
    let resolve_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r1a-upscale-resolve"),
        size: 256,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r1a-upscale-read"),
        size: 256,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    for mode in [UpscaleMode::TsrRcas, UpscaleMode::Bilinear] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        upscaler.set_timestamp_writes(Some(UpscaleTimestamps { query_set: qs.clone(), first_index: 2 }));
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r1a-up") });
        let _ = upscaler.upscale_view(
            &ctx.device,
            &ctx.queue,
            &mut enc,
            0,
            mode,
            QualityPreset::Quality,
            0.45,
            (64, 36),
            (128, 72),
            [0.0, 0.0],
            true,
            &color_tex,
            &color_view,
            &depth_tex,
            &depth_view,
            &motion_tex,
            &motion_view,
        );
        enc.resolve_query_set(&qs, 2..4, &resolve_buf, 0);
        enc.copy_buffer_to_buffer(&resolve_buf, 0, &read_buf, 0, 16);
        ctx.queue.submit([enc.finish()]);

        let slice = read_buf.slice(..16);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let begin = u64::from_le_bytes(view[0..8].try_into().unwrap());
        let end = u64::from_le_bytes(view[8..16].try_into().unwrap());
        drop(view);
        read_buf.unmap();

        assert!(pollster::block_on(scope.pop()).is_none(), "validation error in {mode:?}");
        assert!(end >= begin && !(begin == 0 && end == 0), "{mode:?}: begin={begin} end={end}");
    }

    // Third call without setter: no validation error.
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r1a-up-none") });
    let _ = upscaler.upscale_view(
        &ctx.device,
        &ctx.queue,
        &mut enc,
        0,
        UpscaleMode::TsrRcas,
        QualityPreset::Quality,
        0.45,
        (64, 36),
        (128, 72),
        [0.0, 0.0],
        false,
        &color_tex,
        &color_view,
        &depth_tex,
        &depth_view,
        &motion_tex,
        &motion_view,
    );
    ctx.queue.submit([enc.finish()]);
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    assert!(pollster::block_on(scope.pop()).is_none(), "validation error without timestamp setter");
}
