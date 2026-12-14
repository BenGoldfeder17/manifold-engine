//! Structural GPU pass-timing tests (R1b).

use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{gpu_context_or_skip, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{GpuContext, PassId, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

fn timestamp_context_or_skip(name: &str) -> Option<GpuContext> {
    let ctx = gpu_context_or_skip(name)?;
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping {name}: adapter does not expose TIMESTAMP_QUERY");
        return None;
    }
    Some(ctx)
}

fn physical_timestamp_context_or_skip(name: &str) -> Option<GpuContext> {
    let ctx = physical_context_or_skip(name)?;
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping {name}: adapter does not expose TIMESTAMP_QUERY");
        return None;
    }
    Some(ctx)
}

#[test]
fn every_stylised_pass_reports_a_time() {
    let Some(ctx) = timestamp_context_or_skip("every_stylised_pass_reports_a_time") else { return };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig { output_size: (256, 144), upscale_mode: UpscaleMode::TsrRcas, ..RenderConfig::default() };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    r.set_gpu_timing(true);

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _ = render_frames(&ctx, &mut r, 6, |reset| f.scene(reset));
    assert!(pollster::block_on(scope.pop()).is_none(), "validation error in timed stylised frames");

    let pt = r.gpu_pass_ms().expect("expected pass timings after 6 frames");
    let got: Vec<PassId> = pt.passes.iter().map(|(id, _)| *id).collect();
    let expected = [
        PassId::Gbuffer,
        PassId::Light,
        PassId::Resolve,
        PassId::Upscale,
        PassId::Bloom,
        PassId::Post,
    ];
    for id in [PassId::Probe, PassId::Denoise, PassId::Exposure] {
        assert!(!got.contains(&id), "stylised frame must not report {id:?}: {got:?}");
    }
    assert!(got.windows(2).all(|w| w[0] < w[1]), "pass ids out of order: {got:?}");
    if matches!(ctx.info.backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12) {
        assert_eq!(got, expected);
    } else {
        for id in &got {
            assert!(expected.contains(id), "unexpected pass id {id:?}");
        }
    }
    let mut sum = 0.0;
    for &(id, ms) in &pt.passes {
        assert!(ms.is_finite() && (0.0..1000.0).contains(&ms), "{id:?}: {ms} ms");
        sum += ms;
    }
    assert!(((pt.traced_ms + pt.output_ms) - sum).abs() < 1e-9);
}

#[test]
fn physical_frames_time_the_hooks() {
    let Some(ctx) = physical_timestamp_context_or_skip("physical_frames_time_the_hooks") else { return };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        output_size: (256, 144),
        upscale_mode: UpscaleMode::TsrRcas,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    r.set_gpu_timing(true);

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _ = render_frames(&ctx, &mut r, 6, |reset| f.scene(reset));
    assert!(pollster::block_on(scope.pop()).is_none(), "validation error in timed physical frames");

    let pt = r.gpu_pass_ms().expect("expected physical pass timings after 6 frames");
    let got: Vec<PassId> = pt.passes.iter().map(|(id, _)| *id).collect();
    assert!(got.windows(2).all(|w| w[0] < w[1]), "pass ids out of order: {got:?}");
    if matches!(ctx.info.backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12) {
        assert_eq!(got, PassId::ALL);
    }
    let mut sum = 0.0;
    for &(id, ms) in &pt.passes {
        assert!(ms.is_finite() && (0.0..1000.0).contains(&ms), "{id:?}: {ms} ms");
        sum += ms;
    }
    assert!(((pt.traced_ms + pt.output_ms) - sum).abs() < 1e-9);
}

#[test]
fn timing_changes_no_pixel() {
    let Some(ctx) = gpu_context_or_skip("timing_changes_no_pixel") else { return };
    let has_phys = manifold_render::physical_mode_support(&ctx.adapter).is_ok();
    let models: Vec<ShadingModel> =
        if has_phys { vec![ShadingModel::Stylised, ShadingModel::Physical] } else { vec![ShadingModel::Stylised] };

    for fid in [FixtureId::Meshes, FixtureId::Portals] {
        let f = fixture(fid);
        for shading in &models {
            let cfg = RenderConfig {
                quality: RayQuality::High,
                upscale_mode: UpscaleMode::TsrRcas,
                output_size: (256, 144),
                shading: *shading,
                ..RenderConfig::default()
            };
            let mut r_off = renderer_for(&ctx, cfg);
            let mut r_on = renderer_for(&ctx, cfg);
            upload_fixture(&ctx, &mut r_off, &f);
            upload_fixture(&ctx, &mut r_on, &f);
            r_on.set_gpu_timing(true);

            let out_off = render_fixture_with(&ctx, &mut r_off, &f, 4);
            let out_on = render_fixture_with(&ctx, &mut r_on, &f, 4);
            assert_eq!(out_off.rgba, out_on.rgba, "{fid:?} {shading:?}: RGBA8 differed with timing on");
            assert_eq!(out_off.resolved, out_on.resolved, "{fid:?} {shading:?}: resolved HDR differed with timing on");
        }
    }
}

#[test]
fn split_screen_views_time_independently() {
    let Some(ctx) = timestamp_context_or_skip("split_screen_views_time_independently") else { return };
    let f_left = fixture(FixtureId::RoomLights);
    let f_right = fixture(FixtureId::Dynamic);
    let cfg = RenderConfig { output_size: (256, 144), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() };
    let mut r_left = renderer_for(&ctx, cfg);
    let mut r_right = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r_left, &f_left);
    upload_fixture(&ctx, &mut r_right, &f_right);
    r_left.set_gpu_timing(true);
    r_right.set_gpu_timing(true);

    let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r1b-split-target"),
        size: wgpu::Extent3d { width: 512, height: 144, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    for i in 0..6 {
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r1b-split") });
        let s_left = f_left.scene(i == 0);
        let s_right = f_right.scene(i == 0);
        r_left.render_frame_in_rect(&ctx.device, &ctx.queue, &mut enc, &view, [0, 0, 256, 144], &s_left);
        r_right.render_frame_in_rect(&ctx.device, &ctx.queue, &mut enc, &view, [256, 0, 256, 144], &s_right);
        ctx.queue.submit([enc.finish()]);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }
    assert!(pollster::block_on(scope.pop()).is_none(), "validation error in split-screen timed frames");
    assert!(r_left.gpu_pass_ms().is_some(), "left split view produced no timings");
    assert!(r_right.gpu_pass_ms().is_some(), "right split view produced no timings");
}
