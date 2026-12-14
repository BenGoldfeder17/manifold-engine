//! Regression guards for the split frame passes (`passes.rs`) and `render_frame_in_rect` (R3b1a).

use manifold_render::fixtures::{FixtureId, fixture, fnv1a64, render_fixture, upload_fixture};
use manifold_render::test_support::{gpu_context_or_skip, renderer_for};
use manifold_render::{DebugView, QualityPreset, RayQuality, RenderConfig, UpscaleMode};

#[test]
fn split_frame_is_reproducible() {
    let Some(ctx) = gpu_context_or_skip("split_frame_is_reproducible") else {
        return;
    };
    let cases = [
        (RayQuality::High, UpscaleMode::Bilinear, 1u32),
        (RayQuality::Ultra, UpscaleMode::Bilinear, 1u32),
        (RayQuality::High, UpscaleMode::TsrRcas, 4u32),
    ];
    for id in [FixtureId::Meshes, FixtureId::CourtyardSun] {
        let f = fixture(id);
        for (quality, upscale_mode, frames) in cases {
            let cfg = RenderConfig {
                quality,
                upscale_mode,
                quality_preset: QualityPreset::Quality,
                output_size: (256, 144),
                debug_view: DebugView::None,
                ..RenderConfig::default()
            };
            let a = render_fixture(&ctx, &f, cfg, frames);
            let b = render_fixture(&ctx, &f, cfg, frames);
            assert_eq!(fnv1a64(&a.rgba), fnv1a64(&b.rgba), "{:?} {quality:?} {upscale_mode:?} rgba mismatch", id);
            assert_eq!(
                fnv1a64(&a.resolved),
                fnv1a64(&b.resolved),
                "{:?} {quality:?} {upscale_mode:?} resolved mismatch",
                id
            );
        }
    }
}

#[test]
fn render_frame_in_rect_still_keeps_other_pixels() {
    let Some(ctx) = gpu_context_or_skip("render_frame_in_rect_still_keeps_other_pixels") else {
        return;
    };
    let (w, h) = (512u32, 144u32);
    let half_w = w / 2;
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (half_w, h),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut renderer = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut renderer, &f);

    let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r3b1a-split-target"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let clear_rgba = [0x33u8, 0x66u8, 0x99u8, 0xFFu8];
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r3b1a-split") });
    {
        let _clear = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("r3b1a-clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(clear_rgba[0]) / 255.0,
                        g: f64::from(clear_rgba[1]) / 255.0,
                        b: f64::from(clear_rgba[2]) / 255.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    let scene = f.scene(true);
    renderer.render_frame_in_rect(&ctx.device, &ctx.queue, &mut enc, &view, [0, 0, half_w, h], &scene);

    let row_bytes = (w * 4).div_ceil(256) * 256;
    let stage = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r3b1a-readback"),
        size: (row_bytes * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row_bytes), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);

    let slice = stage.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll split readback");
    let mapped = slice.get_mapped_range().expect("map split readback");

    let mut left_differs = false;
    for y in 0..h {
        let row = &mapped[(y * row_bytes) as usize..];
        for x in 0..half_w {
            let px = &row[(x * 4) as usize..(x * 4 + 4) as usize];
            if px != clear_rgba {
                left_differs = true;
            }
        }
        for x in half_w..w {
            let px = &row[(x * 4) as usize..(x * 4 + 4) as usize];
            assert_eq!(px, clear_rgba, "right-half pixel ({x}, {y}) was modified");
        }
    }
    assert!(left_differs, "left half was not rendered into");
    drop(mapped);
    stage.unmap();
}
