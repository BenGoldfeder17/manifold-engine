use manifold_render::{GpuContext, QualityPreset, UpscaleMode, test_support};
use manifold_upscale::Upscaler;

const SIZE: u32 = 32;

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    if h_exp <= 0 {
        return sign;
    }
    sign | ((h_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn make_checker_rgba16f(ctx: &GpuContext, scale: f32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r26-tsr-color"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut data = Vec::with_capacity((SIZE * SIZE * 8) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let v = if (x + y) % 2 == 0 { 0.2 * scale } else { 1.0 * scale };
            let h = f32_to_f16(v).to_le_bytes();
            let one = f32_to_f16(1.0).to_le_bytes();
            data.extend_from_slice(&h);
            data.extend_from_slice(&h);
            data.extend_from_slice(&h);
            data.extend_from_slice(&one);
        }
    }
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * 8), rows_per_image: Some(SIZE) },
        wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn make_depth_motion(ctx: &GpuContext) -> (wgpu::Texture, wgpu::TextureView, wgpu::Texture, wgpu::TextureView) {
    let depth = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r26-tsr-depth"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let depth_data: Vec<u8> = vec![0.5_f32; (SIZE * SIZE) as usize].into_iter().flat_map(f32::to_le_bytes).collect();
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &depth,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &depth_data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * 4), rows_per_image: Some(SIZE) },
        wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
    );
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

    let motion = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r26-tsr-motion"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let motion_data = vec![0u8; (SIZE * SIZE * 4) as usize];
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &motion,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &motion_data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * 4), rows_per_image: Some(SIZE) },
        wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
    );
    let motion_view = motion.create_view(&wgpu::TextureViewDescriptor::default());
    (depth, depth_view, motion, motion_view)
}

fn make_exposure_buf(ctx: &GpuContext, w_scale: f32) -> wgpu::Buffer {
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r26-tsr-exp"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let data = [1.0_f32, 0.0, 1.0, w_scale];
    ctx.queue.write_buffer(&buf, 0, bytemuck::bytes_of(&data));
    buf
}

fn blit_to_rgba32f_and_read(ctx: &GpuContext, src_view: &wgpu::TextureView) -> Vec<[f32; 4]> {
    let wgsl = r#"
@group(0) @binding(0) var t_src: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return textureLoad(t_src, vec2<i32>(pos.xy), 0);
}
"#;
    let sm = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("r26-blit"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("r26-blit-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let pl = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("r26-blit-pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("r26-blit-pipe"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &sm,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &sm,
            entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("r26-blit-bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) }],
    });
    let dst = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r26-blit-dst"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
    let bpp = 16u32;
    let unpadded = SIZE * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r26-blit-read"),
        size: u64::from(padded) * u64::from(SIZE),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r26-blit-enc") });
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("r26-blit-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &dst,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(SIZE) },
        },
        wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
    );
    ctx.queue.submit(Some(enc.finish()));
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((SIZE * SIZE) as usize);
    for y in 0..SIZE {
        let row_start = (y * padded) as usize;
        let row = &mapped[row_start..row_start + unpadded as usize];
        for px in row.as_chunks::<16>().0 {
            out.push([
                f32::from_le_bytes(px[0..4].try_into().unwrap()),
                f32::from_le_bytes(px[4..8].try_into().unwrap()),
                f32::from_le_bytes(px[8..12].try_into().unwrap()),
                f32::from_le_bytes(px[12..16].try_into().unwrap()),
            ]);
        }
    }
    drop(mapped);
    buf.unmap();
    out
}

fn run_two_frames(ctx: &GpuContext, scale1: f32, scale2: f32, exp_w2: Option<f32>) -> Vec<[f32; 4]> {
    let mut up = Upscaler::new(&ctx.device, &ctx.queue, ctx.info.vendor, ctx.info.backend);
    let (c1, c1_v) = make_checker_rgba16f(ctx, scale1);
    let (c2, c2_v) = make_checker_rgba16f(ctx, scale2);
    let (d, d_v, m, m_v) = make_depth_motion(ctx);

    let buf1 = make_exposure_buf(ctx, 1.0);
    up.set_exposure_source(Some(&buf1));
    let mut enc1 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r26-tsr-f1") });
    let _ = up.upscale_view(
        &ctx.device,
        &ctx.queue,
        &mut enc1,
        0,
        UpscaleMode::TsrRcas,
        QualityPreset::NativeAA,
        0.0,
        (SIZE, SIZE),
        (SIZE, SIZE),
        [0.0, 0.0],
        true,
        &c1,
        &c1_v,
        &d,
        &d_v,
        &m,
        &m_v,
    );
    ctx.queue.submit(Some(enc1.finish()));

    let buf2 = exp_w2.map(|w| make_exposure_buf(ctx, w));
    up.set_exposure_source(buf2.as_ref());
    let mut enc2 = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r26-tsr-f2") });
    let out_v = up
        .upscale_view(
            &ctx.device,
            &ctx.queue,
            &mut enc2,
            0,
            UpscaleMode::TsrRcas,
            QualityPreset::NativeAA,
            0.0,
            (SIZE, SIZE),
            (SIZE, SIZE),
            [0.0, 0.0],
            false,
            &c2,
            &c2_v,
            &d,
            &d_v,
            &m,
            &m_v,
        )
        .clone();
    ctx.queue.submit(Some(enc2.finish()));
    blit_to_rgba32f_and_read(ctx, &out_v)
}

#[test]
fn tsr_history_is_rescaled_by_the_exposure_ratio() {
    let Some(ctx) = test_support::gpu_context_or_skip("tsr_history_is_rescaled_by_the_exposure_ratio") else {
        return;
    };
    let a = run_two_frames(&ctx, 1.0, 2.0, Some(2.0));
    let b = run_two_frames(&ctx, 2.0, 2.0, Some(1.0));
    let ctrl = run_two_frames(&ctx, 1.0, 2.0, Some(1.0));

    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        for ch in 0..3 {
            let rel = (pa[ch] - pb[ch]).abs() / pb[ch].abs().max(1.0e-6);
            assert!(rel <= 1.0e-3, "px {i} ch {ch}: A={} B={} rel={rel}", pa[ch], pb[ch]);
        }
    }
    let max_ctrl_rel = ctrl
        .iter()
        .zip(b.iter())
        .map(|(pc, pb)| (pc[0] - pb[0]).abs() / pb[0].abs().max(1.0e-6))
        .fold(0.0_f32, f32::max);
    assert!(max_ctrl_rel >= 0.05, "control max rel diff {max_ctrl_rel:.4} < 0.05");
}

#[test]
fn default_source_is_a_scale_of_one() {
    let Some(ctx) = test_support::gpu_context_or_skip("default_source_is_a_scale_of_one") else {
        return;
    };
    let a = run_two_frames(&ctx, 1.0, 2.0, None);
    let b = run_two_frames(&ctx, 1.0, 2.0, Some(1.0));
    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        for ch in 0..3 {
            assert_eq!(pa[ch].to_bits(), pb[ch].to_bits(), "px {i} ch {ch}: None={} w1={}", pa[ch], pb[ch]);
        }
    }
}

#[test]
fn bad_scales_are_ignored() {
    let Some(ctx) = test_support::gpu_context_or_skip("bad_scales_are_ignored") else {
        return;
    };
    let expected = run_two_frames(&ctx, 1.0, 2.0, Some(1.0));
    for bad in [f32::NAN, 0.0, -1.0] {
        let got = run_two_frames(&ctx, 1.0, 2.0, Some(bad));
        for (i, (pg, pe)) in got.iter().zip(expected.iter()).enumerate() {
            for ch in 0..3 {
                assert_eq!(
                    pg[ch].to_bits(),
                    pe[ch].to_bits(),
                    "bad scale {bad:?} px {i} ch {ch}: got={} expected={}",
                    pg[ch],
                    pe[ch]
                );
            }
        }
    }
}
