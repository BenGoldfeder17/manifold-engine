//! Unit and GPU tests for R54a: physical-mode reconstructor settings (strict 5-tap RCAS clamp,
//! default 0.15 physical sharpness, TSR 0.95 blend on denoised signal, and `aux.a` -> `resolved.a`
//! reactive mask for emissive, glass, and flickering pixels).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_light_targets, read_resolved_linear,
    renderer_for,
};
use manifold_render::{
    AUX_FLAG_REACTIVE, DebugView, Denoise, FrameScene, GpuContext, PHYSICAL_RCAS_SHARPNESS, PHYSICAL_TSR_BLEND_BASE,
    QualityPreset, RayQuality, RenderConfig, STYLISED_RCAS_SHARPNESS, STYLISED_TSR_BLEND_BASE, ShadingModel,
    UpscaleMode, light_shader_source_for, pack_aux_alpha, pack_aux_alpha_flags, probe_shader_source,
    resolve_shader_source_for, unpack_aux_alpha, unpack_aux_alpha_flags,
};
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

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let man = (h & 0x3FF) as f32;
    sign * match exp {
        0 => man * 2.0_f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + man / 1024.0) * 2.0_f32.powi(exp - 15),
    }
}

fn roundtrip_f16(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
}

fn make_rgba16f_tex(
    ctx: &GpuContext,
    w: u32,
    h: u32,
    mut pixel: impl FnMut(u32, u32) -> [f32; 4],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r54a-color"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut data = Vec::with_capacity((w * h * 8) as usize);
    for y in 0..h {
        for x in 0..w {
            let p = pixel(x, y);
            for ch in p {
                data.extend_from_slice(&f32_to_f16(ch).to_le_bytes());
            }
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
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn make_depth_motion(
    ctx: &GpuContext,
    w: u32,
    h: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Texture, wgpu::TextureView) {
    let depth = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r54a-depth"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let depth_data: Vec<u8> = vec![0.5_f32; (w * h) as usize].into_iter().flat_map(f32::to_le_bytes).collect();
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &depth,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &depth_data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

    let motion = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r54a-motion"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let motion_data = vec![0u8; (w * h * 4) as usize];
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &motion,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &motion_data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let motion_view = motion.create_view(&wgpu::TextureViewDescriptor::default());
    (depth, depth_view, motion, motion_view)
}

fn read_view_rgba32f(ctx: &GpuContext, src_view: &wgpu::TextureView, w: u32, h: u32) -> Vec<[f32; 4]> {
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
        label: Some("r54a-blit"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("r54a-blit-bgl"),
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
        label: Some("r54a-blit-pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("r54a-blit-pipe"),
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
        label: Some("r54a-blit-bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) }],
    });
    let dst = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r54a-blit-dst"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
    let bpp = 16u32;
    let unpadded = w * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r54a-blit-read"),
        size: u64::from(padded) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r54a-blit-enc") });
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("r54a-blit-pass"),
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
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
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
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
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

#[test]
fn aux_alpha_flags_packing_round_trips() {
    assert_eq!(AUX_FLAG_REACTIVE, 16);
    for direct_valid in [false, true] {
        for class in 0..=7u32 {
            assert_eq!(pack_aux_alpha(direct_valid, class), pack_aux_alpha_flags(direct_valid, class, 0));
            for flags in [0u32, AUX_FLAG_REACTIVE, AUX_FLAG_REACTIVE | 32, 0x7F0] {
                let packed = pack_aux_alpha_flags(direct_valid, class, flags);
                assert!(packed.is_finite() && packed == packed.trunc() && (0.0..=2047.0).contains(&packed));
                assert_eq!(unpack_aux_alpha(packed), (direct_valid, class));
                assert_eq!(unpack_aux_alpha_flags(packed), flags);
            }
        }
    }
    // Low bits (0..3) and bits >= 11 in `extra_flags` must be masked off cleanly.
    let masked = pack_aux_alpha_flags(false, 2, 0xFFFF_FFFF);
    assert_eq!(unpack_aux_alpha(masked), (false, 2));
    assert_eq!(unpack_aux_alpha_flags(masked), 0x7F0);
    assert_eq!(unpack_aux_alpha_flags(f32::NAN), 0);
    assert_eq!(unpack_aux_alpha_flags(-4.0), 0);
}

#[test]
fn wgsl_r54a_contracts_validate() {
    for (name, src) in [
        ("light:physical", light_shader_source_for(ShadingModel::Physical)),
        ("resolve:physical", resolve_shader_source_for(ShadingModel::Physical)),
        ("probe", probe_shader_source()),
    ] {
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("parse {name}:\n{e}"));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("validate {name}:\n{e:?}"));
    }

    let light_mod = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse");
    let bool_s = naga::TypeInner::Scalar(naga::Scalar::BOOL);
    let u32_s = naga::TypeInner::Scalar(naga::Scalar::U32);
    let f32_s = naga::TypeInner::Scalar(naga::Scalar::F32);

    let paf = light_mod
        .functions
        .iter()
        .find_map(|(_, f)| (f.name.as_deref() == Some("pack_aux_alpha_flags")).then_some(f))
        .expect("pack_aux_alpha_flags missing in light_phys.wgsl");
    assert_eq!(paf.arguments.len(), 3);
    assert_eq!(light_mod.types[paf.arguments[0].ty].inner, bool_s);
    assert_eq!(light_mod.types[paf.arguments[1].ty].inner, u32_s);
    assert_eq!(light_mod.types[paf.arguments[2].ty].inner, u32_s);
    assert_eq!(light_mod.types[paf.result.as_ref().unwrap().ty].inner, f32_s);
}

#[test]
fn effective_rcas_sharpness_defaults_and_overrides() {
    let def = RenderConfig::default();
    assert!((def.rcas_sharpness - STYLISED_RCAS_SHARPNESS).abs() < 1.0e-6);
    assert!((def.effective_rcas_sharpness(ShadingModel::Stylised) - 0.45).abs() < 1.0e-6);
    assert!((def.effective_rcas_sharpness(ShadingModel::Physical) - PHYSICAL_RCAS_SHARPNESS).abs() < 1.0e-6);
    assert!((PHYSICAL_RCAS_SHARPNESS - 0.15).abs() < 1.0e-6);
    assert!((STYLISED_TSR_BLEND_BASE - 0.90).abs() < 1.0e-6);
    assert!((PHYSICAL_TSR_BLEND_BASE - 0.95).abs() < 1.0e-6);

    for explicit in [0.0_f32, 0.15, 0.30, 0.85] {
        let cfg = RenderConfig { rcas_sharpness: explicit, ..RenderConfig::default() };
        assert!((cfg.effective_rcas_sharpness(ShadingModel::Stylised) - explicit).abs() < 1.0e-6);
        assert!((cfg.effective_rcas_sharpness(ShadingModel::Physical) - explicit).abs() < 1.0e-6);
    }
}

#[test]
fn physical_rcas_eliminates_sky_silhouette_overshoot() {
    let Some(ctx) = gpu_context_or_skip("physical_rcas_eliminates_sky_silhouette_overshoot") else { return };
    let sky_v = roundtrip_f16(12.0);
    let wall_v = roundtrip_f16(0.05);
    let (color, color_v) = make_rgba16f_tex(&ctx, SIZE, SIZE, |_x, y| {
        let v = if y < SIZE / 2 { sky_v } else { wall_v };
        [v, v, v, 0.0]
    });
    let (depth, depth_v, motion, motion_v) = make_depth_motion(&ctx, SIZE, SIZE);

    let run_one = |physical: bool, sharpness: f32| -> Vec<[f32; 4]> {
        let mut up = Upscaler::new(&ctx.device, &ctx.queue, ctx.info.vendor, ctx.info.backend);
        up.set_physical_reconstructor(physical);
        assert_eq!(up.physical_reconstructor(), physical);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r54a-rcas") });
        let out_v = up
            .upscale_view(
                &ctx.device,
                &ctx.queue,
                &mut enc,
                0,
                UpscaleMode::TsrRcas,
                QualityPreset::NativeAA,
                sharpness,
                (SIZE, SIZE),
                (SIZE, SIZE),
                [0.0, 0.0],
                true,
                &color,
                &color_v,
                &depth,
                &depth_v,
                &motion,
                &motion_v,
            )
            .clone();
        ctx.queue.submit(Some(enc.finish()));
        read_view_rgba32f(&ctx, &out_v, SIZE, SIZE)
    };

    // Physical mode: strictly clamped to 5-tap [cmin, cmax] -> 0% overshoot at any sharpness.
    for sharp in [PHYSICAL_RCAS_SHARPNESS, STYLISED_RCAS_SHARPNESS, 1.0] {
        let out = run_one(true, sharp);
        let mut max_overshoot = 0.0_f32;
        let mut max_undershoot = 0.0_f32;
        for (i, px) in out.iter().enumerate() {
            for &c in &px[..3] {
                assert!(c.is_finite(), "sharp={sharp} px {i} non-finite");
                max_overshoot = max_overshoot.max((c - sky_v) / sky_v);
                max_undershoot = max_undershoot.max((wall_v - c) / wall_v);
            }
        }
        assert!(
            max_overshoot <= 1.0e-3,
            "physical RCAS (sharp={sharp}) overshot sky silhouette by {:.4}%",
            max_overshoot * 100.0
        );
        assert!(
            max_undershoot <= 1.0e-3,
            "physical RCAS (sharp={sharp}) undershot wall silhouette by {:.4}%",
            max_undershoot * 100.0
        );
    }

    // Stylised mode keeps its legacy path unchanged (produces ringing overshoot at sharp=0.45).
    let styl = run_one(false, STYLISED_RCAS_SHARPNESS);
    let edge_sky = styl[(15 * SIZE + 16) as usize][0];
    let styl_overshoot = (edge_sky - sky_v) / sky_v;
    assert!(
        styl_overshoot > 0.01,
        "stylised RCAS should preserve legacy overshoot on sharp edge, got {:.4}%",
        styl_overshoot * 100.0
    );

    // Physical RCAS still sharpens genuine interior contrast strictly inside [cmin, cmax].
    let (grad_c, grad_v) = make_rgba16f_tex(&ctx, SIZE, SIZE, |x, y| {
        let v = if x == 15 && y == 16 {
            0.60
        } else if x > 15 && y == 16 {
            0.85
        } else {
            0.30
        };
        [v, v, v, 0.0]
    });
    let mut up_p = Upscaler::new(&ctx.device, &ctx.queue, ctx.info.vendor, ctx.info.backend);
    up_p.set_physical_reconstructor(true);
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r54a-grad") });
    let out_v = up_p
        .upscale_view(
            &ctx.device,
            &ctx.queue,
            &mut enc,
            0,
            UpscaleMode::TsrRcas,
            QualityPreset::NativeAA,
            PHYSICAL_RCAS_SHARPNESS,
            (SIZE, SIZE),
            (SIZE, SIZE),
            [0.0, 0.0],
            true,
            &grad_c,
            &grad_v,
            &depth,
            &depth_v,
            &motion,
            &motion_v,
        )
        .clone();
    ctx.queue.submit(Some(enc.finish()));
    let grad_out = read_view_rgba32f(&ctx, &out_v, SIZE, SIZE);
    let mid_px = grad_out[(16 * SIZE + 15) as usize][0];
    let e_mid = roundtrip_f16(0.60);
    let cmin = roundtrip_f16(0.30);
    let cmax = roundtrip_f16(0.85);
    assert!(
        mid_px > e_mid + 3.0e-3 && mid_px <= cmax + 1.0e-4 && mid_px >= cmin - 1.0e-4,
        "physical RCAS should sharpen interior contrast inside [{cmin}, {cmax}]: e={e_mid} got={mid_px}"
    );
}

#[test]
fn physical_tsr_raises_static_stability_and_sheds_reactive_history() {
    let Some(ctx) = gpu_context_or_skip("physical_tsr_raises_static_stability_and_sheds_reactive_history") else {
        return;
    };

    // Identical high-contrast 3x3 neighbourhood around every probe pixel `(3*k+1, 3*m+1)`
    // (vertical neighbours 1.0, horizontal neighbours 0.1, diagonals 0.55) so changing the probe
    // pixel from 0.30 to 0.80 stays strictly inside the YCoCg variance box on both halves,
    // isolating temporal history weight and reactive mask attenuation.
    let make_frame = |w: u32, h: u32, probe_val: f32, alpha_mode: u32| -> (wgpu::Texture, wgpu::TextureView) {
        make_rgba16f_tex(&ctx, w, h, |x, y| {
            let v = match (x % 3 == 1, y % 3 == 1) {
                (true, true) => probe_val,
                (true, false) => 1.0,
                (false, true) => 0.1,
                (false, false) => 0.55,
            };
            let a = match alpha_mode {
                0 => {
                    if x < w / 2 {
                        0.0
                    } else {
                        1.0
                    }
                }
                1 => f32::NAN,
                _ => 5.0,
            };
            [v, v, v, a]
        })
    };

    let run_seq = |physical: bool, preset: QualityPreset, rw: u32, rh: u32, alpha_mode: u32| -> Vec<[f32; 4]> {
        let mut up = Upscaler::new(&ctx.device, &ctx.queue, ctx.info.vendor, ctx.info.backend);
        up.set_physical_reconstructor(physical);
        let (c_base, c_base_v) = make_frame(rw, rh, 0.30, alpha_mode);
        let (c_step, c_step_v) = make_frame(rw, rh, 0.80, alpha_mode);
        let (d, d_v, m, m_v) = make_depth_motion(&ctx, rw, rh);

        for frame in 0..30u32 {
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            let _ = up.upscale_view(
                &ctx.device,
                &ctx.queue,
                &mut enc,
                0,
                UpscaleMode::TsrRcas,
                preset,
                0.0,
                (rw, rh),
                (SIZE, SIZE),
                [0.0, 0.0],
                frame == 0,
                &c_base,
                &c_base_v,
                &d,
                &d_v,
                &m,
                &m_v,
            );
            ctx.queue.submit(Some(enc.finish()));
        }

        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let out_v = up
            .upscale_view(
                &ctx.device,
                &ctx.queue,
                &mut enc,
                0,
                UpscaleMode::TsrRcas,
                preset,
                0.0,
                (rw, rh),
                (SIZE, SIZE),
                [0.0, 0.0],
                false,
                &c_step,
                &c_step_v,
                &d,
                &d_v,
                &m,
                &m_v,
            )
            .clone();
        ctx.queue.submit(Some(enc.finish()));
        read_view_rgba32f(&ctx, &out_v, SIZE, SIZE)
    };

    let run_steady = |physical: bool| -> Vec<[f32; 4]> {
        let mut up = Upscaler::new(&ctx.device, &ctx.queue, ctx.info.vendor, ctx.info.backend);
        up.set_physical_reconstructor(physical);
        let (c_base, c_base_v) = make_frame(SIZE, SIZE, 0.30, 0);
        let (d, d_v, m, m_v) = make_depth_motion(&ctx, SIZE, SIZE);
        let mut out_v = None;
        for frame in 0..30u32 {
            let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            let v = up
                .upscale_view(
                    &ctx.device,
                    &ctx.queue,
                    &mut enc,
                    0,
                    UpscaleMode::TsrRcas,
                    QualityPreset::NativeAA,
                    0.0,
                    (SIZE, SIZE),
                    (SIZE, SIZE),
                    [0.0, 0.0],
                    frame == 0,
                    &c_base,
                    &c_base_v,
                    &d,
                    &d_v,
                    &m,
                    &m_v,
                )
                .clone();
            ctx.queue.submit(Some(enc.finish()));
            out_v = Some(v);
        }
        read_view_rgba32f(&ctx, &out_v.unwrap(), SIZE, SIZE)
    };

    let steady_base = run_steady(true);
    let styl = run_seq(false, QualityPreset::NativeAA, SIZE, SIZE, 0);
    let phys = run_seq(true, QualityPreset::NativeAA, SIZE, SIZE, 0);

    // Interior probe pixels cleanly inside the non-reactive left half and reactive right half.
    let idx_left = (13 * SIZE + 7) as usize; // (7, 13): 7 % 3 == 1, 13 % 3 == 1, x < 16
    let idx_right = (13 * SIZE + 25) as usize; // (25, 13): 25 % 3 == 1, 13 % 3 == 1, x >= 16

    // Stylised mode must ignore `color.a` bit-identically.
    assert_eq!(
        styl[idx_left][0].to_bits(),
        styl[idx_right][0].to_bits(),
        "stylised TSR must ignore color.a: left={} right={}",
        styl[idx_left][0],
        styl[idx_right][0]
    );

    // Exact kernel-weighted current-frame target at `probe_val = 0.80` (vs steady `0.30` baseline).
    let base_v = steady_base[idx_left][0];
    let step_styl = styl[idx_left][0] - base_v;
    let step_phys_nonreact = phys[idx_left][0] - base_v;
    let step_phys_react = phys[idx_right][0] - base_v;
    eprintln!(
        "r54a TSR native deltas (base={base_v:.4}): styl={step_styl:.4}, phys_nonreact={step_phys_nonreact:.4}, phys_react={step_phys_react:.4}"
    );

    // Physical non-reactive (blend 0.95 -> hist_cap 19) moves ~half as much as stylised (0.90 -> 9).
    assert!(
        step_phys_nonreact > 0.005 && step_phys_nonreact <= 0.65 * step_styl,
        "physical non-reactive TSR delta ({step_phys_nonreact:.4}) not ~half of stylised ({step_styl:.4})"
    );
    // Physical reactive (a = 1.0 -> blend 0.15) sheds history rapidly in a single frame.
    assert!(
        step_phys_react >= 0.20 && step_phys_react >= 10.0 * step_phys_nonreact,
        "physical reactive TSR delta ({step_phys_react:.4}) did not shed history rapidly vs non-reactive ({step_phys_nonreact:.4})"
    );

    // Verify reactive shedding also works at Performance (2x upscaling, 16x16 -> 32x32).
    let phys_perf = run_seq(true, QualityPreset::Performance, SIZE / 2, SIZE / 2, 0);
    // Render texel (4, 7) -> output (8..10, 14..16); render texel (10, 7) -> output (20..22, 14..16).
    let perf_nonreact_px = phys_perf[(14 * SIZE + 8) as usize][0];
    let perf_react_px = phys_perf[(14 * SIZE + 20) as usize][0];
    eprintln!("r54a TSR performance (2x) probe values: nonreact={perf_nonreact_px:.4}, react={perf_react_px:.4}");
    assert!(
        perf_react_px > perf_nonreact_px + 0.10,
        "2x upscaling reactive pixel ({perf_react_px:.4}) did not respond faster than non-reactive ({perf_nonreact_px:.4})"
    );

    // Verify NaN and >1.0 reactive alpha inputs are sanitized safely in physical mode.
    let phys_nan = run_seq(true, QualityPreset::NativeAA, SIZE, SIZE, 1);
    let phys_big = run_seq(true, QualityPreset::NativeAA, SIZE, SIZE, 2);
    assert!(phys_nan.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
    assert!(phys_big.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
    assert_eq!(
        phys_nan[idx_left][0].to_bits(),
        phys[idx_left][0].to_bits(),
        "NaN reactive alpha must fall back to 0.0 (non-reactive)"
    );
    assert_eq!(
        phys_big[idx_right][0].to_bits(),
        phys[idx_right][0].to_bits(),
        "reactive alpha > 1.0 must clamp to 1.0"
    );
}

#[test]
fn physical_light_and_resolve_mark_emissive_and_flicker_reactive() {
    let Some(ctx) = physical_context_or_skip("physical_light_and_resolve_mark_emissive_and_flicker_reactive") else {
        return;
    };
    const W: u32 = 96;
    const H: u32 = 64;

    // 1. Steady room: Light::On with one emissive NEON_TRIM wall cell and matte BRICK walls.
    let mut b_steady = WorldBuilder::new();
    let r_steady = b_steady.euclidean_room(3, 3, 0.0, 1.8, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b_steady.cell_mut(r_steady.at(1, 1)).light = Light::On;
    b_steady.cell_mut(r_steady.at(2, 2)).wall_mat = mat::NEON_TRIM;
    let w_steady = b_steady.finish(LevelMeta {
        name: "r54a_steady".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells_steady = pack_cells(&w_steady, &bake(&w_steady, &BakeConfig::default()));
    let cam_steady = Camera {
        cell: r_steady.at(0, 0),
        pos: [0.35, 0.35, EYE],
        yaw: std::f32::consts::FRAC_PI_4,
        pitch: -0.05,
        ..Camera::default()
    };

    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &cells_steady);
    let scene_steady = FrameScene {
        world: Some(&w_steady),
        camera: cam_steady,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        post: manual_exposure(8.0),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene_steady);
    let lt = read_light_targets(&ctx, &r);
    let aux = lt.aux.as_ref().expect("physical aux");
    let resolved = read_resolved_linear(&ctx, &r);
    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let mut non_emissive_wall = 0usize;
    let mut emissive_wall = 0usize;
    for i in 0..(W * H) as usize {
        let s = gb.samples[i];
        if s.surf != 4 {
            continue;
        }
        let is_emit = aux[i][0] > 0.0 || aux[i][1] > 0.0 || aux[i][2] > 0.0;
        let flag_set = (unpack_aux_alpha_flags(aux[i][3]) & AUX_FLAG_REACTIVE) != 0;
        if is_emit {
            emissive_wall += 1;
            assert!(flag_set, "emissive wall px {i} missing AUX_FLAG_REACTIVE (aux.a={})", aux[i][3]);
            assert!((resolved[i][3] - 1.0).abs() < 1.0e-3, "emissive wall px {i} resolved.a={} != 1.0", resolved[i][3]);
        } else {
            non_emissive_wall += 1;
            assert!(!flag_set, "steady matte wall px {i} unexpectedly marked reactive (aux.a={})", aux[i][3]);
            assert!(resolved[i][3].abs() < 1.0e-3, "steady matte wall px {i} resolved.a={} != 0.0", resolved[i][3]);
        }
    }
    assert!(non_emissive_wall >= 200, "too few steady non-emissive wall pixels: {non_emissive_wall}");
    assert!(emissive_wall >= 50, "too few emissive NEON_TRIM wall pixels: {emissive_wall}");

    // 2. Flickering room: Light::Flicker marks lit surfaces in that room reactive in both aux.a and resolved.a.
    let mut b_flick = WorldBuilder::new();
    let r_flick = b_flick.euclidean_room(3, 3, 0.0, 1.8, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b_flick.cell_mut(r_flick.at(1, 1)).light = Light::Flicker;
    let w_flick = b_flick.finish(LevelMeta {
        name: "r54a_flicker".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells_flick = pack_cells(&w_flick, &bake(&w_flick, &BakeConfig::default()));
    r.upload_cells(&ctx.device, &ctx.queue, &cells_flick);
    let scene_flick = FrameScene {
        world: Some(&w_flick),
        camera: cam_steady,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        time_secs: 1.25,
        post: manual_exposure(8.0),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene_flick);
    let lt_f = read_light_targets(&ctx, &r);
    let aux_f = lt_f.aux.as_ref().expect("physical aux");
    let resolved_f = read_resolved_linear(&ctx, &r);
    let gb_f = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let mut flick_wall = 0usize;
    for i in 0..(W * H) as usize {
        if gb_f.samples[i].surf != 4 {
            continue;
        }
        flick_wall += 1;
        let flag_set = (unpack_aux_alpha_flags(aux_f[i][3]) & AUX_FLAG_REACTIVE) != 0;
        assert!(flag_set, "flicker-lit wall px {i} missing AUX_FLAG_REACTIVE (aux.a={})", aux_f[i][3]);
        assert!(
            (resolved_f[i][3] - 1.0).abs() < 1.0e-3,
            "flicker-lit wall px {i} resolved.a={} != 1.0",
            resolved_f[i][3]
        );
    }
    assert!(flick_wall >= 200, "too few flicker-lit wall pixels: {flick_wall}");

    // 3. Open-sky courtyard: sky pixels (surf == 12) must remain non-reactive (`aux.a == 0`, `resolved.a == 0`).
    let sky = SkySettings { enabled: true, ..SkySettings::default() };
    let mut b_sky = WorldBuilder::new();
    let yard = b_sky.euclidean_room(4, 4, 0.0, 2.5, mat::COBBLESTONE, mat::BRICK, mat::CEIL_TILE, true, 0);
    let w_sky = b_sky.finish(LevelMeta {
        name: "r54a_sky".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells_sky = pack_cells(&w_sky, &bake(&w_sky, &BakeConfig::default()));
    r.upload_cells(&ctx.device, &ctx.queue, &cells_sky);
    let cam_sky = Camera {
        cell: yard.at(1, 0),
        pos: [0.5, 0.3, EYE],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.30,
        ..Camera::default()
    };
    let scene_sky = FrameScene {
        world: Some(&w_sky),
        camera: cam_sky,
        sky,
        fog_density: 0.0,
        post: manual_exposure(14.0),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene_sky);
    let lt_s = read_light_targets(&ctx, &r);
    let aux_s = lt_s.aux.as_ref().expect("physical aux");
    let resolved_s = read_resolved_linear(&ctx, &r);
    let gb_s = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let mut sky_px = 0usize;
    for i in 0..(W * H) as usize {
        if gb_s.samples[i].surf != 12 {
            continue;
        }
        sky_px += 1;
        assert_eq!(aux_s[i][3], pack_aux_alpha(false, 0), "sky px {i} aux.a={}", aux_s[i][3]);
        assert!(resolved_s[i][3].abs() < 1.0e-3, "sky px {i} resolved.a={} != 0.0", resolved_s[i][3]);
    }
    assert!(sky_px >= 200, "too few sky pixels: {sky_px}");
}

#[test]
fn physical_full_pipeline_performance_sky_silhouette_clean() {
    let Some(ctx) = physical_context_or_skip("physical_full_pipeline_performance_sky_silhouette_clean") else { return };
    const W: u32 = 160;
    const H: u32 = 96;
    let sky = SkySettings { enabled: true, ..SkySettings::default() };
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 2.2, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, true, 0);
    let world = b.finish(LevelMeta {
        name: "r54a_perf_sky".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &bake(&world, &BakeConfig::default()));
    let cam = Camera {
        cell: yard.at(2, 0),
        pos: [0.5, 0.35, EYE],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.18,
        ..Camera::default()
    };

    // Default RenderConfig with Physical + TsrRcas + Performance (automatically picks 0.15 sharpness + strict clamp).
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::Performance,
        output_size: (W, H),
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);

    let mut rgba = Vec::new();
    for frame in 0..6u32 {
        let mut post = manual_exposure(14.0);
        post.bloom_intensity = 0.0;
        post.vignette = 0.0;
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky,
            fog_density: 0.0,
            post,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;
    }

    // Measure any bright ringing overshoot at the top-of-wall / sky-horizon transition along vertical columns.
    // Sky is strictly brighter than the brick wall below; with strict RCAS clamp, the sky pixel right above
    // the silhouette must never exceed its interior sky neighbour by more than 5%.
    let luma = |x: u32, y: u32| -> f32 {
        let i = ((y * W + x) * 4) as usize;
        0.2126 * f32::from(rgba[i]) + 0.7152 * f32::from(rgba[i + 1]) + 0.0722 * f32::from(rgba[i + 2])
    };
    let mut checked_edges = 0usize;
    let mut max_overshoot_frac = 0.0_f32;
    for x in 4..(W - 4) {
        for y in 4..(H - 4) {
            let above = luma(x, y - 1);
            let cur = luma(x, y);
            let below = luma(x, y + 1);
            if cur > below + 40.0 && above > below + 40.0 {
                // `cur` is the sky row immediately above the dark brick silhouette.
                checked_edges += 1;
                let overshoot = (cur - above).max(0.0) / above.max(1.0);
                max_overshoot_frac = max_overshoot_frac.max(overshoot);
            }
        }
    }
    eprintln!(
        "r54a full-pipeline sky silhouette: checked_edges={checked_edges}, max_overshoot={:.3}%",
        max_overshoot_frac * 100.0
    );
    assert!(checked_edges >= 40, "expected >= 40 sky-wall silhouette columns, got {checked_edges}");
    assert!(max_overshoot_frac <= 0.05, "sky silhouette overshoot {:.2}% exceeded 5%", max_overshoot_frac * 100.0);
}
