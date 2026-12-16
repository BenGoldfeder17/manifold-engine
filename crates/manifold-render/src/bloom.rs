//! Bloom pass module: legacy quarter-res thresholded bloom and physical six-level half-resolution
//! energy-conserving bloom chain.

use crate::passes::PassCtx;
use crate::{DebugView, ShadingModel, clear_att};
use bytemuck::{Pod, Zeroable};
use manifold_core::view::{BloomMode, PHYSICAL_BLOOM_LEVELS, PostEffectsState};
use std::num::NonZeroU64;
use std::time::Instant;

pub(crate) struct PostInputs<'a> {
    pub layout: &'a wgpu::BindGroupLayout,
    pub uniforms: &'a wgpu::Buffer,
    pub hdr: &'a wgpu::TextureView,
    pub hud: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub env: &'a wgpu::Buffer,
    pub target: &'a wgpu::TextureView,
}

/// Physical bloom shader source (`bloom_phys.wgsl`).
pub(crate) fn bloom_phys_shader_source() -> String {
    String::from(include_str!("bloom_phys.wgsl"))
}

/// `(size of level 0, number of levels)` for an output size:
/// `level 0 = (max(w / 2, 1), max(h / 2, 1))`,
/// `levels = min(PHYSICAL_BLOOM_LEVELS, 1 + floor(log2(max(w0, h0))))`.
pub(crate) fn bloom_chain_layout(output: (u32, u32)) -> ((u32, u32), u32) {
    let w0 = (output.0 / 2).max(1);
    let h0 = (output.1 / 2).max(1);
    let levels = (1 + w0.max(h0).ilog2()).min(PHYSICAL_BLOOM_LEVELS);
    ((w0, h0), levels)
}

fn mip_size(base: (u32, u32), level: u32) -> (u32, u32) {
    ((base.0 >> level).max(1), (base.1 >> level).max(1))
}

pub(crate) fn physical_bloom_active(
    post: &PostEffectsState,
    physical: bool,
    debug_view: DebugView,
    prepared: bool,
) -> bool {
    post.bloom_mode == BloomMode::Physical
        && physical
        && prepared
        && debug_view == DebugView::None
        && post.bloom_intensity.is_finite()
        && post.bloom_intensity > 0.0
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BloomPassUniforms {
    /// xy = 1 / source size in texels, zw = 0
    src_texel: [f32; 4],
    /// x = weight of upsampled source (up passes; 0 for down passes), yzw = 0
    params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<BloomPassUniforms>() == 32);

struct PhysicalBloomChain {
    output_size: (u32, u32),
    levels: u32,
    stride: u64,
    texture: wgpu::Texture,
    mip_views: Vec<wgpu::TextureView>,
    pass_uniforms: wgpu::Buffer,
}

impl PhysicalBloomChain {
    fn new(device: &wgpu::Device, output_size: (u32, u32)) -> Self {
        let ((w0, h0), levels) = bloom_chain_layout(output_size);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-bloom-phys-chain"),
            size: wgpu::Extent3d { width: w0, height: h0, depth_or_array_layers: 1 },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mip_views: Vec<wgpu::TextureView> = (0..levels)
            .map(|mip| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("manifold-bloom-phys-mip"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        let stride = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(256));
        let pass_count = (2 * levels - 1) as usize;
        let buf_size = stride * pass_count as u64;
        let pass_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-bloom-phys-pass-uniforms"),
            size: buf_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut data = vec![0u8; buf_size as usize];
            let mut write_slot = |slot: usize, u: BloomPassUniforms| {
                let off = slot * stride as usize;
                data[off..off + std::mem::size_of::<BloomPassUniforms>()].copy_from_slice(bytemuck::bytes_of(&u));
            };

            let out_w = output_size.0.max(1) as f32;
            let out_h = output_size.1.max(1) as f32;
            write_slot(0, BloomPassUniforms { src_texel: [1.0 / out_w, 1.0 / out_h, 0.0, 0.0], params: [0.0; 4] });
            for i in 1..levels {
                let (sw, sh) = mip_size((w0, h0), i - 1);
                write_slot(
                    i as usize,
                    BloomPassUniforms { src_texel: [1.0 / sw as f32, 1.0 / sh as f32, 0.0, 0.0], params: [0.0; 4] },
                );
            }
            for step in 0..(levels - 1) {
                let i = levels - 2 - step;
                let (sw, sh) = mip_size((w0, h0), i + 1);
                let up_w = (levels - 1 - i) as f32 / (levels - i) as f32;
                write_slot(
                    (levels + step) as usize,
                    BloomPassUniforms {
                        src_texel: [1.0 / sw as f32, 1.0 / sh as f32, 0.0, 0.0],
                        params: [up_w, 0.0, 0.0, 0.0],
                    },
                );
            }
            let mut mapped = pass_uniforms.slice(..).get_mapped_range_mut().unwrap();
            mapped.copy_from_slice(&data);
        }
        pass_uniforms.unmap();

        Self { output_size, levels, stride, texture, mip_views, pass_uniforms }
    }
}

struct PhysicalBloomPipelines {
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    down_first: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
}

pub(crate) struct Bloom {
    pipe: wgpu::RenderPipeline,
    phys_pipes: Option<PhysicalBloomPipelines>,
    chain: Option<PhysicalBloomChain>,
    ran_physical: bool,
    warned_stylised: bool,
}

impl Bloom {
    pub(crate) fn new_legacy(pipe: wgpu::RenderPipeline) -> Self {
        Self { pipe, phys_pipes: None, chain: None, ran_physical: false, warned_stylised: false }
    }

    /// The one decision used by both the post-uniform statement and the bloom hook.
    pub(crate) fn will_run_physical(&self, post: &PostEffectsState, physical: bool, debug_view: DebugView) -> bool {
        physical_bloom_active(post, physical, debug_view, self.phys_pipes.is_some())
    }

    pub(crate) fn encode(&mut self, ctx: &mut PassCtx<'_>, inputs: &PostInputs<'_>) {
        let physical = ctx.shading == ShadingModel::Physical;
        let debug_view = ctx.config.debug_view;
        let post = ctx.env.post_tracker.post();
        if let Some(p) = post {
            if p.bloom_mode == BloomMode::Physical && !physical && !self.warned_stylised {
                self.warned_stylised = true;
                eprintln!(
                    "manifold-render: warning: BloomMode::Physical needs physical shading; using Legacy (warned once)"
                );
            }
            if self.will_run_physical(p, physical, debug_view)
                && self.encode_physical(ctx.device, ctx.encoder, inputs.hdr, ctx.output_size)
            {
                self.ran_physical = true;
                return;
            }
        }
        self.ran_physical = false;
        let bloom_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-bloom-bg"),
            layout: inputs.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: inputs.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(inputs.hdr) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(inputs.hdr) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(inputs.hud) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(inputs.sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: inputs.env.as_entire_binding() },
            ],
        });
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("manifold-pass-bloom"),
            color_attachments: &[Some(clear_att(inputs.target))],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &bloom_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn encode_physical(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        output_size: (u32, u32),
    ) -> bool {
        let Some(pipes) = self.phys_pipes.as_ref() else {
            return false;
        };
        let norm_out = (output_size.0.max(1), output_size.1.max(1));
        if self.chain.as_ref().is_none_or(|c| c.output_size != norm_out) {
            self.chain = Some(PhysicalBloomChain::new(device, norm_out));
        }
        let chain = self.chain.as_ref().unwrap();
        let levels = chain.levels;
        let stride = chain.stride;
        let u_size = NonZeroU64::new(std::mem::size_of::<BloomPassUniforms>() as u64);

        let mk_bg = |slot: u32, src_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("manifold-bloom-phys-bg"),
                layout: &pipes.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &chain.pass_uniforms,
                            offset: u64::from(slot) * stride,
                            size: u_size,
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&pipes.sampler) },
                ],
            })
        };

        // Down 0 (Karis average): source -> mip 0.
        {
            let bg = mk_bg(0, source);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-bloom-down-0"),
                color_attachments: &[Some(clear_att(&chain.mip_views[0]))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.down_first);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Down 1..L-1: mip i-1 -> mip i.
        for i in 1..levels {
            let bg = mk_bg(i, &chain.mip_views[(i - 1) as usize]);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-bloom-down"),
                color_attachments: &[Some(clear_att(&chain.mip_views[i as usize]))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.down);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Up L-2 down to 0: tent(mip i+1) * (L-1-i)/(L-i) + mip i * 1/(L-i).
        for step in 0..(levels - 1) {
            let i = levels - 2 - step;
            let bg = mk_bg(levels + step, &chain.mip_views[(i + 1) as usize]);
            let c = 1.0 / f64::from(levels - i);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-bloom-up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &chain.mip_views[i as usize],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.up);
            pass.set_blend_constant(wgpu::Color { r: c, g: c, b: c, a: 1.0 });
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        true
    }

    /// View `fs_post_present` binds at post binding 2 this frame.
    pub(crate) fn present_view<'a>(&'a self, legacy: &'a wgpu::TextureView) -> &'a wgpu::TextureView {
        if self.ran_physical
            && let Some(chain) = &self.chain
        {
            &chain.mip_views[0]
        } else {
            legacy
        }
    }

    pub(crate) fn create_pipelines(&mut self, device: &wgpu::Device) -> (f64, f64) {
        let t_naga = Instant::now();
        let src = bloom_phys_shader_source();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-bloom-phys"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let naga_ms = t_naga.elapsed().as_secs_f64() * 1000.0;

        let t_pipe = Instant::now();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-bloom-phys-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<BloomPassUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-bloom-phys-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("manifold-bloom-phys-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let mk_pipe = |label, entry, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_bloom"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let down_first = mk_pipe("manifold-bloom-phys-down-first", "fs_bloom_down_first", None);
        let down = mk_pipe("manifold-bloom-phys-down", "fs_bloom_down", None);
        let up_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::Constant,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let up = mk_pipe("manifold-bloom-phys-up", "fs_bloom_up", Some(up_blend));
        let pipe_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;

        self.phys_pipes = Some(PhysicalBloomPipelines { bgl, sampler, down_first, down, up });
        (naga_ms, pipe_ms)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        let Some(chain) = &self.chain else {
            return Vec::new();
        };
        vec![
            ("manifold-bloom-phys-chain", crate::memory::texture_bytes(&chain.texture)),
            ("manifold-bloom-phys-pass-uniforms", chain.pass_uniforms.size()),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{self, FixtureId};
    use crate::{RayQuality, RenderConfig, UpscaleMode, readback, test_support};

    fn make_bloom(device: &wgpu::Device) -> Bloom {
        // Minimal placeholder legacy pipeline for unit tests driving `encode_physical`.
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("r27-unit-dummy"),
            source: wgpu::ShaderSource::Wgsl(
                "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
                 @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }"
                    .into(),
            ),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("r27-unit-dummy-pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("r27-unit-dummy-pipe"),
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
                    format: wgpu::TextureFormat::Rgba16Float,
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
        let mut b = Bloom::new_legacy(pipe);
        b.create_pipelines(device);
        b
    }

    fn make_source_rgba16f(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        pixels: &[[f32; 3]],
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("r27-unit-src"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let f32_to_f16 = |v: f32| -> u16 {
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
                if h_exp < -10 {
                    return sign;
                }
                let mant = (frac | 0x0080_0000) >> (1 - h_exp + 13);
                return sign | (mant as u16);
            }
            sign | ((h_exp as u16) << 10) | ((frac >> 13) as u16)
        };
        let mut data = Vec::with_capacity((w * h * 8) as usize);
        let one = f32_to_f16(1.0).to_le_bytes();
        for &[r, g, b] in pixels {
            data.extend_from_slice(&f32_to_f16(r).to_le_bytes());
            data.extend_from_slice(&f32_to_f16(g).to_le_bytes());
            data.extend_from_slice(&f32_to_f16(b).to_le_bytes());
            data.extend_from_slice(&one);
        }
        queue.write_texture(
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

    fn read_chain_level0(device: &wgpu::Device, queue: &wgpu::Queue, bloom: &Bloom) -> (u32, u32, Vec<[f32; 4]>) {
        let chain = bloom.chain.as_ref().expect("physical bloom chain allocated");
        let ((w0, h0), _) = bloom_chain_layout(chain.output_size);
        let raw = readback::read_texture(device, queue, &chain.texture, w0, h0, 8);
        let f16 = |b: &[u8], o: usize| readback::f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
        let px: Vec<[f32; 4]> =
            raw.as_chunks::<8>().0.iter().map(|p| [f16(p, 0), f16(p, 2), f16(p, 4), f16(p, 6)]).collect();
        (w0, h0, px)
    }

    #[test]
    fn bloom_phys_shader_validates_with_naga() {
        let src = bloom_phys_shader_source();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("WGSL parse error:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error:\n{e:?}"));

        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) =
            module.types.iter().find(|(_, t)| t.name.as_deref() == Some("BloomPass")).expect("BloomPass in WGSL");
        assert_eq!(layouter[handle].size as usize, std::mem::size_of::<BloomPassUniforms>());
    }

    #[test]
    fn chain_layout() {
        assert_eq!(bloom_chain_layout((2560, 1440)), ((1280, 720), 6));
        assert_eq!(bloom_chain_layout((256, 144)), ((128, 72), 6));
        assert_eq!(bloom_chain_layout((7, 1)), ((3, 1), 2));
        assert_eq!(bloom_chain_layout((3, 2)), ((1, 1), 1));
        assert_eq!(bloom_chain_layout((1, 1)), ((1, 1), 1));
        assert_eq!(bloom_chain_layout((0, 0)), ((1, 1), 1));
    }

    #[test]
    fn active_rule() {
        let on = PostEffectsState { bloom_mode: BloomMode::Physical, bloom_intensity: 0.04, ..Default::default() };
        assert!(physical_bloom_active(&on, true, DebugView::None, true));
        assert!(!physical_bloom_active(
            &PostEffectsState { bloom_mode: BloomMode::Legacy, bloom_intensity: 0.04, ..Default::default() },
            true,
            DebugView::None,
            true
        ));
        assert!(!physical_bloom_active(&on, false, DebugView::None, true));
        assert!(!physical_bloom_active(&on, true, DebugView::None, false));
        assert!(!physical_bloom_active(&on, true, DebugView::Albedo, true));
        assert!(!physical_bloom_active(
            &PostEffectsState { bloom_mode: BloomMode::Physical, bloom_intensity: 0.0, ..Default::default() },
            true,
            DebugView::None,
            true
        ));
        assert!(!physical_bloom_active(
            &PostEffectsState { bloom_mode: BloomMode::Physical, bloom_intensity: f32::NAN, ..Default::default() },
            true,
            DebugView::None,
            true
        ));
        assert!(!physical_bloom_active(
            &PostEffectsState { bloom_mode: BloomMode::Physical, bloom_intensity: f32::INFINITY, ..Default::default() },
            true,
            DebugView::None,
            true
        ));
    }

    #[test]
    fn uniform_image_stays_uniform() {
        let Some(ctx) = test_support::gpu_context_or_skip("uniform_image_stays_uniform") else { return };
        let mut bloom = make_bloom(&ctx.device);
        let col = [0.5_f32, 0.25, 0.125];
        let src = vec![col; 128 * 72];
        let (_t, v) = make_source_rgba16f(&ctx.device, &ctx.queue, 128, 72, &src);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(bloom.encode_physical(&ctx.device, &mut enc, &v, (128, 72)));
        ctx.queue.submit(Some(enc.finish()));

        let (_, _, px) = read_chain_level0(&ctx.device, &ctx.queue, &bloom);
        for (i, p) in px.iter().enumerate() {
            for ch in 0..3 {
                let rel = (p[ch] - col[ch]).abs() / col[ch];
                assert!(rel <= 1.0e-3, "texel {i} ch {ch}: got={} expected={} rel={rel}", p[ch], col[ch]);
            }
        }
    }

    #[test]
    fn small_dim_block_keeps_its_energy_and_spreads_far() {
        let Some(ctx) = test_support::gpu_context_or_skip("small_dim_block_keeps_its_energy_and_spreads_far") else {
            return;
        };
        let mut bloom = make_bloom(&ctx.device);
        let (w, h) = (256u32, 144u32);
        let mut src = vec![[0.0_f32; 3]; (w * h) as usize];
        for y in 70..74u32 {
            for x in 126..130u32 {
                src[(y * w + x) as usize] = [0.01; 3];
            }
        }
        let src_sum: f64 = src.iter().map(|p| f64::from(p[0])).sum();
        let (_t, v) = make_source_rgba16f(&ctx.device, &ctx.queue, w, h, &src);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(bloom.encode_physical(&ctx.device, &mut enc, &v, (w, h)));
        ctx.queue.submit(Some(enc.finish()));

        let (w0, h0, px) = read_chain_level0(&ctx.device, &ctx.queue, &bloom);
        let dst_sum: f64 = px.iter().map(|p| f64::from(p[0])).sum();
        let energy_rel = ((4.0 * dst_sum) - src_sum).abs() / src_sum;
        assert!(energy_rel <= 0.05, "4 * dst_sum={:.6} vs src_sum={:.6} (rel={energy_rel:.4})", 4.0 * dst_sum, src_sum);

        let cy = h0 / 2;
        let cx = w0 / 2;
        let at = |dx: u32| px[(cy * w0 + cx + dx) as usize][0];
        let v0 = at(0);
        let v4 = at(4);
        let v8 = at(8);
        let v16 = at(16);
        let v24 = at(24);
        assert!(
            v0 > v4 && v4 > v8 && v8 > v16 && v16 > v24 && v24 > 0.0,
            "not strictly decreasing positive tail: v0={v0} v4={v4} v8={v8} v16={v16} v24={v24}"
        );
        assert!(v24 >= 1.0e-4 * v0, "tail too short: v24={v24} vs 1e-4*v0={}", 1.0e-4 * v0);
    }

    #[test]
    fn firefly_does_not_spread() {
        let Some(ctx) = test_support::gpu_context_or_skip("firefly_does_not_spread") else { return };
        let mut bloom = make_bloom(&ctx.device);
        let (w, h) = (128u32, 72u32);
        let mut src = vec![[0.1_f32; 3]; (w * h) as usize];
        src[(36 * w + 64) as usize] = [60_000.0; 3];
        let (_t, v) = make_source_rgba16f(&ctx.device, &ctx.queue, w, h, &src);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(bloom.encode_physical(&ctx.device, &mut enc, &v, (w, h)));
        ctx.queue.submit(Some(enc.finish()));

        let (_, _, px) = read_chain_level0(&ctx.device, &ctx.queue, &bloom);
        let mut peak = 0.0_f32;
        for (i, p) in px.iter().enumerate() {
            for (ch, &v) in p[..3].iter().enumerate() {
                assert!(v.is_finite(), "texel {i} ch {ch} non-finite");
                peak = peak.max(v);
            }
        }
        assert!(peak < 10.0, "firefly spread too high: peak={peak}");
    }

    #[test]
    fn f16_ceiling_does_not_overflow() {
        let Some(ctx) = test_support::gpu_context_or_skip("f16_ceiling_does_not_overflow") else { return };
        let mut bloom = make_bloom(&ctx.device);
        let (w, h) = (64u32, 36u32);
        let src = vec![[65_000.0_f32; 3]; (w * h) as usize];
        let (_t, v) = make_source_rgba16f(&ctx.device, &ctx.queue, w, h, &src);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(bloom.encode_physical(&ctx.device, &mut enc, &v, (w, h)));
        ctx.queue.submit(Some(enc.finish()));

        let (_, _, px) = read_chain_level0(&ctx.device, &ctx.queue, &bloom);
        for (i, p) in px.iter().enumerate() {
            for (ch, &v) in p[..3].iter().enumerate() {
                assert!(v.is_finite() && v <= 65_000.0, "texel {i} ch {ch} overflowed: {v}");
            }
        }
    }

    #[test]
    fn one_texel_output_works() {
        let Some(ctx) = test_support::gpu_context_or_skip("one_texel_output_works") else { return };
        let mut bloom = make_bloom(&ctx.device);
        let col = [0.25_f32, 0.5, 0.75];
        let (_t, v) = make_source_rgba16f(&ctx.device, &ctx.queue, 1, 1, &[col]);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(bloom.encode_physical(&ctx.device, &mut enc, &v, (1, 1)));
        ctx.queue.submit(Some(enc.finish()));
        assert!(pollster::block_on(scope.pop()).is_none());

        let (w0, h0, px) = read_chain_level0(&ctx.device, &ctx.queue, &bloom);
        assert_eq!((w0, h0), (1, 1));
        assert_eq!(bloom.chain.as_ref().unwrap().levels, 1);
        for ch in 0..3 {
            assert!((px[0][ch] - col[ch]).abs() <= 1.0e-3, "ch {ch}: got={} expected={}", px[0][ch], col[ch]);
        }
    }

    #[test]
    fn hook_decision_matches_will_run_physical() {
        let Some(ctx) = test_support::physical_context_or_skip("hook_decision_matches_will_run_physical") else {
            return;
        };
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            output_size: (128, 72),
            quality: RayQuality::Low,
            upscale_mode: UpscaleMode::Bilinear,
            ..RenderConfig::default()
        };
        let f = fixtures::fixture(FixtureId::RoomLights);
        let mut r = test_support::renderer_for(&ctx, cfg);
        fixtures::upload_fixture(&ctx, &mut r, &f);

        for (mode, debug, expect) in [
            (BloomMode::Physical, DebugView::None, true),
            (BloomMode::Legacy, DebugView::None, false),
            (BloomMode::Physical, DebugView::Albedo, false),
        ] {
            r.config.debug_view = debug;
            let mut s = f.scene(true);
            s.post = test_support::manual_exposure(crate::EV100_UNITY);
            s.post.bloom_mode = mode;
            s.post.bloom_intensity = 0.05;
            let want = r.bloom.will_run_physical(&s.post, true, debug);
            assert_eq!(want, expect, "mode={mode:?} debug={debug:?}");
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
            assert_eq!(r.bloom.ran_physical, want, "ran_physical mismatch for mode={mode:?} debug={debug:?}");
        }
    }
}
