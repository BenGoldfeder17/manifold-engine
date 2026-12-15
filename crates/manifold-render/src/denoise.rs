//! Spatial-temporal physical denoiser hook: previous G-buffer history, portal-aware reprojection,
//! and test capture readback.

use crate::memory::texture_bytes;
use crate::passes::PassCtx;
use crate::readback::{f16_to_f32, read_texture};
use crate::shading::{PhysicalTargets, ShadingModel, denoise_shader_source};
use crate::{RenderTargets, Renderer, clear_att, color_target, tex_float_entry, tex_uint_entry, uniform_entry};
use bytemuck::{Pod, Zeroable};
use manifold_core::view::Camera;
use std::num::NonZeroU64;
use std::time::Instant;

/// Per-frame uniforms of the denoise passes (`DnParams` in `denoise.wgsl`). 160 B fixed layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct DenoiseUniforms {
    /// x, y = this frame's traced size; z, w = previous frame's traced size (pixels, as f32).
    sizes: [f32; 4],
    /// x = bit 0: previous G-buffer valid; bit 1: history textures valid;
    /// y = previous-camera source (0 = `RenderUniforms`, 1 = `prev_own_*`);
    /// z = 1 when the previous frame's camera was mirrored;
    /// w = 1 when the capture pass runs this frame.
    flags: [u32; 4],
    /// Previous camera in its own chart: xyz = `Camera::pos`, w = tan(fov_y / 2).
    prev_own_pos_tan: [f32; 4],
    /// xyz = forward of `Camera::basis()`, w = previous output aspect (w / h).
    prev_own_fwd_aspect: [f32; 4],
    /// xyz = right of `Camera::basis()` (mirror-adjusted), w = 0.
    prev_own_right: [f32; 4],
    /// xyz = up of `Camera::basis()`, w = 0.
    prev_own_up: [f32; 4],
    /// History accumulation parameters.
    hist: [f32; 4],
    /// Specular history parameters.
    spec: [f32; 4],
    /// Spatial filter parameters.
    filter: [f32; 4],
    /// Additional spatial filter parameters.
    filter2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DenoiseUniforms>() == 160);

pub(crate) struct DenoiseViews<'a> {
    pub diffuse: &'a wgpu::TextureView,
    pub specular: &'a wgpu::TextureView,
    pub sun_vis: &'a wgpu::TextureView,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ViewRef {
    #[default]
    RawDiff,
    RawSpec,
    SunTerm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolveChoice {
    diff: ViewRef,
    spec: ViewRef,
    vis: ViewRef,
}

impl Default for ResolveChoice {
    fn default() -> Self {
        Self { diff: ViewRef::RawDiff, spec: ViewRef::RawSpec, vis: ViewRef::SunTerm }
    }
}

#[derive(Clone, Copy, Debug)]
struct LastFrame {
    frame_index: u32,
    camera: Camera,
    render_size: (u32, u32),
    output_size: (u32, u32),
}

struct TexView {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

impl TexView {
    fn new_2d(
        device: &wgpu::Device,
        label: &'static str,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self { tex, view }
    }
}

struct CaptureTargets {
    reproj: TexView,
    raw_diff: TexView,
    raw_spec: TexView,
}

impl CaptureTargets {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        Self {
            reproj: TexView::new_2d(
                device,
                "manifold-denoise-capture-reproj",
                w,
                h,
                wgpu::TextureFormat::Rgba32Float,
                usage,
            ),
            raw_diff: TexView::new_2d(
                device,
                "manifold-denoise-capture-raw-diff",
                w,
                h,
                wgpu::TextureFormat::Rgba16Float,
                usage,
            ),
            raw_spec: TexView::new_2d(
                device,
                "manifold-denoise-capture-raw-spec",
                w,
                h,
                wgpu::TextureFormat::Rgba16Float,
                usage,
            ),
        }
    }
}

struct DenoiseTargets {
    size: (u32, u32),
    prev_pos_t: TexView,
    prev_ids: TexView,
    prev_norm_mot: TexView,
    capture: Option<CaptureTargets>,
    dummy_f32: TexView,
}

impl DenoiseTargets {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, size: (u32, u32), capture: bool) -> Self {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let prev_usage = wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING;
        let prev_pos_t =
            TexView::new_2d(device, "manifold-denoise-prev-pos-t", w, h, wgpu::TextureFormat::Rgba32Float, prev_usage);
        let prev_ids =
            TexView::new_2d(device, "manifold-denoise-prev-ids", w, h, wgpu::TextureFormat::Rg32Uint, prev_usage);
        let prev_norm_mot = TexView::new_2d(
            device,
            "manifold-denoise-prev-norm-mot",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            prev_usage,
        );
        let dummy_f32 = TexView::new_2d(
            device,
            "manifold-denoise-dummy",
            1,
            1,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_f32.tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let capture = capture.then(|| CaptureTargets::new(device, w, h));
        Self { size: (w, h), prev_pos_t, prev_ids, prev_norm_mot, capture, dummy_f32 }
    }
}

struct DenoisePipelines {
    uniforms_buf: wgpu::Buffer,
    reproject_bgl: wgpu::BindGroupLayout,
    capture: wgpu::RenderPipeline,
}

pub(crate) struct DenoiseModule {
    targets: Option<DenoiseTargets>,
    last: Option<LastFrame>,
    capture: bool,
    pipelines: Option<DenoisePipelines>,
    choice: ResolveChoice,
}

impl DenoiseModule {
    pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self { targets: None, last: None, capture: false, pipelines: None, choice: ResolveChoice::default() }
    }

    pub(crate) fn encode(&mut self, ctx: &mut PassCtx<'_>) {
        self.choice = ResolveChoice::default();
        if ctx.shading != ShadingModel::Physical {
            return;
        }
        let Some(pipelines) = self.pipelines.as_ref() else {
            return;
        };
        let Some(pt) = ctx.targets.physical.as_ref() else {
            return;
        };

        let (rw, rh) = (ctx.render_size.0.max(1), ctx.render_size.1.max(1));
        let reallocated = if self.targets.as_ref().is_none_or(|t| t.size != (rw, rh)) {
            self.targets = Some(DenoiseTargets::new(ctx.device, ctx.queue, (rw, rh), self.capture));
            true
        } else {
            let targets = self.targets.as_mut().unwrap();
            if self.capture && targets.capture.is_none() {
                targets.capture = Some(CaptureTargets::new(ctx.device, targets.size.0, targets.size.1));
            } else if !self.capture && targets.capture.is_some() {
                targets.capture = None;
            }
            false
        };

        let history_allowed = !ctx.scene_reset
            && !reallocated
            && self.last.is_some_and(|l| {
                l.frame_index.wrapping_add(1) == ctx.frame_index
                    && l.render_size == ctx.render_size
                    && l.output_size == ctx.output_size
            });

        let (prev_rw, prev_rh) = if history_allowed {
            let l = self.last.unwrap();
            (l.render_size.0.max(1), l.render_size.1.max(1))
        } else {
            (rw, rh)
        };

        let (prev_own_pos_tan, prev_own_fwd_aspect, prev_own_right, prev_own_up, prev_mir) = if let Some(l) = self.last
        {
            let (pf, pr, pu) = l.camera.basis();
            let ptan = (l.camera.fov_y * 0.5).tan();
            let pasp = l.output_size.0.max(1) as f32 / l.output_size.1.max(1) as f32;
            (
                [l.camera.pos[0], l.camera.pos[1], l.camera.pos[2], ptan],
                [pf[0], pf[1], pf[2], pasp],
                [pr[0], pr[1], pr[2], 0.0],
                [pu[0], pu[1], pu[2], 0.0],
                u32::from(l.camera.mirror),
            )
        } else {
            ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], 0)
        };

        let uniforms = DenoiseUniforms {
            sizes: [rw as f32, rh as f32, prev_rw as f32, prev_rh as f32],
            flags: [u32::from(history_allowed), 0, prev_mir, u32::from(self.capture)],
            prev_own_pos_tan,
            prev_own_fwd_aspect,
            prev_own_right,
            prev_own_up,
            hist: [0.0; 4],
            spec: [0.0; 4],
            filter: [0.0; 4],
            filter2: [0.0; 4],
        };
        ctx.queue.write_buffer(&pipelines.uniforms_buf, 0, bytemuck::bytes_of(&uniforms));

        let targets = self.targets.as_ref().unwrap();
        if let Some(cap) = targets.capture.as_ref() {
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("manifold-denoise-reproject-bg"),
                layout: &pipelines.reproject_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: pipelines.uniforms_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ctx.env.buffer().as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&ctx.targets.g_pos_t_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&ctx.targets.g_ids_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&ctx.targets.g_norm_mot_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&targets.prev_pos_t.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&targets.prev_ids.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&targets.prev_norm_mot.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&ctx.targets.diff_irrad_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(&ctx.targets.spec_em_view),
                    },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&pt.aux_view) },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(&pt.sun_term_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&targets.dummy_f32.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&targets.dummy_f32.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::TextureView(&targets.dummy_f32.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: wgpu::BindingResource::TextureView(&ctx.targets.albedo_rough_view),
                    },
                ],
            });
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-denoise-capture"),
                color_attachments: &[
                    Some(clear_att(&cap.reproj.view)),
                    Some(clear_att(&cap.raw_diff.view)),
                    Some(clear_att(&cap.raw_spec.view)),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, rw as f32, rh as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, rw, rh);
            pass.set_pipeline(&pipelines.capture);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        let extent = wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 };
        let copy_tex = |encoder: &mut wgpu::CommandEncoder, src: &wgpu::Texture, dst: &wgpu::Texture| {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: src,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: dst,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                extent,
            );
        };
        copy_tex(ctx.encoder, &ctx.targets.g_pos_t, &targets.prev_pos_t.tex);
        copy_tex(ctx.encoder, &ctx.targets.g_ids, &targets.prev_ids.tex);
        copy_tex(ctx.encoder, &ctx.targets.g_norm_mot, &targets.prev_norm_mot.tex);

        self.last = Some(LastFrame {
            frame_index: ctx.frame_index,
            camera: ctx.camera,
            render_size: ctx.render_size,
            output_size: ctx.output_size,
        });
    }

    pub(crate) fn resolve_inputs<'a>(
        &'a self,
        targets: &'a RenderTargets,
        physical: &'a PhysicalTargets,
    ) -> DenoiseViews<'a> {
        let pick = |v: ViewRef| match v {
            ViewRef::RawDiff => &targets.diff_irrad_view,
            ViewRef::RawSpec => &targets.spec_em_view,
            ViewRef::SunTerm => &physical.sun_term_view,
        };
        DenoiseViews {
            diffuse: pick(self.choice.diff),
            specular: pick(self.choice.spec),
            sun_vis: pick(self.choice.vis),
        }
    }

    pub(crate) fn create_pipelines(&mut self, device: &wgpu::Device) -> (f64, f64) {
        let t0 = Instant::now();
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-denoise-sm"),
            source: wgpu::ShaderSource::Wgsl(denoise_shader_source().into()),
        });
        let t_naga_end = Instant::now();
        let naga_ms = (t_naga_end - t0).as_secs_f64() * 1000.0;

        let uniforms_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-denoise-uniforms"),
            size: std::mem::size_of::<DenoiseUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let env_entry = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(512),
            },
            count: None,
        };
        let reproject_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-denoise-reproject-bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                env_entry,
                tex_float_entry(3, false),
                tex_uint_entry(4),
                tex_float_entry(5, false),
                tex_float_entry(6, false),
                tex_uint_entry(7),
                tex_float_entry(8, false),
                tex_float_entry(9, false),
                tex_float_entry(10, false),
                tex_float_entry(11, false),
                tex_float_entry(12, false),
                tex_float_entry(13, false),
                tex_float_entry(14, false),
                tex_float_entry(15, false),
                tex_float_entry(16, false),
            ],
        });
        let reproj_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-denoise-reproject-pl"),
            bind_group_layouts: &[Some(&reproject_bgl)],
            immediate_size: 0,
        });
        let capture = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-denoise-capture-pipe"),
            layout: Some(&reproj_pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_dn_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_dn_capture"),
                compilation_options: Default::default(),
                targets: &[
                    Some(color_target(wgpu::TextureFormat::Rgba32Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pipeline_ms = (Instant::now() - t_naga_end).as_secs_f64() * 1000.0;
        self.pipelines = Some(DenoisePipelines { uniforms_buf, reproject_bgl, capture });
        (naga_ms, pipeline_ms)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        let mut out = Vec::new();
        if let Some(p) = self.pipelines.as_ref() {
            out.push(("manifold-denoise-uniforms", p.uniforms_buf.size()));
        }
        if let Some(t) = self.targets.as_ref() {
            out.push(("manifold-denoise-prev-pos-t", texture_bytes(&t.prev_pos_t.tex)));
            out.push(("manifold-denoise-prev-ids", texture_bytes(&t.prev_ids.tex)));
            out.push(("manifold-denoise-prev-norm-mot", texture_bytes(&t.prev_norm_mot.tex)));
            out.push(("manifold-denoise-dummy", texture_bytes(&t.dummy_f32.tex)));
            if let Some(c) = t.capture.as_ref() {
                out.push(("manifold-denoise-capture-reproj", texture_bytes(&c.reproj.tex)));
                out.push(("manifold-denoise-capture-raw-diff", texture_bytes(&c.raw_diff.tex)));
                out.push(("manifold-denoise-capture-raw-spec", texture_bytes(&c.raw_spec.tex)));
            }
        }
        out
    }
}

/// Per-pixel denoiser state read back after a physical frame (traced size, row-major).
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct DenoiseReadback {
    pub width: u32,
    pub height: u32,
    /// Capture on: per pixel `(prev_px.x, prev_px.y, accepted weight sum 0..1, accepted-tap mask
    /// 0..15 as f32)`; `(-1, -1, 0, 0)` where the pixel has no reprojection (no history allowed,
    /// not a lit surface, behind the previous camera). Taps: bit 0 = base, 1 = base + (1, 0),
    /// 2 = base + (0, 1), 3 = base + (1, 1), base = floor(prev_px - 0.5).
    pub reprojection: Option<Vec<[f32; 4]>>,
    /// Capture on: raw `diff` (rgb) with the raw sun visibility `sun_term.a` in a.
    pub raw_diff: Option<Vec<[f32; 4]>>,
    /// Capture on: raw `spec` (rgb) with `spec.a` (reflection hit distance) in a.
    pub raw_spec: Option<Vec<[f32; 4]>>,
}

fn decode_rgba32f(raw: &[u8]) -> Vec<[f32; 4]> {
    let f32_at = |b: &[u8], o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    raw.as_chunks::<16>().0.iter().map(|px| [f32_at(px, 0), f32_at(px, 4), f32_at(px, 8), f32_at(px, 12)]).collect()
}

fn decode_rgba16f(raw: &[u8]) -> Vec<[f32; 4]> {
    let f16_at = |b: &[u8], o: usize| f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
    raw.as_chunks::<8>().0.iter().map(|px| [f16_at(px, 0), f16_at(px, 2), f16_at(px, 4), f16_at(px, 6)]).collect()
}

impl Renderer {
    /// Turn the denoise capture pass on or off (tests and tools; physical mode only). While on,
    /// every physical frame writes the reprojection result and copies of the raw light signals
    /// into capture targets that [`Renderer::read_denoise_state`] returns. Off by default; costs
    /// nothing when off.
    #[doc(hidden)]
    pub fn set_denoise_capture(&mut self, on: bool) {
        self.denoise.capture = on;
        if !on && let Some(t) = self.denoise.targets.as_mut() {
            t.capture = None;
        }
    }

    /// The denoiser's per-pixel state after the last physical frame, at traced size, row-major.
    /// `None` before the first physical frame or in stylised mode. Blocks until the GPU is done.
    #[doc(hidden)]
    pub fn read_denoise_state(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<DenoiseReadback> {
        if self.config.shading != ShadingModel::Physical || self.physical.is_none() {
            return None;
        }
        let targets = self.denoise.targets.as_ref()?;
        let last = self.denoise.last?;
        let (w, h) = (last.render_size.0.max(1), last.render_size.1.max(1));
        let (reprojection, raw_diff, raw_spec) = match targets.capture.as_ref() {
            Some(c) => (
                Some(decode_rgba32f(&read_texture(device, queue, &c.reproj.tex, w, h, 16))),
                Some(decode_rgba16f(&read_texture(device, queue, &c.raw_diff.tex, w, h, 8))),
                Some(decode_rgba16f(&read_texture(device, queue, &c.raw_spec.tex, w, h, 8))),
            ),
            None => (None, None, None),
        };
        Some(DenoiseReadback { width: w, height: h, reprojection, raw_diff, raw_spec })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn denoise_uniforms_layout() {
        assert_eq!(size_of::<DenoiseUniforms>(), 160);
        assert_eq!(offset_of!(DenoiseUniforms, flags), 16);
        assert_eq!(offset_of!(DenoiseUniforms, prev_own_pos_tan), 32);
        assert_eq!(offset_of!(DenoiseUniforms, hist), 96);
        assert_eq!(offset_of!(DenoiseUniforms, filter2), 144);
    }
}
