//! Spatial-temporal physical denoiser hook: previous G-buffer history, portal-aware reprojection,
//! temporal diffuse, sun-visibility, and roughness-limited specular accumulation, dynamic target
//! sizing across render-size steps, variance-guided a-trous filtering, and test capture readback.

use crate::memory::texture_bytes;
use crate::passes::PassCtx;
use crate::readback::{f16_to_f32, read_texture};
use crate::shading::{PhysicalTargets, ShadingModel, denoise_shader_source};
use crate::{RenderTargets, Renderer, clear_att, color_target, tex_float_entry, tex_uint_entry, uniform_entry};
use bytemuck::{Pod, Zeroable};
use manifold_core::view::Camera;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU64;
use std::time::Instant;

/// What the physical shading path does with its one-sample lighting before composing it
/// (ignored in stylised mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Denoise {
    /// Temporal accumulation and variance-guided spatial filtering.
    #[default]
    Filtered,
    /// The light pass's raw targets, unfiltered: for comparisons, references and debugging.
    Raw,
}

/// Runtime tuning parameters of the physical denoiser (tests and tuning tools).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiseTuning {
    /// Longest diffuse history, frames (the blend never goes below `1 / this`). Default: 32.
    pub diff_max_len: f32,
    /// Lowest blend factor of the moments (they track variance faster than colour). Default: 0.15.
    pub moments_alpha_min: f32,
    /// Antilag threshold in standard deviations; 0 turns the antilag rule off. Default: 3.0.
    pub antilag_k: f32,
    /// History length the antilag rule cuts to, frames. Default: 2.0.
    pub antilag_len: f32,
    /// Longest specular history at roughness 0.1 (linear to `spec_len_rough` at 0.8). Default: 4.
    pub spec_len_smooth: f32,
    /// Longest specular history at roughness 0.8 (linear from `spec_len_smooth` at 0.1). Default: 24.
    pub spec_len_rough: f32,
    /// Below this roughness the specular history follows the reflected image; 0 = never. Default: 0.3.
    pub virtual_max_rough: f32,
    /// Specular antilag threshold in standard deviations; 0 = off. Default: 5.0.
    pub spec_antilag_k: f32,
    /// A-trous iterations (steps 1, 2, 4); 0 = no spatial filter (and no history feedback). Default: 2.
    pub filter_iterations: u32,
    /// Luminance edge stop, in standard deviations. Default: 3.0.
    pub sigma_luminance: f32,
    /// Visibility edge stop, in standard deviations. Default: 2.5.
    pub sigma_visibility: f32,
    /// Exponent of the G-buffer-normal stop. Default: 64.0.
    pub normal_power: f32,
    /// Exponent of the shading-normal stop. Default: 128.0.
    pub shading_normal_power: f32,
    /// Plane-distance stop, in pixel footprints per unit of step. Default: 1.0.
    pub plane_sigma_px: f32,
    /// Below this history length the variance is estimated spatially and boosted. Default: 4.0.
    pub short_history_len: f32,
    /// Specular is filtered only at and above this roughness, and only with taps at or above it. 0.3.
    pub spec_min_rough: f32,
    /// Relative luminance stop of the specular filter (fraction of the brighter tap). 0.5.
    pub sigma_spec_rel: f32,
}

impl Default for DenoiseTuning {
    fn default() -> Self {
        Self {
            diff_max_len: 32.0,
            moments_alpha_min: 0.15,
            antilag_k: 3.0,
            antilag_len: 2.0,
            spec_len_smooth: 4.0,
            spec_len_rough: 24.0,
            virtual_max_rough: 0.3,
            spec_antilag_k: 5.0,
            filter_iterations: 2,
            sigma_luminance: 3.0,
            sigma_visibility: 2.5,
            normal_power: 64.0,
            shading_normal_power: 128.0,
            plane_sigma_px: 1.0,
            short_history_len: 4.0,
            spec_min_rough: 0.3,
            sigma_spec_rel: 0.5,
        }
    }
}

fn sanitize_tuning_f32(name: &str, v: f32, old: f32, lo: f32, hi: f32) -> f32 {
    if !v.is_finite() {
        eprintln!("manifold-render: warning: ignoring non-finite DenoiseTuning::{name} ({v}); keeping {old}");
        return old;
    }
    v.clamp(lo, hi)
}

/// Per-frame uniforms of the denoise passes (`DnParams` in `denoise.wgsl`). 160 B fixed layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct DenoiseUniforms {
    /// x, y = this frame's traced size; z, w = previous frame's traced size (pixels, as f32).
    pub sizes: [f32; 4],
    /// x = bit 0: previous G-buffer valid; bit 1: history textures valid;
    /// y = previous-camera source (0 = `RenderUniforms`, 1 = `prev_own_*`);
    /// z = 1 when the previous frame's camera was mirrored;
    /// w = capture mode (0 = off, 1 = reprojection + raw, 2 = composition inputs).
    pub flags: [u32; 4],
    /// Previous camera in its own chart: xyz = `Camera::pos`, w = tan(fov_y / 2).
    pub prev_own_pos_tan: [f32; 4],
    /// xyz = forward of `Camera::basis()`, w = previous output aspect (w / h).
    pub prev_own_fwd_aspect: [f32; 4],
    /// xyz = right of `Camera::basis()` (mirror-adjusted), w = 0.
    pub prev_own_right: [f32; 4],
    /// xyz = up of `Camera::basis()`, w = 0.
    pub prev_own_up: [f32; 4],
    /// History accumulation parameters: `[diff_max_len, moments_alpha_min, antilag_k, antilag_len]`.
    pub hist: [f32; 4],
    /// Specular history parameters: `[spec_len_smooth, spec_len_rough, virtual_max_rough, spec_antilag_k]`.
    pub spec: [f32; 4],
    /// Spatial filter parameters: `[sigma_luminance, normal_power, shading_normal_power, plane_sigma_px]`.
    pub filter: [f32; 4],
    /// Additional spatial filter parameters: `[spec_min_rough, sigma_visibility, sigma_spec_rel, short_history_len]`.
    pub filter2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DenoiseUniforms>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(super) struct DenoisePassUniform {
    pub step: [u32; 4],
}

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
    HistDiff(usize),
    HistSpec(usize),
    AtrousDiff(usize),
    AtrousSpec(usize),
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

pub(super) struct TexView {
    pub tex: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl TexView {
    pub(super) fn new_2d(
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

struct AtrousSet {
    diff: TexView,
    spec: TexView,
    var: TexView,
}

impl AtrousSet {
    fn new(device: &wgpu::Device, w: u32, h: u32, idx: usize) -> Self {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let (ld, ls, lv) = if idx == 0 {
            ("manifold-denoise-atrous-0-diff", "manifold-denoise-atrous-0-spec", "manifold-denoise-atrous-0-var")
        } else {
            ("manifold-denoise-atrous-1-diff", "manifold-denoise-atrous-1-spec", "manifold-denoise-atrous-1-var")
        };
        Self {
            diff: TexView::new_2d(device, ld, w, h, wgpu::TextureFormat::Rgba16Float, usage),
            spec: TexView::new_2d(device, ls, w, h, wgpu::TextureFormat::Rgba16Float, usage),
            var: TexView::new_2d(device, lv, w, h, wgpu::TextureFormat::Rg16Float, usage),
        }
    }
}

struct DenoiseTargets {
    alloc: (u32, u32),
    alloc_output: (u32, u32),
    prev_pos_t: TexView,
    prev_ids: TexView,
    prev_norm_mot: TexView,
    hist_diff: [TexView; 2],
    moments: [TexView; 2],
    hist_spec: [TexView; 2],
    key: TexView,
    atrous: [AtrousSet; 2],
    capture: Option<CaptureTargets>,
}

impl DenoiseTargets {
    fn new(device: &wgpu::Device, alloc: (u32, u32), alloc_output: (u32, u32), capture: bool) -> Self {
        let (w, h) = (alloc.0.max(1), alloc.1.max(1));
        let prev_usage = wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING;
        let hist_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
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
        let hist_diff = [
            TexView::new_2d(device, "manifold-denoise-hist-diff-0", w, h, wgpu::TextureFormat::Rgba16Float, hist_usage),
            TexView::new_2d(device, "manifold-denoise-hist-diff-1", w, h, wgpu::TextureFormat::Rgba16Float, hist_usage),
        ];
        let moments = [
            TexView::new_2d(device, "manifold-denoise-moments-0", w, h, wgpu::TextureFormat::Rgba16Float, hist_usage),
            TexView::new_2d(device, "manifold-denoise-moments-1", w, h, wgpu::TextureFormat::Rgba16Float, hist_usage),
        ];
        let hist_spec = [
            TexView::new_2d(device, "manifold-denoise-hist-spec-0", w, h, wgpu::TextureFormat::Rgba16Float, hist_usage),
            TexView::new_2d(device, "manifold-denoise-hist-spec-1", w, h, wgpu::TextureFormat::Rgba16Float, hist_usage),
        ];
        let key = TexView::new_2d(device, "manifold-denoise-key", w, h, wgpu::TextureFormat::Rgba16Uint, hist_usage);
        let atrous = [AtrousSet::new(device, w, h, 0), AtrousSet::new(device, w, h, 1)];
        let capture = capture.then(|| CaptureTargets::new(device, w, h));
        Self {
            alloc: (w, h),
            alloc_output: (alloc_output.0.max(1), alloc_output.1.max(1)),
            prev_pos_t,
            prev_ids,
            prev_norm_mot,
            hist_diff,
            moments,
            hist_spec,
            key,
            atrous,
            capture,
        }
    }
}

pub(super) struct AccumulateViews<'a> {
    pub frame_uniforms: &'a wgpu::Buffer,
    pub denoise_uniforms: &'a wgpu::Buffer,
    pub env_uniforms: &'a wgpu::Buffer,
    pub cur_pos_t: &'a wgpu::TextureView,
    pub cur_ids: &'a wgpu::TextureView,
    pub cur_norm_mot: &'a wgpu::TextureView,
    pub prev_pos_t: &'a wgpu::TextureView,
    pub prev_ids: &'a wgpu::TextureView,
    pub prev_norm_mot: &'a wgpu::TextureView,
    pub raw_diff: &'a wgpu::TextureView,
    pub raw_spec: &'a wgpu::TextureView,
    pub aux: &'a wgpu::TextureView,
    pub sun_term: &'a wgpu::TextureView,
    pub hist_diff: &'a wgpu::TextureView,
    pub hist_moments: &'a wgpu::TextureView,
    pub hist_spec: &'a wgpu::TextureView,
    pub albedo_rough: &'a wgpu::TextureView,
}

pub(super) struct AtrousViews<'a> {
    pub frame_uniforms: &'a wgpu::Buffer,
    pub denoise_uniforms: &'a wgpu::Buffer,
    pub pass_uniform: &'a wgpu::Buffer,
    pub key: &'a wgpu::TextureView,
    pub in_diff: &'a wgpu::TextureView,
    pub in_spec: &'a wgpu::TextureView,
    pub in_var: &'a wgpu::TextureView,
    pub moments: &'a wgpu::TextureView,
}

struct DenoisePipelines {
    uniforms_buf: wgpu::Buffer,
    pass_bufs: [wgpu::Buffer; 3],
    reproject_bgl: wgpu::BindGroupLayout,
    atrous_bgl: wgpu::BindGroupLayout,
    capture: wgpu::RenderPipeline,
    accumulate: wgpu::RenderPipeline,
    atrous_first: wgpu::RenderPipeline,
    atrous: wgpu::RenderPipeline,
}

pub(crate) struct DenoiseModule {
    targets: Option<DenoiseTargets>,
    last: Option<LastFrame>,
    capture: bool,
    capture_composition: bool,
    last_capture_mode: u32,
    pipelines: Option<DenoisePipelines>,
    choice: ResolveChoice,
    tuning: DenoiseTuning,
    hist_read: usize,
    diff_read: usize,
    hist_frame: Option<u32>,
    last_atrous: Option<usize>,
}

impl DenoiseModule {
    pub(crate) fn new(_device: &wgpu::Device, _queue: &wgpu::Queue) -> Self {
        Self {
            targets: None,
            last: None,
            capture: false,
            capture_composition: false,
            last_capture_mode: 0,
            pipelines: None,
            choice: ResolveChoice::default(),
            tuning: DenoiseTuning::default(),
            hist_read: 0,
            diff_read: 0,
            hist_frame: None,
            last_atrous: None,
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, render_size: (u32, u32), output_size: (u32, u32)) -> bool {
        let (rw, rh) = (render_size.0.max(1), render_size.1.max(1));
        let (ow, oh) = (output_size.0.max(1), output_size.1.max(1));
        let need_realloc =
            self.targets.as_ref().is_none_or(|t| t.alloc_output != (ow, oh) || rw > t.alloc.0 || rh > t.alloc.1);
        if need_realloc {
            self.targets = Some(DenoiseTargets::new(device, (rw, rh), (ow, oh), self.capture));
            self.hist_read = 0;
            self.diff_read = 0;
            true
        } else {
            let targets = self.targets.as_mut().unwrap();
            if self.capture && targets.capture.is_none() {
                targets.capture = Some(CaptureTargets::new(device, targets.alloc.0, targets.alloc.1));
            } else if !self.capture && targets.capture.is_some() {
                targets.capture = None;
            }
            false
        }
    }

    fn build_reproject_bg(&self, device: &wgpu::Device, bind: &AccumulateViews<'_>) -> wgpu::BindGroup {
        let pipelines = self.pipelines.as_ref().expect("denoise pipelines created");
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-denoise-reproject-bg"),
            layout: &pipelines.reproject_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: bind.frame_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bind.denoise_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bind.env_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(bind.cur_pos_t) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(bind.cur_ids) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(bind.cur_norm_mot) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(bind.prev_pos_t) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(bind.prev_ids) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(bind.prev_norm_mot) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(bind.raw_diff) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(bind.raw_spec) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(bind.aux) },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(bind.sun_term) },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(bind.hist_diff) },
                wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(bind.hist_moments) },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(bind.hist_spec) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(bind.albedo_rough) },
            ],
        })
    }

    fn build_atrous_bg(&self, device: &wgpu::Device, bind: &AtrousViews<'_>) -> wgpu::BindGroup {
        let pipelines = self.pipelines.as_ref().expect("denoise pipelines created");
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-denoise-atrous-bg"),
            layout: &pipelines.atrous_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: bind.frame_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bind.denoise_uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: bind.pass_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(bind.key) },
                wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(bind.in_diff) },
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(bind.in_spec) },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::TextureView(bind.in_var) },
                wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(bind.moments) },
            ],
        })
    }

    pub(super) fn encode_accumulate(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bind: &AccumulateViews<'_>,
        out: [&wgpu::TextureView; 4],
        size: (u32, u32),
    ) {
        let pipelines = self.pipelines.as_ref().expect("denoise pipelines created");
        let bg = self.build_reproject_bg(device, bind);
        let (rw, rh) = (size.0.max(1), size.1.max(1));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("manifold-denoise-accumulate"),
            color_attachments: &[
                Some(clear_att(out[0])),
                Some(clear_att(out[1])),
                Some(clear_att(out[2])),
                Some(clear_att(out[3])),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(0.0, 0.0, rw as f32, rh as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, rw, rh);
        pass.set_pipeline(&pipelines.accumulate);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub(super) fn encode_atrous_first(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        bind: &AtrousViews<'_>,
        out: [&wgpu::TextureView; 4],
        size: (u32, u32),
    ) {
        let pipelines = self.pipelines.as_ref().expect("denoise pipelines created");
        let bg = self.build_atrous_bg(device, bind);
        let (rw, rh) = (size.0.max(1), size.1.max(1));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("manifold-denoise-atrous-0"),
            color_attachments: &[
                Some(clear_att(out[0])),
                Some(clear_att(out[1])),
                Some(clear_att(out[2])),
                Some(clear_att(out[3])),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(0.0, 0.0, rw as f32, rh as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, rw, rh);
        pass.set_pipeline(&pipelines.atrous_first);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub(super) fn encode_atrous(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        label: &'static str,
        bind: &AtrousViews<'_>,
        out: [&wgpu::TextureView; 3],
        size: (u32, u32),
    ) {
        let pipelines = self.pipelines.as_ref().expect("denoise pipelines created");
        let bg = self.build_atrous_bg(device, bind);
        let (rw, rh) = (size.0.max(1), size.1.max(1));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(clear_att(out[0])), Some(clear_att(out[1])), Some(clear_att(out[2]))],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(0.0, 0.0, rw as f32, rh as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, rw, rh);
        pass.set_pipeline(&pipelines.atrous);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub(crate) fn encode(&mut self, ctx: &mut PassCtx<'_>) {
        self.choice = ResolveChoice::default();
        self.last_atrous = None;
        if ctx.shading != ShadingModel::Physical {
            return;
        }
        if self.pipelines.is_none() {
            return;
        }
        let Some(pt) = ctx.targets.physical.as_ref() else {
            return;
        };

        let (rw, rh) = (ctx.render_size.0.max(1), ctx.render_size.1.max(1));
        let reallocated = self.ensure_targets(ctx.device, ctx.render_size, ctx.output_size);

        let dbg = ctx.config.debug_view.as_u32();
        let run_filtered = ctx.config.denoise == Denoise::Filtered && dbg != 10 && dbg != 11;

        let mut history_allowed = !ctx.scene_reset
            && !reallocated
            && self
                .last
                .is_some_and(|l| l.frame_index.wrapping_add(1) == ctx.frame_index && l.output_size == ctx.output_size);
        let mut cam_source = 0u32;
        if history_allowed
            && let Some(l) = self.last
            && l.render_size != ctx.render_size
        {
            if l.camera.cell == ctx.camera.cell {
                cam_source = 1;
            } else {
                history_allowed = false;
            }
        }
        let history_valid =
            run_filtered && history_allowed && self.hist_frame.is_some_and(|f| f.wrapping_add(1) == ctx.frame_index);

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

        let flags_x = u32::from(history_allowed) | (u32::from(history_valid) << 1);
        let capture_mode = if self.capture { if self.capture_composition { 2u32 } else { 1u32 } } else { 0u32 };
        self.last_capture_mode = capture_mode;
        let t = self.tuning;
        let uniforms = DenoiseUniforms {
            sizes: [rw as f32, rh as f32, prev_rw as f32, prev_rh as f32],
            flags: [flags_x, cam_source, prev_mir, capture_mode],
            prev_own_pos_tan,
            prev_own_fwd_aspect,
            prev_own_right,
            prev_own_up,
            hist: [t.diff_max_len, t.moments_alpha_min, t.antilag_k, t.antilag_len],
            spec: [t.spec_len_smooth, t.spec_len_rough, t.virtual_max_rough, t.spec_antilag_k],
            filter: [t.sigma_luminance, t.normal_power, t.shading_normal_power, t.plane_sigma_px],
            filter2: [t.spec_min_rough, t.sigma_visibility, t.sigma_spec_rel, t.short_history_len],
        };
        let pipelines = self.pipelines.as_ref().unwrap();
        ctx.queue.write_buffer(&pipelines.uniforms_buf, 0, bytemuck::bytes_of(&uniforms));

        let targets = self.targets.as_ref().unwrap();
        let diff_r = self.diff_read;
        let diff_w = 1 - diff_r;
        let hist_r = self.hist_read;
        let hist_w = 1 - hist_r;

        let bind = AccumulateViews {
            frame_uniforms: ctx.uniforms,
            denoise_uniforms: &pipelines.uniforms_buf,
            env_uniforms: ctx.env.buffer(),
            cur_pos_t: &ctx.targets.g_pos_t_view,
            cur_ids: &ctx.targets.g_ids_view,
            cur_norm_mot: &ctx.targets.g_norm_mot_view,
            prev_pos_t: &targets.prev_pos_t.view,
            prev_ids: &targets.prev_ids.view,
            prev_norm_mot: &targets.prev_norm_mot.view,
            raw_diff: &ctx.targets.diff_irrad_view,
            raw_spec: &ctx.targets.spec_em_view,
            aux: &pt.aux_view,
            sun_term: &pt.sun_term_view,
            hist_diff: &targets.hist_diff[diff_r].view,
            hist_moments: &targets.moments[hist_r].view,
            hist_spec: &targets.hist_spec[hist_r].view,
            albedo_rough: &ctx.targets.albedo_rough_view,
        };

        if run_filtered {
            self.encode_accumulate(
                ctx.device,
                ctx.encoder,
                &bind,
                [
                    &targets.hist_diff[diff_w].view,
                    &targets.moments[hist_w].view,
                    &targets.hist_spec[hist_w].view,
                    &targets.key.view,
                ],
                (rw, rh),
            );
        }

        if let Some(cap) = targets.capture.as_ref() {
            let bg = self.build_reproject_bg(ctx.device, &bind);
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

        if run_filtered {
            let n_iter = ctx.config.physical.denoise_iterations.unwrap_or(t.filter_iterations).min(3);
            if n_iter > 0 {
                // Iteration 0: reads accumulate outputs, writes atrous[0] + feedback into hist_diff[diff_r].
                let a0_bind = AtrousViews {
                    frame_uniforms: ctx.uniforms,
                    denoise_uniforms: &pipelines.uniforms_buf,
                    pass_uniform: &pipelines.pass_bufs[0],
                    key: &targets.key.view,
                    in_diff: &targets.hist_diff[diff_w].view,
                    in_spec: &targets.hist_spec[hist_w].view,
                    in_var: &targets.moments[hist_w].view,
                    moments: &targets.moments[hist_w].view,
                };
                self.encode_atrous_first(
                    ctx.device,
                    ctx.encoder,
                    &a0_bind,
                    [
                        &targets.atrous[0].diff.view,
                        &targets.atrous[0].spec.view,
                        &targets.atrous[0].var.view,
                        &targets.hist_diff[diff_r].view,
                    ],
                    (rw, rh),
                );
                if n_iter >= 2 {
                    let a1_bind = AtrousViews {
                        frame_uniforms: ctx.uniforms,
                        denoise_uniforms: &pipelines.uniforms_buf,
                        pass_uniform: &pipelines.pass_bufs[1],
                        key: &targets.key.view,
                        in_diff: &targets.atrous[0].diff.view,
                        in_spec: &targets.atrous[0].spec.view,
                        in_var: &targets.atrous[0].var.view,
                        moments: &targets.moments[hist_w].view,
                    };
                    self.encode_atrous(
                        ctx.device,
                        ctx.encoder,
                        "manifold-denoise-atrous-1",
                        &a1_bind,
                        [
                            &targets.atrous[1].diff.view,
                            &targets.atrous[1].spec.view,
                            &targets.atrous[1].var.view,
                        ],
                        (rw, rh),
                    );
                }
                if n_iter >= 3 {
                    let a2_bind = AtrousViews {
                        frame_uniforms: ctx.uniforms,
                        denoise_uniforms: &pipelines.uniforms_buf,
                        pass_uniform: &pipelines.pass_bufs[2],
                        key: &targets.key.view,
                        in_diff: &targets.atrous[1].diff.view,
                        in_spec: &targets.atrous[1].spec.view,
                        in_var: &targets.atrous[1].var.view,
                        moments: &targets.moments[hist_w].view,
                    };
                    self.encode_atrous(
                        ctx.device,
                        ctx.encoder,
                        "manifold-denoise-atrous-2",
                        &a2_bind,
                        [
                            &targets.atrous[0].diff.view,
                            &targets.atrous[0].spec.view,
                            &targets.atrous[0].var.view,
                        ],
                        (rw, rh),
                    );
                }
                let last_k = ((n_iter - 1) as usize) % 2;
                self.choice = ResolveChoice {
                    diff: ViewRef::AtrousDiff(last_k),
                    spec: ViewRef::AtrousSpec(last_k),
                    vis: ViewRef::AtrousDiff(last_k),
                };
                self.last_atrous = Some(last_k);
                self.hist_read = hist_w;
                // diff_read stays diff_r: iteration 0 wrote feedback into hist_diff[diff_r].
            } else {
                self.choice = ResolveChoice {
                    diff: ViewRef::HistDiff(diff_w),
                    spec: ViewRef::HistSpec(hist_w),
                    vis: ViewRef::SunTerm,
                };
                self.hist_read = hist_w;
                self.diff_read = diff_w;
            }
            self.hist_frame = Some(ctx.frame_index);
        }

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
            ViewRef::HistDiff(i) => &self.targets.as_ref().expect("denoise targets allocated").hist_diff[i].view,
            ViewRef::HistSpec(i) => &self.targets.as_ref().expect("denoise targets allocated").hist_spec[i].view,
            ViewRef::AtrousDiff(i) => &self.targets.as_ref().expect("denoise targets allocated").atrous[i].diff.view,
            ViewRef::AtrousSpec(i) => &self.targets.as_ref().expect("denoise targets allocated").atrous[i].spec.view,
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
        let mk_pass_buf = |i: u32, label: &'static str| {
            let u = DenoisePassUniform { step: [1u32 << i, i, 0, 0] };
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<DenoisePassUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: true,
            });
            {
                let mut view = buf.slice(..).get_mapped_range_mut().expect("map pass uniform");
                view.copy_from_slice(bytemuck::bytes_of(&u));
            }
            buf.unmap();
            buf
        };
        let pass_bufs = [
            mk_pass_buf(0, "manifold-denoise-pass-0"),
            mk_pass_buf(1, "manifold-denoise-pass-1"),
            mk_pass_buf(2, "manifold-denoise-pass-2"),
        ];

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
        let accumulate = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-denoise-accumulate-pipe"),
            layout: Some(&reproj_pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_dn_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_dn_accumulate"),
                compilation_options: Default::default(),
                targets: &[
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Uint)),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let atrous_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-denoise-atrous-bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                uniform_entry(17),
                tex_uint_entry(18),
                tex_float_entry(19, false),
                tex_float_entry(20, false),
                tex_float_entry(21, false),
                tex_float_entry(22, false),
            ],
        });
        let atrous_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-denoise-atrous-pl"),
            bind_group_layouts: &[Some(&atrous_bgl)],
            immediate_size: 0,
        });
        let atrous_first = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-denoise-atrous-first-pipe"),
            layout: Some(&atrous_pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_dn_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_dn_atrous_first"),
                compilation_options: Default::default(),
                targets: &[
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rg16Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let atrous = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-denoise-atrous-pipe"),
            layout: Some(&atrous_pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_dn_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_dn_atrous"),
                compilation_options: Default::default(),
                targets: &[
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                    Some(color_target(wgpu::TextureFormat::Rg16Float)),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let pipeline_ms = (Instant::now() - t_naga_end).as_secs_f64() * 1000.0;
        self.pipelines = Some(DenoisePipelines {
            uniforms_buf,
            pass_bufs,
            reproject_bgl,
            atrous_bgl,
            capture,
            accumulate,
            atrous_first,
            atrous,
        });
        (naga_ms, pipeline_ms)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        let mut out = Vec::new();
        if let Some(p) = self.pipelines.as_ref() {
            out.push(("manifold-denoise-uniforms", p.uniforms_buf.size()));
            out.push(("manifold-denoise-pass-0", p.pass_bufs[0].size()));
            out.push(("manifold-denoise-pass-1", p.pass_bufs[1].size()));
            out.push(("manifold-denoise-pass-2", p.pass_bufs[2].size()));
        }
        if let Some(t) = self.targets.as_ref() {
            out.push(("manifold-denoise-prev-pos-t", texture_bytes(&t.prev_pos_t.tex)));
            out.push(("manifold-denoise-prev-ids", texture_bytes(&t.prev_ids.tex)));
            out.push(("manifold-denoise-prev-norm-mot", texture_bytes(&t.prev_norm_mot.tex)));
            out.push(("manifold-denoise-hist-diff-0", texture_bytes(&t.hist_diff[0].tex)));
            out.push(("manifold-denoise-hist-diff-1", texture_bytes(&t.hist_diff[1].tex)));
            out.push(("manifold-denoise-moments-0", texture_bytes(&t.moments[0].tex)));
            out.push(("manifold-denoise-moments-1", texture_bytes(&t.moments[1].tex)));
            out.push(("manifold-denoise-hist-spec-0", texture_bytes(&t.hist_spec[0].tex)));
            out.push(("manifold-denoise-hist-spec-1", texture_bytes(&t.hist_spec[1].tex)));
            out.push(("manifold-denoise-key", texture_bytes(&t.key.tex)));
            out.push(("manifold-denoise-atrous-0-diff", texture_bytes(&t.atrous[0].diff.tex)));
            out.push(("manifold-denoise-atrous-0-spec", texture_bytes(&t.atrous[0].spec.tex)));
            out.push(("manifold-denoise-atrous-0-var", texture_bytes(&t.atrous[0].var.tex)));
            out.push(("manifold-denoise-atrous-1-diff", texture_bytes(&t.atrous[1].diff.tex)));
            out.push(("manifold-denoise-atrous-1-spec", texture_bytes(&t.atrous[1].spec.tex)));
            out.push(("manifold-denoise-atrous-1-var", texture_bytes(&t.atrous[1].var.tex)));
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
    /// The accumulated diffuse written this frame (post iteration-0 feedback when filtering):
    /// rgb pre-exposed, a = history length (frames).
    pub history_diff: Option<Vec<[f32; 4]>>,
    /// x, y = first and second moment of diffuse luminance; z = mean sun visibility (`-1` = none
    /// yet); w = second moment of the visibility.
    pub moments: Option<Vec<[f32; 4]>>,
    /// The accumulated specular written this frame: rgb pre-exposed, a = specular history length.
    pub history_spec: Option<Vec<[f32; 4]>>,
    /// The filter's final output: rgb = filtered diffuse (pre-exposed), a = filtered sun visibility
    /// (`-1` = unknown). Equals the accumulate output when `filter_iterations` is 0.
    pub filtered_diff: Option<Vec<[f32; 4]>>,
    /// The filter's final specular.
    pub filtered_spec: Option<Vec<[f32; 4]>>,
    /// x = diffuse luminance variance, y = visibility variance, after the last iteration.
    pub variance: Option<Vec<[f32; 2]>>,
    /// Capture-composition mode: the light pass's albedo (sRGB-encoded rgb) and roughness (a).
    pub albedo_rough: Option<Vec<[f32; 4]>>,
    /// Capture-composition mode: `aux` (rgb = emission and other unfiltered radiance; a = flags).
    pub aux: Option<Vec<[f32; 4]>>,
    /// Capture-composition mode: `sun_term` (rgb = unshadowed sun radiance; a = raw visibility).
    pub sun_term: Option<Vec<[f32; 4]>>,
}

fn decode_rgba32f(raw: &[u8]) -> Vec<[f32; 4]> {
    let f32_at = |b: &[u8], o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    raw.as_chunks::<16>().0.iter().map(|px| [f32_at(px, 0), f32_at(px, 4), f32_at(px, 8), f32_at(px, 12)]).collect()
}

pub(super) fn decode_rgba16f(raw: &[u8]) -> Vec<[f32; 4]> {
    let f16_at = |b: &[u8], o: usize| f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
    raw.as_chunks::<8>().0.iter().map(|px| [f16_at(px, 0), f16_at(px, 2), f16_at(px, 4), f16_at(px, 6)]).collect()
}

pub(super) fn decode_rg16f(raw: &[u8]) -> Vec<[f32; 2]> {
    let f16_at = |b: &[u8], o: usize| f16_to_f32(u16::from_le_bytes(b[o..o + 2].try_into().unwrap()));
    raw.as_chunks::<4>().0.iter().map(|px| [f16_at(px, 0), f16_at(px, 2)]).collect()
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

    /// While capture is on, capture the physical composition's inputs (albedo/roughness, aux, sun
    /// term) instead of the reprojection and raw signals. Tests only.
    #[doc(hidden)]
    pub fn set_denoise_capture_composition(&mut self, on: bool) {
        self.denoise.capture_composition = on;
    }

    /// Update the physical denoiser's runtime tuning parameters, clamping out-of-range values and
    /// keeping the previous value on non-finite inputs.
    #[doc(hidden)]
    pub fn set_denoise_tuning(&mut self, tuning: DenoiseTuning) {
        let cur = self.denoise.tuning;
        let diff_max_len = sanitize_tuning_f32("diff_max_len", tuning.diff_max_len, cur.diff_max_len, 1.0, 255.0);
        let moments_alpha_min =
            sanitize_tuning_f32("moments_alpha_min", tuning.moments_alpha_min, cur.moments_alpha_min, 0.01, 1.0);
        let antilag_k = sanitize_tuning_f32("antilag_k", tuning.antilag_k, cur.antilag_k, 0.0, 100.0);
        let antilag_len = sanitize_tuning_f32(
            "antilag_len",
            tuning.antilag_len,
            cur.antilag_len.min(diff_max_len),
            1.0,
            diff_max_len,
        );
        let spec_len_smooth =
            sanitize_tuning_f32("spec_len_smooth", tuning.spec_len_smooth, cur.spec_len_smooth, 1.0, 255.0);
        let spec_len_rough =
            sanitize_tuning_f32("spec_len_rough", tuning.spec_len_rough, cur.spec_len_rough, 1.0, 255.0);
        let virtual_max_rough =
            sanitize_tuning_f32("virtual_max_rough", tuning.virtual_max_rough, cur.virtual_max_rough, 0.0, 1.0);
        let spec_antilag_k =
            sanitize_tuning_f32("spec_antilag_k", tuning.spec_antilag_k, cur.spec_antilag_k, 0.0, 100.0);
        let filter_iterations = tuning.filter_iterations.min(3);
        let sigma_luminance =
            sanitize_tuning_f32("sigma_luminance", tuning.sigma_luminance, cur.sigma_luminance, 1.0e-4, 1000.0);
        let sigma_visibility =
            sanitize_tuning_f32("sigma_visibility", tuning.sigma_visibility, cur.sigma_visibility, 1.0e-4, 1000.0);
        let normal_power = sanitize_tuning_f32("normal_power", tuning.normal_power, cur.normal_power, 1.0e-4, 1000.0);
        let shading_normal_power = sanitize_tuning_f32(
            "shading_normal_power",
            tuning.shading_normal_power,
            cur.shading_normal_power,
            1.0e-4,
            1000.0,
        );
        let plane_sigma_px =
            sanitize_tuning_f32("plane_sigma_px", tuning.plane_sigma_px, cur.plane_sigma_px, 1.0e-4, 1000.0);
        let short_history_len =
            sanitize_tuning_f32("short_history_len", tuning.short_history_len, cur.short_history_len, 1.0e-4, 1000.0);
        let spec_min_rough = sanitize_tuning_f32("spec_min_rough", tuning.spec_min_rough, cur.spec_min_rough, 0.0, 1.0);
        let sigma_spec_rel =
            sanitize_tuning_f32("sigma_spec_rel", tuning.sigma_spec_rel, cur.sigma_spec_rel, 1.0e-4, 10.0);
        self.denoise.tuning = DenoiseTuning {
            diff_max_len,
            moments_alpha_min,
            antilag_k,
            antilag_len,
            spec_len_smooth,
            spec_len_rough,
            virtual_max_rough,
            spec_antilag_k,
            filter_iterations,
            sigma_luminance,
            sigma_visibility,
            normal_power,
            shading_normal_power,
            plane_sigma_px,
            short_history_len,
            spec_min_rough,
            sigma_spec_rel,
        };
    }

    /// Current runtime tuning parameters of the physical denoiser.
    #[doc(hidden)]
    pub fn denoise_tuning(&self) -> DenoiseTuning {
        self.denoise.tuning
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
        let (reprojection, raw_diff, raw_spec, albedo_rough, aux, sun_term) = match targets.capture.as_ref() {
            Some(c) if self.denoise.last_capture_mode == 1 => (
                Some(decode_rgba32f(&read_texture(device, queue, &c.reproj.tex, w, h, 16))),
                Some(decode_rgba16f(&read_texture(device, queue, &c.raw_diff.tex, w, h, 8))),
                Some(decode_rgba16f(&read_texture(device, queue, &c.raw_spec.tex, w, h, 8))),
                None,
                None,
                None,
            ),
            Some(c) if self.denoise.last_capture_mode == 2 => (
                None,
                None,
                None,
                Some(decode_rgba32f(&read_texture(device, queue, &c.reproj.tex, w, h, 16))),
                Some(decode_rgba16f(&read_texture(device, queue, &c.raw_diff.tex, w, h, 8))),
                Some(decode_rgba16f(&read_texture(device, queue, &c.raw_spec.tex, w, h, 8))),
            ),
            _ => (None, None, None, None, None, None),
        };
        let (history_diff, moments, history_spec, filtered_diff, filtered_spec, variance) =
            if self.denoise.hist_frame == Some(last.frame_index) {
                let d_idx = self.denoise.diff_read;
                let h_idx = self.denoise.hist_read;
                let hd = decode_rgba16f(&read_texture(device, queue, &targets.hist_diff[d_idx].tex, w, h, 8));
                let mom = decode_rgba16f(&read_texture(device, queue, &targets.moments[h_idx].tex, w, h, 8));
                let hs = decode_rgba16f(&read_texture(device, queue, &targets.hist_spec[h_idx].tex, w, h, 8));
                let (fd, fs, var) = if let Some(k) = self.denoise.last_atrous {
                    (
                        Some(decode_rgba16f(&read_texture(device, queue, &targets.atrous[k].diff.tex, w, h, 8))),
                        Some(decode_rgba16f(&read_texture(device, queue, &targets.atrous[k].spec.tex, w, h, 8))),
                        Some(decode_rg16f(&read_texture(device, queue, &targets.atrous[k].var.tex, w, h, 4))),
                    )
                } else {
                    let fd: Vec<[f32; 4]> = hd.iter().zip(&mom).map(|(d, m)| [d[0], d[1], d[2], m[2]]).collect();
                    (Some(fd), Some(hs.clone()), None)
                };
                (Some(hd), Some(mom), Some(hs), fd, fs, var)
            } else {
                (None, None, None, None, None, None)
            };
        Some(DenoiseReadback {
            width: w,
            height: h,
            reprojection,
            raw_diff,
            raw_spec,
            history_diff,
            moments,
            history_spec,
            filtered_diff,
            filtered_spec,
            variance,
            albedo_rough,
            aux,
            sun_term,
        })
    }
}

#[cfg(test)]
#[path = "denoise_tests.rs"]
mod tests;
