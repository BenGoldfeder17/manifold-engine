//! # Manifold Upscale (`manifold-upscale`)
//!
//! Unified multi-vendor upscaling RHI for **Manifold Engine**:
//! - **NVIDIA GPUs (`0x10DE`)**: Native NGX D3D12 **DLSS Super Resolution & DLAA** when built with
//!   `--features dlss` and `DLSS_SDK` (supports both `x86_64` and `aarch64` Windows!), with
//!   automatic zero-config fallback to WGSL TSR+RCAS.
//! - **AMD GPUs (`0x1002`)**: Cross-vendor **FSR-class Temporal Super Resolution (5-tap Catmull-Rom
//!   + YCoCg variance clipping + closest-depth velocity dilation) + FidelityFX RCAS sharpening**.
//! - **Apple Silicon (`0x106B` / Metal)**: Metal-native TSR+RCAS shader execution with `MetalFX`
//!   preset & scale negotiation on M1/M2/M3/M4+ Apple GPUs.
//! - **Intel (`0x8086`) & Qualcomm (`0x5143`)**: Cross-vendor TSR+RCAS & Bilinear fallback.

#![deny(unsafe_code)]

// The only unsafe code in the engine: D3D12 + NVIDIA NGX FFI, compiled only with the DLSS SDK.
#[allow(unsafe_code)]
pub mod dlss;

use bytemuck::{Pod, Zeroable};
use dlss::DlssBackend;
use serde::{Deserialize, Serialize};

/// Default FidelityFX RCAS sharpening strength in stylised mode.
pub const STYLISED_RCAS_SHARPNESS: f32 = 0.45;
/// Default FidelityFX RCAS sharpening strength in physical mode (paired with strict neighbourhood clamp).
pub const PHYSICAL_RCAS_SHARPNESS: f32 = 0.15;
/// Base temporal history blend factor in stylised mode.
pub const STYLISED_TSR_BLEND_BASE: f32 = 0.90;
/// Base temporal history blend factor in physical mode (accumulating over the denoised signal).
pub const PHYSICAL_TSR_BLEND_BASE: f32 = 0.95;

/// Detected hardware GPU vendor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Apple,
    Intel,
    Qualcomm,
    Other(u32),
}

impl GpuVendor {
    pub fn from_id(vendor_id: u32, backend: wgpu::Backend) -> Self {
        if backend == wgpu::Backend::Metal && (vendor_id == 0 || vendor_id == 0x106B) {
            return Self::Apple;
        }
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x106B => Self::Apple,
            0x8086 => Self::Intel,
            0x5143 => Self::Qualcomm,
            other => Self::Other(other),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Apple => "Apple Silicon",
            Self::Intel => "Intel",
            Self::Qualcomm => "Qualcomm Adreno",
            Self::Other(_) => "Generic GPU",
        }
    }
}

/// Requested upscaler mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscaleMode {
    /// Automatically pick best available upscaler for current vendor (DLSS -> MetalFX/TSR -> TSR+RCAS).
    #[default]
    Auto,
    /// Request NVIDIA DLSS Super Resolution / DLAA (falls back to TSR+RCAS if unavailable).
    Dlss,
    /// Cross-vendor FSR/TSR Temporal Super Resolution + FidelityFX RCAS sharpening.
    TsrRcas,
    /// Request Apple Silicon MetalFX temporal profile (runs Metal-native TSR+RCAS when standalone).
    MetalFx,
    /// Spatial single-frame bilinear + optional RCAS sharpening.
    Bilinear,
}

/// Resolution scaling quality tier matching DLSS / FSR / MetalFX conventions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    /// 1.00x (100% render resolution — DLAA / Native Temporal AA).
    NativeAA,
    /// 1.50x (~66.7% render scale).
    #[default]
    Quality,
    /// 1.70x (~58.8% render scale).
    Balanced,
    /// 2.00x (50.0% render scale).
    Performance,
    /// 3.00x (33.3% render scale).
    UltraPerformance,
}

impl QualityPreset {
    pub fn render_scale(self) -> f32 {
        match self {
            Self::NativeAA => 1.0,
            Self::Quality => 1.0 / 1.5,
            Self::Balanced => 1.0 / 1.7,
            Self::Performance => 0.5,
            Self::UltraPerformance => 1.0 / 3.0,
        }
    }

    /// The preset named `s` (case-insensitive, surrounding spaces ignored): `native` / `dlaa`,
    /// `quality`, `balanced`, `performance`, `ultra` / `ultra_performance`; `None` for anything
    /// else.
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "dlaa" => Some(Self::NativeAA),
            "quality" => Some(Self::Quality),
            "balanced" => Some(Self::Balanced),
            "performance" => Some(Self::Performance),
            "ultra" | "ultra_performance" => Some(Self::UltraPerformance),
            _ => None,
        }
    }

    /// Recommended Halton(2,3) jitter cycle length (`>= 8 * (output / render)^2`).
    pub fn jitter_phase_count(self) -> u32 {
        match self {
            Self::NativeAA => 8,
            Self::Quality => 18,
            Self::Balanced => 24,
            Self::Performance => 32,
            Self::UltraPerformance => 72,
        }
    }
}

/// Truthful per-frame active upscaler backend (never reports `Dlss` unless NGX evaluated that frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActiveUpscaler {
    NvidiaDlss,
    AppleMetalTsr,
    FsrTsrRcas,
    Bilinear,
}

impl ActiveUpscaler {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NvidiaDlss => "NVIDIA DLSS",
            Self::AppleMetalTsr => "Apple Metal TSR+RCAS",
            Self::FsrTsrRcas => "FSR/TSR + RCAS",
            Self::Bilinear => "Bilinear",
        }
    }
}

/// Low-discrepancy Halton(2, 3) sub-pixel jitter in `[-0.5, +0.5]` render pixels.
pub fn halton_jitter(frame_index: u32, phase_count: u32) -> [f32; 2] {
    let idx = (frame_index % phase_count.max(1)) + 1;
    [radical_inverse(idx, 2) - 0.5, radical_inverse(idx, 3) - 0.5]
}

fn radical_inverse(mut n: u32, base: u32) -> f32 {
    let inv_base = 1.0 / base as f32;
    let mut f = inv_base;
    let mut result = 0.0;
    while n > 0 {
        result += (n % base) as f32 * f;
        n /= base;
        f *= inv_base;
    }
    result
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct UpscaleUniforms {
    sizes: [f32; 4],
    params: [f32; 4],
    jitter: [f32; 4],
}

struct ViewHistory {
    output_size: (u32, u32),
    hist_a: wgpu::Texture,
    hist_a_view: wgpu::TextureView,
    hist_b: wgpu::Texture,
    hist_b_view: wgpu::TextureView,
    out_hdr: wgpu::Texture,
    out_hdr_view: wgpu::TextureView,
    ping: bool,
    has_valid_history: bool,
}

impl ViewHistory {
    fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        let mk = |label| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (hist_a, hist_a_view) = mk("manifold-tsr-hist-a");
        let (hist_b, hist_b_view) = mk("manifold-tsr-hist-b");
        let (out_hdr, out_hdr_view) = mk("manifold-upscale-out-hdr");
        Self {
            output_size: size,
            hist_a,
            hist_a_view,
            hist_b,
            hist_b_view,
            out_hdr,
            out_hdr_view,
            ping: false,
            has_valid_history: false,
        }
    }
}

/// Timestamp queries for the passes the next `Upscaler::upscale_view` records: its first pass
/// writes `first_index` at its beginning, its last pass `first_index + 1` at its end. The query set
/// must have room for both (the caller's responsibility; wgpu reports an overrun as a validation error).
#[derive(Clone, Debug)]
pub struct UpscaleTimestamps {
    pub query_set: wgpu::QuerySet,
    pub first_index: u32,
}

fn pass_writes(ts: &Option<UpscaleTimestamps>, begin: bool, end: bool) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    let ts = ts.as_ref()?;
    Some(wgpu::RenderPassTimestampWrites {
        query_set: &ts.query_set,
        beginning_of_pass_write_index: begin.then_some(ts.first_index),
        end_of_pass_write_index: end.then_some(ts.first_index + 1),
    })
}

/// Multi-view upscaler managing NVIDIA DLSS + cross-vendor WGSL TSR & FidelityFX RCAS pipelines.
pub struct Upscaler {
    vendor: GpuVendor,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    pipe_bilinear: wgpu::RenderPipeline,
    pipe_tsr: wgpu::RenderPipeline,
    pipe_rcas: wgpu::RenderPipeline,
    dlss: Option<DlssBackend>,
    views: Vec<Option<ViewHistory>>,
    last_active: ActiveUpscaler,
    timestamps: Option<UpscaleTimestamps>,
    exposure_default: wgpu::Buffer,
    exposure_source: Option<wgpu::Buffer>,
    warned_bad_exposure_source: bool,
    physical_reconstructor: bool,
}

impl Upscaler {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, vendor_id: u32, backend: wgpu::Backend) -> Self {
        let vendor = GpuVendor::from_id(vendor_id, backend);
        let dlss = if backend == wgpu::Backend::Dx12 { DlssBackend::try_new(device, queue, vendor_id) } else { None };

        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-tsr-rcas"),
            source: wgpu::ShaderSource::Wgsl(include_str!("tsr_rcas.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-upscale-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1, true),
                tex_entry(2, false),
                tex_entry(3, false),
                tex_entry(4, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(16),
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-upscale-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let mk_pipe = |label, entry| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &sm,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &sm,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let pipe_bilinear = mk_pipe("manifold-upscale-bilinear", "fs_bilinear");
        let pipe_tsr = mk_pipe("manifold-upscale-tsr", "fs_tsr_accumulate");
        let pipe_rcas = mk_pipe("manifold-upscale-rcas", "fs_rcas_sharpen");

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("manifold-upscale-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-upscale-uniforms"),
            size: std::mem::size_of::<UpscaleUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let exposure_default = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-upscale-exposure-default"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&exposure_default, 0, bytemuck::bytes_of(&[1.0_f32; 4]));

        let default_active = if dlss.is_some() {
            ActiveUpscaler::NvidiaDlss
        } else if vendor == GpuVendor::Apple {
            ActiveUpscaler::AppleMetalTsr
        } else {
            ActiveUpscaler::FsrTsrRcas
        };

        Self {
            vendor,
            bgl,
            sampler,
            uniform_buf,
            pipe_bilinear,
            pipe_tsr,
            pipe_rcas,
            dlss,
            views: Vec::new(),
            last_active: default_active,
            timestamps: None,
            exposure_default,
            exposure_source: None,
            warned_bad_exposure_source: false,
            physical_reconstructor: false,
        }
    }

    pub fn dlss_available(&self) -> bool {
        self.dlss.is_some()
    }

    pub fn vendor(&self) -> GpuVendor {
        self.vendor
    }

    pub fn active_upscaler(&self) -> ActiveUpscaler {
        self.last_active
    }

    /// Timestamp writes for the next `upscale_view` call only (it takes them); `None` clears.
    pub fn set_timestamp_writes(&mut self, writes: Option<UpscaleTimestamps>) {
        self.timestamps = writes;
    }

    /// Select physical-mode reconstructor settings (strict 5-tap RCAS clamp, higher TSR blend
    /// ceiling of `0.95`, and reactive-mask history attenuation from `color.a`). Defaults to
    /// `false` (stylised behaviour).
    pub fn set_physical_reconstructor(&mut self, physical: bool) {
        self.physical_reconstructor = physical;
    }

    /// Whether physical-mode reconstructor settings are active.
    pub fn physical_reconstructor(&self) -> bool {
        self.physical_reconstructor
    }

    /// Recommended RCAS sharpening strength for the active reconstructor mode.
    pub fn default_rcas_sharpness(&self) -> f32 {
        if self.physical_reconstructor { PHYSICAL_RCAS_SHARPNESS } else { STYLISED_RCAS_SHARPNESS }
    }

    /// Uniform buffer supplying `EnvUniforms.exposure` (`vec4<f32>` at offset 0, `.w` = history
    /// scale) to TSR. Persists across frames until replaced; `None` restores the constant
    /// `(1, 1, 1, 1)` default.
    pub fn set_exposure_source(&mut self, source: Option<&wgpu::Buffer>) {
        let valid = match source {
            None => None,
            Some(buf) => {
                if buf.size() < 16 || !buf.usage().contains(wgpu::BufferUsages::UNIFORM) {
                    if !self.warned_bad_exposure_source {
                        self.warned_bad_exposure_source = true;
                        eprintln!(
                            "manifold-upscale: warning: ignoring invalid exposure source buffer \
                             (needs >= 16 bytes and UNIFORM usage; warned once)"
                        );
                    }
                    None
                } else {
                    Some(buf)
                }
            }
        };
        if self.exposure_source.as_ref() != valid {
            self.exposure_source = valid.cloned();
        }
    }

    /// Every texture this upscaler created, for `Renderer::memory_report`: the history targets of
    /// each view slot as `manifold-tsr-hist-a#<slot>`, `manifold-tsr-hist-b#<slot>`,
    /// `manifold-upscale-out-hdr#<slot>`, and DLSS's wrapped output as `manifold-dlss-out` when it
    /// exists. NGX's own allocations are invisible to wgpu and not listed.
    pub fn gpu_textures(&self) -> Vec<(String, &wgpu::Texture)> {
        let mut out = Vec::new();
        for (slot, view) in self.views.iter().enumerate() {
            if let Some(v) = view {
                out.push((format!("manifold-tsr-hist-a#{slot}"), &v.hist_a));
                out.push((format!("manifold-tsr-hist-b#{slot}"), &v.hist_b));
                out.push((format!("manifold-upscale-out-hdr#{slot}"), &v.out_hdr));
            }
        }
        if let Some(dlss) = &self.dlss
            && let Some(tex) = &dlss.wrapped_out
        {
            out.push(("manifold-dlss-out".to_string(), tex));
        }
        out
    }

    /// Every buffer this upscaler created: `manifold-upscale-uniforms` and
    /// `manifold-upscale-exposure-default`.
    pub fn gpu_buffers(&self) -> Vec<(String, &wgpu::Buffer)> {
        vec![
            ("manifold-upscale-uniforms".to_string(), &self.uniform_buf),
            ("manifold-upscale-exposure-default".to_string(), &self.exposure_default),
        ]
    }

    /// Compute optimal internal render resolution for `output_size`, `mode`, and `preset`.
    pub fn compute_render_size(&self, output_size: (u32, u32), mode: UpscaleMode, preset: QualityPreset) -> (u32, u32) {
        let ow = output_size.0.max(1);
        let oh = output_size.1.max(1);
        if matches!(mode, UpscaleMode::Auto | UpscaleMode::Dlss)
            && let Some(dlss) = &self.dlss
            && let Some(sz) = dlss.optimal_render_size(ow, oh, preset)
        {
            return sz;
        }
        let s = preset.render_scale();
        (((ow as f32 * s).round() as u32).max(1), ((oh as f32 * s).round() as u32).max(1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upscale_view<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_slot: usize,
        mode: UpscaleMode,
        preset: QualityPreset,
        sharpness: f32,
        render_size: (u32, u32),
        output_size: (u32, u32),
        jitter: [f32; 2],
        reset_history: bool,
        color_tex: &wgpu::Texture,
        color_view: &wgpu::TextureView,
        depth_tex: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        motion_tex: &wgpu::Texture,
        motion_view: &wgpu::TextureView,
    ) -> &'a wgpu::TextureView {
        let ts = self.timestamps.take();
        if self.views.len() <= view_slot {
            self.views.resize_with(view_slot + 1, || None);
        }
        let needs_alloc = self.views[view_slot].as_ref().is_none_or(|v| v.output_size != output_size);
        if needs_alloc {
            self.views[view_slot] = Some(ViewHistory::new(device, output_size));
        }

        // Try native NVIDIA NGX DLSS when requested & available (single primary view).
        let want_dlss = view_slot == 0 && matches!(mode, UpscaleMode::Auto | UpscaleMode::Dlss);
        if want_dlss
            && let Some(dlss) = &mut self.dlss
            && dlss.ensure_feature(device, render_size, output_size, preset)
            && dlss.evaluate(color_tex, depth_tex, motion_tex, jitter, render_size, reset_history)
            && let Some(wrapped) = &dlss.wrapped_out
        {
            self.last_active = ActiveUpscaler::NvidiaDlss;
            let vh = self.views[view_slot].as_mut().unwrap();
            // TSR history is not updated while DLSS runs; never blend it in after a switch back.
            vh.has_valid_history = false;
            let dlss_view = wrapped.create_view(&wgpu::TextureViewDescriptor::default());
            // Copy/sharpen DLSS output into `vh.out_hdr_view` so downstream post-process reads a uniform view.
            let u = UpscaleUniforms {
                sizes: [
                    output_size.0 as f32,
                    output_size.1 as f32,
                    render_size.0 as f32,
                    render_size.1 as f32,
                ],
                params: [1.0, 0.0, 0.90, 0.0],
                jitter: [0.0; 4],
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("manifold-dlss-passthrough-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dlss_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(motion_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&dlss_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.exposure_source.as_ref().unwrap_or(&self.exposure_default),
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-dlss-blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &vh.out_hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: pass_writes(&ts, true, true),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipe_bilinear);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            return &self.views[view_slot].as_ref().unwrap().out_hdr_view;
        }

        let vh = self.views[view_slot].as_mut().unwrap();
        if mode == UpscaleMode::Bilinear {
            self.last_active = ActiveUpscaler::Bilinear;
            vh.has_valid_history = false;
            let u = UpscaleUniforms {
                sizes: [
                    output_size.0 as f32,
                    output_size.1 as f32,
                    render_size.0 as f32,
                    render_size.1 as f32,
                ],
                params: [0.0, 0.0, 0.0, 1.0],
                jitter: [0.0; 4],
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("manifold-bilinear-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(color_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(motion_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&vh.hist_a_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.exposure_source.as_ref().unwrap_or(&self.exposure_default),
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-upscale-bilinear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &vh.out_hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: pass_writes(&ts, true, true),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipe_bilinear);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            return &self.views[view_slot].as_ref().unwrap().out_hdr_view;
        }

        // Cross-Vendor TSR + AMD FidelityFX RCAS (runs on AMD, Apple Silicon Metal, NVIDIA, Intel).
        self.last_active = if self.vendor == GpuVendor::Apple || mode == UpscaleMode::MetalFx {
            ActiveUpscaler::AppleMetalTsr
        } else {
            ActiveUpscaler::FsrTsrRcas
        };

        let hist_valid = if vh.has_valid_history && !reset_history { 1.0 } else { 0.0 };
        let blend_base = if self.physical_reconstructor { PHYSICAL_TSR_BLEND_BASE } else { STYLISED_TSR_BLEND_BASE };
        let phys_flag = if self.physical_reconstructor { 1.0 } else { 0.0 };
        let u = UpscaleUniforms {
            sizes: [
                output_size.0 as f32,
                output_size.1 as f32,
                render_size.0 as f32,
                render_size.1 as f32,
            ],
            params: [
                hist_valid,
                sharpness.clamp(0.0, 1.0),
                blend_base,
                if reset_history { 1.0 } else { 0.0 },
            ],
            jitter: [jitter[0], jitter[1], phys_flag, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let (prev_hist_view, next_hist_view) =
            if vh.ping { (&vh.hist_b_view, &vh.hist_a_view) } else { (&vh.hist_a_view, &vh.hist_b_view) };

        // Pass A: TSR temporal accumulation -> `next_hist_view`
        let bg_tsr = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-tsr-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(color_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(motion_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(prev_hist_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.exposure_source.as_ref().unwrap_or(&self.exposure_default),
                        offset: 0,
                        size: std::num::NonZeroU64::new(16),
                    }),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-tsr-accumulate"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: next_hist_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: pass_writes(&ts, true, false),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipe_tsr);
            pass.set_bind_group(0, &bg_tsr, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass B: FidelityFX RCAS sharpening `next_hist_view` -> `vh.out_hdr_view`
        let bg_rcas = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-rcas-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(color_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(motion_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(next_hist_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.exposure_source.as_ref().unwrap_or(&self.exposure_default),
                        offset: 0,
                        size: std::num::NonZeroU64::new(16),
                    }),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-rcas-sharpen"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &vh.out_hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: pass_writes(&ts, false, true),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipe_rcas);
            pass.set_bind_group(0, &bg_rcas, &[]);
            pass.draw(0..3, 0..1);
        }

        vh.ping = !vh.ping;
        vh.has_valid_history = true;
        let _ = &vh.hist_a;
        let _ = &vh.hist_b;
        let _ = &vh.out_hdr;
        &self.views[view_slot].as_ref().unwrap().out_hdr_view
    }
}

fn tex_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_jitter_stays_in_subpixel_bounds_for_all_presets() {
        for preset in [
            QualityPreset::NativeAA,
            QualityPreset::Quality,
            QualityPreset::Balanced,
            QualityPreset::Performance,
            QualityPreset::UltraPerformance,
        ] {
            let phases = preset.jitter_phase_count();
            assert!(phases >= 8);
            for f in 0..phases * 2 {
                let j = halton_jitter(f, phases);
                assert!(j[0] >= -0.5 && j[0] <= 0.5);
                assert!(j[1] >= -0.5 && j[1] <= 0.5);
            }
        }
    }

    #[test]
    fn tsr_rcas_shader_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(include_str!("tsr_rcas.wgsl"))
            .unwrap_or_else(|e| panic!("WGSL parse error in tsr_rcas:\n{e}"));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("Naga validation error in tsr_rcas:\n{e:?}"));
    }

    #[test]
    fn upscale_uniforms_match_wgsl_struct_size() {
        let module = naga::front::wgsl::parse_str(include_str!("tsr_rcas.wgsl")).unwrap();
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("UpscaleUniforms"))
            .expect("UpscaleUniforms in WGSL");
        assert_eq!(layouter[handle].size as usize, std::mem::size_of::<UpscaleUniforms>());
    }

    #[test]
    fn vendor_detection_identifies_nvidia_amd_apple_intel() {
        assert_eq!(GpuVendor::from_id(0x10DE, wgpu::Backend::Dx12), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::from_id(0x1002, wgpu::Backend::Vulkan), GpuVendor::Amd);
        assert_eq!(GpuVendor::from_id(0x106B, wgpu::Backend::Metal), GpuVendor::Apple);
        assert_eq!(GpuVendor::from_id(0x8086, wgpu::Backend::Vulkan), GpuVendor::Intel);
    }

    #[test]
    fn physical_reconstructor_constants_match_spec() {
        assert!((STYLISED_RCAS_SHARPNESS - 0.45).abs() < 1.0e-6);
        assert!((PHYSICAL_RCAS_SHARPNESS - 0.15).abs() < 1.0e-6);
        assert!((STYLISED_TSR_BLEND_BASE - 0.90).abs() < 1.0e-6);
        assert!((PHYSICAL_TSR_BLEND_BASE - 0.95).abs() < 1.0e-6);
    }
}
