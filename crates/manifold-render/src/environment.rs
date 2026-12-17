//! Prefiltered physical environment map, GPU GGX prefilter passes, and per-frame sky cache.

use crate::atmosphere::{Atmosphere, AtmosphereParams, PHYSICAL_SOURCE_SIZE};
use crate::env::{EnvUniforms, sun_disc_radiance};
use crate::env_map::{
    ENV_SH_HEIGHT, ENV_SH_WIDTH, EnvironmentMap, GRADIENT_SOURCE_HEIGHT, GRADIENT_SOURCE_WIDTH, PreparedEnvironment,
    gradient_sky_source,
};
use crate::passes::PassCtx;
use crate::{Renderer, ShadingModel};
use bytemuck::{Pod, Zeroable};
use manifold_core::world::{Backdrop, SkyModel, SkySettings};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Instant;

/// Environment map level-0 width.
pub const ENV_MAP_WIDTH: u32 = 2048;
/// Environment map level-0 height.
pub const ENV_MAP_HEIGHT: u32 = 1024;
/// Full mip chain length (`2048x1024` down to `1x1`).
pub const ENV_MAP_MIPS: u32 = 12;
/// Base GGX alpha step (`4 * pi / 2048`); level `m` (1..=8) has alpha `min(ENV_ALPHA_PER_TEXEL * 2^m, 1)`.
pub const ENV_ALPHA_PER_TEXEL: f32 = 4.0 * std::f32::consts::PI / (ENV_MAP_WIDTH as f32);
/// Number of GGX-prefiltered mip levels (levels `1..=8`; levels `9..=11` use solid-angle 2x2 box reduction).
pub const ENV_GGX_LEVELS: u32 = 8;
/// Fixed Hammersley sample count per texel for GGX prefiltering.
pub const ENV_PREFILTER_SAMPLES: u32 = 64;
/// Target maximum value stored in the `Rgba16Float` environment map.
pub const ENV_STORE_TARGET: f32 = 32_768.0;
/// Angular change in sun direction (radians; 0.1 deg) before rebuilding the physical sky source.
pub const SUN_REBUILD_ANGLE: f32 = 0.001_745_33;

const ENV_PARAM_STRIDE: u64 = 256;
const ENV_PARAM_BUFFER_BYTES: u64 = ENV_PARAM_STRIDE * (ENV_MAP_MIPS as u64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct EnvPassParams {
    a: [f32; 4],
    b: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<EnvPassParams>() == 32);

/// WGSL source for the environment-map resample and prefilter passes.
pub(crate) const ENV_PREFILTER_WGSL: &str = include_str!("env_prefilter.wgsl");

/// The physical environment map: `2048 x 1024` `Rgba16Float`, 12 mip levels, and one view per level.
#[doc(hidden)]
pub struct EnvMapTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub levels: Vec<wgpu::TextureView>,
}

impl EnvMapTexture {
    /// Total allocated texture footprint across all 12 mip levels (`22,369,624` bytes).
    pub const BYTES: u64 = 22_369_624;

    pub fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("environment map"),
            size: wgpu::Extent3d { width: ENV_MAP_WIDTH, height: ENV_MAP_HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: ENV_MAP_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("environment map full view"),
            ..Default::default()
        });
        let mut levels = Vec::with_capacity(ENV_MAP_MIPS as usize);
        for m in 0..ENV_MAP_MIPS {
            levels.push(texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("environment map mip view"),
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            }));
        }
        Self { texture, view, levels }
    }
}

/// Environment map sampler: repeat `u`, clamp-to-edge `v` and `w`, linear mag/min/mip filters.
pub fn env_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("manifold-env-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

/// The two environment-map upload pipelines (`fs_env_resample` + `fs_env_prefilter`) and their layouts.
#[doc(hidden)]
pub struct EnvPrefilter {
    resample_bgl: wgpu::BindGroupLayout,
    prefilter_bgl: wgpu::BindGroupLayout,
    resample_pipe: wgpu::RenderPipeline,
    prefilter_pipe: wgpu::RenderPipeline,
    params_buf: wgpu::Buffer,
    sampler: wgpu::Sampler,
}

impl EnvPrefilter {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_timed(device).0
    }

    fn new_timed(device: &wgpu::Device) -> (Self, f64, f64) {
        let t0 = Instant::now();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-env-prefilter-wgsl"),
            source: wgpu::ShaderSource::Wgsl(ENV_PREFILTER_WGSL.into()),
        });
        let t_naga = Instant::now();

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(std::mem::size_of::<EnvPassParams>() as u64),
            },
            count: None,
        };

        let resample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-env-resample-bgl"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let prefilter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-env-prefilter-bgl"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let resample_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-env-resample-pl"),
            bind_group_layouts: &[Some(&resample_bgl)],
            immediate_size: 0,
        });
        let prefilter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-env-prefilter-pl"),
            bind_group_layouts: &[Some(&prefilter_bgl)],
            immediate_size: 0,
        });

        let color_target = Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba16Float,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });

        let resample_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-env-resample-pipe"),
            layout: Some(&resample_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_env"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_env_resample"),
                compilation_options: Default::default(),
                targets: std::slice::from_ref(&color_target),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let prefilter_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-env-prefilter-pipe"),
            layout: Some(&prefilter_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_env"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_env_prefilter"),
                compilation_options: Default::default(),
                targets: std::slice::from_ref(&color_target),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("environment upload params"),
            size: ENV_PARAM_BUFFER_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = env_sampler(device);
        let t_end = Instant::now();

        let naga_ms = (t_naga - t0).as_secs_f64() * 1000.0;
        let pipe_ms = (t_end - t_naga).as_secs_f64() * 1000.0;
        (Self { resample_bgl, prefilter_bgl, resample_pipe, prefilter_pipe, params_buf, sampler }, naga_ms, pipe_ms)
    }

    /// Upload `source` (in file units or cd/m2) and record the level-0 resample pass plus all 11
    /// prefilter passes into `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source: &EnvironmentMap,
        yaw: f32,
        store_scale: f32,
        target: &EnvMapTexture,
    ) {
        let sw = source.width();
        let sh = source.height();
        let mut rgba = Vec::with_capacity((sw as usize) * (sh as usize));
        for &[r, g, b] in source.texels() {
            rgba.push([r, g, b, 1.0f32]);
        }

        let src_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-env-source"),
            size: wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&rgba),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(sw * 16), rows_per_image: Some(sh) },
            wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
        );
        let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut param_bytes = [0u8; ENV_PARAM_BUFFER_BYTES as usize];
        let yaw_clean = if yaw.is_finite() { yaw } else { 0.0 };
        let scale_clean = if store_scale.is_finite() && store_scale >= 0.0 { store_scale } else { 0.0 };

        let p0 = EnvPassParams {
            a: [yaw_clean / std::f32::consts::TAU, scale_clean, 0.0, 0.0],
            b: [sw, sh, ENV_MAP_WIDTH, ENV_MAP_HEIGHT],
        };
        param_bytes[0..32].copy_from_slice(bytemuck::bytes_of(&p0));

        for m in 1..ENV_MAP_MIPS {
            let tw = (ENV_MAP_WIDTH >> m).max(1);
            let th = (ENV_MAP_HEIGHT >> m).max(1);
            let alpha_inc = if m <= ENV_GGX_LEVELS {
                let a_cur = (ENV_ALPHA_PER_TEXEL * ((1u32 << m) as f32)).min(1.0);
                let a_prev = if m == 1 { 0.0 } else { (ENV_ALPHA_PER_TEXEL * ((1u32 << (m - 1)) as f32)).min(1.0) };
                (a_cur * a_cur - a_prev * a_prev).max(0.0).sqrt()
            } else {
                0.0
            };
            let pm = EnvPassParams { a: [alpha_inc, 0.0, 0.0, 0.0], b: [ENV_PREFILTER_SAMPLES, 0, tw, th] };
            let off = (m as usize) * (ENV_PARAM_STRIDE as usize);
            param_bytes[off..off + 32].copy_from_slice(bytemuck::bytes_of(&pm));
        }
        queue.write_buffer(&self.params_buf, 0, &param_bytes);

        let param_size = NonZeroU64::new(std::mem::size_of::<EnvPassParams>() as u64);

        // Pass 0: resample CPU source into level 0.
        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-env-resample-bg"),
            layout: &self.resample_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params_buf,
                        offset: 0,
                        size: param_size,
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&src_view) },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-env-resample"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.levels[0],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.resample_pipe);
            pass.set_bind_group(0, &bg0, &[]);
            pass.draw(0..3, 0..1);
        }

        // Passes 1..12: prefilter each level from level m - 1.
        for m in 1..ENV_MAP_MIPS {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("manifold-env-prefilter-bg"),
                layout: &self.prefilter_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.params_buf,
                            offset: u64::from(m) * ENV_PARAM_STRIDE,
                            size: param_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&target.levels[(m - 1) as usize]),
                    },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-env-prefilter"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.levels[m as usize],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.prefilter_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UploadKey {
    pub source_revision: u64,
    pub yaw_bits: u32,
    pub scale_bits: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SunOverride {
    FromSettings,
    Given { dir: [f32; 3], radiance: [f32; 3], lux: f32, radius: f32 },
    Off,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SkyFrame {
    pub sh: [[f32; 3]; 9],
    pub ground: [f32; 4],
    pub model_code: u32,
    pub sun: SunOverride,
    pub upload: Option<UploadKey>,
}

/// Snapshot of the sky and sun fields written to `EnvUniforms` on the last physical frame.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyFrameInfo {
    pub sh: [[f32; 3]; 9],
    pub ground: [f32; 4],
    pub model_code: u32,
    pub sun_dir: [f32; 3],
    pub sun_radius: f32,
    pub sun_radiance: [f32; 3],
    pub sun_lux: f32,
}

#[derive(Clone)]
enum SkySource {
    Owned(Arc<EnvironmentMap>),
    Prepared(Arc<PreparedEnvironment>),
}

impl SkySource {
    fn as_map(&self) -> &EnvironmentMap {
        match self {
            Self::Owned(m) => m.as_ref(),
            Self::Prepared(p) => &p.base,
        }
    }
}

fn sanitize_ground_albedo(albedo: [f32; 3]) -> [f32; 3] {
    [
        if albedo[0].is_finite() { albedo[0].clamp(0.0, 1.0) } else { 0.3 },
        if albedo[1].is_finite() { albedo[1].clamp(0.0, 1.0) } else { 0.3 },
        if albedo[2].is_finite() { albedo[2].clamp(0.0, 1.0) } else { 0.3 },
    ]
}

fn compute_store_scale(map: &EnvironmentMap) -> f32 {
    let max_val = map.max_value().max(1.0e-20);
    (ENV_STORE_TARGET / max_val).min(1.0)
}

fn gradient_key(sky: &SkySettings) -> [u32; 17] {
    [
        sky.zenith_color[0].to_bits(),
        sky.zenith_color[1].to_bits(),
        sky.zenith_color[2].to_bits(),
        sky.horizon_color[0].to_bits(),
        sky.horizon_color[1].to_bits(),
        sky.horizon_color[2].to_bits(),
        sky.sun_dir[0].to_bits(),
        sky.sun_dir[1].to_bits(),
        sky.sun_dir[2].to_bits(),
        sky.sun_color[0].to_bits(),
        sky.sun_color[1].to_bits(),
        sky.sun_color[2].to_bits(),
        sky.sun_intensity.to_bits(),
        sky.sun_illuminance_lux.to_bits(),
        sky.ground_albedo[0].to_bits(),
        sky.ground_albedo[1].to_bits(),
        sky.ground_albedo[2].to_bits(),
    ]
}

fn rot_z_unit(dir: [f32; 3], yaw: f32) -> [f32; 3] {
    let (s, c) = yaw.sin_cos();
    let x = dir[0] * c - dir[1] * s;
    let y = dir[0] * s + dir[1] * c;
    let z = dir[2];
    let len = (x * x + y * y + z * z).sqrt();
    if len > 1.0e-12 && len.is_finite() { [x / len, y / len, z / len] } else { [0.0, 0.0, 1.0] }
}

#[derive(Clone, Copy, Debug)]
struct PhysicalKey {
    params: AtmosphereParams,
    sun_dir_built: [f32; 3],
    lux_bits: u32,
}

fn atmosphere_params_bits(p: AtmosphereParams) -> [u32; 4] {
    [
        p.turbidity.to_bits(),
        p.ground_albedo[0].to_bits(),
        p.ground_albedo[1].to_bits(),
        p.ground_albedo[2].to_bits(),
    ]
}

fn sanitize_physical_sun_dir(dir: [f32; 3], warned: &mut bool) -> [f32; 3] {
    let finite = dir.iter().all(|v| v.is_finite());
    if finite {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len > 1.0e-12 && len.is_finite() {
            return [dir[0] / len, dir[1] / len, dir[2] / len];
        }
    }
    if !*warned {
        *warned = true;
        eprintln!("manifold-render: zero or non-finite SkySettings::sun_dir replaced with default (warned once)");
    }
    let def = SkySettings::default().sun_dir;
    let len = (def[0] * def[0] + def[1] * def[1] + def[2] * def[2]).sqrt().max(1.0e-12);
    [def[0] / len, def[1] / len, def[2] / len]
}

/// Per-renderer physical sky state cached across frames inside `EnvState`.
#[derive(Default)]
pub(crate) struct SkyCache {
    map: Option<Arc<PreparedEnvironment>>,
    map_revision: u64,
    loaded_map_revision: u64,
    backdrop: Option<Backdrop>,
    backdrop_revision: u64,
    /// The shared backdrop last handed to `sync_backdrop` (`None`: none, or never synced).
    synced_backdrop: Option<Arc<Backdrop>>,
    gradient_key: Option<[u32; 17]>,
    atmosphere: Option<(AtmosphereParams, Atmosphere)>,
    physical_key: Option<PhysicalKey>,
    source: Option<SkySource>,
    source_revision: u64,
    source_kind: SkyModel,
    composited: Option<Arc<EnvironmentMap>>,
    composited_key: Option<(u64, u64, u32, u32)>,
    active_revision: u64,
    store_scale: f32,
    sh_source: [[f32; 3]; 9],
    sh_key: (u64, u32),
    warned_stylised: bool,
    warned_no_map: bool,
    warned_intensity: bool,
    warned_bad_sun_dir: bool,
    frame: Option<SkyFrame>,
    last_info: Option<SkyFrameInfo>,
}

impl SkyCache {
    pub(crate) fn set_map(&mut self, map: Option<Arc<PreparedEnvironment>>) {
        self.map = map;
        self.map_revision = self.map_revision.wrapping_add(1);
    }

    pub(crate) fn set_backdrop(&mut self, backdrop: Option<Backdrop>) {
        if self.backdrop != backdrop {
            self.backdrop = backdrop;
            self.backdrop_revision = self.backdrop_revision.wrapping_add(1);
        }
    }

    /// `set_backdrop` when `backdrop` is not the `Arc` (or the `None`) synced last: one pointer
    /// comparison per call, the image is cloned and compared only when it changes.
    pub(crate) fn sync_backdrop(&mut self, backdrop: Option<&Arc<Backdrop>>) {
        let same = match (&self.synced_backdrop, backdrop) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if !same {
            self.synced_backdrop = backdrop.cloned();
            self.set_backdrop(backdrop.map(|b| Backdrop::clone(b)));
        }
    }

    pub(crate) fn frame(&self) -> Option<&SkyFrame> {
        self.frame.as_ref()
    }

    pub(crate) fn last_info(&self) -> Option<SkyFrameInfo> {
        self.last_info
    }

    pub(crate) fn source_map(&self) -> Option<&EnvironmentMap> {
        self.composited.as_deref().or_else(|| self.source.as_ref().map(SkySource::as_map))
    }

    /// Update sky, sun, ground, and model-flag fields in `u` for one frame before uploading
    /// `EnvUniforms`. In stylised mode only emits a one-time warning if physical sky settings or a
    /// map are active, leaving `u` untouched.
    pub(crate) fn apply(&mut self, u: &mut EnvUniforms, sky: &SkySettings, physical: bool) {
        if !physical {
            if (sky.model != SkyModel::Gradient || self.map.is_some()) && !self.warned_stylised {
                self.warned_stylised = true;
                eprintln!("manifold-render: SkyModel and environment maps are ignored in stylised mode (warned once)");
            }
            return;
        }

        let ground_albedo = sanitize_ground_albedo(sky.ground_albedo);
        if !sky.enabled {
            let frame = SkyFrame {
                sh: [[0.0; 3]; 9],
                ground: [ground_albedo[0], ground_albedo[1], ground_albedo[2], 0.0],
                model_code: 0,
                sun: SunOverride::Off,
                upload: None,
            };
            self.write_to_uniforms(u, frame);
            return;
        }

        // Resolve effective sky model.
        let effective = match sky.model {
            SkyModel::Gradient => SkyModel::Gradient,
            SkyModel::Map => {
                if self.map.is_some() {
                    SkyModel::Map
                } else {
                    if !self.warned_no_map {
                        self.warned_no_map = true;
                        eprintln!(
                            "manifold-render: SkyModel::Map requested with no map set (call Renderer::set_environment_map); falling back to Gradient (warned once)"
                        );
                    }
                    SkyModel::Gradient
                }
            }
            SkyModel::Physical => SkyModel::Physical,
        };

        // Ensure source map is current (and keep physical sun parameters when effective == Physical).
        let mut physical_sun = None;
        let mut effective_ground_albedo = ground_albedo;
        let mut base_changed = false;
        match effective {
            SkyModel::Gradient => {
                let key = gradient_key(sky);
                if self.source.is_none() || self.source_kind != SkyModel::Gradient || self.gradient_key != Some(key) {
                    let src = Arc::new(gradient_sky_source(sky, GRADIENT_SOURCE_WIDTH, GRADIENT_SOURCE_HEIGHT));
                    self.store_scale = compute_store_scale(&src);
                    self.source = Some(SkySource::Owned(src));
                    self.source_kind = SkyModel::Gradient;
                    self.gradient_key = Some(key);
                    self.source_revision = self.source_revision.wrapping_add(1);
                    base_changed = true;
                }
            }
            SkyModel::Physical => {
                let params = AtmosphereParams::from_sky(sky);
                effective_ground_albedo = params.ground_albedo;
                let need_atm = self
                    .atmosphere
                    .as_ref()
                    .is_none_or(|(p, _)| atmosphere_params_bits(*p) != atmosphere_params_bits(params));
                if need_atm {
                    self.atmosphere = Some((params, Atmosphere::new(params)));
                }
                let atm = &self.atmosphere.as_ref().unwrap().1;
                let sun_dir = sanitize_physical_sun_dir(sky.sun_dir, &mut self.warned_bad_sun_dir);
                let lux = if sky.sun_illuminance_lux.is_finite() && sky.sun_illuminance_lux >= 0.0 {
                    sky.sun_illuminance_lux
                } else {
                    SkySettings::default().sun_illuminance_lux
                };
                let cos_thresh = SUN_REBUILD_ANGLE.cos();
                let need_source = self.source.is_none()
                    || self.source_kind != SkyModel::Physical
                    || self.physical_key.as_ref().is_none_or(|k| {
                        atmosphere_params_bits(k.params) != atmosphere_params_bits(params)
                            || k.lux_bits != lux.to_bits()
                            || (sun_dir[0] * k.sun_dir_built[0]
                                + sun_dir[1] * k.sun_dir_built[1]
                                + sun_dir[2] * k.sun_dir_built[2])
                                < cos_thresh
                    });
                if need_source {
                    let e_toa = atm.toa_illuminance(lux);
                    let src = Arc::new(
                        atm.sky_view(sun_dir, e_toa).to_equirect(PHYSICAL_SOURCE_SIZE.0, PHYSICAL_SOURCE_SIZE.1),
                    );
                    self.store_scale = compute_store_scale(&src);
                    self.source = Some(SkySource::Owned(src));
                    self.source_kind = SkyModel::Physical;
                    self.physical_key = Some(PhysicalKey { params, sun_dir_built: sun_dir, lux_bits: lux.to_bits() });
                    self.source_revision = self.source_revision.wrapping_add(1);
                    base_changed = true;
                }
                let radius = if sky.sun_angular_radius.is_finite() {
                    sky.sun_angular_radius.clamp(1.0e-4, 0.2)
                } else {
                    0.00465
                };
                let s = atm.sun(sun_dir, lux, radius);
                physical_sun =
                    Some(SunOverride::Given { dir: s.dir, radiance: s.radiance, lux: s.illuminance_lux, radius });
            }
            SkyModel::Map => {
                if self.source.is_none()
                    || self.source_kind != SkyModel::Map
                    || self.loaded_map_revision != self.map_revision
                {
                    let prep = Arc::clone(self.map.as_ref().unwrap());
                    self.store_scale = compute_store_scale(&prep.base);
                    self.source = Some(SkySource::Prepared(prep));
                    self.source_kind = SkyModel::Map;
                    self.loaded_map_revision = self.map_revision;
                    self.source_revision = self.source_revision.wrapping_add(1);
                    base_changed = true;
                }
            }
        }

        let yaw = if effective == SkyModel::Map && sky.map_yaw.is_finite() {
            if sky.map_yaw == 0.0 { 0.0 } else { sky.map_yaw }
        } else {
            0.0
        };

        let intensity = match effective {
            SkyModel::Map => {
                if sky.map_intensity.is_finite() {
                    sky.map_intensity.max(0.0)
                } else {
                    if !self.warned_intensity {
                        self.warned_intensity = true;
                        eprintln!(
                            "manifold-render: non-finite SkySettings::map_intensity replaced with 1.0 (warned once)"
                        );
                    }
                    1.0
                }
            }
            SkyModel::Gradient | SkyModel::Physical => 1.0,
        };

        // Composite optional cylindrical backdrop over the sky source in root frame / cd/m2.
        let (upload_yaw, effective_intensity) = if let Some(ref bd) = self.backdrop {
            let ckey = (self.source_revision, self.backdrop_revision, yaw.to_bits(), intensity.to_bits());
            if self.composited_key != Some(ckey) {
                let base_map = self.source.as_ref().unwrap().as_map();
                let comp = Arc::new(base_map.composite_backdrop_with_transform(bd, yaw, intensity));
                self.store_scale = compute_store_scale(&comp);
                self.composited = Some(comp);
                self.composited_key = Some(ckey);
                self.active_revision = self.active_revision.wrapping_add(1);
            }
            (0.0f32, 1.0f32)
        } else {
            if self.composited.is_some() {
                self.composited = None;
                self.composited_key = None;
                self.store_scale = compute_store_scale(self.source.as_ref().unwrap().as_map());
                self.active_revision = self.active_revision.wrapping_add(1);
            } else if base_changed {
                self.active_revision = self.active_revision.wrapping_add(1);
            }
            (yaw, intensity)
        };

        // Recompute L2 SH only when active source revision or upload yaw changes.
        let sh_key = (self.active_revision, upload_yaw.to_bits());
        if self.sh_key != sh_key {
            self.sh_source = if let Some(ref comp) = self.composited {
                comp.box_resample(ENV_SH_WIDTH, ENV_SH_HEIGHT).sh9(0.0)
            } else {
                match self.source.as_ref().unwrap() {
                    SkySource::Owned(src) => src.box_resample(ENV_SH_WIDTH, ENV_SH_HEIGHT).sh9(0.0),
                    SkySource::Prepared(prep) => prep.small.sh9(upload_yaw),
                }
            };
            self.sh_key = sh_key;
        }

        let mut sh = [[0.0f32; 3]; 9];
        for i in 0..9 {
            sh[i] = [
                self.sh_source[i][0] * effective_intensity,
                self.sh_source[i][1] * effective_intensity,
                self.sh_source[i][2] * effective_intensity,
            ];
        }

        let decode = if self.store_scale > 0.0 { effective_intensity / self.store_scale } else { 0.0 };
        let ground = [
            effective_ground_albedo[0],
            effective_ground_albedo[1],
            effective_ground_albedo[2],
            decode,
        ];

        let (model_code, sun) = match effective {
            SkyModel::Gradient => (0u32, SunOverride::FromSettings),
            SkyModel::Physical => (1u32, physical_sun.unwrap()),
            SkyModel::Map => {
                let prep = self.map.as_ref().unwrap();
                let sun = if let Some(s) = prep.sun {
                    let dir = rot_z_unit(s.dir, yaw);
                    let e = [
                        s.illuminance[0] * intensity,
                        s.illuminance[1] * intensity,
                        s.illuminance[2] * intensity,
                    ];
                    let lux = 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2];
                    let radius = if sky.sun_angular_radius.is_finite() {
                        sky.sun_angular_radius.clamp(1.0e-4, 0.2)
                    } else {
                        0.00465
                    };
                    let disc_scale = sun_disc_radiance(1.0, radius);
                    let radiance = [e[0] * disc_scale, e[1] * disc_scale, e[2] * disc_scale];
                    SunOverride::Given { dir, radiance, lux, radius }
                } else {
                    SunOverride::Off
                };
                (2u32, sun)
            }
        };

        let upload = Some(UploadKey {
            source_revision: self.active_revision,
            yaw_bits: upload_yaw.to_bits(),
            scale_bits: self.store_scale.to_bits(),
        });
        let frame = SkyFrame { sh, ground, model_code, sun, upload };
        self.write_to_uniforms(u, frame);
    }

    fn write_to_uniforms(&mut self, u: &mut EnvUniforms, frame: SkyFrame) {
        for i in 0..9 {
            u.sky_sh[i] = [frame.sh[i][0], frame.sh[i][1], frame.sh[i][2], 0.0];
        }
        u.ground = frame.ground;
        u.flags[0] = frame.model_code;
        match frame.sun {
            SunOverride::Given { dir, radiance, lux, radius } => {
                u.sun_dir_radius = [dir[0], dir[1], dir[2], radius];
                u.sun_radiance = [radiance[0], radiance[1], radiance[2], lux];
            }
            SunOverride::Off => {
                u.sun_radiance = [0.0; 4];
            }
            SunOverride::FromSettings => {}
        }
        self.frame = Some(frame);
        self.last_info = Some(SkyFrameInfo {
            sh: frame.sh,
            ground: frame.ground,
            model_code: frame.model_code,
            sun_dir: [u.sun_dir_radius[0], u.sun_dir_radius[1], u.sun_dir_radius[2]],
            sun_radius: u.sun_dir_radius[3],
            sun_radiance: [u.sun_radiance[0], u.sun_radiance[1], u.sun_radiance[2]],
            sun_lux: u.sun_radiance[3],
        });
    }
}

pub(crate) struct Environment {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    map: Option<EnvMapTexture>,
    prefilter: Option<EnvPrefilter>,
    uploaded: Option<UploadKey>,
    upload_count: u64,
}

impl Environment {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-env-map"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = env_sampler(device);
        Self { _tex: tex, view, sampler, map: None, prefilter: None, uploaded: None, upload_count: 0 }
    }

    pub(crate) fn view(&self) -> &wgpu::TextureView {
        self.map.as_ref().map_or(&self.view, |m| &m.view)
    }

    pub(crate) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    pub(crate) fn encode_upload(&mut self, ctx: &mut PassCtx<'_>) {
        if ctx.shading != ShadingModel::Physical {
            return;
        }
        let (Some(prefilter), Some(map)) = (&self.prefilter, &self.map) else {
            return;
        };
        let Some(frame) = ctx.env.sky.frame() else {
            return;
        };
        let Some(key) = frame.upload else {
            return;
        };
        if self.uploaded == Some(key) {
            return;
        }
        let Some(source) = ctx.env.sky.source_map() else {
            return;
        };
        prefilter.encode(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            source,
            f32::from_bits(key.yaw_bits),
            f32::from_bits(key.scale_bits),
            map,
        );
        self.uploaded = Some(key);
        self.upload_count += 1;
    }

    pub(crate) fn create_pipelines(&mut self, device: &wgpu::Device) -> (f64, f64) {
        if self.map.is_some() && self.prefilter.is_some() {
            return (0.0, 0.0);
        }
        let mut naga_ms = 0.0;
        let mut pipe_ms = 0.0;
        if self.prefilter.is_none() {
            let (prefilter, n, p) = EnvPrefilter::new_timed(device);
            self.prefilter = Some(prefilter);
            naga_ms = n;
            pipe_ms = p;
        }
        if self.map.is_none() {
            self.map = Some(EnvMapTexture::new(device));
        }
        (naga_ms, pipe_ms)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        let mut out = Vec::new();
        if let Some(map) = &self.map {
            out.push(("environment map", crate::memory::texture_bytes(&map.texture)));
        } else {
            out.push(("manifold-env-map", crate::memory::texture_bytes(&self._tex)));
        }
        if let Some(prefilter) = &self.prefilter {
            out.push(("environment upload params", prefilter.params_buf.size()));
        }
        out
    }

    pub(crate) fn upload_count(&self) -> u64 {
        self.upload_count
    }

    pub(crate) fn map_texture(&self) -> Option<&EnvMapTexture> {
        self.map.as_ref()
    }
}

impl Renderer {
    /// Physical mode, `SkyModel::Map`: set the prepared environment map (`None` clears it so `Map`
    /// falls back to the gradient). Share one `Arc` between views; uploaded on the next physical
    /// frame.
    pub fn set_environment_map(&mut self, map: Option<Arc<PreparedEnvironment>>) {
        self.env.sky.set_map(map);
    }

    /// Physical mode: set an optional cylindrical horizon [`Backdrop`] composited over the sky
    /// source before GGX prefiltering and SH projection (`None` clears it). Ignored in stylised
    /// mode.
    pub fn set_backdrop(&mut self, backdrop: Option<Backdrop>) {
        self.env.sky.set_backdrop(backdrop);
    }

    /// [`Renderer::set_backdrop`] for a backdrop shared by several views and offered every frame
    /// (`GameSession::backdrop()`; the app calls this for each view's renderer): nothing happens
    /// while `backdrop` is the same `Arc` (or `None`) as at the last call, so it costs one
    /// pointer comparison per frame. A backdrop set with [`Renderer::set_backdrop`] stays until
    /// the synced value changes.
    pub fn sync_backdrop(&mut self, backdrop: Option<&Arc<Backdrop>>) {
        self.env.sky.sync_backdrop(backdrop);
    }

    /// Number of GPU environment-map prefilter uploads recorded since creation.
    #[doc(hidden)]
    pub fn environment_upload_count(&self) -> u64 {
        self.environment.upload_count()
    }

    /// Sky and sun fields written to `EnvUniforms` on the last physical frame (`None` before the
    /// first physical frame; stylised frames leave it unchanged).
    #[doc(hidden)]
    pub fn last_sky_frame(&self) -> Option<SkyFrameInfo> {
        self.env.sky.last_info()
    }

    /// Access the renderer's physical environment map texture once prepared (for GPU tests).
    #[doc(hidden)]
    pub fn environment_map_texture(&self) -> Option<&EnvMapTexture> {
        self.environment.map_texture()
    }
}
