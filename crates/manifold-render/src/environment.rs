//! Prefiltered physical environment map, GPU GGX prefilter passes, and per-frame sky cache.

use crate::atmosphere::{Atmosphere, AtmosphereParams};
use crate::env::{EnvUniforms, sun_disc_radiance};
use crate::env_map::{
    ENV_SH_HEIGHT, ENV_SH_WIDTH, EnvironmentMap, GRADIENT_SOURCE_HEIGHT, GRADIENT_SOURCE_WIDTH, PreparedEnvironment,
    gradient_sky_source,
};
use crate::passes::PassCtx;
use crate::sky_build::{
    CompositeJob, CompositeResult, PendingBuild, PhysicalKey, Polled, SkyBuildJob, SkyBuildResult, SkyJob,
    SkyJobResult, SkyUpdate, backdrop_sky_scale, compute_store_scale, run_composite, run_job,
};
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
    /// GPU objects [`Self::encode_reusing`] keeps between uploads.
    reuse: std::sync::Mutex<Option<PrefilterReuse>>,
}

/// The source texture, its bind group, the staging texels and the 11 prefilter bind groups of
/// the last [`EnvPrefilter::encode_reusing`] call. They depend only on the source size and the
/// target texture, so a moving sun reuses all of them.
struct PrefilterReuse {
    source_size: (u32, u32),
    source_tex: wgpu::Texture,
    resample_bg: wgpu::BindGroup,
    target: wgpu::Texture,
    prefilter_bgs: Vec<wgpu::BindGroup>,
    rgba: Vec<[f32; 4]>,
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
        let reuse = std::sync::Mutex::new(None);
        (
            Self { resample_bgl, prefilter_bgl, resample_pipe, prefilter_pipe, params_buf, sampler, reuse },
            naga_ms,
            pipe_ms,
        )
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
        let mut rgba = Vec::new();
        let src_tex = self.create_source_texture(device, source.width(), source.height());
        Self::write_source(queue, &src_tex, source, &mut rgba);
        self.write_params(queue, source.width(), source.height(), yaw, store_scale);
        let bg0 = self.resample_bind_group(device, &src_tex);
        let bgs = self.prefilter_bind_groups(device, target);
        self.record_passes(encoder, target, &bg0, &bgs);
    }

    /// [`Self::encode`], keeping the source texture, the staging texels and every bind group for
    /// the next call (they are rebuilt only when the source size or `target` changes). Record at
    /// most one such upload per submitted encoder: the source texels are written through the
    /// queue, so two uploads in one submission would both read the later source.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_reusing(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        source: &EnvironmentMap,
        yaw: f32,
        store_scale: f32,
        target: &EnvMapTexture,
    ) {
        let mut guard = self.reuse.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let size = (source.width(), source.height());
        let fits = guard.as_ref().is_some_and(|r| r.source_size == size && r.target == target.texture);
        if !fits {
            let rgba = guard.take().map(|r| r.rgba).unwrap_or_default();
            let source_tex = self.create_source_texture(device, size.0, size.1);
            let resample_bg = self.resample_bind_group(device, &source_tex);
            let prefilter_bgs = self.prefilter_bind_groups(device, target);
            *guard = Some(PrefilterReuse {
                source_size: size,
                source_tex,
                resample_bg,
                target: target.texture.clone(),
                prefilter_bgs,
                rgba,
            });
        }
        let reuse = guard.as_mut().expect("reuse state was just filled");
        Self::write_source(queue, &reuse.source_tex, source, &mut reuse.rgba);
        self.write_params(queue, size.0, size.1, yaw, store_scale);
        self.record_passes(encoder, target, &reuse.resample_bg, &reuse.prefilter_bgs);
    }

    fn create_source_texture(&self, device: &wgpu::Device, sw: u32, sh: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-env-source"),
            size: wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn write_source(queue: &wgpu::Queue, src_tex: &wgpu::Texture, source: &EnvironmentMap, rgba: &mut Vec<[f32; 4]>) {
        let sw = source.width();
        let sh = source.height();
        rgba.clear();
        rgba.reserve((sw as usize) * (sh as usize));
        for &[r, g, b] in source.texels() {
            rgba.push([r, g, b, 1.0f32]);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(rgba),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(sw * 16), rows_per_image: Some(sh) },
            wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
        );
    }

    fn write_params(&self, queue: &wgpu::Queue, sw: u32, sh: u32, yaw: f32, store_scale: f32) {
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
    }

    /// Bind group of pass 0 (resample the CPU source into level 0).
    fn resample_bind_group(&self, device: &wgpu::Device, src_tex: &wgpu::Texture) -> wgpu::BindGroup {
        let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-env-resample-bg"),
            layout: &self.resample_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params_buf,
                        offset: 0,
                        size: NonZeroU64::new(std::mem::size_of::<EnvPassParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&src_view) },
            ],
        })
    }

    /// Bind groups of passes 1..12 (level `m` reads level `m - 1`), index `m - 1`.
    fn prefilter_bind_groups(&self, device: &wgpu::Device, target: &EnvMapTexture) -> Vec<wgpu::BindGroup> {
        (1..ENV_MAP_MIPS)
            .map(|m| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("manifold-env-prefilter-bg"),
                    layout: &self.prefilter_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &self.params_buf,
                                offset: u64::from(m) * ENV_PARAM_STRIDE,
                                size: NonZeroU64::new(std::mem::size_of::<EnvPassParams>() as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&target.levels[(m - 1) as usize]),
                        },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                })
            })
            .collect()
    }

    fn record_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &EnvMapTexture,
        bg0: &wgpu::BindGroup,
        bgs: &[wgpu::BindGroup],
    ) {
        // Pass 0: resample CPU source into level 0.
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
            pass.set_bind_group(0, bg0, &[]);
            pass.draw(0..3, 0..1);
        }

        // Passes 1..12: prefilter each level from level m - 1.
        for m in 1..ENV_MAP_MIPS {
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
            pass.set_bind_group(0, &bgs[(m - 1) as usize], &[]);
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

/// Height (z of the unit direction) at or below which the physical light shaders use no direct
/// light: a sun or moon lower than this lights nothing, and the moon takes the direct-light slot
/// from a sun this low. One value for the renderer's moon hand-over, the fog-shafts test and the
/// CPU reference's sun ([`crate::reference::ref_sun_from_settings`]), so they cannot drift.
pub(crate) const DIRECT_LIGHT_MIN_Z: f32 = 0.01;
/// Largest angular radius (radians) of the sun or moon under physical shading; larger values are
/// clamped to it ([`crate::atmosphere::Atmosphere::sun`], [`crate::night_sky`], the sun below).
pub(crate) const PHYSICAL_SUN_RADIUS_MAX: f32 = 0.2;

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

/// The sun of the physical-mode gradient sky as the light on its cloud sheet: the direction and
/// per-channel illuminance of the sun block already written to `u` (`None` when it is off or
/// too low for the shaders to light anything).
fn gradient_cloud_light(u: &EnvUniforms) -> Option<crate::clouds::CloudLight> {
    let [r, g, b, lux] = u.sun_radiance;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if !(lux > 0.0 && y > 0.0 && u.sun_dir_radius[2] > DIRECT_LIGHT_MIN_Z) {
        return None;
    }
    let k = lux / y;
    Some(crate::clouds::CloudLight {
        dir: [u.sun_dir_radius[0], u.sun_dir_radius[1], u.sun_dir_radius[2]],
        illuminance: [r * k, g * k, b * k],
    })
}

/// `sun` dimmed by the cloud in front of it (`SkySettings::clouds`, `shade_sun`).
fn shade_direct_light(sun: SunOverride, sky: &SkySettings, u: &EnvUniforms) -> SunOverride {
    let (dir, radiance, lux, radius) = match sun {
        SunOverride::Given { dir, radiance, lux, radius } => (dir, radiance, lux, radius),
        SunOverride::FromSettings => (
            [u.sun_dir_radius[0], u.sun_dir_radius[1], u.sun_dir_radius[2]],
            [u.sun_radiance[0], u.sun_radiance[1], u.sun_radiance[2]],
            u.sun_radiance[3],
            u.sun_dir_radius[3],
        ),
        SunOverride::Off => return sun,
    };
    let shade = crate::clouds::light_shade(&sky.clouds, dir);
    if shade >= 1.0 {
        return sun;
    }
    SunOverride::Given { dir, radiance: radiance.map(|v| v * shade), lux: lux * shade, radius }
}

fn rot_z_unit(dir: [f32; 3], yaw: f32) -> [f32; 3] {
    let (s, c) = yaw.sin_cos();
    let x = dir[0] * c - dir[1] * s;
    let y = dir[0] * s + dir[1] * c;
    let z = dir[2];
    let len = (x * x + y * y + z * z).sqrt();
    if len > 1.0e-12 && len.is_finite() { [x / len, y / len, z / len] } else { [0.0, 0.0, 1.0] }
}

/// The unit sun direction the physical model uses for `dir`, and whether `dir` (zero or
/// non-finite) was replaced by the default direction.
pub(crate) fn physical_sun_dir(dir: [f32; 3]) -> ([f32; 3], bool) {
    let finite = dir.iter().all(|v| v.is_finite());
    if finite {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len > 1.0e-12 && len.is_finite() {
            return ([dir[0] / len, dir[1] / len, dir[2] / len], false);
        }
    }
    let def = SkySettings::default().sun_dir;
    let len = (def[0] * def[0] + def[1] * def[1] + def[2] * def[2]).sqrt().max(1.0e-12);
    ([def[0] / len, def[1] / len, def[2] / len], true)
}

fn sanitize_physical_sun_dir(dir: [f32; 3], warned: &mut bool) -> [f32; 3] {
    let (dir, replaced) = physical_sun_dir(dir);
    if replaced && !*warned {
        *warned = true;
        eprintln!("manifold-render: zero or non-finite SkySettings::sun_dir replaced with default (warned once)");
    }
    dir
}

/// The sun illuminance (lux) the physical model uses for `lux`: itself when finite and not
/// negative, else the default (100,000).
pub(crate) fn physical_sun_lux(lux: f32) -> f32 {
    if lux.is_finite() && lux >= 0.0 { lux } else { SkySettings::default().sun_illuminance_lux }
}

/// The sun's angular radius the physical model uses for `radius`: clamped to
/// `1e-4..=`[`PHYSICAL_SUN_RADIUS_MAX`], and `0.00465` (the real sun) when not finite.
pub(crate) fn physical_sun_radius(radius: f32) -> f32 {
    if radius.is_finite() { radius.clamp(1.0e-4, PHYSICAL_SUN_RADIUS_MAX) } else { 0.00465 }
}

/// The one direct light of a physical frame, before cloud shading: the sun (`sun_dir`, `lux` and
/// `radius` as [`physical_sun_dir`], [`physical_sun_lux`] and [`physical_sun_radius`] give them),
/// or the moon (`SkySettings::moon`) once the sun gives none: no light left after the
/// atmosphere, or lower than [`DIRECT_LIGHT_MIN_Z`], where the shaders drop it. The CPU reference
/// ([`crate::reference::ref_sun_from_settings`]) calls this too.
pub(crate) fn physical_direct_light(
    atm: &Atmosphere,
    moon: &manifold_core::world::MoonSettings,
    sun_dir: [f32; 3],
    lux: f32,
    radius: f32,
) -> SunOverride {
    let s = atm.sun(sun_dir, lux, radius);
    if (s.illuminance_lux <= 0.0 || sun_dir[2] <= DIRECT_LIGHT_MIN_Z)
        && let Some((m, moon_radius)) = crate::night_sky::moon_direct(atm, moon)
    {
        return SunOverride::Given { dir: m.dir, radiance: m.radiance, lux: m.illuminance_lux, radius: moon_radius };
    }
    SunOverride::Given { dir: s.dir, radiance: s.radiance, lux: s.illuminance_lux, radius }
}

struct Prebuilt {
    composited: Option<crate::sky_build::BuiltComposite>,
    sh: [[f32; 3]; 9],
}

/// Per-renderer physical sky state cached across frames inside `EnvState`.
#[derive(Default)]
pub(crate) struct SkyCache {
    map: Option<Arc<PreparedEnvironment>>,
    map_revision: u64,
    loaded_map_revision: u64,
    backdrop: Option<Arc<Backdrop>>,
    backdrop_revision: u64,
    gradient_key: Option<[u32; 17]>,
    gradient_clouds: Option<crate::clouds::CloudKey>,
    atmosphere: Option<(AtmosphereParams, Arc<Atmosphere>)>,
    physical_key: Option<PhysicalKey>,
    update: SkyUpdate,
    /// The background job in flight (at most one: a build or a backdrop composite).
    pending: Option<PendingBuild>,
    /// A cancelled background job that may still be finishing its current step; no new job
    /// starts until it has ended.
    draining: Option<PendingBuild>,
    /// A finished background build that the next physical frame swaps in.
    ready: Option<Box<SkyBuildResult>>,
    /// A finished background backdrop composite that the next physical frame swaps in.
    ready_composite: Option<Box<CompositeResult>>,
    /// Set when a worker thread could not be started or died: builds stay on the render thread.
    background_failed: bool,
    /// Background builds started since creation.
    background_builds: u64,
    /// Background backdrop composites started since creation.
    background_composites: u64,
    /// Composite and SH a build made for the source installed this frame.
    prebuilt: Option<Prebuilt>,
    source: Option<SkySource>,
    source_revision: u64,
    source_kind: SkyModel,
    composited: Option<Arc<EnvironmentMap>>,
    composited_key: Option<(u64, u64, u32, u32)>,
    /// Scale the sky had under the backdrop in `composited` (`SkyModel::Physical`: the quantised
    /// live-over-built sun illuminance; other models: their intensity).
    composited_scale: f32,
    active_revision: u64,
    store_scale: f32,
    sh_source: [[f32; 3]; 9],
    sh_key: (u64, u32),
    warned_no_map: bool,
    warned_intensity: bool,
    warned_bad_sun_dir: bool,
    frame: Option<SkyFrame>,
    last_info: Option<SkyFrameInfo>,
}

impl SkyCache {
    pub(crate) fn set_map(&mut self, map: Option<Arc<PreparedEnvironment>>) {
        // The map already in use (the same `Arc`, or none again) is not uploaded a second time.
        let same = match (&self.map, &map) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if same {
            return;
        }
        self.map = map;
        self.map_revision = self.map_revision.wrapping_add(1);
    }

    pub(crate) fn set_backdrop(&mut self, backdrop: Option<Arc<Backdrop>>) {
        let same = match (&self.backdrop, &backdrop) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        if !same {
            self.backdrop = backdrop;
            self.backdrop_revision = self.backdrop_revision.wrapping_add(1);
        }
    }

    pub(crate) fn set_update(&mut self, update: SkyUpdate) {
        self.update = update;
    }

    pub(crate) fn update(&self) -> SkyUpdate {
        self.update
    }

    /// Block until the background build in flight (if any) is done; the next physical frame swaps
    /// it in. Returns whether a build was waited for or was already waiting.
    pub(crate) fn wait_pending(&mut self) -> bool {
        if let Some(pending) = self.pending.take() {
            match pending.wait() {
                Some(res) => self.store_result(res),
                None => self.background_failed = true,
            }
        }
        self.ready.is_some() || self.ready_composite.is_some()
    }

    /// Whether a background job is running or its result is waiting to be swapped in.
    pub(crate) fn update_pending(&self) -> bool {
        self.pending.is_some() || self.ready.is_some() || self.ready_composite.is_some()
    }

    fn store_result(&mut self, res: SkyJobResult) {
        match res {
            SkyJobResult::Build(res) => self.ready = Some(res),
            SkyJobResult::Composite(res) => self.ready_composite = Some(res),
        }
    }

    /// Take the result of the background job in flight if it is done.
    fn poll_pending(&mut self) {
        if let Some(pending) = &self.pending {
            match pending.poll() {
                Polled::Ready(res) => {
                    self.pending = None;
                    self.store_result(res);
                }
                Polled::Running => {}
                Polled::Lost => {
                    self.pending = None;
                    self.background_failed = true;
                }
            }
        }
    }

    /// Drop the background job in flight and any result waiting. The worker stops at its next
    /// step; until it has, no other background job starts.
    fn cancel_background(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.cancel();
            self.draining = Some(pending);
        }
        self.ready = None;
        self.ready_composite = None;
    }

    /// Whether a new background job may start now: none in flight, none still draining.
    fn worker_free(&mut self) -> bool {
        if self.pending.is_some() {
            return false;
        }
        if let Some(draining) = &self.draining {
            if matches!(draining.poll(), Polled::Running) {
                return false;
            }
            self.draining = None;
        }
        true
    }

    /// Start `job` in the background. `Err` hands it back when no thread could be started (the
    /// cache then stays on the render thread).
    fn spawn_job(&mut self, job: SkyJob) -> Result<(), Box<SkyJob>> {
        match PendingBuild::spawn(job) {
            Ok(pending) => {
                self.pending = Some(pending);
                Ok(())
            }
            Err(job) => {
                self.background_failed = true;
                Err(job)
            }
        }
    }

    fn physical_job(&self, key: PhysicalKey) -> SkyBuildJob {
        let atmosphere = self
            .atmosphere
            .as_ref()
            .filter(|(p, _)| {
                crate::sky_build::atmosphere_params_bits(*p) == crate::sky_build::atmosphere_params_bits(key.params)
            })
            .map(|(_, a)| Arc::clone(a));
        let backdrop = self.backdrop.as_ref().map(|b| (Arc::clone(b), self.backdrop_revision));
        SkyBuildJob { key, atmosphere, backdrop }
    }

    fn install_physical(&mut self, res: SkyBuildResult) {
        self.atmosphere = Some((res.key.params, res.atmosphere));
        self.store_scale = res.store_scale;
        self.source = Some(SkySource::Owned(res.source));
        self.source_kind = SkyModel::Physical;
        self.physical_key = Some(res.key);
        self.source_revision = self.source_revision.wrapping_add(1);
        self.prebuilt = Some(Prebuilt { composited: res.composited, sh: res.sh });
    }

    /// Make `res` the backdrop composite in use; returns its SH.
    fn install_composite(&mut self, res: CompositeResult) -> [[f32; 3]; 9] {
        self.store_scale = res.store_scale;
        self.composited = Some(res.map);
        self.composited_scale = res.sky_scale;
        self.composited_key = Some((res.source_revision, res.backdrop_revision, 0, res.sky_scale.to_bits()));
        self.active_revision = self.active_revision.wrapping_add(1);
        res.sh
    }

    /// Revision of the sky source (bumped on every rebuild).
    #[cfg(test)]
    pub(crate) fn source_revision(&self) -> u64 {
        self.source_revision
    }

    /// Background builds started since creation.
    #[cfg(test)]
    pub(crate) fn background_builds(&self) -> u64 {
        self.background_builds
    }

    /// Background backdrop composites started since creation.
    #[cfg(test)]
    pub(crate) fn background_composites(&self) -> u64 {
        self.background_composites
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
    /// `EnvUniforms`. Stylised mode leaves `u` untouched and says nothing: the sky model and the
    /// environment map are physical-only settings, and a game that supports both shading models
    /// keeps them set.
    pub(crate) fn apply(&mut self, u: &mut EnvUniforms, sky: &SkySettings, physical: bool) {
        if !physical {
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
        let mut physical_intensity = 1.0f32;
        match effective {
            SkyModel::Gradient => {
                self.cancel_background();
                let key = gradient_key(sky);
                let clouds = crate::clouds::CloudKey::from_layer(&sky.clouds);
                if self.source.is_none()
                    || self.source_kind != SkyModel::Gradient
                    || self.gradient_key != Some(key)
                    || self.gradient_clouds != clouds
                {
                    let mut src = gradient_sky_source(sky, GRADIENT_SOURCE_WIDTH, GRADIENT_SOURCE_HEIGHT);
                    if let Some(clouds) = &clouds {
                        crate::clouds::apply_clouds(&mut src, clouds, gradient_cloud_light(u));
                    }
                    let src = Arc::new(src);
                    self.store_scale = compute_store_scale(&src);
                    self.source = Some(SkySource::Owned(src));
                    self.source_kind = SkyModel::Gradient;
                    self.gradient_key = Some(key);
                    self.gradient_clouds = clouds;
                    self.source_revision = self.source_revision.wrapping_add(1);
                    base_changed = true;
                }
            }
            SkyModel::Physical => {
                let params = AtmosphereParams::from_sky(sky);
                effective_ground_albedo = params.ground_albedo;
                let sun_dir = sanitize_physical_sun_dir(sky.sun_dir, &mut self.warned_bad_sun_dir);
                let lux = physical_sun_lux(sky.sun_illuminance_lux);

                // Swap in a finished background build.
                self.poll_pending();
                let first = self.source.is_none() || self.source_kind != SkyModel::Physical;
                if let Some(res) = self.ready.take()
                    && !first
                {
                    self.install_physical(*res);
                    base_changed = true;
                }

                let night = crate::night_sky::NightKey::from_sky(sky);
                let live = PhysicalKey {
                    params,
                    sun_dir_built: sun_dir,
                    built_lux: PhysicalKey::build_lux(lux, &night),
                    night,
                    clouds: crate::clouds::CloudKey::from_layer(&sky.clouds),
                };
                let cos_thresh = SUN_REBUILD_ANGLE.cos();
                let stale = first || self.physical_key.as_ref().is_none_or(|k| k.needs_rebuild(&live, lux, cos_thresh));
                if stale {
                    if first || self.update == SkyUpdate::Blocking || self.background_failed {
                        self.cancel_background();
                        let res = run_job(self.physical_job(live));
                        self.install_physical(res);
                        base_changed = true;
                    } else if self.worker_free() {
                        match self.spawn_job(SkyJob::Build(self.physical_job(live))) {
                            Ok(()) => self.background_builds += 1,
                            Err(job) => {
                                if let SkyJob::Build(job) = *job {
                                    let res = run_job(job);
                                    self.install_physical(res);
                                    base_changed = true;
                                }
                            }
                        }
                    }
                }
                // The sky radiance is linear in the sun's illuminance, so a change of lux rescales
                // the built source (exactly 1 while lux is the value it was built for).
                physical_intensity = self.physical_key.as_ref().map_or(1.0, |k| k.rescale(lux));
                let atm = &self.atmosphere.as_ref().unwrap().1;
                let radius = physical_sun_radius(sky.sun_angular_radius);
                physical_sun = Some(physical_direct_light(atm, &sky.moon, sun_dir, lux, radius));
            }
            SkyModel::Map => {
                self.cancel_background();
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
            SkyModel::Gradient => 1.0,
            SkyModel::Physical => physical_intensity,
        };

        // What a build made for the source installed this frame (used below when it still fits).
        let mut prebuilt = self.prebuilt.take();
        let mut prebuilt_sh: Option<[[f32; 3]; 9]> = None;
        if self.backdrop.is_none() && self.composited.is_none() {
            prebuilt_sh = prebuilt.as_ref().filter(|p| p.composited.is_none()).map(|p| p.sh);
        }

        // Composite optional cylindrical backdrop over the sky source in root frame / cd/m2.
        let (upload_yaw, effective_intensity) = if let Some(bd) = self.backdrop.clone() {
            let physical = effective == SkyModel::Physical;
            // The backdrop does not follow the sun, so the physical sky's scale is baked into the
            // composite, in steps (`backdrop_sky_scale`); the decode factor shows the rest.
            let sky_scale = if physical { backdrop_sky_scale(intensity) } else { intensity };
            let ckey = (self.source_revision, self.backdrop_revision, yaw.to_bits(), sky_scale.to_bits());
            // A finished background composite of the installed source and backdrop.
            if let Some(res) = self.ready_composite.take()
                && physical
                && res.source_revision == self.source_revision
                && res.backdrop_revision == self.backdrop_revision
                && yaw.to_bits() == 0
            {
                prebuilt_sh = Some(self.install_composite(*res));
            }
            if self.composited_key != Some(ckey) {
                // In Background mode a physical sky whose scale alone changed keeps a composite of
                // its source (the one in use, or the one its build made at scale 1) until the
                // worker has made the new one.
                let background =
                    physical && sky_scale > 0.0 && self.update == SkyUpdate::Background && !self.background_failed;
                let current_fits = self.composited.is_some()
                    && self.composited_scale > 0.0
                    && self.composited_key.is_some_and(|(s, b, y, _)| {
                        s == self.source_revision && b == self.backdrop_revision && y == yaw.to_bits()
                    });
                let built = prebuilt
                    .as_mut()
                    .and_then(|p| p.composited.take())
                    .filter(|c| c.backdrop_revision == self.backdrop_revision && yaw.to_bits() == 0);
                if let Some(built) = built
                    && (sky_scale == 1.0 || background)
                {
                    self.store_scale = built.store_scale;
                    self.composited = Some(built.map);
                    self.composited_scale = 1.0;
                    self.composited_key =
                        Some((self.source_revision, self.backdrop_revision, yaw.to_bits(), 1.0f32.to_bits()));
                    self.active_revision = self.active_revision.wrapping_add(1);
                    prebuilt_sh = prebuilt.as_ref().map(|p| p.sh);
                } else if !(background && current_fits) {
                    let base_map = self.source.as_ref().unwrap().as_map();
                    let comp = Arc::new(base_map.composite_backdrop_with_transform(&bd, yaw, sky_scale));
                    self.store_scale = compute_store_scale(&comp);
                    self.composited = Some(comp);
                    self.composited_scale = sky_scale;
                    self.composited_key = Some(ckey);
                    self.active_revision = self.active_revision.wrapping_add(1);
                    prebuilt_sh = None;
                }
                if self.composited_key != Some(ckey)
                    && background
                    && self.worker_free()
                    && let Some(SkySource::Owned(src)) = &self.source
                {
                    let job = CompositeJob {
                        source: Arc::clone(src),
                        source_revision: self.source_revision,
                        backdrop: Arc::clone(&bd),
                        backdrop_revision: self.backdrop_revision,
                        sky_scale,
                    };
                    match self.spawn_job(SkyJob::Composite(job)) {
                        Ok(()) => self.background_composites += 1,
                        Err(job) => {
                            if let SkyJob::Composite(job) = *job {
                                prebuilt_sh = Some(self.install_composite(run_composite(job)));
                            }
                        }
                    }
                }
            }
            // What the composite's sky scale leaves to the decode factor (exactly 1 when the sun
            // illuminance is the one the sky was built at).
            let rest = if physical && self.composited_scale > 0.0 { intensity / self.composited_scale } else { 1.0 };
            (0.0f32, rest)
        } else {
            self.ready_composite = None;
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
            self.sh_source = if let Some(sh) = prebuilt_sh {
                sh
            } else if let Some(ref comp) = self.composited {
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
            SkyModel::Gradient => (0u32, shade_direct_light(SunOverride::FromSettings, sky, u)),
            SkyModel::Physical => (1u32, shade_direct_light(physical_sun.unwrap(), sky, u)),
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
        prefilter.encode_reusing(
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
    /// frame. Setting the `Arc` that is already set does nothing, so it may be called every frame.
    pub fn set_environment_map(&mut self, map: Option<Arc<PreparedEnvironment>>) {
        self.env.sky.set_map(map);
    }

    /// Physical mode: set an optional cylindrical horizon [`Backdrop`] composited over the sky
    /// source before GGX prefiltering and SH projection (`None` clears it). Ignored in stylised
    /// mode.
    pub fn set_backdrop(&mut self, backdrop: Option<Backdrop>) {
        self.env.sky.set_backdrop(backdrop.map(Arc::new));
    }

    /// [`Self::set_backdrop`] for a backdrop that is shared (between views, or with the game that
    /// owns it): the pixels are not copied. The same `Arc` (or `None`) again costs one pointer
    /// comparison, so it may be offered every frame: `manifold-app` does that for every view with
    /// `GameSession::sky_backdrop` (`GameSession::set_backdrop`).
    pub fn set_backdrop_shared(&mut self, backdrop: Option<Arc<Backdrop>>) {
        self.env.sky.set_backdrop(backdrop);
    }

    /// Choose how the physical sky (`SkyModel::Physical`) is rebuilt when the sun moves:
    /// [`SkyUpdate::Blocking`] (the default: inside the frame, deterministic) or
    /// [`SkyUpdate::Background`] (on a worker thread; the sky dome follows a frame or so later,
    /// the direct sun's direction and strength every frame, its colour after a turbidity or
    /// ground-albedo change only when the new sky lands).
    ///
    /// A change of `sun_illuminance_lux` alone rescales the built sky: nothing is rebuilt or
    /// uploaded, unless a backdrop is set (the backdrop keeps its own brightness, so the
    /// composite is remade each time the illuminance has moved 1/32 of an octave, about 2 %, and
    /// uploaded once; in `Background` mode on the worker, showing the old composite rescaled
    /// until then) or a moon or night layer is on (the sky is then rebuilt like after a sun
    /// move).
    pub fn set_sky_update(&mut self, update: SkyUpdate) {
        self.env.sky.set_update(update);
    }

    /// The mode set with [`Self::set_sky_update`].
    pub fn sky_update(&self) -> SkyUpdate {
        self.env.sky.update()
    }

    /// Block until the background sky job in flight (a build or a backdrop composite, if any) is
    /// done, so the next physical frame shows it. Returns whether there is a finished job for
    /// that frame to swap in.
    #[doc(hidden)]
    pub fn wait_sky_update(&mut self) -> bool {
        self.env.sky.wait_pending()
    }

    /// Whether a background sky job (a build or a backdrop composite) is running or waiting to
    /// be swapped in.
    #[doc(hidden)]
    pub fn sky_update_pending(&self) -> bool {
        self.env.sky.update_pending()
    }

    /// Number of GPU environment-map prefilter uploads recorded since creation.
    #[doc(hidden)]
    pub fn environment_upload_count(&self) -> u64 {
        self.environment.upload_count()
    }

    /// Notes about the frames rendered so far with physical shading: one for each stylised-only
    /// sky or fog value (`sun_intensity`, `sun_color`, the sky colours, `fog_color`) that the
    /// level changed while leaving its physical counterpart at the default, so physical shading
    /// ignored it (see `manifold_core::physical_sky_notes`). There is one note per kind of value
    /// (`manifold_core::SkyNoteKind`), naming the first value met, so a value a game animates
    /// gives one note; each is also printed once to stderr.
    pub fn sky_notes(&self) -> &[String] {
        self.env.sky_notes()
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

#[cfg(test)]
#[path = "sky_cache_tests.rs"]
mod sky_cache_tests;
