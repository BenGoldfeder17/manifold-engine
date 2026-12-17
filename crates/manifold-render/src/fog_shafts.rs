//! Fog light shafts (physical shading): a quarter-resolution pass that finds, for the fog along
//! each primary ray, the fraction the sun reaches, so the resolve pass can shadow the fog's sun
//! glow (`HeightFog::phase_g`). See `fog_shafts.wgsl` for the method.
//!
//! The pass runs only when it can change the picture: physical shading, fog (the physical
//! density: `HeightFog::density` when set, otherwise `fog_density`) with a sun glow, a
//! sun (or moon) above the horizon, ray quality `High` or `Ultra`, and
//! [`crate::RenderConfig::fog_shafts`]. Otherwise the resolve pass is handed a single white texel
//! and applies fog exactly as it did before this pass existed. Its GPU time is counted in
//! `PassId::Probe`. Its pipeline (the whole physical light shader a second time) is compiled
//! with the other physical pipelines in [`crate::Renderer::prepare_physical`] when the settings
//! mean the pass will be used ([`config_wants`]: physical shading, [`crate::RenderConfig::fog_shafts`]
//! and ray quality `High` or `Ultra`), so the first frame with fog does not hitch; otherwise it is
//! compiled the first time a frame needs the pass, and a renderer that never shows shafts (stylised
//! shading, `Low` quality, `fog_shafts` off) never compiles it.
//!
//! Besides surfaces, it traces the pixels the light pass fogs itself: far misses (out to the view
//! range) and sky below the horizon past an open world's edge; the resolve pass then takes the
//! shaded part of their sun glow off again.
//!
//! Each frame's estimate is blended with the previous frame's, reprojected with the G-buffer's
//! motion vectors, in two targets used in turn. The history is dropped on a reset
//! (`FrameScene::reset_history`, a camera that cannot be related to the previous one), a resize,
//! and after a frame without the pass.

use crate::passes::{PassCtx, SharedBindings};
use crate::shading::{ShadingModel, fog_shafts_shader_source, light_layout_entries};
use crate::{DebugView, RayQuality};
use std::time::Instant;

/// The pass traces one pixel of every `FOG_SHAFT_BLOCK x FOG_SHAFT_BLOCK` block.
const FOG_SHAFT_BLOCK: u32 = 4;
/// Format of the fog-shafts targets: `.r` = lit fraction, `.g` = hit distance of the pixel it
/// was traced for (lets the next frame reject history across depth edges).
const FOG_SHAFT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// Format of the white texel bound when there is no target or no history.
const FOG_SHAFT_OFF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Light-pass bindings the fog-shafts module binds (the walk, the G-buffer with its motion, the
/// environment uniforms and the blue noise).
const SHAFT_LIGHT_INDICES: &[u32] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 29,
];
/// The previous frame's target (`t_shaft_hist` in `fog_shafts.wgsl`), above the light range.
const SHAFT_HISTORY_BINDING: u32 = 32;

struct ShaftPipelines {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::RenderPipeline,
}

/// The two targets the pass writes in turn.
struct ShaftTargets {
    textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    size: (u32, u32),
}

pub(crate) struct FogShafts {
    pipelines: Option<ShaftPipelines>,
    targets: Option<ShaftTargets>,
    /// The target the last run wrote; the other one is written next.
    current: usize,
    /// One white texel: "all of the fog is lit", bound when the pass does not run, and as the
    /// history when there is none.
    white: wgpu::Texture,
    white_view: wgpu::TextureView,
    /// Whether the pass ran in the frame being encoded.
    ran: bool,
}

/// Size of the fog-shafts target for a render size.
fn fog_shaft_size(render_size: (u32, u32)) -> (u32, u32) {
    (render_size.0.max(1).div_ceil(FOG_SHAFT_BLOCK), render_size.1.max(1).div_ceil(FOG_SHAFT_BLOCK))
}

/// Whether `config` alone means the pass is used by frames that have fog with a sun glow: physical
/// shading, [`crate::RenderConfig::fog_shafts`], ray quality `High` or `Ultra`, no debug view
/// (the part of [`FogShafts::wanted`] that does not depend on the scene). The pipeline is built
/// ahead of the first frame when this holds.
pub(crate) fn config_wants(config: &crate::RenderConfig) -> bool {
    config.shading == ShadingModel::Physical
        && config.fog_shafts
        && matches!(config.quality, RayQuality::High | RayQuality::Ultra)
        && config.debug_view == DebugView::None
}

/// The shader's test for a direct light that can cast shafts: `sun_root().z > 0.01` (the light
/// pass cuts the direct sun at the same height).
fn sun_is_up(dir: [f32; 3]) -> bool {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    len > 1.0e-6 && dir[2] / len > crate::environment::DIRECT_LIGHT_MIN_Z
}

fn shaft_texture(
    device: &wgpu::Device,
    label: &'static str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl FogShafts {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let white = shaft_texture(device, "manifold-fog-shafts-off", (1, 1), FOG_SHAFT_OFF_FORMAT);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &white,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let white_view = white.create_view(&wgpu::TextureViewDescriptor::default());
        Self { pipelines: None, targets: None, current: 0, white, white_view, ran: false }
    }

    pub(crate) fn create_pipelines(&mut self, device: &wgpu::Device) -> (f64, f64) {
        if self.pipelines.is_some() {
            return (0.0, 0.0);
        }
        let t0 = Instant::now();
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-fog-shafts-wgsl"),
            source: wgpu::ShaderSource::Wgsl(fog_shafts_shader_source().into()),
        });
        let t1 = Instant::now();
        let mut entries: Vec<wgpu::BindGroupLayoutEntry> = light_layout_entries(ShadingModel::Physical)
            .into_iter()
            .filter(|e| SHAFT_LIGHT_INDICES.contains(&e.binding))
            .collect();
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: SHAFT_HISTORY_BINDING,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-fog-shafts-bgl"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-fog-shafts-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-fog-shafts-pipe"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_fog_shafts"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_fog_shafts"),
                compilation_options: Default::default(),
                targets: &[Some(crate::color_target(FOG_SHAFT_FORMAT))],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines = Some(ShaftPipelines { bgl, pipe });
        let t2 = Instant::now();
        ((t1 - t0).as_secs_f64() * 1000.0, (t2 - t1).as_secs_f64() * 1000.0)
    }

    /// Whether this frame has fog whose sun glow can be shadowed, and the settings ask for it.
    fn wanted(&self, ctx: &PassCtx<'_>) -> bool {
        let fog = ctx.sky.height_fog;
        // The density physical fog uses (`env.fog.w`, see `env::fog_block`): the fog's own
        // `density` when the game set one, otherwise the level's `fog_density`.
        let density = fog.density.filter(|d| d.is_finite()).unwrap_or(ctx.fog[3]);
        ctx.shading == ShadingModel::Physical
            && ctx.config.fog_shafts
            && matches!(ctx.config.quality, RayQuality::High | RayQuality::Ultra)
            && ctx.config.debug_view == DebugView::None
            && ctx.sky.enabled
            && density > 0.0
            && fog.phase_g.is_finite()
            && fog.phase_g != 0.0
            && ctx.env.sky.last_info().is_some_and(|s| s.sun_lux > 0.0 && sun_is_up(s.sun_dir))
    }

    /// Record the pass (after the G-buffer pass, before the resolve pass), or mark it as not run.
    pub(crate) fn encode(&mut self, ctx: &mut PassCtx<'_>, shared: &SharedBindings<'_>) {
        let ran_before = self.ran;
        self.ran = false;
        if !self.wanted(ctx) {
            return;
        }
        if self.pipelines.is_none() {
            let _ = self.create_pipelines(ctx.device);
        }
        let size = fog_shaft_size(ctx.render_size);
        let mut history = ran_before && !ctx.reset;
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            let textures = [
                shaft_texture(ctx.device, "manifold-fog-shafts#0", size, FOG_SHAFT_FORMAT),
                shaft_texture(ctx.device, "manifold-fog-shafts#1", size, FOG_SHAFT_FORMAT),
            ];
            let views = [
                textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
                textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
            ];
            self.targets = Some(ShaftTargets { textures, views, size });
            history = false;
        }
        let (Some(pipes), Some(targets)) = (&self.pipelines, &self.targets) else {
            return;
        };
        let write = 1 - self.current;
        let history_view = if history { &targets.views[self.current] } else { &self.white_view };
        let tex = |v| wgpu::BindingResource::TextureView(v);
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-fog-shafts-bg"),
            layout: &pipes.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: shared.cells.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: shared.sprites.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: tex(shared.sprite_atlas) },
                wgpu::BindGroupEntry { binding: 4, resource: shared.mesh_nodes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: shared.mesh_tris.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: shared.mesh_insts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: tex(shared.mesh_tex) },
                wgpu::BindGroupEntry { binding: 12, resource: tex(&ctx.targets.g_pos_t_view) },
                wgpu::BindGroupEntry { binding: 13, resource: tex(&ctx.targets.g_ids_view) },
                wgpu::BindGroupEntry { binding: 14, resource: tex(&ctx.targets.g_norm_mot_view) },
                wgpu::BindGroupEntry { binding: 15, resource: shared.dyn_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: shared.custom_pbr_slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::Sampler(shared.mesh_sampler) },
                wgpu::BindGroupEntry { binding: 19, resource: tex(shared.mesh_tex_large) },
                wgpu::BindGroupEntry { binding: 20, resource: ctx.env.buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: tex(shared.blue_noise) },
                wgpu::BindGroupEntry { binding: 22, resource: tex(shared.mesh_tex_huge) },
                wgpu::BindGroupEntry { binding: 23, resource: shared.mesh_materials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 24, resource: tex(shared.env_map) },
                wgpu::BindGroupEntry { binding: 25, resource: wgpu::BindingResource::Sampler(shared.env_sampler) },
                wgpu::BindGroupEntry { binding: 27, resource: shared.light_profiles.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 29, resource: tex(shared.cell_runs) },
                wgpu::BindGroupEntry { binding: SHAFT_HISTORY_BINDING, resource: tex(history_view) },
            ],
        });
        {
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-fog-shafts"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.views[write],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.current = write;
        self.ran = true;
    }

    /// What the resolve pass binds: this frame's target, or the white texel when the pass did
    /// not run.
    pub(crate) fn resolve_view(&self) -> &wgpu::TextureView {
        match (&self.targets, self.ran) {
            (Some(t), true) => &t.views[self.current],
            _ => &self.white_view,
        }
    }

    /// Whether the pass ran in the last encoded frame.
    pub(crate) fn ran(&self) -> bool {
        self.ran
    }

    /// The target the last frame wrote, when the pass ran.
    fn current_texture(&self) -> Option<&wgpu::Texture> {
        self.targets.as_ref().filter(|_| self.ran).map(|t| &t.textures[self.current])
    }

    /// List every texture this module creates, with `memory::texture_bytes`.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        let mut out = vec![("manifold-fog-shafts-off", crate::memory::texture_bytes(&self.white))];
        if let Some(t) = &self.targets {
            out.push(("manifold-fog-shafts#0", crate::memory::texture_bytes(&t.textures[0])));
            out.push(("manifold-fog-shafts#1", crate::memory::texture_bytes(&t.textures[1])));
        }
        out
    }
}

impl crate::Renderer {
    /// Whether the fog-shafts pipeline is compiled (by [`crate::Renderer::prepare_physical`] when
    /// the settings mean the pass will be used, else by the first frame that runs it).
    #[doc(hidden)]
    pub fn fog_shafts_pipeline_ready(&self) -> bool {
        self.fog_shafts.pipelines.is_some()
    }

    /// Whether the fog-shafts pass ran in the last frame (physical shading, fog with a sun glow,
    /// the sun or moon up, quality `High` or `Ultra`, and `RenderConfig::fog_shafts`).
    #[doc(hidden)]
    pub fn fog_shafts_ran(&self) -> bool {
        self.fog_shafts.ran()
    }

    /// Read the fog-shafts target of the last frame: `(width, height, lit fraction per texel)`,
    /// or `None` when the pass did not run.
    #[doc(hidden)]
    pub fn read_fog_shafts(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<(u32, u32, Vec<f32>)> {
        let tex = self.fog_shafts.current_texture()?;
        let (w, h) = (tex.width(), tex.height());
        let raw = crate::readback::read_texture(device, queue, tex, w, h, 4);
        let lit =
            raw.as_chunks::<4>().0.iter().map(|px| crate::readback::f16_to_f32(u16::from_le_bytes([px[0], px[1]])));
        let lit = lit.collect();
        Some((w, h, lit))
    }
}
