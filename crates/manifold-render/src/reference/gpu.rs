//! GPU physical-mode renderer for side-by-side comparison against the CPU reference.

use super::translate::RefPose;
use crate::env::F16_SAFE_MAX;
use crate::{
    DEFAULT_PHYSICAL_EV100, DebugView, FlashlightState, FrameScene, GBufferReadback, GpuContext, RayQuality,
    RenderConfig, Renderer, ShadingModel, UpscaleMode, ev100_to_exposure, test_support,
};

/// Configuration for [`render_gpu_linear`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuCompareConfig {
    /// Output and traced size `(width, height)` (`UpscaleMode::Bilinear`).
    pub size: (u32, u32),
    /// Ray quality tier (`High` by default).
    pub quality: RayQuality,
    /// Manual exposure value (`DEFAULT_PHYSICAL_EV100 = 9.0` by default).
    pub ev100: f32,
    /// Number of frames to render (`>= 1`, `64` by default for temporal warm-up).
    pub frames: u32,
}

impl Default for GpuCompareConfig {
    fn default() -> Self {
        Self { size: (1280, 720), quality: RayQuality::High, ev100: DEFAULT_PHYSICAL_EV100, frames: 64 }
    }
}

/// Linear pre-tone-map GPU radiance (cd/m^2) and G-buffer readback from [`render_gpu_linear`].
#[derive(Clone, Debug)]
pub struct GpuLinear {
    pub width: u32,
    pub height: u32,
    /// Resolved HDR colour divided by `pre_exposure`, in linear cd/m^2 (`width * height`).
    pub radiance: Vec<[f32; 3]>,
    /// True where any resolved f16 channel was `>= 0.99 * F16_SAFE_MAX` (`64_350`).
    pub saturated: Vec<bool>,
    /// Primary-hit G-buffer at the same traced resolution.
    pub gbuffer: GBufferReadback,
    /// Pre-exposure factor `P = 1 / (1.2 * 2^ev100)` used by the GPU frame.
    pub pre_exposure: f32,
    /// Number of dynamic lights dropped by the GPU light table on the last frame.
    pub dropped_dynamic_lights: usize,
}

/// Physical pre-exposure factor `P = 1 / (1.2 * 2^ev100)`.
#[inline]
pub fn pre_exposure(ev100: f32) -> f32 {
    ev100_to_exposure(ev100)
}

/// Render `pose` on the GPU in physical mode (`UpscaleMode::Bilinear`, Manual exposure, fog off,
/// no sprites, no flashlight) and return linear cd/m^2 radiance plus G-buffer readback.
pub fn render_gpu_linear(ctx: &GpuContext, pose: &RefPose<'_>, cfg: &GpuCompareConfig) -> Result<GpuLinear, String> {
    if cfg.size.0 == 0 || cfg.size.1 == 0 {
        return Err(format!("gpu compare size must be non-zero, got {}x{}", cfg.size.0, cfg.size.1));
    }
    if cfg.frames == 0 {
        return Err("gpu compare frames must be >= 1, got 0".to_string());
    }
    if !cfg.ev100.is_finite() {
        return Err(format!("gpu compare ev100 must be finite, got {}", cfg.ev100));
    }
    let p = pre_exposure(cfg.ev100);
    if !p.is_finite() || p <= 0.0 {
        return Err(format!("gpu compare ev100 {} produced non-positive pre-exposure {p}", cfg.ev100));
    }

    let rcfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: cfg.quality,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: cfg.size,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, rcfg);
    renderer.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)?;

    // Upload cells, mesh textures, large mesh textures, and material overrides (no VFX/decals).
    renderer.upload_cells(&ctx.device, &ctx.queue, pose.cells);
    if !pose.registry.mesh_textures.is_empty() {
        renderer.upload_mesh_textures(&ctx.device, &ctx.queue, &pose.registry.mesh_textures);
    }
    if !pose.registry.large_mesh_textures.is_empty() {
        renderer.upload_large_mesh_textures(&ctx.device, &ctx.queue, &pose.registry.large_mesh_textures);
    }
    if !pose.registry.custom_pbr_layers.is_empty() {
        renderer.upload_material_overrides(&ctx.device, &ctx.queue, pose.registry);
    }

    let out_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("manifold-reference-gpu"),
        size: wgpu::Extent3d { width: cfg.size.0, height: cfg.size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    renderer.frame_index = 0;
    renderer.prev_camera = None;

    let meshes = pose.meshes.filter(|m| !m.instances.is_empty());
    let post = test_support::manual_exposure(cfg.ev100);
    let flashlight = FlashlightState { enabled: false, ..FlashlightState::default() };

    for frame in 0..cfg.frames {
        let scene = FrameScene {
            world: Some(pose.world),
            camera: pose.camera,
            flashlight,
            sprites: &[],
            meshes,
            dynamic_lights: pose.dynamic_lights,
            sky: pose.sky,
            fog_density: 0.0,
            light_color: pose.light_color,
            time_secs: pose.time_secs,
            post,
            hud: None,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-reference-gpu-enc") });
        renderer.render_frame(&ctx.device, &ctx.queue, &mut enc, &out_view, &scene);
        ctx.queue.submit([enc.finish()]);
    }

    let resolved = renderer
        .read_resolved(&ctx.device, &ctx.queue)
        .ok_or_else(|| "render_gpu_linear: read_resolved returned None".to_string())?;
    let gbuffer = renderer
        .read_gbuffer(&ctx.device, &ctx.queue)
        .ok_or_else(|| "render_gpu_linear: read_gbuffer returned None".to_string())?;
    let dropped_dynamic_lights = renderer.dropped_dynamic_lights();

    let sat_limit = 0.99 * F16_SAFE_MAX;
    let inv_p = 1.0 / p;
    let mut radiance = Vec::with_capacity(resolved.color.len());
    let mut saturated = Vec::with_capacity(resolved.color.len());
    for c in &resolved.color {
        let is_sat = c[0] >= sat_limit || c[1] >= sat_limit || c[2] >= sat_limit;
        saturated.push(is_sat);
        radiance.push([c[0] * inv_p, c[1] * inv_p, c[2] * inv_p]);
    }

    Ok(GpuLinear {
        width: resolved.width,
        height: resolved.height,
        radiance,
        saturated,
        gbuffer,
        pre_exposure: p,
        dropped_dynamic_lights,
    })
}
