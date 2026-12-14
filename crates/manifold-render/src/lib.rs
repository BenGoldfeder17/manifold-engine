//! # Manifold Render (`manifold-render`)
//!
//! Multi-vendor GPU Ray Tracer, Edge-Aware Spatial Denoiser, Upscaling Pipeline, and Post-Processor.
//!
//! - **Universal Cross-Vendor Execution**: Runs on **NVIDIA** (DX12 / Vulkan + optional native NGX DLSS),
//!   **AMD** (Vulkan / DX12 + FSR/TSR + FidelityFX RCAS), **Apple Silicon** (Metal + MetalFX-compatible
//!   TSR + RCAS), and **Intel / Qualcomm** within standard `wgpu::Limits::default()` (`32B/sample` MRT).
//! - **Unified Euclidean & Non-Euclidean Ray Tracing**: Traces primary rays, soft area-light shadows,
//!   outdoor directional sun shadows, multi-bounce mirror/glossy reflections, and 1-bounce diffuse GI
//!   across cell portals AND stackless skip-pointer 3D `.glb` mesh BVHs.
//! - **Headless & Verification Ready**: Offscreen PNG rendering, 9 diagnostic G-buffer/lighting debug
//!   views, CPU unfolded map rendering, and pixel-by-pixel CPU-vs-GPU ray-tracer parity verification.

#![forbid(unsafe_code)]

pub mod debug_cpu;
pub mod device;
#[doc(hidden)]
pub mod fixtures;
mod readback;
pub mod shading;
#[doc(hidden)]
pub mod test_support;

pub use debug_cpu::{CpuPrimaryHit, trace_primary_with_meshes};
pub use readback::{GBufferReadback, GBufferSample, ResolvedReadback};

pub use debug_cpu::{render_cpu_preview_png, render_unfolded_map_png};
pub use device::{
    BackendPreference, GpuAdapterReport, GpuContext, SOFTWARE_GPU_ENV, SoftwareGpuPolicy, TEXTURE_LAYERS_ENV,
    build_adapter_report, check_adapter_kind, create_headless_context, create_headless_context_with_storage_limit,
    create_headless_context_with_texture_layers, enumerate_adapters, request_adapter, request_adapter_with_policy,
    required_limits, texture_layers_to_request,
};
pub use manifold_upscale::{ActiveUpscaler, GpuVendor, QualityPreset, UpscaleMode};
pub use shading::{
    CompileTimes, ShadingModel, gbuffer_shader_source_for, light_shader_source_for, physical_mode_support,
    physical_mode_support_for_flags, resolve_shader_source_for,
};

use bytemuck::{Pod, Zeroable};
use manifold_assets::INST_FLAG_VIEWMODEL;
use manifold_assets::{AssetRegistry, DecalLook, builtin_decal_look};
use manifold_assets::{
    AtlasRect, GpuBvhNode, GpuMeshInst, GpuMeshTri, MESH_TEX_SIZE, MeshGpuFrame, decal_atlas, decor_atlas,
    draw_hud_rgba, sprite_atlas,
};
use manifold_core::gpu::GpuCell;
use manifold_core::march::{Surf, march};
use manifold_core::topo::find_relative_xf;
use manifold_core::view::{Camera, GpuSprite, HudState, MAX_SPRITES, PostEffectsState, PostProfile, SpriteInst};
use manifold_core::view::{MAX_DECALS_PER_CELL, MAX_PLACED_DECALS, PlacedDecal};
use manifold_core::world::{SkySettings, World};
use manifold_upscale::{Upscaler, halton_jitter};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Largest level (in cells) the G-buffer can shade correctly: `g_ids.x` keeps 16 bits of the cell id.
pub const MAX_SHADED_CELLS: usize = 1 << 16;

/// Warning text for a level that exceeds [`MAX_SHADED_CELLS`], or `None` when it fits.
pub fn cell_count_warning(cells: usize) -> Option<String> {
    (cells > MAX_SHADED_CELLS).then(|| {
        format!(
            "level has {cells} cells but the G-buffer stores 16-bit cell ids; cells {MAX_SHADED_CELLS}.. \
             will shade with the materials and lights of cell (id % {MAX_SHADED_CELLS})"
        )
    })
}

/// `size` with its height limited to `max_height` (0 = no limit) and its width scaled to keep
/// the aspect (rounded to the nearest pixel). The result is never larger than `size` and never
/// smaller than 1x1; a 0 in `size` counts as 1. `cap_render_size((2560, 1440), 1080)` is
/// `(1920, 1080)`. See [`RenderConfig::max_render_height`].
pub fn cap_render_size(size: (u32, u32), max_height: u32) -> (u32, u32) {
    let (w, h) = (size.0.max(1), size.1.max(1));
    if max_height == 0 || h <= max_height {
        return (w, h);
    }
    // Round to nearest: w * max_height / h, in 64 bits so 4K sizes cannot overflow.
    let scaled = (u64::from(w) * u64::from(max_height) + u64::from(h) / 2) / u64::from(h);
    ((scaled as u32).clamp(1, w), max_height)
}

/// Total G-buffer MRT bytes/sample (`Rgba32Float` 16B + `Rg32Uint` 8B + `Rgba16Float` 8B = 32B).
pub const GBUFFER_BYTES_PER_SAMPLE: u32 = 32;

/// Ray-tracing secondary-ray budget tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RayQuality {
    /// Primary rays + baked portal fill (0 secondary rays).
    Off,
    /// Primary rays + soft area-light shadows & directional sun shadows.
    Low,
    /// Shadows + multi-bounce planar mirror & glossy PBR reflections.
    #[default]
    High,
    /// Shadows + reflections + 1-bounce cosine-weighted diffuse Global Illumination.
    Ultra,
}

impl RayQuality {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::High => 2,
            Self::Ultra => 3,
        }
    }
}

/// Diagnostic buffer visualization mode for LLM inspection & shader debugging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugView {
    #[default]
    None,
    CellId,
    Distance,
    Normal,
    PortalSteps,
    Albedo,
    DiffuseIrradiance,
    SpecularEmissive,
    MotionVectors,
    Depth,
}

impl DebugView {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::None => 0,
            Self::CellId => 1,
            Self::Distance => 2,
            Self::Normal => 3,
            Self::PortalSteps => 4,
            Self::Albedo => 5,
            Self::DiffuseIrradiance => 6,
            Self::SpecularEmissive => 7,
            Self::MotionVectors => 8,
            Self::Depth => 9,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "lit" | "" => Some(Self::None),
            "cell" | "cell_id" => Some(Self::CellId),
            "dist" | "distance" => Some(Self::Distance),
            "norm" | "normal" => Some(Self::Normal),
            "steps" | "portal_steps" => Some(Self::PortalSteps),
            "albedo" => Some(Self::Albedo),
            "diffuse" | "gi" => Some(Self::DiffuseIrradiance),
            "spec" | "specular" | "emissive" => Some(Self::SpecularEmissive),
            "motion" | "mv" => Some(Self::MotionVectors),
            "depth" => Some(Self::Depth),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderConfig {
    pub quality: RayQuality,
    pub upscale_mode: UpscaleMode,
    pub quality_preset: QualityPreset,
    pub rcas_sharpness: f32,
    pub output_size: (u32, u32),
    /// Largest height, in pixels, the frame is traced at (0, the default, means no cap). When
    /// the preset's internal size is taller, it is scaled down to this height keeping its aspect
    /// (see [`cap_render_size`]) and the upscaler brings it to `output_size` as usual. It does
    /// not apply to the debug views or [`UpscaleMode::Bilinear`] (they trace at the output
    /// size), nor when DLSS is available and the mode is `Auto` or `Dlss` (DLSS picks its own
    /// internal size); [`Renderer::render_cap_applies`] says whether it acts. Changing it
    /// resizes the render targets and restarts the temporal history.
    #[serde(default)]
    pub max_render_height: u32,
    pub debug_view: DebugView,
    /// Stylised (default) or physical shading. Physical needs [`Renderer::prepare_physical`] (the
    /// app and `manifold shot --shading physical` call it); without it frames are stylised, warned
    /// once.
    #[serde(default)]
    pub shading: ShadingModel,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Auto,
            quality_preset: QualityPreset::Quality,
            rcas_sharpness: 0.45,
            output_size: (1280, 720),
            max_render_height: 0,
            debug_view: DebugView::None,
            shading: ShadingModel::Stylised,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashlightState {
    pub enabled: bool,
    pub intensity: f32,
    pub range: f32,
    pub spot_cos: f32,
}

impl Default for FlashlightState {
    fn default() -> Self {
        Self { enabled: false, intensity: 2.2, range: 12.0, spot_cos: 0.86 }
    }
}

/// Dynamic colored point or spotlight passed per-frame to [`Renderer::render_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicLightInput {
    pub cell: u32,
    pub pos: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    /// Optional spotlight direction (`[0, 0, 0]` = omnidirectional point light).
    pub spot_dir: [f32; 3],
    pub spot_cos: f32,
}

pub const MAX_GPU_DYN_LIGHTS: usize = 256;

/// Per-frame scene inputs passed to [`Renderer::render_frame`].
pub struct FrameScene<'a> {
    pub world: Option<&'a World>,
    pub camera: Camera,
    pub flashlight: FlashlightState,
    pub sprites: &'a [SpriteInst],
    pub meshes: Option<&'a MeshGpuFrame>,
    pub dynamic_lights: &'a [DynamicLightInput],
    pub sky: SkySettings,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub light_color: [f32; 3],
    pub time_secs: f32,
    pub post: PostEffectsState,
    pub hud: Option<&'a HudState>,
    /// Optional pre-rendered `output_w x output_h x 4` RGBA8 UI overlay (from `manifold-ui`).
    /// When set, composites directly instead of calling `draw_hud_rgba`.
    pub hud_overlay_rgba: Option<&'a [u8]>,
    /// Revision of `hud_overlay_rgba` (e.g. `UiController::overlay_revision`): the renderer
    /// skips the upload when its overlay texture already holds this revision, and uploads only
    /// `hud_overlay_dirty` when it holds the one before. `None` uploads the overlay every frame.
    pub hud_overlay_revision: Option<u64>,
    /// Rectangles `[x, y, w, h]` of `hud_overlay_rgba` changed since revision - 1 (e.g.
    /// `UiController::overlay_dirty_rects`); `None` = all of it.
    pub hud_overlay_dirty: Option<&'a [[u32; 4]]>,
    pub reset_history: bool,
    /// Local player whose view this is (split-screen; 0 otherwise): sprites owned by this
    /// player (`SpriteInst::owner`, e.g. its own body) are skipped right in front of the
    /// camera.
    pub view_player: u8,
}

impl Default for FrameScene<'_> {
    fn default() -> Self {
        Self {
            world: None,
            camera: Camera::default(),
            flashlight: FlashlightState::default(),
            sprites: &[],
            meshes: None,
            dynamic_lights: &[],
            sky: SkySettings::default(),
            fog_color: [0.04, 0.045, 0.055],
            fog_density: 0.035,
            light_color: [1.0, 0.96, 0.90],
            time_secs: 0.0,
            post: PostEffectsState::default(),
            hud: None,
            hud_overlay_rgba: None,
            hud_overlay_revision: None,
            hud_overlay_dirty: None,
            reset_history: false,
            view_player: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuDynamicLight {
    pos_radius: [f32; 4],
    color_intensity: [f32; 4],
    spot_dir_cos: [f32; 4],
    cell_flags: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RenderUniforms {
    cam_pos_tan: [f32; 4],
    cam_fwd_aspect: [f32; 4],
    cam_right_jx: [f32; 4],
    cam_up_jy: [f32; 4],
    prev_pos_tan: [f32; 4],
    prev_fwd_aspect: [f32; 4],
    prev_right: [f32; 4],
    prev_up_valid: [f32; 4],
    res_info: [f32; 4],
    counts: [u32; 4],
    mode_flags: [u32; 4],
    fog_info: [f32; 4],
    light_time: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    vfx_counts: [u32; 4],
    /// x = [`FrameScene::view_player`].
    view_player: [u32; 4],
}

/// `struct CustomPbrSlots` in `light.wgsl`: base layer per material id `0..=255` (`u32::MAX` =
/// procedural), per-slot emission (rgb linear x strength, `a = 1` when overridden) and per-slot
/// parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CustomPbrUniform {
    slots: [u32; 256],
    emissive: [[f32; 4]; 256],
    /// Per slot: `x` = size of one override image in cells (`scale`, `[0.001, 1]`); `y`, `z`, `w` are
    /// reserved for later per-slot parameters; write 0.
    params: [[f32; 4]; 256],
}

impl CustomPbrUniform {
    /// The first 256 entries of each table; missing entries and slots that are disabled
    /// (`u32::MAX`) get no emission override, and scale 1.0.
    fn new(slots: &[u32], emissive: &[[f32; 4]], scale: &[f32]) -> Self {
        let mut out = Self { slots: [u32::MAX; 256], emissive: [[0.0; 4]; 256], params: [[1.0, 0.0, 0.0, 0.0]; 256] };
        for (k, &s) in slots.iter().take(256).enumerate() {
            if s != u32::MAX {
                out.slots[k] = s;
                out.emissive[k] = emissive.get(k).copied().unwrap_or([0.0; 4]);
                out.params[k][0] = scale.get(k).copied().unwrap_or(1.0);
            }
        }
        out
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PostUniforms {
    size_time_exp: [f32; 4],
    effects: [f32; 4],
    flags: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AtlasRectGpu {
    uv: [f32; 4],
    placement: [f32; 4],
}

impl From<&AtlasRect> for AtlasRectGpu {
    fn from(r: &AtlasRect) -> Self {
        Self { uv: r.uv, placement: r.placement }
    }
}

/// `struct DecalRecord` in `light.wgsl`: one entry of the decal table or one placed decal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct DecalRecordGpu {
    ids: [u32; 4],
    b: [f32; 4],
    c: [f32; 4],
    d: [f32; 4],
}

/// The decal table records (UV rect, floor placement, look) of a decal atlas's entries.
fn decal_table_records(rects: &[AtlasRect], looks: &[DecalLook]) -> Vec<DecalRecordGpu> {
    rects
        .iter()
        .zip(looks)
        .map(|(r, l)| DecalRecordGpu {
            ids: [l.wet as u32, 0, 0, 0],
            b: r.uv,
            c: r.placement,
            d: [l.emissive, l.wet_tint, 0.0, 0.0],
        })
        .collect()
}

/// Records of the placed decals to draw: those with a decal id in the table (`1..kinds`),
/// sorted by cell (stable), at most [`MAX_DECALS_PER_CELL`] per cell (the first in list order)
/// and [`MAX_PLACED_DECALS`] in all. Returns the records and how many decals were left out.
fn placed_decal_records(decals: &[PlacedDecal], kinds: u32) -> (Vec<DecalRecordGpu>, usize) {
    let mut sorted: Vec<&PlacedDecal> = decals.iter().filter(|d| d.decal != 0 && (d.decal as u32) < kinds).collect();
    let mut dropped = decals.len() - sorted.len();
    sorted.sort_by_key(|d| d.cell);
    let mut out = Vec::with_capacity(sorted.len().min(MAX_PLACED_DECALS));
    let mut run = (u32::MAX, 0usize);
    for d in sorted {
        run = if run.0 == d.cell { (d.cell, run.1 + 1) } else { (d.cell, 1) };
        if run.1 > MAX_DECALS_PER_CELL || out.len() >= MAX_PLACED_DECALS {
            dropped += 1;
            continue;
        }
        let (s, c) = d.rotation.sin_cos();
        out.push(DecalRecordGpu {
            ids: [d.cell, d.surface.code() | ((d.decal as u32) << 8), 0, 0],
            b: [d.pos[0], d.pos[1], (d.size[0] * 0.5).max(1.0e-4), (d.size[1] * 0.5).max(1.0e-4)],
            c: [c, s, 0.0, 0.0],
            d: d.tint.map(|v| v.clamp(0.0, 1.0)),
        });
    }
    (out, dropped)
}

struct RenderTargets {
    render_size: (u32, u32),
    output_size: (u32, u32),
    g_pos_t: wgpu::Texture,
    g_pos_t_view: wgpu::TextureView,
    g_ids: wgpu::Texture,
    g_ids_view: wgpu::TextureView,
    g_norm_mot: wgpu::Texture,
    g_norm_mot_view: wgpu::TextureView,
    diff_irrad_view: wgpu::TextureView,
    spec_em_view: wgpu::TextureView,
    albedo_rough_view: wgpu::TextureView,
    resolved_hdr: wgpu::Texture,
    resolved_hdr_view: wgpu::TextureView,
    dlss_depth: wgpu::Texture,
    dlss_depth_view: wgpu::TextureView,
    dlss_motion: wgpu::Texture,
    dlss_motion_view: wgpu::TextureView,
    bloom_tex_view: wgpu::TextureView,
    hud_tex: wgpu::Texture,
    hud_tex_view: wgpu::TextureView,
    hud_cpu_buf: Vec<u8>,
    /// `FrameScene::hud_overlay_revision` of the overlay `hud_tex` holds (`None`: unknown, or
    /// drawn by the renderer itself).
    hud_revision: Option<u64>,
}

impl RenderTargets {
    fn new(device: &wgpu::Device, render_size: (u32, u32), output_size: (u32, u32)) -> Self {
        let rw = render_size.0.max(1);
        let rh = render_size.1.max(1);
        let ow = output_size.0.max(1);
        let oh = output_size.1.max(1);

        let mk = |label, w, h, format, extra_usage| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | extra_usage,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let (g_pos_t, g_pos_t_view) =
            mk("manifold-g-pos-t", rw, rh, wgpu::TextureFormat::Rgba32Float, wgpu::TextureUsages::COPY_SRC);
        let (g_ids, g_ids_view) =
            mk("manifold-g-ids", rw, rh, wgpu::TextureFormat::Rg32Uint, wgpu::TextureUsages::COPY_SRC);
        let (g_norm_mot, g_norm_mot_view) = mk(
            "manifold-g-norm-mot",
            rw,
            rh,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_SRC, // `Renderer::read_gbuffer`
        );
        let (_diff_tex, diff_irrad_view) =
            mk("manifold-diff-irrad", rw, rh, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::empty());
        let (_spec_tex, spec_em_view) =
            mk("manifold-spec-em", rw, rh, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::empty());
        let (_alb_tex, albedo_rough_view) =
            mk("manifold-albedo-rough", rw, rh, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::empty());
        let (resolved_hdr, resolved_hdr_view) =
            mk("manifold-resolved-hdr", rw, rh, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::COPY_SRC);
        let (dlss_depth, dlss_depth_view) = mk(
            "manifold-upscale-depth",
            rw,
            rh,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureUsages::COPY_SRC, // `Renderer::read_resolved`
        );
        let (dlss_motion, dlss_motion_view) = mk(
            "manifold-upscale-motion",
            rw,
            rh,
            wgpu::TextureFormat::Rg16Float,
            wgpu::TextureUsages::COPY_SRC, // `Renderer::read_resolved`
        );
        let (_bloom_tex, bloom_tex_view) = mk(
            "manifold-bloom-quarter",
            (ow / 4).max(1),
            (oh / 4).max(1),
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::empty(),
        );

        let hud_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-hud-overlay"),
            size: wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hud_tex_view = hud_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            render_size: (rw, rh),
            output_size: (ow, oh),
            g_pos_t,
            g_pos_t_view,
            g_ids,
            g_ids_view,
            g_norm_mot,
            g_norm_mot_view,
            diff_irrad_view,
            spec_em_view,
            albedo_rough_view,
            resolved_hdr,
            resolved_hdr_view,
            dlss_depth,
            dlss_depth_view,
            dlss_motion,
            dlss_motion_view,
            bloom_tex_view,
            hud_tex,
            hud_tex_view,
            hud_cpu_buf: vec![0u8; (ow * oh * 4) as usize],
            hud_revision: None,
        }
    }

    /// Upload the rectangle `[x, y, w, h]` (inside the overlay) of `hud_cpu_buf` to `hud_tex`.
    fn write_hud_rect(&self, queue: &wgpu::Queue, [x, y, w, h]: [u32; 4]) {
        let row_px = self.output_size.0 as u64;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.hud_tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &self.hud_cpu_buf,
            wgpu::TexelCopyBufferLayout {
                offset: (y as u64 * row_px + x as u64) * 4,
                bytes_per_row: Some(self.output_size.0 * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }
}

pub fn gbuffer_shader_source() -> String {
    gbuffer_shader_source_for(ShadingModel::Stylised)
}

pub fn light_shader_source() -> String {
    light_shader_source_for(ShadingModel::Stylised)
}

pub fn resolve_shader_source() -> String {
    resolve_shader_source_for(ShadingModel::Stylised)
}

pub fn post_shader_source() -> &'static str {
    include_str!("post.wgsl")
}

/// Complete Manifold GPU Renderer + Upscaler + Post-Processor.
pub struct Renderer {
    pub config: RenderConfig,
    pub shader_compile_ms: f64,
    target_format: wgpu::TextureFormat,
    uniform_buf: wgpu::Buffer,
    post_uniform_buf: wgpu::Buffer,
    cells_buf: wgpu::Buffer,
    cells_cap: usize,
    cell_count: u32,
    sprites_buf: wgpu::Buffer,
    /// The frame's sprites as uploaded: the first `MAX_SPRITES` of the list, sorted by cell.
    sprites_sorted: Vec<GpuSprite>,
    dropped_sprites: usize,
    warned_sprite_cap: bool,
    mesh_nodes_buf: wgpu::Buffer,
    mesh_nodes_cap: usize,
    mesh_tris_buf: wgpu::Buffer,
    mesh_tris_cap: usize,
    mesh_insts_buf: wgpu::Buffer,
    mesh_insts_cap: usize,
    /// Scratch copy of the frame's instances, sorted by cell before upload.
    mesh_insts_sorted: Vec<GpuMeshInst>,
    warned_mesh_limits: bool,
    /// Mesh instances left out of the last frame because the frame did not fit the buffers.
    dropped_mesh_instances: usize,
    warned_mesh_drop: bool,
    mesh_tex_view: wgpu::TextureView,
    /// The mesh texture array, its layer capacity, and how many layers of the registry's list are
    /// in it (for [`Renderer::append_mesh_textures`]).
    mesh_tex: Option<wgpu::Texture>,
    mesh_tex_capacity: usize,
    mesh_tex_uploaded: usize,
    /// The large mesh texture array (G-buffer binding 8, lighting binding 19), its layer
    /// capacity, how many registry layers are in it, and the side its layers are stored at.
    large_tex_view: wgpu::TextureView,
    large_tex: Option<wgpu::Texture>,
    large_tex_capacity: usize,
    large_tex_uploaded: usize,
    large_tex_size: u32,
    dyn_lights_buf: wgpu::Buffer,
    dyn_lights_scratch: Vec<GpuDynamicLight>,
    dropped_dyn_lights: usize,
    warned_dyn_light_cap: bool,
    custom_pbr_tex_view: wgpu::TextureView,
    custom_pbr_slots_buf: wgpu::Buffer,
    /// The material override array (`None` = the placeholder), its layer capacity, the
    /// `AssetRegistry::custom_pbr_revision` it holds (`u64::MAX` = unknown: the next
    /// [`Renderer::sync_material_overrides`] rebuilds it) and the stamp of each layer in it.
    custom_pbr_tex: Option<wgpu::Texture>,
    custom_pbr_capacity: u32,
    custom_pbr_uploaded_rev: u64,
    custom_pbr_uploaded_layer_revs: Vec<u64>,
    sprite_atlas_view: wgpu::TextureView,
    decor_atlas_view: wgpu::TextureView,
    decor_rects_buf: wgpu::Buffer,
    decal_atlas_view: wgpu::TextureView,
    decal_rects_buf: wgpu::Buffer,
    /// Records the decal buffer holds room for.
    decal_rects_cap: usize,
    /// The decal table (one record per decal id), then the placed decals sorted by cell.
    decal_records: Vec<DecalRecordGpu>,
    decal_kind_count: u32,
    /// `AssetRegistry::vfx_revision` of the atlases last uploaded (`None` = built-in atlases).
    vfx_atlas_revision: Option<u64>,
    dropped_placed_decals: usize,
    warned_placed_decal_cap: bool,
    /// Revision passed to the last [`Renderer::sync_placed_decals`] upload.
    placed_decals_revision: Option<u64>,
    linear_sampler: wgpu::Sampler,
    /// Repeat + trilinear sampler for mesh base-colour textures (lighting pass binding 18).
    mesh_sampler: wgpu::Sampler,

    gbuf_bgl: wgpu::BindGroupLayout,
    gbuf_pipe: wgpu::RenderPipeline,
    light_bgl: wgpu::BindGroupLayout,
    light_pipe: wgpu::RenderPipeline,
    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipe: wgpu::RenderPipeline,
    post_bgl: wgpu::BindGroupLayout,
    bloom_pipe: wgpu::RenderPipeline,
    present_pipe: wgpu::RenderPipeline,
    physical: Option<shading::PhysicalPipelines>,
    compile_times: CompileTimes,
    physical_refusal: Option<String>,
    warned_physical_unprepared: bool,

    upscaler: Upscaler,
    targets: Option<RenderTargets>,
    frame_index: u32,
    prev_camera: Option<Camera>,
    /// `[x, y, w, h]` of the target the present pass draws into while
    /// [`Renderer::render_frame_in_rect`] runs (`None`: the whole target, cleared first).
    present_rect: Option<[u32; 4]>,
    /// HUD overlay uploads so far: full, partial, skipped ([`Renderer::hud_overlay_uploads`]).
    hud_overlay_uploads: (u64, u64, u64),
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter_info: &wgpu::AdapterInfo,
        target_format: wgpu::TextureFormat,
        config: RenderConfig,
    ) -> Self {
        let t0 = Instant::now();

        let gbuf_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-gbuffer-sm"),
            source: wgpu::ShaderSource::Wgsl(gbuffer_shader_source().into()),
        });
        let light_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-light-sm"),
            source: wgpu::ShaderSource::Wgsl(light_shader_source().into()),
        });
        let resolve_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-resolve-sm"),
            source: wgpu::ShaderSource::Wgsl(resolve_shader_source().into()),
        });
        let post_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-post-sm"),
            source: wgpu::ShaderSource::Wgsl(post_shader_source().into()),
        });
        let t_naga_end = Instant::now();
        let stylised_naga_ms = (t_naga_end - t0).as_secs_f64() * 1000.0;

        let gbuf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-gbuf-bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1),
                storage_ro_entry(2),
                tex_float_entry(3, false),
                storage_ro_entry(4),
                storage_ro_entry(5),
                storage_ro_entry(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // Large (1024x1024) mesh texture array, for alpha cutouts.
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let gbuf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-gbuf-pl"),
            bind_group_layouts: &[Some(&gbuf_bgl)],
            immediate_size: 0,
        });
        let gbuf_pipe = shading::gbuffer_pipeline(device, &gbuf_pl, &gbuf_sm, "manifold-gbuf-pipe");

        let light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-light-bgl"),
            entries: &[
                uniform_entry(0),
                storage_ro_entry(1),
                storage_ro_entry(2),
                tex_float_entry(3, false),
                storage_ro_entry(4),
                storage_ro_entry(5),
                storage_ro_entry(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // Filterable: the mesh base colour is sampled trilinearly (binding 18).
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                tex_float_entry(8, false),
                storage_ro_entry(9),
                tex_float_entry(10, false),
                storage_ro_entry(11),
                tex_float_entry(12, false),
                tex_uint_entry(13),
                tex_float_entry(14, false),
                storage_ro_entry(15),
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // Filterable: material overrides are sampled trilinearly on primary hits
                        // (binding 18).
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(17),
                // Repeat + trilinear sampler for mesh base-colour textures (primary hits).
                wgpu::BindGroupLayoutEntry {
                    binding: 18,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Large (1024x1024) mesh texture array: base colour and alpha cutouts.
                wgpu::BindGroupLayoutEntry {
                    binding: 19,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let light_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-light-pl"),
            bind_group_layouts: &[Some(&light_bgl)],
            immediate_size: 0,
        });
        let light_pipe = shading::light_pipeline(
            device,
            &light_pl,
            &light_sm,
            &[
                Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                Some(color_target(wgpu::TextureFormat::Rgba8Unorm)),
            ],
            "manifold-light-pipe",
        );

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-resolve-bgl"),
            entries: &[
                uniform_entry(0),
                tex_float_entry(1, false),
                tex_uint_entry(2),
                tex_float_entry(3, false),
                tex_float_entry(4, false),
                tex_float_entry(5, false),
                tex_float_entry(6, false),
                storage_ro_entry(7),
            ],
        });
        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-resolve-pl"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let resolve_pipe = shading::resolve_pipeline(device, &resolve_pl, &resolve_sm, "manifold-resolve-pipe");

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-post-bgl"),
            entries: &[
                uniform_entry(0),
                tex_float_entry(1, true),
                tex_float_entry(2, true),
                tex_float_entry(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-post-pl"),
            bind_group_layouts: &[Some(&post_bgl)],
            immediate_size: 0,
        });
        let bloom_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-bloom-pipe"),
            layout: Some(&post_pl),
            vertex: wgpu::VertexState {
                module: &post_sm,
                entry_point: Some("vs_post"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_sm,
                entry_point: Some("fs_bloom_downsample"),
                compilation_options: Default::default(),
                targets: &[Some(color_target(wgpu::TextureFormat::Rgba16Float))],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let present_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-present-pipe"),
            layout: Some(&post_pl),
            vertex: wgpu::VertexState {
                module: &post_sm,
                entry_point: Some("vs_post"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_sm,
                entry_point: Some("fs_post_present"),
                compilation_options: Default::default(),
                targets: &[Some(color_target(target_format))],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let t_pipe_end = Instant::now();
        let stylised_pipeline_ms = (t_pipe_end - t_naga_end).as_secs_f64() * 1000.0;
        let shader_compile_ms = (t_pipe_end - t0).as_secs_f64() * 1000.0;
        let compile_times =
            CompileTimes { stylised_naga_ms, stylised_pipeline_ms, physical_naga_ms: None, physical_pipeline_ms: None };

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-render-uniforms"),
            size: std::mem::size_of::<RenderUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let post_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-post-uniforms"),
            size: std::mem::size_of::<PostUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_cell = GpuCell::zeroed();
        let cells_buf = create_storage_buf(device, "manifold-cells-buf", bytemuck::bytes_of(&dummy_cell));
        let dummy_sprites = vec![GpuSprite::zeroed(); MAX_SPRITES];
        let sprites_buf = create_storage_buf(device, "manifold-sprites-buf", bytemuck::cast_slice(&dummy_sprites));

        let dummy_node = GpuBvhNode::zeroed();
        let mesh_nodes_buf = create_storage_buf(device, "manifold-mesh-nodes", bytemuck::bytes_of(&dummy_node));
        let dummy_tri = GpuMeshTri::zeroed();
        let mesh_tris_buf = create_storage_buf(device, "manifold-mesh-tris", bytemuck::bytes_of(&dummy_tri));
        let dummy_inst = GpuMeshInst::zeroed();
        let mesh_insts_buf = create_storage_buf(device, "manifold-mesh-insts", bytemuck::bytes_of(&dummy_inst));

        // Procedural atlases uploaded once at initialization
        let (decor_img, decor_rects) = decor_atlas();
        let decor_atlas_view =
            upload_rgba_tex(device, queue, "manifold-decor-atlas", decor_img.width, decor_img.height, &decor_img.rgba);
        let decor_gpu: Vec<AtlasRectGpu> = decor_rects.iter().map(AtlasRectGpu::from).collect();
        let decor_rects_buf = create_storage_buf(device, "manifold-decor-rects", bytemuck::cast_slice(&decor_gpu));

        let (decal_img, decal_rects) = decal_atlas();
        let decal_atlas_view =
            upload_rgba_tex(device, queue, "manifold-decal-atlas", decal_img.width, decal_img.height, &decal_img.rgba);
        let decal_looks: Vec<DecalLook> = (0..decal_rects.len() as u8).map(builtin_decal_look).collect();
        let decal_gpu = decal_table_records(&decal_rects, &decal_looks);
        let decal_rects_buf = create_storage_buf(device, "manifold-decal-rects", bytemuck::cast_slice(&decal_gpu));

        let sp_img = sprite_atlas();
        let sprite_atlas_view =
            upload_rgba_tex(device, queue, "manifold-sprite-atlas", sp_img.width, sp_img.height, &sp_img.rgba);

        let mesh_tex_view = create_mesh_tex_array(device, queue, &[]);
        let large_tex_view = empty_large_tex_array(device, queue);
        let dummy_dyn_lights = [GpuDynamicLight::zeroed(); MAX_GPU_DYN_LIGHTS];
        let dyn_lights_buf = create_storage_buf(device, "manifold-dyn-lights", bytemuck::cast_slice(&dummy_dyn_lights));
        let custom_pbr_tex_view = create_mesh_tex_array(device, queue, &[]);
        let custom_pbr_slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-custom-pbr-slots"),
            size: std::mem::size_of::<CustomPbrUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&custom_pbr_slots_buf, 0, bytemuck::bytes_of(&CustomPbrUniform::new(&[], &[], &[])));

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("manifold-post-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let mesh_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("manifold-mesh-tex-trilinear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..Default::default()
        });

        let upscaler = Upscaler::new(device, queue, adapter_info.vendor, adapter_info.backend);

        Self {
            config,
            shader_compile_ms,
            target_format,
            uniform_buf,
            post_uniform_buf,
            cells_buf,
            cells_cap: 1,
            cell_count: 1,
            sprites_buf,
            sprites_sorted: Vec::with_capacity(MAX_SPRITES),
            dropped_sprites: 0,
            warned_sprite_cap: false,
            mesh_nodes_buf,
            mesh_nodes_cap: 1,
            mesh_tris_buf,
            mesh_tris_cap: 1,
            mesh_insts_buf,
            mesh_insts_cap: 1,
            mesh_insts_sorted: Vec::new(),
            warned_mesh_limits: false,
            dropped_mesh_instances: 0,
            warned_mesh_drop: false,
            mesh_tex_view,
            mesh_tex: None,
            mesh_tex_capacity: 0,
            mesh_tex_uploaded: 0,
            large_tex_view,
            large_tex: None,
            large_tex_capacity: 0,
            large_tex_uploaded: 0,
            large_tex_size: large_mesh_texture_size_for(&device.limits()),
            dyn_lights_buf,
            dyn_lights_scratch: Vec::new(),
            dropped_dyn_lights: 0,
            warned_dyn_light_cap: false,
            custom_pbr_tex_view,
            custom_pbr_slots_buf,
            custom_pbr_tex: None,
            custom_pbr_capacity: 1,
            custom_pbr_uploaded_rev: u64::MAX,
            custom_pbr_uploaded_layer_revs: Vec::new(),
            sprite_atlas_view,
            decor_atlas_view,
            decor_rects_buf,
            decal_atlas_view,
            decal_rects_buf,
            decal_rects_cap: decal_gpu.len(),
            decal_kind_count: decal_gpu.len() as u32,
            decal_records: decal_gpu,
            vfx_atlas_revision: None,
            dropped_placed_decals: 0,
            warned_placed_decal_cap: false,
            placed_decals_revision: None,
            linear_sampler,
            mesh_sampler,
            gbuf_bgl,
            gbuf_pipe,
            light_bgl,
            light_pipe,
            resolve_bgl,
            resolve_pipe,
            post_bgl,
            bloom_pipe,
            present_pipe,
            physical: None,
            compile_times,
            physical_refusal: None,
            warned_physical_unprepared: false,
            upscaler,
            targets: None,
            frame_index: 0,
            prev_camera: None,
            present_rect: None,
            hud_overlay_uploads: (0, 0, 0),
        }
    }

    /// Upload a level's packed cells. An empty slice clears the level (every ray then misses);
    /// a level above [`MAX_SHADED_CELLS`] is uploaded but triggers a warning, since the G-buffer
    /// stores 16-bit cell ids and higher cells would shade with another cell's data. Cells past
    /// what one storage binding of the device holds are left out with a warning.
    pub fn upload_cells(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cells: &[GpuCell]) {
        self.prev_camera = None;
        if cells.is_empty() {
            self.cell_count = 0;
            return;
        }
        if let Some(msg) = cell_count_warning(cells.len()) {
            eprintln!("manifold-render: warning: {msg}");
        }
        // One storage binding holds the whole level; cells past it are not uploaded.
        let max_cells = storage_max_elems::<GpuCell>(device);
        if cells.len() > max_cells {
            eprintln!(
                "manifold-render: warning: level has {} cells but this GPU binds at most {max_cells}; \
                 cells {max_cells}.. are not uploaded",
                cells.len()
            );
        }
        let cells = &cells[..cells.len().min(max_cells)];
        self.cell_count = cells.len() as u32;
        upload_dynamic_storage(
            device,
            queue,
            "manifold-cells-buf",
            &mut self.cells_buf,
            &mut self.cells_cap,
            cells,
            max_cells,
        );
    }

    pub fn update_cells_subrange(&self, queue: &wgpu::Queue, first: usize, cells: &[GpuCell]) {
        if cells.is_empty() || first + cells.len() > self.cells_cap {
            return;
        }
        let offset = (first * std::mem::size_of::<GpuCell>()) as u64;
        queue.write_buffer(&self.cells_buf, offset, bytemuck::cast_slice(cells));
    }

    /// Replace the mesh texture array with `layers` (an array sized for exactly these layers).
    /// Layers past the device's `max_texture_array_layers` are dropped with a warning; triangles
    /// using them render untextured.
    pub fn upload_mesh_textures(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layers: &[Vec<u8>]) {
        let keep = self.mesh_layers_that_fit(device, layers.len());
        self.realloc_mesh_textures(device, queue, &layers[..keep], keep);
    }

    /// Upload only the layers added since the last upload: `layers` must start with the layers
    /// uploaded before, unchanged (the asset registry only ever appends). New layers go into the
    /// existing array while it has room; otherwise the array grows (by a quarter, within the
    /// device limit): the layers already uploaded are copied on the GPU with their mips and only
    /// the new layers are built on the CPU, so they are not read again from `layers`. Use
    /// [`Renderer::upload_mesh_textures`] for an unrelated set.
    pub fn append_mesh_textures(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layers: &[Vec<u8>]) {
        let keep = self.mesh_layers_that_fit(device, layers.len());
        if self.mesh_tex.is_none() || keep < self.mesh_tex_uploaded {
            self.upload_mesh_textures(device, queue, layers);
            return;
        }
        if keep == self.mesh_tex_uploaded {
            return;
        }
        if keep <= self.mesh_tex_capacity
            && let Some(tex) = &self.mesh_tex
        {
            write_mipped_layers(
                queue,
                tex,
                &layers[self.mesh_tex_uploaded..keep],
                self.mesh_tex_uploaded as u32,
                MESH_TEX_SIZE,
            );
            self.mesh_tex_uploaded = keep;
            return;
        }
        let max = device.limits().max_texture_array_layers as usize;
        let capacity = (keep + keep / 4).min(max).max(keep);
        if let Some(old) = &self.mesh_tex
            && self.mesh_tex_uploaded > 0
        {
            // Grow: the uploaded layers and their mips are copied on the GPU; only the new
            // layers are built on the CPU.
            let (tex, view) = grown_mesh_layer_array(
                device,
                queue,
                old,
                self.mesh_tex_uploaded as u32,
                "manifold-mesh-tex-array",
                MESH_TEX_SIZE,
                capacity as u32,
            );
            write_mipped_layers(
                queue,
                &tex,
                &layers[self.mesh_tex_uploaded..keep],
                self.mesh_tex_uploaded as u32,
                MESH_TEX_SIZE,
            );
            self.mesh_tex_view = view;
            self.mesh_tex = Some(tex);
            self.mesh_tex_capacity = capacity;
            self.mesh_tex_uploaded = keep;
            return;
        }
        self.realloc_mesh_textures(device, queue, &layers[..keep], capacity);
    }

    fn mesh_layers_that_fit(&self, device: &wgpu::Device, requested: usize) -> usize {
        let max_layers = device.limits().max_texture_array_layers;
        let keep = clamp_layer_count(requested, max_layers);
        if keep < requested {
            eprintln!(
                "manifold-render: warning: {requested} mesh texture layers exceed the device limit of {max_layers}; \
                 layers {keep}.. are dropped and those triangles render untextured"
            );
        }
        keep
    }

    fn realloc_mesh_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<u8>],
        capacity: usize,
    ) {
        let (tex, view) =
            create_mesh_layer_array(device, "manifold-mesh-tex-array", MESH_TEX_SIZE, capacity.max(1) as u32);
        if layers.is_empty() {
            write_mipped_layers(
                queue,
                &tex,
                &[vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize]],
                0,
                MESH_TEX_SIZE,
            );
        } else {
            write_mipped_layers(queue, &tex, layers, 0, MESH_TEX_SIZE);
        }
        self.mesh_tex_view = view;
        self.mesh_tex = Some(tex);
        self.mesh_tex_capacity = capacity.max(1);
        self.mesh_tex_uploaded = layers.len();
    }

    /// Layers currently in the mesh texture array (uploaded, capacity).
    pub fn mesh_texture_layers(&self) -> (usize, usize) {
        (self.mesh_tex_uploaded, self.mesh_tex_capacity)
    }

    /// Replace the large mesh texture array with `layers` (`1024x1024` RGBA8 each, normally
    /// `AssetRegistry::large_mesh_textures`; triangles name them with `MESH_TEX_LARGE_BIT`), with
    /// full mip chains. On a device where [`large_mesh_texture_size_for`] is 256 every layer is
    /// stored reduced to `256x256` (area filter): still textured, only less detailed. Layers past
    /// [`manifold_assets::LARGE_MESH_TEXTURE_LAYERS`] (or the device's array limit) are dropped
    /// and render untextured. Returns a warning (also printed) when layers were reduced or
    /// dropped.
    pub fn upload_large_mesh_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<u8>],
    ) -> Option<String> {
        let keep = self.large_layers_that_fit(device, layers.len());
        self.realloc_large_textures(device, queue, &layers[..keep], keep);
        self.large_texture_warning(device, layers.len(), keep)
    }

    /// Upload only the large layers added since the last upload (`layers` must start with the
    /// layers uploaded before, unchanged), growing the array by a quarter when it is full (old
    /// layers copied on the GPU, as in [`Renderer::append_mesh_textures`]). Same
    /// warnings as [`Renderer::upload_large_mesh_textures`], given when new layers arrive.
    pub fn append_large_mesh_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<u8>],
    ) -> Option<String> {
        let keep = self.large_layers_that_fit(device, layers.len());
        if self.large_tex.is_none() || keep < self.large_tex_uploaded {
            return self.upload_large_mesh_textures(device, queue, layers);
        }
        if keep == self.large_tex_uploaded {
            return None;
        }
        if keep <= self.large_tex_capacity
            && let Some(tex) = &self.large_tex
        {
            let stored = stored_large_layers(&layers[self.large_tex_uploaded..keep], self.large_tex_size);
            write_mipped_layers(queue, tex, &stored, self.large_tex_uploaded as u32, self.large_tex_size);
            self.large_tex_uploaded = keep;
        } else {
            let cap = manifold_assets::LARGE_MESH_TEXTURE_LAYERS.min(device.limits().max_texture_array_layers as usize);
            let capacity = (keep + keep / 4).min(cap).max(keep);
            if let Some(old) = &self.large_tex
                && self.large_tex_uploaded > 0
            {
                // Grow as `append_mesh_textures` does: old layers copied on the GPU.
                let size = self.large_tex_size;
                let (tex, view) = grown_mesh_layer_array(
                    device,
                    queue,
                    old,
                    self.large_tex_uploaded as u32,
                    "manifold-mesh-tex-large-array",
                    size,
                    capacity as u32,
                );
                let stored = stored_large_layers(&layers[self.large_tex_uploaded..keep], size);
                write_mipped_layers(queue, &tex, &stored, self.large_tex_uploaded as u32, size);
                self.large_tex_view = view;
                self.large_tex = Some(tex);
                self.large_tex_capacity = capacity;
                self.large_tex_uploaded = keep;
            } else {
                self.realloc_large_textures(device, queue, &layers[..keep], capacity);
            }
        }
        self.large_texture_warning(device, layers.len(), keep)
    }

    /// Large layers currently in the large mesh texture array (uploaded, capacity).
    pub fn large_mesh_texture_layers(&self) -> (usize, usize) {
        (self.large_tex_uploaded, self.large_tex_capacity)
    }

    /// Side at which this renderer stores large mesh texture layers (see
    /// [`large_mesh_texture_size_for`]).
    pub fn large_mesh_texture_size(&self) -> u32 {
        self.large_tex_size
    }

    fn large_layers_that_fit(&self, device: &wgpu::Device, requested: usize) -> usize {
        requested.min(manifold_assets::LARGE_MESH_TEXTURE_LAYERS).min(device.limits().max_texture_array_layers as usize)
    }

    fn realloc_large_textures(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<u8>],
        capacity: usize,
    ) {
        self.large_tex_size = large_mesh_texture_size_for(&device.limits());
        if layers.is_empty() {
            self.large_tex_view = empty_large_tex_array(device, queue);
            self.large_tex = None;
            self.large_tex_capacity = 0;
            self.large_tex_uploaded = 0;
            return;
        }
        let (tex, view) = create_mesh_layer_array(
            device,
            "manifold-mesh-tex-large-array",
            self.large_tex_size,
            capacity.max(1) as u32,
        );
        write_mipped_layers(queue, &tex, &stored_large_layers(layers, self.large_tex_size), 0, self.large_tex_size);
        self.large_tex_view = view;
        self.large_tex = Some(tex);
        self.large_tex_capacity = capacity.max(1);
        self.large_tex_uploaded = layers.len();
    }

    fn large_texture_warning(&self, device: &wgpu::Device, requested: usize, kept: usize) -> Option<String> {
        let mut parts = Vec::new();
        if kept < requested {
            parts.push(format!(
                "{requested} large mesh texture layers exceed the large array's {kept} layers; layers {kept}.. are dropped and those triangles render untextured"
            ));
        }
        if kept > 0 && self.large_tex_size < manifold_assets::LARGE_MESH_TEX_SIZE {
            let l = device.limits();
            parts.push(format!(
                "{kept} large mesh texture layer(s) are stored at {s}x{s}: this device offers only the baseline \
                 limits ({} texture-array layers, {} px textures), so 1024x1024 detail is not kept",
                l.max_texture_array_layers,
                l.max_texture_dimension_2d,
                s = self.large_tex_size
            ));
        }
        if parts.is_empty() {
            return None;
        }
        let msg = parts.join("; ");
        eprintln!("manifold-render: warning: {msg}");
        Some(msg)
    }

    /// Upload custom image-based PBR surface textures (`256x256` RGBA8 albedo/normal/ORM layers),
    /// the slot map (per material id, up to 256 entries; missing ones are procedural), and each
    /// slot's emission (`AssetRegistry::custom_pbr_emissive`: rgb = linear colour times strength,
    /// masked per texel by the ORM alpha; `a = 1` when the slot is overridden, which replaces the
    /// procedural material's emission). Returns how many material slots are overridden on this
    /// device (slots whose maps do not fit the device's texture-array layers keep their procedural
    /// look, with a warning).
    ///
    /// Every image is one per cell (scale 1.0); [`Renderer::upload_material_overrides`] also
    /// uploads each slot's `scale`. Both build the layers' mip chains, so overrides are filtered.
    /// The next [`Renderer::sync_material_overrides`] replaces what this uploaded with its
    /// registry's overrides.
    pub fn upload_custom_pbr_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<u8>],
        slots: &[u32],
        emissive: &[[f32; 4]],
    ) -> usize {
        self.upload_custom_pbr_with_scales(device, queue, layers, slots, emissive, &[])
    }

    /// Upload the material overrides of `assets` (`custom_pbr_layers`, `custom_pbr_slots`,
    /// `custom_pbr_emissive`, `custom_pbr_scale`), replacing whatever was uploaded before: a
    /// registry without overrides clears them. The layers get a full mip chain (plain box
    /// averages, in linear light for albedo), and primary hits sample them bilinearly up close and
    /// trilinearly far away. A slot's scale outside `[0.001, 1]` or not finite is used as 1.0, with
    /// one warning per upload. Returns how many material slots are overridden on this device (as
    /// [`Renderer::upload_custom_pbr_materials`]). Records the registry's revision and layer
    /// stamps for [`Renderer::sync_material_overrides`].
    pub fn upload_material_overrides(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        assets: &AssetRegistry,
    ) -> usize {
        let overridden = self.upload_custom_pbr_with_scales(
            device,
            queue,
            &assets.custom_pbr_layers,
            &assets.custom_pbr_slots,
            &assets.custom_pbr_emissive,
            &assets.custom_pbr_scale,
        );
        let stamps = assets.custom_pbr_layer_revisions();
        for (i, r) in self.custom_pbr_uploaded_layer_revs.iter_mut().enumerate() {
            *r = stamps.get(i).copied().unwrap_or(u64::MAX);
        }
        self.custom_pbr_uploaded_rev = assets.custom_pbr_revision();
        overridden
    }

    /// Bring the GPU copy of `assets`' material overrides up to date. Returns how many texture
    /// layers were written (0 when nothing changed, which is the per-frame case).
    ///
    /// A change made with `AssetRegistry::set_material_override` / `clear_material_override` is
    /// uploaded layer by layer: only the layers whose stamp changed are written (three for one
    /// override; none for a clear), and the array grows by a GPU copy when it needs more layers.
    /// The whole array is rebuilt only when nothing from this registry was uploaded before, the
    /// layer list shrank, or a game edited the public `custom_pbr_*` fields directly (direct edits
    /// without a `set_material_override` are not seen here: they arrive with the next
    /// [`Renderer::upload_material_overrides`], i.e. the next level load).
    pub fn sync_material_overrides(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        assets: &AssetRegistry,
    ) -> usize {
        let rev = assets.custom_pbr_revision();
        if rev == self.custom_pbr_uploaded_rev {
            return 0;
        }
        let layers = &assets.custom_pbr_layers;
        let stamps = assets.custom_pbr_layer_revisions();
        let keep = custom_pbr_layers_that_fit(device, layers.len());
        let uploaded = self.custom_pbr_uploaded_layer_revs.len();
        if self.custom_pbr_tex.is_none()
            || self.custom_pbr_uploaded_rev == u64::MAX
            || stamps.len() != layers.len()
            || keep < uploaded
            || uploaded == 0
        {
            self.upload_material_overrides(device, queue, assets);
            return keep;
        }
        if keep > self.custom_pbr_capacity as usize
            && let Some(old) = &self.custom_pbr_tex
        {
            // Grow: the uploaded layers and their mips are copied on the GPU.
            let capacity = custom_pbr_capacity_for(keep, device.limits().max_texture_array_layers);
            let (tex, view) = grown_mesh_layer_array(
                device,
                queue,
                old,
                uploaded as u32,
                "manifold-custom-pbr",
                MESH_TEX_SIZE,
                capacity,
            );
            self.custom_pbr_tex_view = view;
            self.custom_pbr_tex = Some(tex);
            self.custom_pbr_capacity = capacity;
        }
        let slots = custom_pbr_slots_within(&assets.custom_pbr_slots, keep);
        let kinds = custom_pbr_colour_layers(&slots, keep);
        let mut written = 0;
        if let Some(tex) = &self.custom_pbr_tex {
            for i in 0..keep {
                if self.custom_pbr_uploaded_layer_revs.get(i) != Some(&stamps[i]) {
                    write_custom_pbr_layers(queue, tex, &layers[i..i + 1], &kinds[i..i + 1], i as u32, MESH_TEX_SIZE);
                    written += 1;
                }
            }
        }
        let scale = checked_custom_pbr_scales(&slots, &assets.custom_pbr_scale);
        queue.write_buffer(
            &self.custom_pbr_slots_buf,
            0,
            bytemuck::bytes_of(&CustomPbrUniform::new(&slots, &assets.custom_pbr_emissive, &scale)),
        );
        self.custom_pbr_uploaded_layer_revs = stamps[..keep].to_vec();
        self.custom_pbr_uploaded_rev = rev;
        written
    }

    /// Shared body of [`Renderer::upload_custom_pbr_materials`] and
    /// [`Renderer::upload_material_overrides`]: a new array (room for a few more overrides, see
    /// [`custom_pbr_capacity_for`]) with every kept layer, the slot table, and "unknown" stamps.
    fn upload_custom_pbr_with_scales(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<u8>],
        slots: &[u32],
        emissive: &[[f32; 4]],
        scale: &[f32],
    ) -> usize {
        let keep = custom_pbr_layers_that_fit(device, layers.len());
        let slots = custom_pbr_slots_within(slots, keep);
        let scale = checked_custom_pbr_scales(&slots, scale);
        let capacity = custom_pbr_capacity_for(keep, device.limits().max_texture_array_layers);
        let (tex, view) = create_mesh_layer_array(device, "manifold-custom-pbr", MESH_TEX_SIZE, capacity);
        if keep == 0 {
            // No slot names it: a white placeholder so the binding is valid.
            let white = vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize];
            write_custom_pbr_layers(queue, &tex, &[white], &[false], 0, MESH_TEX_SIZE);
        } else {
            let kinds = custom_pbr_colour_layers(&slots, keep);
            write_custom_pbr_layers(queue, &tex, &layers[..keep], &kinds, 0, MESH_TEX_SIZE);
        }
        self.custom_pbr_tex_view = view;
        self.custom_pbr_tex = Some(tex);
        self.custom_pbr_capacity = capacity;
        self.custom_pbr_uploaded_rev = u64::MAX;
        self.custom_pbr_uploaded_layer_revs = vec![u64::MAX; keep];
        queue.write_buffer(
            &self.custom_pbr_slots_buf,
            0,
            bytemuck::bytes_of(&CustomPbrUniform::new(&slots, emissive, &scale)),
        );
        slots.iter().filter(|&&s| s != u32::MAX).count()
    }

    /// Dynamic lights left out of the last frame because the GPU light table was full.
    pub fn dropped_dynamic_lights(&self) -> usize {
        self.dropped_dyn_lights
    }

    /// Rebuild the sprite and decal atlases and the decal table from `assets`: the built-in
    /// sprite kinds and decals plus those added from data (`assets/sprites/*.png`,
    /// `assets/decals/*.png`, `AssetRegistry::add_sprite_kind` / `add_decal`). Call it after
    /// loading a session's assets and again whenever `AssetRegistry::vfx_revision` changes.
    /// Placed decals are kept. Without a call the renderer draws the built-in atlases.
    pub fn upload_vfx_atlases(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, assets: &AssetRegistry) {
        let sp = assets.sprite_atlas();
        self.sprite_atlas_view =
            upload_rgba_tex(device, queue, "manifold-sprite-atlas", sp.image.width, sp.image.height, &sp.image.rgba);
        let da = assets.decal_atlas();
        self.decal_atlas_view =
            upload_rgba_tex(device, queue, "manifold-decal-atlas", da.image.width, da.image.height, &da.image.rgba);
        let placed = self.decal_records.split_off(self.decal_kind_count as usize);
        self.decal_records = decal_table_records(&da.rects, &da.looks);
        self.decal_kind_count = self.decal_records.len() as u32;
        self.decal_records.extend(placed);
        upload_dynamic_storage(
            device,
            queue,
            "manifold-decal-rects",
            &mut self.decal_rects_buf,
            &mut self.decal_rects_cap,
            &self.decal_records,
            storage_max_elems::<DecalRecordGpu>(device),
        );
        self.vfx_atlas_revision = Some(assets.vfx_revision());
    }

    /// Replace the placed decals (several per cell, on floors, ceilings and walls; see
    /// [`PlacedDecal`]). Call it when the list changes (`GameSession::decals_revision`), not every
    /// frame. They are kept in the decal buffer after the decal table, sorted by cell; at most
    /// [`MAX_DECALS_PER_CELL`] per cell and [`MAX_PLACED_DECALS`] in all are drawn, and decals
    /// with an id outside the table are skipped. Returns how many were left out (also
    /// [`Renderer::dropped_placed_decals`]).
    pub fn upload_placed_decals(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        decals: &[PlacedDecal],
    ) -> usize {
        let (records, dropped) = placed_decal_records(decals, self.decal_kind_count);
        if dropped > 0 && !self.warned_placed_decal_cap {
            self.warned_placed_decal_cap = true;
            eprintln!(
                "manifold-render: warning: {dropped} placed decal(s) not drawn: more than {MAX_DECALS_PER_CELL} in a cell, \
                 more than {MAX_PLACED_DECALS} in all, or an unknown decal id (warned once)"
            );
        }
        self.dropped_placed_decals = dropped;
        self.placed_decals_revision = None;
        self.decal_records.truncate(self.decal_kind_count as usize);
        self.decal_records.extend(records);
        upload_dynamic_storage(
            device,
            queue,
            "manifold-decal-rects",
            &mut self.decal_rects_buf,
            &mut self.decal_rects_cap,
            &self.decal_records,
            storage_max_elems::<DecalRecordGpu>(device),
        );
        dropped
    }

    /// Placed decals left out by the last [`Renderer::upload_placed_decals`].
    pub fn dropped_placed_decals(&self) -> usize {
        self.dropped_placed_decals
    }

    /// The size the frame is traced at (before upscaling): that of the last rendered frame, or
    /// before the first frame the size the next one will use.
    pub fn render_size(&self) -> (u32, u32) {
        match &self.targets {
            Some(t) => t.render_size,
            None => self.planned_render_size((self.config.output_size.0.max(1), self.config.output_size.1.max(1))),
        }
    }

    /// Whether [`RenderConfig::max_render_height`] can change the traced size with the current
    /// settings: no debug view, not [`UpscaleMode::Bilinear`], and not DLSS (available, with the
    /// mode `Auto` or `Dlss`), which picks its own internal size.
    pub fn render_cap_applies(&self) -> bool {
        self.config.debug_view == DebugView::None
            && self.config.upscale_mode != UpscaleMode::Bilinear
            && !(self.upscaler.dlss_available()
                && matches!(self.config.upscale_mode, UpscaleMode::Auto | UpscaleMode::Dlss))
    }

    /// The traced size for an output of `out_sz` with the current settings: the output size for
    /// the debug views and `Bilinear`, else the upscaler's size for the preset, capped at
    /// [`RenderConfig::max_render_height`] where [`Renderer::render_cap_applies`].
    fn planned_render_size(&self, out_sz: (u32, u32)) -> (u32, u32) {
        if self.config.debug_view != DebugView::None || self.config.upscale_mode == UpscaleMode::Bilinear {
            return out_sz;
        }
        let sz = self.upscaler.compute_render_size(out_sz, self.config.upscale_mode, self.config.quality_preset);
        if self.render_cap_applies() { cap_render_size(sz, self.config.max_render_height) } else { sz }
    }

    /// [`Renderer::upload_placed_decals`] unless `revision` (`GameSession::decals_revision`) is
    /// the one this method uploaded last (cheap to call every frame).
    pub fn sync_placed_decals(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        revision: u64,
        decals: &[PlacedDecal],
    ) {
        if self.placed_decals_revision != Some(revision) {
            self.upload_placed_decals(device, queue, decals);
            self.placed_decals_revision = Some(revision);
        }
    }

    /// [`Renderer::upload_vfx_atlases`] if `assets.vfx_revision()` differs from the revision last
    /// uploaded (cheap to call every frame).
    pub fn sync_vfx_atlases(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, assets: &AssetRegistry) {
        if self.vfx_atlas_revision != Some(assets.vfx_revision()) {
            self.upload_vfx_atlases(device, queue, assets);
        }
    }

    /// Sprites left out of the last frame: only the first [`MAX_SPRITES`] of
    /// [`FrameScene::sprites`] are drawn, so put the ones that matter most first
    /// (`GameSession::build_visual_entities` lists VFX particles last).
    pub fn dropped_sprites(&self) -> usize {
        self.dropped_sprites
    }

    /// Mesh instances left out of the last frame: a frame whose triangles, BVH nodes or
    /// instances do not fit one storage binding of this device (or exceed
    /// [`manifold_assets::MAX_FRAME_TRIS`] / [`manifold_assets::MAX_FRAME_INSTANCES`]) loses
    /// whole instances ([`MeshGpuFrame::truncate_to_fit`]): over the instance limit the last ones,
    /// over the triangle or node limit those whose posed mesh first appears latest in the
    /// placement list (a later placement that shares an earlier one's pose stays). So put the
    /// meshes that matter most first, animated ones especially
    /// (`GameSession::build_visual_entities_for_view` places NPCs, then actors in list order, then
    /// `extra_meshes`). Zero when the whole frame fitted.
    pub fn dropped_mesh_instances(&self) -> usize {
        self.dropped_mesh_instances
    }

    pub fn active_upscaler(&self) -> ActiveUpscaler {
        self.upscaler.active_upscaler()
    }

    /// Compile the physical pipeline set (once; later calls return `Ok(0.0)` immediately). Returns
    /// the milliseconds this call spent. `Err`, without compiling anything, when `downlevel` lacks
    /// `FRAGMENT_WRITABLE_STORAGE` (the refusal is remembered and returned again).
    pub fn prepare_physical(&mut self, device: &wgpu::Device, downlevel: wgpu::DownlevelFlags) -> Result<f64, String> {
        if self.physical.is_some() {
            return Ok(0.0);
        }
        if let Some(refusal) = &self.physical_refusal {
            return Err(refusal.clone());
        }
        if let Err(err) = physical_mode_support_for_flags(downlevel) {
            self.physical_refusal = Some(err.clone());
            return Err(err);
        }

        let t0 = Instant::now();
        let gbuf_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-gbuffer-phys-sm"),
            source: wgpu::ShaderSource::Wgsl(gbuffer_shader_source_for(ShadingModel::Physical).into()),
        });
        let light_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-light-phys-sm"),
            source: wgpu::ShaderSource::Wgsl(light_shader_source_for(ShadingModel::Physical).into()),
        });
        let resolve_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-resolve-phys-sm"),
            source: wgpu::ShaderSource::Wgsl(resolve_shader_source_for(ShadingModel::Physical).into()),
        });
        let t_naga_end = Instant::now();
        let physical_naga_ms = (t_naga_end - t0).as_secs_f64() * 1000.0;

        let gbuf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-gbuf-phys-pl"),
            bind_group_layouts: &[Some(&self.gbuf_bgl)],
            immediate_size: 0,
        });
        let gbuf_pipe = shading::gbuffer_pipeline(device, &gbuf_pl, &gbuf_sm, "manifold-gbuf-phys-pipe");

        let light_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-light-phys-pl"),
            bind_group_layouts: &[Some(&self.light_bgl)],
            immediate_size: 0,
        });
        let light_pipe = shading::light_pipeline(
            device,
            &light_pl,
            &light_sm,
            &[
                Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                Some(color_target(wgpu::TextureFormat::Rgba16Float)),
                Some(color_target(wgpu::TextureFormat::Rgba8Unorm)),
            ],
            "manifold-light-phys-pipe",
        );

        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-resolve-phys-pl"),
            bind_group_layouts: &[Some(&self.resolve_bgl)],
            immediate_size: 0,
        });
        let resolve_pipe = shading::resolve_pipeline(device, &resolve_pl, &resolve_sm, "manifold-resolve-phys-pipe");

        let t_pipe_end = Instant::now();
        let physical_pipeline_ms = (t_pipe_end - t_naga_end).as_secs_f64() * 1000.0;
        let total_ms = (t_pipe_end - t0).as_secs_f64() * 1000.0;

        self.physical = Some(shading::PhysicalPipelines { gbuf_pipe, light_pipe, resolve_pipe });
        self.compile_times.physical_naga_ms = Some(physical_naga_ms);
        self.compile_times.physical_pipeline_ms = Some(physical_pipeline_ms);
        Ok(total_ms)
    }

    /// Whether [`Renderer::prepare_physical`] succeeded.
    pub fn physical_ready(&self) -> bool {
        self.physical.is_some()
    }

    pub fn compile_times(&self) -> CompileTimes {
        self.compile_times
    }

    /// Physical naga + pipeline compile time in milliseconds, `None` before
    /// [`Renderer::prepare_physical`] succeeded.
    pub fn physical_compile_ms(&self) -> Option<f64> {
        Some(self.compile_times.physical_naga_ms? + self.compile_times.physical_pipeline_ms?)
    }

    /// HUD overlay texture uploads so far, as `(full, partial, skipped)`: an overlay with a
    /// [`FrameScene::hud_overlay_revision`] is skipped when the texture already holds that
    /// revision, and uploaded only in its [`FrameScene::hud_overlay_dirty`] rectangles when the
    /// texture holds the revision before; everything else (including the built-in HUD) is a
    /// full upload.
    pub fn hud_overlay_uploads(&self) -> (u64, u64, u64) {
        self.hud_overlay_uploads
    }

    /// [`Renderer::render_frame`] into the rectangle `rect = [x, y, width, height]` of
    /// `target_view` (split-screen: one renderer per view, each with its own history), leaving
    /// the rest of the target as it was. The frame is rendered at `config.output_size` and
    /// stretched to the rectangle, so set `output_size` to the rectangle's size for 1:1 pixels.
    /// The rectangle must lie inside the target. Nothing clears the target first: clear it
    /// yourself where no view covers it.
    pub fn render_frame_in_rect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        rect: [u32; 4],
        scene: &FrameScene<'_>,
    ) {
        self.present_rect = Some([rect[0], rect[1], rect[2].max(1), rect[3].max(1)]);
        self.render_frame(device, queue, encoder, target_view, scene);
        self.present_rect = None;
    }

    /// Encode a complete ray-traced + denoised + upscaled + post-processed frame into `target_view`.
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        scene: &FrameScene<'_>,
    ) {
        let phys = self.config.shading == ShadingModel::Physical && self.physical.is_some();
        if self.config.shading == ShadingModel::Physical && !phys && !self.warned_physical_unprepared {
            self.warned_physical_unprepared = true;
            let reason = self.physical_refusal.as_deref().unwrap_or("call Renderer::prepare_physical");
            eprintln!(
                "manifold-render: warning: physical shading is not prepared ({reason}); rendering stylised (warned once)"
            );
        }

        let out_sz = (self.config.output_size.0.max(1), self.config.output_size.1.max(1));
        // The preset's size, capped at `max_render_height` (see `planned_render_size`).
        let render_sz = self.planned_render_size(out_sz);

        let need_targets = self.targets.as_ref().is_none_or(|t| t.render_size != render_sz || t.output_size != out_sz);
        if need_targets {
            self.targets = Some(RenderTargets::new(device, render_sz, out_sz));
            self.prev_camera = None;
        }

        // Upload sprites (the first `MAX_SPRITES` of the list, sorted by cell) & dynamic posed 3D mesh BVHs
        let dropped_sprites = pack_sprites(scene.sprites, &mut self.sprites_sorted);
        if dropped_sprites > 0 && !self.warned_sprite_cap {
            self.warned_sprite_cap = true;
            eprintln!(
                "manifold-render: warning: {dropped_sprites} sprite(s) dropped this frame: only the first \
                 {MAX_SPRITES} of the list are drawn (warned once)"
            );
        }
        self.dropped_sprites = dropped_sprites;
        let sprite_count = self.sprites_sorted.len();
        if sprite_count > 0 {
            queue.write_buffer(&self.sprites_buf, 0, bytemuck::cast_slice(&self.sprites_sorted));
        }

        let mut has_view_model = false;
        self.dropped_mesh_instances = 0;
        let mesh_inst_count = if let Some(full) = scene.meshes
            && !full.is_empty()
        {
            // A frame that does not fit one storage binding per buffer (or the G-buffer's
            // instance and triangle limits) loses whole instances (see `truncate_to_fit`); the
            // normal path uses the frame as it is, without a copy.
            let cap_n = storage_max_elems::<GpuBvhNode>(device);
            let cap_t = storage_max_elems::<GpuMeshTri>(device).min(manifold_assets::MAX_FRAME_TRIS);
            let cap_i = storage_max_elems::<GpuMeshInst>(device).min(manifold_assets::MAX_FRAME_INSTANCES);
            let trimmed;
            let mf = if full.nodes.len() > cap_n || full.tris.len() > cap_t || full.instances.len() > cap_i {
                let mut t = full.clone();
                let dropped = t.truncate_to_fit(cap_n, cap_t, cap_i);
                if dropped > 0 && !self.warned_mesh_drop {
                    self.warned_mesh_drop = true;
                    eprintln!(
                        "manifold-render: warning: {dropped} mesh instance(s) dropped this frame: the frame needs \
                         {} triangles / {} nodes / {} instances but at most {cap_t} / {cap_n} / {cap_i} fit on this GPU \
                         (warned once)",
                        full.tris.len(),
                        full.nodes.len(),
                        full.instances.len()
                    );
                }
                self.dropped_mesh_instances = dropped;
                trimmed = t;
                &trimmed
            } else {
                full
            };
            upload_dynamic_storage(
                device,
                queue,
                "manifold-mesh-nodes",
                &mut self.mesh_nodes_buf,
                &mut self.mesh_nodes_cap,
                &mf.nodes,
                cap_n,
            );
            upload_dynamic_storage(
                device,
                queue,
                "manifold-mesh-tris",
                &mut self.mesh_tris_buf,
                &mut self.mesh_tris_cap,
                &mf.tris,
                cap_t,
            );
            if !self.warned_mesh_limits {
                let problems = full.limit_warnings();
                if !problems.is_empty() {
                    self.warned_mesh_limits = true;
                    for p in problems {
                        eprintln!("manifold-render: warning: {p} (warned once)");
                    }
                }
            }
            // The shaders find a cell's instances with a binary search, so upload them sorted by cell.
            // Instance indices in the G-buffer refer to this sorted buffer.
            has_view_model = sort_instances_by_cell(&mf.instances, &mut self.mesh_insts_sorted);
            upload_dynamic_storage(
                device,
                queue,
                "manifold-mesh-insts",
                &mut self.mesh_insts_buf,
                &mut self.mesh_insts_cap,
                &self.mesh_insts_sorted,
                cap_i,
            );
            mf.instances.len() as u32
        } else {
            self.mesh_insts_sorted.clear();
            0
        };

        let use_jitter = self.config.debug_view == DebugView::None && self.config.upscale_mode != UpscaleMode::Bilinear;
        let jitter = if use_jitter {
            halton_jitter(self.frame_index, self.config.quality_preset.jitter_phase_count())
        } else {
            [0.0, 0.0]
        };

        // Re-express previous frame's camera in the current start cell's coordinate chart for portal-seamless reprojection!
        let aspect = out_sz.0 as f32 / out_sz.1 as f32;
        let (fwd, right, up) = scene.camera.basis();
        let tan_half = (scene.camera.fov_y * 0.5).tan();

        let mut prev_pos_tan = [0.0f32; 4];
        let mut prev_fwd_aspect = [0.0f32; 4];
        let mut prev_right = [0.0f32; 4];
        let mut prev_up_valid = [0.0f32; 4];

        if !scene.reset_history
            && let Some(prev_cam) = self.prev_camera
        {
            let maybe_xf = if prev_cam.cell == scene.camera.cell {
                Some(manifold_core::topo::Xf::IDENTITY)
            } else if let Some(w) = scene.world {
                find_relative_xf(w, prev_cam.cell, scene.camera.cell, 4)
            } else {
                None
            };
            if let Some(xf) = maybe_xf {
                let p_pos = xf.point3(prev_cam.pos);
                let mut xformed_prev = prev_cam;
                xformed_prev.cell = scene.camera.cell;
                xformed_prev.pos = p_pos;
                xformed_prev.yaw = xf.yaw(prev_cam.yaw);
                xformed_prev.mirror = prev_cam.mirror ^ xf.mirror;
                let (pf, pr, pu) = xformed_prev.basis();
                prev_pos_tan = [p_pos[0], p_pos[1], p_pos[2], (prev_cam.fov_y * 0.5).tan()];
                prev_fwd_aspect = [pf[0], pf[1], pf[2], aspect];
                prev_right = [pr[0], pr[1], pr[2], 0.0];
                prev_up_valid = [pu[0], pu[1], pu[2], 1.0];
            }
        }

        // Unfold dynamic colored point/spot lights across Euclidean doorways & Non-Euclidean portals into target cells.
        let dropped = pack_dynamic_lights(
            scene.world,
            Some(scene.camera.cell),
            scene.dynamic_lights,
            &mut self.dyn_lights_scratch,
        );
        if dropped > 0 && !self.warned_dyn_light_cap {
            self.warned_dyn_light_cap = true;
            eprintln!(
                "manifold-render: warning: {dropped} dynamic light(s) dropped this frame: their cell images \
                 do not fit the {MAX_GPU_DYN_LIGHTS}-entry GPU light table (warned once)"
            );
        }
        self.dropped_dyn_lights = dropped;
        let gpu_dyn_lights = &self.dyn_lights_scratch;
        if !gpu_dyn_lights.is_empty() {
            queue.write_buffer(&self.dyn_lights_buf, 0, bytemuck::cast_slice(gpu_dyn_lights));
        }
        let dyn_light_count = gpu_dyn_lights.len().min(MAX_GPU_DYN_LIGHTS) as u32;

        let mut view_flags = if scene.camera.mirror { 1u32 } else { 0 };
        if scene.sky.enabled {
            view_flags |= 2;
        }
        if scene.flashlight.enabled {
            view_flags |= 4;
        }
        if has_view_model {
            view_flags |= 8; // `VIEW_FLAG_VIEWMODEL` in march.wgsl
        }
        view_flags |= (dyn_light_count & 0xFFFF) << 8;

        let uniforms = RenderUniforms {
            cam_pos_tan: [scene.camera.pos[0], scene.camera.pos[1], scene.camera.pos[2], tan_half],
            cam_fwd_aspect: [fwd[0], fwd[1], fwd[2], aspect],
            cam_right_jx: [right[0], right[1], right[2], jitter[0]],
            cam_up_jy: [up[0], up[1], up[2], jitter[1]],
            prev_pos_tan,
            prev_fwd_aspect,
            prev_right,
            prev_up_valid,
            res_info: [render_sz.0 as f32, render_sz.1 as f32, out_sz.0 as f32, out_sz.1 as f32],
            counts: [scene.camera.cell, self.cell_count, sprite_count as u32, mesh_inst_count],
            mode_flags: [
                self.config.quality.as_u32(),
                self.config.debug_view.as_u32(),
                self.frame_index,
                view_flags,
            ],
            fog_info: [scene.fog_color[0], scene.fog_color[1], scene.fog_color[2], scene.fog_density],
            light_time: [
                scene.light_color[0],
                scene.light_color[1],
                scene.light_color[2],
                scene.time_secs,
            ],
            sky_zenith: [
                scene.sky.zenith_color[0],
                scene.sky.zenith_color[1],
                scene.sky.zenith_color[2],
                scene.sky.sun_intensity,
            ],
            sky_horizon: [
                scene.sky.horizon_color[0],
                scene.sky.horizon_color[1],
                scene.sky.horizon_color[2],
                scene.flashlight.range,
            ],
            sun_dir: [
                scene.sky.sun_dir[0],
                scene.sky.sun_dir[1],
                scene.sky.sun_dir[2],
                scene.flashlight.spot_cos,
            ],
            sun_color: [
                scene.sky.sun_color[0],
                scene.sky.sun_color[1],
                scene.sky.sun_color[2],
                scene.flashlight.intensity,
            ],
            vfx_counts: [
                self.decal_kind_count,
                (self.decal_records.len() as u32).saturating_sub(self.decal_kind_count),
                0,
                0,
            ],
            view_player: [scene.view_player as u32, 0, 0, 0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let targets = self.targets.as_mut().unwrap();

        // Update HUD overlay RGBA8 texture (`manifold-ui` pre-rendered buffer or built-in `draw_hud_rgba`).
        // An overlay with a revision is not uploaded again while the texture holds that revision,
        // and only its changed rectangles are uploaded when the texture holds the one before.
        let full_rect = [0, 0, out_sz.0, out_sz.1];
        if let Some(overlay) = scene.hud_overlay_rgba
            && overlay.len() == targets.hud_cpu_buf.len()
        {
            let revision = scene.hud_overlay_revision;
            let previous = revision.and_then(|r| r.checked_sub(1));
            if revision.is_some() && revision == targets.hud_revision {
                self.hud_overlay_uploads.2 += 1;
            } else if let Some(rects) = scene.hud_overlay_dirty
                && previous.is_some()
                && previous == targets.hud_revision
            {
                for &[x, y, w, h] in rects {
                    // Clamped to the overlay; empty rectangles upload nothing.
                    let (x0, y0) = (x.min(out_sz.0), y.min(out_sz.1));
                    let (x1, y1) = (x.saturating_add(w).min(out_sz.0), y.saturating_add(h).min(out_sz.1));
                    if x0 >= x1 || y0 >= y1 {
                        continue;
                    }
                    for row in y0 as usize..y1 as usize {
                        let a = (row * out_sz.0 as usize + x0 as usize) * 4;
                        let b = (row * out_sz.0 as usize + x1 as usize) * 4;
                        targets.hud_cpu_buf[a..b].copy_from_slice(&overlay[a..b]);
                    }
                    targets.write_hud_rect(queue, [x0, y0, x1 - x0, y1 - y0]);
                }
                self.hud_overlay_uploads.1 += 1;
            } else {
                targets.hud_cpu_buf.copy_from_slice(overlay);
                targets.write_hud_rect(queue, full_rect);
                self.hud_overlay_uploads.0 += 1;
            }
            targets.hud_revision = revision;
        } else {
            if let Some(hud) = scene.hud {
                draw_hud_rgba(hud, scene.post.profile, &mut targets.hud_cpu_buf, out_sz.0, out_sz.1);
            } else {
                targets.hud_cpu_buf.fill(0);
            }
            targets.write_hud_rect(queue, full_rect);
            self.hud_overlay_uploads.0 += 1;
            targets.hud_revision = None;
        }

        // Pass 1: G-Buffer Primary Ray Trace
        let gbuf_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-gbuf-bg"),
            layout: &self.gbuf_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.sprites_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.sprite_atlas_view),
                },
                wgpu::BindGroupEntry { binding: 4, resource: self.mesh_nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.mesh_tris_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.mesh_insts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.mesh_tex_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.large_tex_view) },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-gbuffer"),
                color_attachments: &[
                    Some(clear_att(&targets.g_pos_t_view)),
                    Some(clear_att(&targets.g_ids_view)),
                    Some(clear_att(&targets.g_norm_mot_view)),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if phys { &self.physical.as_ref().unwrap().gbuf_pipe } else { &self.gbuf_pipe });
            pass.set_bind_group(0, &gbuf_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 2: Ray-Traced Shadows, Reflections & GI
        let light_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-light-bg"),
            layout: &self.light_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.sprites_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.sprite_atlas_view),
                },
                wgpu::BindGroupEntry { binding: 4, resource: self.mesh_nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.mesh_tris_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.mesh_insts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.mesh_tex_view) },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.decor_atlas_view),
                },
                wgpu::BindGroupEntry { binding: 9, resource: self.decor_rects_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&self.decal_atlas_view),
                },
                wgpu::BindGroupEntry { binding: 11, resource: self.decal_rects_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&targets.g_pos_t_view),
                },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&targets.g_ids_view) },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&targets.g_norm_mot_view),
                },
                wgpu::BindGroupEntry { binding: 15, resource: self.dyn_lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: wgpu::BindingResource::TextureView(&self.custom_pbr_tex_view),
                },
                wgpu::BindGroupEntry { binding: 17, resource: self.custom_pbr_slots_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::Sampler(&self.mesh_sampler) },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: wgpu::BindingResource::TextureView(&self.large_tex_view),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-light"),
                color_attachments: &[
                    Some(clear_att(&targets.diff_irrad_view)),
                    Some(clear_att(&targets.spec_em_view)),
                    Some(clear_att(&targets.albedo_rough_view)),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if phys { &self.physical.as_ref().unwrap().light_pipe } else { &self.light_pipe });
            pass.set_bind_group(0, &light_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 3: Edge-Aware Spatial Denoise + Depth/Motion Extraction
        let resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-resolve-bg"),
            layout: &self.resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.g_pos_t_view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&targets.g_ids_view) },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.g_norm_mot_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&targets.diff_irrad_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&targets.spec_em_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&targets.albedo_rough_view),
                },
                wgpu::BindGroupEntry { binding: 7, resource: self.cells_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-resolve"),
                color_attachments: &[
                    Some(clear_att(&targets.resolved_hdr_view)),
                    Some(clear_att(&targets.dlss_depth_view)),
                    Some(clear_att(&targets.dlss_motion_view)),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(if phys { &self.physical.as_ref().unwrap().resolve_pipe } else { &self.resolve_pipe });
            pass.set_bind_group(0, &resolve_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 4: Multi-Vendor Upscaler (NVIDIA DLSS / Apple Metal TSR / AMD FSR-TSR + RCAS)
        let eff_upscale_mode =
            if self.config.debug_view != DebugView::None { UpscaleMode::Bilinear } else { self.config.upscale_mode };
        let upscaled_hdr_view = self.upscaler.upscale_view(
            device,
            queue,
            encoder,
            0,
            eff_upscale_mode,
            self.config.quality_preset,
            self.config.rcas_sharpness,
            render_sz,
            out_sz,
            jitter,
            scene.reset_history || prev_up_valid[3] < 0.5,
            &targets.resolved_hdr,
            &targets.resolved_hdr_view,
            &targets.dlss_depth,
            &targets.dlss_depth_view,
            &targets.dlss_motion,
            &targets.dlss_motion_view,
        );

        // Pass 5: HDR Bloom + Tone Mapping Profile + HUD Overlay
        let profile_code = match scene.post.profile {
            PostProfile::CleanModern => 0.0,
            PostProfile::CinematicFilmic => 1.0,
            PostProfile::RetroCamcorder => 2.0,
            PostProfile::HighContrastSciFi => 3.0,
        };
        let is_srgb_surface = if self.target_format.is_srgb() { 1.0 } else { 0.0 };
        let post_u = PostUniforms {
            size_time_exp: [out_sz.0 as f32, out_sz.1 as f32, scene.post.time, scene.post.exposure],
            effects: [
                if self.config.debug_view == DebugView::None { scene.post.bloom_intensity } else { 0.0 },
                scene.post.glitch,
                scene.post.threat,
                scene.post.snow,
            ],
            flags: [
                if self.config.debug_view == DebugView::None { profile_code } else { 0.0 },
                is_srgb_surface,
                if self.config.debug_view == DebugView::None { scene.post.vignette } else { 0.0 },
                if self.config.debug_view != DebugView::None { 1.0 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.post_uniform_buf, 0, bytemuck::bytes_of(&post_u));

        let bloom_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-bloom-bg"),
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.post_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(upscaled_hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(upscaled_hdr_view) },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.hud_tex_view),
                },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-bloom"),
                color_attachments: &[Some(clear_att(&targets.bloom_tex_view))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bloom_pipe);
            pass.set_bind_group(0, &bloom_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        let present_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-present-bg"),
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.post_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(upscaled_hdr_view) },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&targets.bloom_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.hud_tex_view),
                },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
            ],
        });
        {
            let mut att = clear_att(target_view);
            if self.present_rect.is_some() {
                // Split-screen: keep what the other views drew.
                att.ops.load = wgpu::LoadOp::Load;
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-pass-present"),
                color_attachments: &[Some(att)],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some([x, y, w, h]) = self.present_rect {
                pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, w, h);
            }
            pass.set_pipeline(&self.present_pipe);
            pass.set_bind_group(0, &present_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        let _ = &targets.g_norm_mot;
        self.prev_camera = Some(scene.camera);
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Render `scene` offscreen and return `(rgba8_pixels, width, height)`.
    pub fn render_to_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &FrameScene<'_>,
    ) -> (Vec<u8>, u32, u32) {
        let out_w = self.config.output_size.0.max(1);
        let out_h = self.config.output_size.1.max(1);

        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-headless-rgba8"),
            size: wgpu::Extent3d { width: out_w, height: out_h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let row_bytes = (out_w * 4).div_ceil(256) * 256;
        let stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-headless-readback"),
            size: (row_bytes * out_h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-headless-enc") });
        self.render_frame(device, queue, &mut enc, &out_view, scene);
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(out_h),
                },
            },
            wgpu::Extent3d { width: out_w, height: out_h, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);

        let slice = stage.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll headless GPU render");
        let mapped = slice.get_mapped_range().expect(READBACK_FAILED);
        let mut rgba = Vec::with_capacity((out_w * out_h * 4) as usize);
        for py in 0..out_h {
            let off = (py * row_bytes) as usize;
            rgba.extend_from_slice(&mapped[off..off + (out_w * 4) as usize]);
        }
        drop(mapped);
        stage.unmap();
        (rgba, out_w, out_h)
    }

    /// Read back unjittered GPU G-buffer primary hits and compare pixel-for-pixel against CPU `march`.
    pub fn check_cpu_gpu_parity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &World,
        camera: Camera,
    ) -> ParityReport {
        let saved_mode = self.config.upscale_mode;
        let saved_dbg = self.config.debug_view;
        self.config.upscale_mode = UpscaleMode::Bilinear;
        self.config.debug_view = DebugView::CellId;

        let scene = FrameScene { world: Some(world), camera, reset_history: true, ..FrameScene::default() };
        let _ = self.render_to_rgba8(device, queue, &scene);
        self.config.upscale_mode = saved_mode;
        self.config.debug_view = saved_dbg;

        let targets = self.targets.as_ref().expect("targets allocated");
        let (rw, rh) = targets.render_size;

        let pos_row_bytes = (rw * 16).div_ceil(256) * 256;
        let ids_row_bytes = (rw * 8).div_ceil(256) * 256;

        let pos_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity-pos"),
            size: (pos_row_bytes * rh) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let ids_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity-ids"),
            size: (ids_row_bytes * rh) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("parity-copy") });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.g_pos_t,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &pos_stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pos_row_bytes),
                    rows_per_image: Some(rh),
                },
            },
            wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
        );
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.g_ids,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &ids_stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ids_row_bytes),
                    rows_per_image: Some(rh),
                },
            },
            wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);

        pos_stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        ids_stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll parity");

        let pos_map = pos_stage.slice(..).get_mapped_range().expect(READBACK_FAILED);
        let ids_map = ids_stage.slice(..).get_mapped_range().expect(READBACK_FAILED);

        let aspect = rw as f32 / rh as f32;
        let mut total = 0usize;
        let mut exact_matches = 0usize;
        let mut max_dist_diff = 0.0f32;

        for py in 0..rh {
            let ny = 1.0 - ((py as f32 + 0.5) / rh as f32) * 2.0;
            let p_row = &pos_map[(py * pos_row_bytes) as usize..];
            let i_row = &ids_map[(py * ids_row_bytes) as usize..];
            for px in 0..rw {
                let nx = ((px as f32 + 0.5) / rw as f32) * 2.0 - 1.0;
                let dir = camera.ray(nx, ny, aspect);
                let cpu_hit = march(world, camera.cell, camera.pos, dir, 60.0, 192);

                let p_off = (px * 16) as usize;
                let gpu_t = f32::from_le_bytes(p_row[p_off + 12..p_off + 16].try_into().unwrap());
                let i_off = (px * 8) as usize;
                let ids_x = u32::from_le_bytes(i_row[i_off..i_off + 4].try_into().unwrap());
                let ids_y = u32::from_le_bytes(i_row[i_off + 4..i_off + 8].try_into().unwrap());
                let gpu_cell = ids_x & 0xFFFF;
                let gpu_surf = ids_y & 0xF;

                let cpu_surf = surf_to_gpu_id(cpu_hit.surf);
                total += 1;
                let dt = (gpu_t - cpu_hit.t).abs();
                if gpu_surf == cpu_surf && gpu_cell == cpu_hit.cell && dt < 0.02 {
                    exact_matches += 1;
                    max_dist_diff = max_dist_diff.max(dt);
                }
            }
        }

        drop(pos_map);
        drop(ids_map);
        pos_stage.unmap();
        ids_stage.unmap();

        ParityReport {
            width: rw,
            height: rh,
            total_pixels: total,
            matching_pixels: exact_matches,
            agreement_ratio: if total > 0 { exact_matches as f64 / total as f64 } else { 1.0 },
            max_matched_distance_error: max_dist_diff,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    pub width: u32,
    pub height: u32,
    pub total_pixels: usize,
    pub matching_pixels: usize,
    pub agreement_ratio: f64,
    pub max_matched_distance_error: f32,
}

fn surf_to_gpu_id(s: Surf) -> u32 {
    match s {
        Surf::Miss => 0,
        Surf::Void => 1,
        Surf::Floor => 2,
        Surf::Ceil => 3,
        Surf::Wall => 4,
        Surf::Pillar => 5,
        Surf::Riser => 6,
        Surf::Soffit => 7,
        Surf::ExitPanel => 8,
        Surf::Prop => 9,
        Surf::Sky => 12,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_ro_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_float_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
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

fn tex_uint_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn color_target(format: wgpu::TextureFormat) -> wgpu::ColorTargetState {
    wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL }
}

fn clear_att(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
    }
}

fn create_storage_buf(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let size = (bytes.len().max(16) as u64).div_ceil(16) * 16;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..bytes.len() as u64).get_mapped_range_mut().expect("map storage buffer");
        view.copy_from_slice(bytes);
    }
    buf.unmap();
    buf
}

/// Pack the first [`MAX_SPRITES`] of `sprites` into `out` in ascending cell order (stable, so
/// same-cell order is kept; the shaders binary-search a cell's run). Returns how many sprites
/// past the cap were left out.
fn pack_sprites(sprites: &[SpriteInst], out: &mut Vec<GpuSprite>) -> usize {
    let keep = sprites.len().min(MAX_SPRITES);
    out.clear();
    out.extend(sprites[..keep].iter().map(GpuSprite::from));
    out.sort_by_key(|s| s.ids[0]);
    sprites.len() - keep
}

/// CPU twin of `sprite_lower_bound` in `march.wgsl` (used by tests).
#[cfg(test)]
fn sprite_lower_bound(sprites: &[GpuSprite], cell: u32) -> usize {
    sprites.partition_point(|s| s.ids[0] < cell)
}

/// Unfold `lights` into per-cell GPU entries (at most [`MAX_GPU_DYN_LIGHTS`]) written to `out`.
/// Each light is unfolded through sight-passable portals into the cells its radius reaches and is
/// added with all of those cell images or not at all, so a light is never cut off at a cell edge.
/// When the table cannot hold every light, lights whose cell is fewer portal hops from `view_cell`
/// go first (ties keep the caller's order). Returns the number of lights dropped.
fn pack_dynamic_lights(
    world: Option<&World>,
    view_cell: Option<u32>,
    lights: &[DynamicLightInput],
    out: &mut Vec<GpuDynamicLight>,
) -> usize {
    let mut order: Vec<usize> = (0..lights.len()).collect();
    let dropped = pack_dynamic_lights_in_order(world, lights, &order, out);
    let (Some(w), Some(vc)) = (world, view_cell) else {
        return dropped;
    };
    if dropped == 0 {
        return 0;
    }
    // Overflow: rank lights by portal hops from the viewer and pack again.
    let hops: std::collections::HashMap<u32, u32> =
        manifold_core::topo::unfold(w, vc, 64, 4096, manifold_core::topo::pass_sight)
            .into_iter()
            .map(|u| (u.cell, u.depth))
            .collect();
    order.sort_by_key(|&i| hops.get(&lights[i].cell).copied().unwrap_or(u32::MAX));
    pack_dynamic_lights_in_order(world, lights, &order, out)
}

/// Normalised spot direction and cone cosine; a (near-)zero direction makes it a point light
/// (`spot_cos = 0`) instead of normalising a zero vector into NaN on the GPU.
fn spot_cone(dir: [f32; 3], cos: f32) -> ([f32; 3], f32) {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if !len.is_finite() || len <= 1.0e-6 {
        return ([0.0; 3], 0.0);
    }
    ([dir[0] / len, dir[1] / len, dir[2] / len], cos)
}

fn pack_dynamic_lights_in_order(
    world: Option<&World>,
    lights: &[DynamicLightInput],
    order: &[usize],
    out: &mut Vec<GpuDynamicLight>,
) -> usize {
    out.clear();
    let mut dropped = 0;
    let mut images: Vec<GpuDynamicLight> = Vec::with_capacity(24);
    for dl in order.iter().map(|&i| &lights[i]) {
        if dl.intensity <= 1e-4 || dl.radius <= 0.05 {
            continue;
        }
        let (spot_dir, spot_cos) = spot_cone(dl.spot_dir, dl.spot_cos);
        images.clear();
        if let Some(w) = world
            && (dl.cell as usize) < w.len()
        {
            let depth = (dl.radius.ceil() as u32).clamp(1, 3);
            let unfolded = manifold_core::topo::unfold(w, dl.cell, depth, 24, manifold_core::topo::pass_sight);
            for u in unfolded {
                let inv = u.to_root.inverse();
                let lp = inv.point([dl.pos[0], dl.pos[1]]);
                // Skip cells the light cannot reach: the shader ignores points past the radius.
                let nearest = [lp[0].clamp(0.0, 1.0), lp[1].clamp(0.0, 1.0)];
                let gap = ((lp[0] - nearest[0]).powi(2) + (lp[1] - nearest[1]).powi(2)).sqrt();
                if gap >= dl.radius {
                    continue;
                }
                let lz = dl.pos[2] - u.to_root.dz;
                let ld_xy = inv.dir([spot_dir[0], spot_dir[1]]);
                images.push(GpuDynamicLight {
                    pos_radius: [lp[0], lp[1], lz, dl.radius],
                    color_intensity: [dl.color[0], dl.color[1], dl.color[2], dl.intensity],
                    spot_dir_cos: [ld_xy[0], ld_xy[1], spot_dir[2], spot_cos],
                    cell_flags: [u.cell, 0, 0, 0],
                });
            }
        } else {
            images.push(GpuDynamicLight {
                pos_radius: [dl.pos[0], dl.pos[1], dl.pos[2], dl.radius],
                color_intensity: [dl.color[0], dl.color[1], dl.color[2], dl.intensity],
                spot_dir_cos: [spot_dir[0], spot_dir[1], spot_dir[2], spot_cos],
                cell_flags: [dl.cell, 0, 0, 0],
            });
        }
        if out.len() + images.len() > MAX_GPU_DYN_LIGHTS {
            dropped += 1;
            continue;
        }
        out.extend_from_slice(&images);
    }
    dropped
}

/// Copy `instances` into `out` in ascending cell order (stable, so same-cell order is kept),
/// with each cell's view-model instances ([`INST_FLAG_VIEWMODEL`]) at the head of its run: the
/// G-buffer's view-model test scans only that head. Returns whether any view model is present.
fn sort_instances_by_cell(instances: &[GpuMeshInst], out: &mut Vec<GpuMeshInst>) -> bool {
    out.clear();
    out.extend_from_slice(instances);
    out.sort_by_key(|i| (i.cell, i.meta[2] & INST_FLAG_VIEWMODEL == 0));
    out.iter().any(|i| i.meta[2] & INST_FLAG_VIEWMODEL != 0)
}

/// CPU twin of `mesh_inst_lower_bound` in `march.wgsl` (used by tests).
#[cfg(test)]
fn mesh_inst_lower_bound(insts: &[GpuMeshInst], cell: u32) -> usize {
    let (mut lo, mut hi) = (0usize, insts.len());
    for _ in 0..32 {
        if lo >= hi {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        if insts[mid].cell < cell {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Most elements of `T` one storage-buffer binding of `device` can hold (its
/// `max_storage_buffer_binding_size`, and `max_buffer_size`, over the element size).
fn storage_max_elems<T>(device: &wgpu::Device) -> usize {
    let limits = device.limits();
    let bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    usize::try_from(bytes / std::mem::size_of::<T>() as u64).unwrap_or(usize::MAX)
}

/// Write `data` to the storage buffer `buf` (bound whole), growing it by doubling when it is too
/// small, but never past `max_elems` elements (from [`storage_max_elems`]): at most the first
/// `max_elems` elements are uploaded, so a caller that must not be truncated checks first.
fn upload_dynamic_storage<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    buf: &mut wgpu::Buffer,
    cap: &mut usize,
    data: &[T],
    max_elems: usize,
) {
    let max_elems = max_elems.max(1);
    let data = &data[..data.len().min(max_elems)];
    if data.is_empty() {
        return;
    }
    if data.len() > *cap {
        let mut new_cap = (*cap).max(1);
        while new_cap < data.len() {
            new_cap = new_cap.saturating_mul(2);
        }
        let new_cap = new_cap.min(max_elems);
        *buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (new_cap * std::mem::size_of::<T>()).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *cap = new_cap;
    }
    queue.write_buffer(buf, 0, bytemuck::cast_slice(data));
}

fn upload_rgba_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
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
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Number of texture-array layers (of `requested`) that fit the device's `max_layers` limit.
/// Panic message when a rendered frame cannot be mapped for reading: wgpu only refuses the
/// mapping after the device is gone (the driver crashed, timed out or ran out of memory).
const READBACK_FAILED: &str = "could not read the rendered frame back: the GPU device was lost \
     (driver crash, timeout or out of memory)";

fn clamp_layer_count(requested: usize, max_layers: u32) -> usize {
    requested.min(max_layers.max(1) as usize)
}

/// Like [`clamp_layer_count`] but keeps whole albedo/normal/ORM triples.
fn clamp_custom_pbr_layer_count(requested: usize, max_layers: u32) -> usize {
    if requested <= max_layers as usize { requested } else { (max_layers as usize / 3) * 3 }
}

/// How many of `requested` custom PBR layers this device keeps ([`clamp_custom_pbr_layer_count`]),
/// with a warning when some are dropped.
fn custom_pbr_layers_that_fit(device: &wgpu::Device, requested: usize) -> usize {
    let max_layers = device.limits().max_texture_array_layers;
    let keep = clamp_custom_pbr_layer_count(requested, max_layers);
    if keep < requested {
        eprintln!(
            "manifold-render: warning: {requested} custom PBR layers ({} materials) exceed the device limit of \
             {max_layers} texture-array layers; materials whose maps do not fit use their procedural look",
            requested / 3
        );
    }
    keep
}

/// Layers to allocate for `keep` custom PBR layers: rounded up to a multiple of 24 (eight slots)
/// so a few more overrides fit without growing the array, at most the device's `max_layers` in
/// whole triples, never fewer than `keep` (already within the device's limit) or 1.
fn custom_pbr_capacity_for(keep: usize, max_layers: u32) -> u32 {
    let whole_triples = (max_layers as usize / 3) * 3;
    (keep.div_ceil(24) * 24).min(whole_triples).max(keep).max(1) as u32
}

/// The slot table (first 256 entries; the rest procedural) with every slot disabled
/// (`u32::MAX`) whose three layers are not all below `kept_layers`.
fn custom_pbr_slots_within(slots: &[u32], kept_layers: usize) -> [u32; 256] {
    let mut out = [u32::MAX; 256];
    for (o, &s) in out.iter_mut().zip(slots) {
        if s != u32::MAX && (s as usize).saturating_add(3) <= kept_layers {
            *o = s;
        }
    }
    out
}

/// Which of the first `layer_count` custom PBR layers hold colour (`true`: an enabled slot's
/// base layer, its albedo) rather than data (the normal and ORM layers after it, and layers no
/// slot names). Read from the slot table, since games may fill the layers in any order.
fn custom_pbr_colour_layers(slots: &[u32], layer_count: usize) -> Vec<bool> {
    let mut colour = vec![false; layer_count];
    for &s in slots.iter().filter(|&&s| s != u32::MAX) {
        if let Some(c) = colour.get_mut(s as usize) {
            *c = true;
        }
    }
    colour
}

/// Each enabled slot's override scale, checked with
/// [`manifold_assets::starter::checked_override_scale`]: a value outside `[0.001, 1]` or not finite
/// becomes 1.0, and the slots that had one are named in one warning. Disabled slots, and slots
/// past the end of `scale`, get 1.0.
fn checked_custom_pbr_scales(slots: &[u32; 256], scale: &[f32]) -> [f32; 256] {
    let mut out = [1.0f32; 256];
    let mut bad = Vec::new();
    for (k, &s) in slots.iter().enumerate() {
        if s == u32::MAX {
            continue;
        }
        match manifold_assets::starter::checked_override_scale(scale.get(k).copied().unwrap_or(1.0)) {
            Ok(v) => out[k] = v,
            Err(e) => bad.push(format!("slot {k}: {e}")),
        }
    }
    if !bad.is_empty() {
        eprintln!(
            "manifold-render: warning: material override scale must be in [0.001, 1]; using 1.0 for {}",
            bad.join(", ")
        );
    }
    out
}

/// Build a `MESH_TEX_SIZE`² RGBA8 texture array from `layers` (one white layer when empty).
/// The caller must already have clamped `layers` to the device's array-layer limit. A layer with
/// the wrong byte size is left white instead of failing validation.
fn create_mesh_tex_array(device: &wgpu::Device, queue: &wgpu::Queue, layers: &[Vec<u8>]) -> wgpu::TextureView {
    let (tex, view) = create_layer_array(device, layers.len().max(1) as u32);
    if layers.is_empty() {
        write_layers(queue, &tex, &[vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize]], 0);
    } else {
        write_layers(queue, &tex, layers, 0);
    }
    view
}

/// An empty `MESH_TEX_SIZE`² RGBA8 texture array with room for `capacity` layers (at least 1).
fn create_layer_array(device: &wgpu::Device, capacity: u32) -> (wgpu::Texture, wgpu::TextureView) {
    create_sized_layer_array(device, "manifold-mesh-tex-array", MESH_TEX_SIZE, capacity, 1)
}

/// An empty `size`² RGBA8 texture array with `mips` mip levels and room for `capacity` layers.
fn create_sized_layer_array(
    device: &wgpu::Device,
    label: &str,
    size: u32,
    capacity: u32,
    mips: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: capacity.max(1) },
        mip_level_count: mips.max(1),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        // COPY_SRC: a growing mesh texture array copies its layers into the larger one.
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view)
}

/// Write `layers` into `tex` starting at array layer `first`; a layer of the wrong byte size is
/// written white instead of failing validation.
fn write_layers(queue: &wgpu::Queue, tex: &wgpu::Texture, layers: &[Vec<u8>], first: u32) {
    let layer_bytes = (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize;
    let white = vec![255u8; layer_bytes];
    for (i, layer) in layers.iter().enumerate() {
        let z = first + i as u32;
        let data: &[u8] = if layer.len() == layer_bytes {
            layer
        } else {
            eprintln!(
                "manifold-render: warning: texture layer {z} has {} bytes, expected {layer_bytes}; using white",
                layer.len()
            );
            &white
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(MESH_TEX_SIZE * 4),
                rows_per_image: Some(MESH_TEX_SIZE),
            },
            wgpu::Extent3d { width: MESH_TEX_SIZE, height: MESH_TEX_SIZE, depth_or_array_layers: 1 },
        );
    }
}

/// Write mesh texture `layers` (each `size`² RGBA8) with their full mip chain into `tex`
/// (created with every mip level of `size`) starting at array layer `first`. The mips are built
/// on the CPU (`manifold_assets::mip_chain`: linear-light, alpha-weighted box filter) after fully
/// transparent texels took their neighbours' colour (`bleed_transparent_texels`). A layer
/// whose byte size is not `size`² RGBA8 is written white instead of failing validation.
fn write_mipped_layers(queue: &wgpu::Queue, tex: &wgpu::Texture, layers: &[Vec<u8>], first: u32, size: u32) {
    let layer_bytes = (size * size * 4) as usize;
    let white = vec![255u8; layer_bytes];
    for (i, layer) in layers.iter().enumerate() {
        let z = first + i as u32;
        let data: &[u8] = if layer.len() == layer_bytes {
            layer
        } else {
            eprintln!(
                "manifold-render: warning: mesh texture layer {z} has {} bytes, expected {layer_bytes} ({size}x{size}); using white",
                layer.len()
            );
            &white
        };
        // Fully transparent texels take their visible neighbours' colour on the GPU copy only
        // (filtering would blend their hidden colour into cutout edges); the mips are built from
        // that copy. The registry's layer, which the CPU twin and the exporter read, is unchanged.
        let bled = manifold_assets::mesh_texture::bleed_transparent_texels(data, size);
        let data = bled.as_deref().unwrap_or(data);
        write_layer_level(queue, tex, z, 0, size, data);
        for (k, level) in manifold_assets::mip_chain(data, size).iter().enumerate() {
            write_layer_level(queue, tex, z, k as u32 + 1, (size >> (k + 1)).max(1), level);
        }
    }
}

/// Write mip `level` (side `side`, RGBA8 `bytes`) of array layer `z` of `tex`.
fn write_layer_level(queue: &wgpu::Queue, tex: &wgpu::Texture, z: u32, level: u32, side: u32, bytes: &[u8]) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: level,
            origin: wgpu::Origin3d { x: 0, y: 0, z },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side * 4), rows_per_image: Some(side) },
        wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
    );
}

/// Write custom PBR override `layers` (each `size`² RGBA8) with their full mip chain into `tex`
/// (created with every mip level of `size`), `layers[i]` at array layer `first + i`. Level 0 is
/// the bytes as given; levels 1.. are plain 2x2 averages
/// ([`manifold_assets::mesh_texture::mip_chain_unweighted`]): in linear light for a colour
/// (albedo) layer (`kinds[i] == true`), byte by byte for data layers (normal, ORM), so neither
/// alpha (the ORM map's alpha is the emission mask) nor transparent texels change other channels.
/// A layer whose byte size is not `size`² RGBA8 is written white instead of failing validation.
fn write_custom_pbr_layers(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layers: &[Vec<u8>],
    kinds: &[bool],
    first: u32,
    size: u32,
) {
    let layer_bytes = (size * size * 4) as usize;
    let white = vec![255u8; layer_bytes];
    for (i, layer) in layers.iter().enumerate() {
        let z = first + i as u32;
        let data: &[u8] = if layer.len() == layer_bytes {
            layer
        } else {
            eprintln!(
                "manifold-render: warning: custom PBR texture layer {z} has {} bytes, expected {layer_bytes} ({size}x{size}); using white",
                layer.len()
            );
            &white
        };
        write_layer_level(queue, tex, z, 0, size, data);
        let colour = kinds.get(i).copied().unwrap_or(false);
        for (k, level) in manifold_assets::mesh_texture::mip_chain_unweighted(data, size, colour).iter().enumerate() {
            write_layer_level(queue, tex, z, k as u32 + 1, (size >> (k + 1)).max(1), level);
        }
    }
}

/// Side at which large mesh texture layers are stored on a device with `limits`:
/// [`manifold_assets::LARGE_MESH_TEX_SIZE`] (1024), or `MESH_TEX_SIZE` (256) on a device that
/// offers only the baseline texture-array layers ([`manifold_assets::BASELINE_TEXTURE_LAYERS`],
/// e.g. under `MANIFOLD_MAX_TEXTURE_LAYERS=256`) or cannot hold 1024-texel textures. A
/// baseline device is treated as a small one, so large pictures cost it no more memory than
/// standard layers.
pub fn large_mesh_texture_size_for(limits: &wgpu::Limits) -> u32 {
    let large = manifold_assets::LARGE_MESH_TEX_SIZE;
    if limits.max_texture_dimension_2d < large
        || limits.max_texture_array_layers as usize <= manifold_assets::BASELINE_TEXTURE_LAYERS
    {
        MESH_TEX_SIZE
    } else {
        large
    }
}

/// `layers` (`1024x1024`) as stored at side `size`: below 1024 colour is reduced with an area
/// filter and alpha point-sampled (`manifold_assets::mesh_texture::reduce_large_layer`), so
/// cutouts agree with the CPU twin `tri_alpha_layers_stored`.
fn stored_large_layers(layers: &[Vec<u8>], size: u32) -> std::borrow::Cow<'_, [Vec<u8>]> {
    let large = manifold_assets::LARGE_MESH_TEX_SIZE;
    if size >= large {
        return std::borrow::Cow::Borrowed(layers);
    }
    std::borrow::Cow::Owned(
        layers
            .iter()
            .map(|l| {
                if l.len() == manifold_assets::LARGE_MESH_TEX_BYTES {
                    manifold_assets::mesh_texture::reduce_large_layer(l, size)
                } else {
                    l.clone() // wrong size: written white by `write_mipped_layers`, with a warning
                }
            })
            .collect(),
    )
}

/// The placeholder large array: one white 1x1 layer (no large layers uploaded).
fn empty_large_tex_array(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let (tex, view) = create_sized_layer_array(device, "manifold-mesh-tex-large-array", 1, 1, 1);
    write_mipped_layers(queue, &tex, &[vec![255u8; 4]], 0, 1);
    view
}

/// An empty mipmapped `size`² mesh texture array for `capacity` layers.
fn create_mesh_layer_array(
    device: &wgpu::Device,
    label: &str,
    size: u32,
    capacity: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    create_sized_layer_array(device, label, size, capacity, manifold_assets::mip_level_count(size))
}

/// A new mipmapped `size`² mesh texture array for `capacity` layers holding the first `count`
/// layers of `old` (same size, every mip level), copied on the GPU.
fn grown_mesh_layer_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    old: &wgpu::Texture,
    count: u32,
    label: &str,
    size: u32,
    capacity: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let (tex, view) = create_mesh_layer_array(device, label, size, capacity.max(count));
    let mut enc =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-mesh-tex-grow") });
    for level in 0..manifold_assets::mip_level_count(size).min(old.mip_level_count()) {
        let side = (size >> level).max(1);
        let at = |texture| wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        };
        enc.copy_texture_to_texture(
            at(old),
            at(&tex),
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: count },
        );
    }
    queue.submit([enc.finish()]);
    (tex, view)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(cell: u32, tag: u32) -> GpuMeshInst {
        let mut i = GpuMeshInst::zeroed();
        i.cell = cell;
        i.meta[3] = tag;
        i
    }

    fn grid_world(w: u32, h: u32) -> (World, manifold_core::Patch) {
        use manifold_core::consts::{CEIL, mat};
        let mut b = manifold_core::WorldBuilder::new();
        let room = b.euclidean_room(w, h, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, false, 0);
        (b.finish(manifold_core::world::LevelMeta::default()), room)
    }

    fn light_at(cell: u32, radius: f32) -> DynamicLightInput {
        DynamicLightInput {
            cell,
            pos: [0.5, 0.5, 0.8],
            color: [1.0, 0.8, 0.6],
            intensity: 2.0,
            radius,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
        }
    }

    #[test]
    fn dynamic_lights_are_packed_whole_or_not_at_all() {
        let (world, room) = grid_world(8, 8);
        let lights: Vec<DynamicLightInput> = (0..40).map(|k| light_at(room.at(k % 8, (k / 8) % 8), 2.5)).collect();
        let mut out = Vec::new();
        let dropped = pack_dynamic_lights(Some(&world), None, &lights, &mut out);
        assert!(out.len() <= MAX_GPU_DYN_LIGHTS);
        assert!(dropped > 0, "40 large lights should overflow the table");

        // Replay first-fit with each light's own image count: the packed table must be exactly
        // the concatenation of the lights that fit.
        let mut expect = Vec::new();
        let mut expect_dropped = 0;
        let mut single = Vec::new();
        for l in &lights {
            pack_dynamic_lights(Some(&world), None, std::slice::from_ref(l), &mut single);
            assert!(!single.is_empty());
            // Every image's cell is reachable within the radius (the centre cell is always included).
            assert!(single.iter().any(|g| g.cell_flags[0] == l.cell));
            if expect.len() + single.len() > MAX_GPU_DYN_LIGHTS {
                expect_dropped += 1;
            } else {
                expect.extend_from_slice(&single);
            }
        }
        assert_eq!(dropped, expect_dropped);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&out), bytemuck::cast_slice::<_, u8>(&expect));
    }

    #[test]
    fn dynamic_lights_nearest_the_view_are_kept_first() {
        let (world, room) = grid_world(40, 1);
        // Two lights per cell, listed far-to-near; ~5 cell images each, so about half fit.
        // `intensity` tags each light with its cell's x so the kept set can be read back.
        let lights: Vec<DynamicLightInput> = (0..80u32)
            .rev()
            .map(|k| DynamicLightInput { intensity: 1.0 + (k / 2) as f32, ..light_at(room.at(k / 2, 0), 2.4) })
            .collect();
        let mut out = Vec::new();
        let dropped = pack_dynamic_lights(Some(&world), Some(room.at(0, 0)), &lights, &mut out);
        assert!(dropped > 0);
        let kept_x: std::collections::BTreeSet<u32> = out.iter().map(|g| (g.color_intensity[3] - 1.0) as u32).collect();
        let max_kept = *kept_x.last().unwrap();
        // Kept lights are exactly the nearest ones: x = 0..=max_kept with no gaps, far ones dropped.
        assert_eq!(kept_x, (0..=max_kept).collect());
        assert!(max_kept < 39);
    }

    #[test]
    fn spot_light_without_direction_becomes_point_light() {
        assert_eq!(spot_cone([0.0; 3], 0.8), ([0.0; 3], 0.0));
        assert_eq!(spot_cone([f32::NAN, 0.0, 0.0], 0.8), ([0.0; 3], 0.0));
        let (d, c) = spot_cone([0.0, 0.0, -2.0], 0.8);
        assert_eq!((d, c), ([0.0, 0.0, -1.0], 0.8));
        let (world, room) = grid_world(2, 1);
        let mut out = Vec::new();
        let l = DynamicLightInput { spot_cos: 0.8, ..light_at(room.at(0, 0), 1.0) };
        pack_dynamic_lights(Some(&world), None, &[l], &mut out);
        assert!(out.iter().all(|g| g.spot_dir_cos == [0.0; 4]));
    }

    #[test]
    fn dynamic_light_skips_cells_beyond_its_radius() {
        let (world, room) = grid_world(8, 1);
        let mut out = Vec::new();
        pack_dynamic_lights(Some(&world), None, &[light_at(room.at(0, 0), 1.2)], &mut out);
        // From the middle of cell 0 a radius of 1.2 reaches cells 0 and 1 only (cell 2 starts 1.5 away).
        let cells: Vec<u32> = out.iter().map(|g| g.cell_flags[0]).collect();
        assert_eq!(cells, vec![room.at(0, 0), room.at(1, 0)]);
    }

    #[test]
    fn texture_layer_request_is_capped_at_2048_and_never_below_the_baseline() {
        assert_eq!(texture_layers_to_request(2048, None), 2048);
        assert_eq!(texture_layers_to_request(8192, None), 2048);
        assert_eq!(texture_layers_to_request(512, None), 512);
        assert_eq!(texture_layers_to_request(2048, Some("256")), 256);
        assert_eq!(texture_layers_to_request(2048, Some("100")), 256);
        assert_eq!(texture_layers_to_request(2048, Some("nonsense")), 2048);
        // All 128 material slots fit the custom PBR array at 2,048 layers, 85 at the baseline.
        assert_eq!(clamp_custom_pbr_layer_count(384, 2048) / 3, 128);
        assert_eq!(clamp_custom_pbr_layer_count(384, 256) / 3, 85);
    }

    #[test]
    fn cell_count_warning_only_above_16_bit_ids() {
        assert!(cell_count_warning(0).is_none());
        assert!(cell_count_warning(MAX_SHADED_CELLS).is_none());
        assert!(cell_count_warning(MAX_SHADED_CELLS + 1).is_some());
    }

    #[test]
    fn texture_layers_are_clamped_to_the_device_limit() {
        assert_eq!(clamp_layer_count(10, 256), 10);
        assert_eq!(clamp_layer_count(300, 256), 256);
        assert_eq!(clamp_layer_count(0, 256), 0);
        // Custom PBR keeps whole albedo/normal/ORM triples.
        assert_eq!(clamp_custom_pbr_layer_count(255, 256), 255);
        assert_eq!(clamp_custom_pbr_layer_count(384, 256), 255);
        assert_eq!(clamp_custom_pbr_layer_count(384, 2048), 384);

        let mut slots = [u32::MAX; 128];
        slots[0] = 0;
        slots[5] = 252;
        slots[9] = 255;
        slots[127] = 381;
        let kept = custom_pbr_slots_within(&slots, 255);
        assert_eq!(kept[0], 0);
        assert_eq!(kept[5], 252);
        assert_eq!(kept[9], u32::MAX);
        assert_eq!(kept[127], u32::MAX);
        assert_eq!(kept[1], u32::MAX);
        let kept = custom_pbr_slots_within(&slots, 384);
        assert_eq!(&kept[..128], &slots[..]);
        assert!(kept[128..].iter().all(|&s| s == u32::MAX));
    }

    #[test]
    fn custom_pbr_array_has_room_for_whole_groups_of_eight_slots() {
        assert_eq!(custom_pbr_capacity_for(0, 2048), 1);
        assert_eq!(custom_pbr_capacity_for(3, 2048), 24);
        assert_eq!(custom_pbr_capacity_for(24, 2048), 24);
        assert_eq!(custom_pbr_capacity_for(27, 2048), 48);
        assert_eq!(custom_pbr_capacity_for(384, 2048), 384);
        // Baseline device: whole triples (255), and never below the kept layers.
        assert_eq!(custom_pbr_capacity_for(250, 256), 255);
        assert_eq!(custom_pbr_capacity_for(255, 256), 255);
        assert_eq!(custom_pbr_capacity_for(256, 256), 256);
    }

    #[test]
    fn instances_sorted_by_cell_form_contiguous_runs_found_by_lower_bound() {
        let cells = [7u32, 2, 7, 0, 9, 2, 2, 7, 5, 0, 9, 9, 1];
        let src: Vec<GpuMeshInst> = cells.iter().enumerate().map(|(k, &c)| inst(c, k as u32)).collect();
        let mut sorted = Vec::new();
        sort_instances_by_cell(&src, &mut sorted);
        assert_eq!(sorted.len(), src.len());
        assert!(sorted.windows(2).all(|w| w[0].cell <= w[1].cell));
        for cell in 0..11u32 {
            let lo = mesh_inst_lower_bound(&sorted, cell);
            let run: Vec<u32> = sorted[lo..].iter().take_while(|i| i.cell == cell).map(|i| i.meta[3]).collect();
            let expect: Vec<u32> = src.iter().filter(|i| i.cell == cell).map(|i| i.meta[3]).collect();
            // Every instance of the cell is found, in original (stable) order.
            assert_eq!(run, expect, "cell {cell}");
        }
        assert_eq!(mesh_inst_lower_bound(&[], 3), 0);
    }

    /// The upload order the shaders rely on: a frame built from placements in any order (here
    /// interleaved across cells, with portal copies and view models) reaches the GPU sorted by
    /// cell, each cell's view models at the head of its run.
    #[test]
    fn uploaded_instances_are_sorted_by_cell_with_view_models_first() {
        let (world, room) = grid_world(4, 2);
        let mut frame = MeshGpuFrame::new();
        let bvh = manifold_assets::build_bvh(&[GpuMeshTri {
            e1: [0.1, 0.0, 0.0],
            e2: [0.0, 0.1, 0.1],
            ..GpuMeshTri::zeroed()
        }]);
        let (root, count) = manifold_assets::append_bvh_to_frame(&mut frame, &bvh);
        for (k, tag) in (0..24u32).zip(0u16..) {
            let cell = room.at(k % 4, (k / 4) % 2);
            let pose = manifold_core::world::Pose::new(cell, if k % 5 == 0 { 0.97 } else { 0.5 }, 0.5, 0.0);
            if k % 7 == 3 {
                manifold_assets::place_view_model_instance(
                    &mut frame,
                    cell,
                    [0.5, 0.5, 0.8],
                    0.0,
                    manifold_assets::MeshTilt::NONE,
                    false,
                    1.0,
                    root,
                    count,
                    0,
                    bvh.aabb_min,
                    bvh.aabb_max,
                    tag,
                );
            } else {
                manifold_assets::place_bvh_instance_in_world(
                    &mut frame,
                    &world,
                    root,
                    count,
                    0,
                    bvh.aabb_min,
                    bvh.aabb_max,
                    tag,
                    pose,
                    0.0,
                    1.0,
                    false,
                );
            }
        }
        assert!(frame.instances.windows(2).any(|w| w[0].cell > w[1].cell), "test input must be unsorted");
        let mut uploaded = Vec::new();
        assert!(sort_instances_by_cell(&frame.instances, &mut uploaded));
        assert!(!sort_instances_by_cell(&frame.instances[..1], &mut Vec::new()));
        assert_eq!(uploaded.len(), frame.instances.len());
        let vm = |i: &GpuMeshInst| i.meta[2] & INST_FLAG_VIEWMODEL != 0;
        for w in uploaded.windows(2) {
            assert!(w[0].cell < w[1].cell || (w[0].cell == w[1].cell && (vm(&w[0]) || !vm(&w[1]))), "{w:?}");
        }
        // Same instances, same relative order within each (cell, kind) group.
        for cell in 0..world.len() as u32 {
            for want_vm in [true, false] {
                let pick = |v: &[GpuMeshInst]| {
                    v.iter().filter(|i| i.cell == cell && vm(i) == want_vm).map(|i| i.meta[0]).collect::<Vec<_>>()
                };
                assert_eq!(pick(&uploaded), pick(&frame.instances));
            }
        }
    }

    /// Names of all functions called directly inside `block` (recursing into nested control flow).
    fn walk_called_functions(block: &naga::Block, module: &naga::Module, out: &mut std::collections::HashSet<String>) {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::Call { function, .. } => {
                    if let Some(n) = &module.functions[*function].name {
                        out.insert(n.clone());
                    }
                }
                naga::Statement::Block(b) => walk_called_functions(b, module, out),
                naga::Statement::If { accept, reject, .. } => {
                    walk_called_functions(accept, module, out);
                    walk_called_functions(reject, module, out);
                }
                naga::Statement::Loop { body, continuing, .. } => {
                    walk_called_functions(body, module, out);
                    walk_called_functions(continuing, module, out);
                }
                naga::Statement::Switch { cases, .. } => {
                    for c in cases {
                        walk_called_functions(&c.body, module, out);
                    }
                }
                _ => {}
            }
        }
    }

    /// Names of all functions called anywhere in `module`.
    fn called_functions(module: &naga::Module) -> std::collections::HashSet<String> {
        let mut out = std::collections::HashSet::new();
        for (_, f) in module.functions.iter() {
            walk_called_functions(&f.body, module, &mut out);
        }
        for ep in &module.entry_points {
            walk_called_functions(&ep.function.body, module, &mut out);
        }
        out
    }

    #[test]
    fn light_module_is_the_ordered_concatenation_of_its_files() {
        let files = shading::light_files(ShadingModel::Stylised);
        let names: Vec<&str> = files.iter().map(|(n, _)| *n).collect();
        let expected = [
            "march.wgsl",
            "shade_common.wgsl",
            "light_decl.wgsl",
            "light_styl.wgsl",
            "light_brdf.wgsl",
            "light_sky.wgsl",
            "light_surface.wgsl",
            "light_mesh.wgsl",
            "light_mesh_styl.wgsl",
            "light_cell.wgsl",
            "light_cell_styl.wgsl",
            "light_lights.wgsl",
            "light_jobs.wgsl",
            "light_secondary.wgsl",
            "light.wgsl",
        ];
        assert_eq!(names, expected);
        let uniq: std::collections::HashSet<&str> = names.iter().copied().collect();
        assert_eq!(uniq.len(), names.len(), "duplicate file in light_files(Stylised)");

        let mut expected_src = String::from("const PHYSICAL: bool = false;");
        expected_src.push('\n');
        expected_src.push_str(&manifold_core::wgsl::prelude());
        expected_src.push('\n');
        expected_src.push_str(manifold_assets::materials_wgsl());
        for (_, part) in files {
            expected_src.push('\n');
            expected_src.push_str(part);
        }
        assert_eq!(light_shader_source(), expected_src);
    }

    #[test]
    fn light_declarations_need_no_materials_library() {
        let mut src = manifold_core::wgsl::prelude();
        for part in [
            include_str!("march.wgsl"),
            include_str!("shade_common.wgsl"),
            include_str!("light_decl.wgsl"),
            include_str!("light_surface.wgsl"),
            include_str!("light_mesh.wgsl"),
            include_str!("light_brdf.wgsl"),
            include_str!("light_sky.wgsl"),
        ] {
            src.push('\n');
            src.push_str(part);
        }
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("WGSL parse error in materials-free light subset:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("Naga validation error in materials-free light subset:\n{e:?}"));
    }

    #[test]
    fn primary_shading_functions_exist_with_their_signatures() {
        let module = naga::front::wgsl::parse_str(&light_shader_source()).unwrap();
        let find_fn = |name: &str| {
            module
                .functions
                .iter()
                .find_map(|(_, f)| (f.name.as_deref() == Some(name)).then_some(f))
                .unwrap_or_else(|| panic!("function `{name}` missing from light module"))
        };
        let mesh_fn = find_fn("shade_mesh_primary");
        assert_eq!(mesh_fn.arguments.len(), 1);
        let ret_ty = mesh_fn.result.as_ref().expect("shade_mesh_primary return type").ty;
        assert_eq!(module.types[ret_ty].name.as_deref(), Some("PrimarySurface"));

        let cell_fn = find_fn("shade_cell_primary");
        assert_eq!(cell_fn.arguments.len(), 2);
        let cell_ret_ty = cell_fn.result.as_ref().expect("shade_cell_primary return type").ty;
        assert_eq!(module.types[cell_ret_ty].name.as_deref(), Some("PrimarySurface"));

        for name in [
            "start_light_job_styl",
            "start_job_styl",
            "dynamic_lights_styl",
            "quality_off_styl",
            "secondary_radiance_styl",
        ] {
            let _ = find_fn(name);
        }

        let ep = module.entry_points.iter().find(|e| e.name == "fs_light").expect("fs_light entry point");
        let mut fs_calls = std::collections::HashSet::new();
        walk_called_functions(&ep.function.body, &module, &mut fs_calls);
        assert!(fs_calls.contains("shade_mesh_primary"), "fs_light does not call shade_mesh_primary");
        assert!(fs_calls.contains("shade_cell_primary"), "fs_light does not call shade_cell_primary");
    }

    #[test]
    fn primary_surface_has_the_contract_layout() {
        let module = naga::front::wgsl::parse_str(&light_shader_source()).unwrap();
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("PrimarySurface"))
            .expect("PrimarySurface missing");
        let naga::TypeInner::Struct { members, .. } = &ty.inner else {
            panic!("PrimarySurface is not a struct");
        };
        let got: Vec<(&str, &naga::TypeInner)> =
            members.iter().map(|m| (m.name.as_deref().unwrap_or(""), &module.types[m.ty].inner)).collect();
        let f32_s = naga::Scalar::F32;
        let u32_s = naga::Scalar::U32;
        let expected = [
            ("albedo", naga::TypeInner::Vector { size: naga::VectorSize::Tri, scalar: f32_s }),
            ("rough", naga::TypeInner::Scalar(f32_s)),
            ("emissive", naga::TypeInner::Vector { size: naga::VectorSize::Tri, scalar: f32_s }),
            ("gloss", naga::TypeInner::Scalar(f32_s)),
            ("shade_n", naga::TypeInner::Vector { size: naga::VectorSize::Tri, scalar: f32_s }),
            ("metallic", naga::TypeInner::Scalar(f32_s)),
            ("emission", naga::TypeInner::Vector { size: naga::VectorSize::Quad, scalar: f32_s }),
            ("occlusion", naga::TypeInner::Scalar(f32_s)),
            ("flags", naga::TypeInner::Scalar(u32_s)),
            ("material", naga::TypeInner::Scalar(u32_s)),
        ];
        assert_eq!(got.len(), expected.len());
        for ((gn, gt), (en, et)) in got.into_iter().zip(expected.iter()) {
            assert_eq!(gn, *en);
            assert_eq!(gt, et, "PrimarySurface.{gn} type mismatch");
        }
    }

    #[test]
    fn shaders_use_the_per_edge_visual_helpers() {
        let light = naga::front::wgsl::parse_str(&light_shader_source()).unwrap();
        let calls = called_functions(&light);
        for f in ["edge_wall_mat", "edge_frame_tint", "edge_frame_weight"] {
            assert!(calls.contains(f), "light.wgsl does not call {f}");
        }
        let resolve = naga::front::wgsl::parse_str(&resolve_shader_source()).unwrap();
        let calls = called_functions(&resolve);
        for f in ["edge_frame_tint", "edge_frame_weight"] {
            assert!(calls.contains(f), "resolve.wgsl does not call {f}");
        }
    }

    #[test]
    fn mesh_structs_match_their_wgsl_layout_and_leaf_size() {
        let module = naga::front::wgsl::parse_str(&gbuffer_shader_source()).unwrap();
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let size_of = |name: &str| {
            let (h, _) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("{name} missing from WGSL"));
            layouter[h].size as usize
        };
        assert_eq!(size_of("GpuMeshTri"), std::mem::size_of::<GpuMeshTri>());
        assert_eq!(size_of("GpuMeshInst"), std::mem::size_of::<GpuMeshInst>());
        assert_eq!(size_of("GpuBvhNode"), std::mem::size_of::<GpuBvhNode>());
        assert_eq!(std::mem::size_of::<GpuMeshTri>() % 16, 0);
        // The shaders' leaf loop covers the largest leaf the BVH builder makes.
        let leaf = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some("MAX_LEAF_TRIS"))
            .map(|(_, c)| match module.global_expressions[c.init] {
                naga::Expression::Literal(naga::Literal::U32(v)) => v,
                ref e => panic!("unexpected MAX_LEAF_TRIS init {e:?}"),
            })
            .expect("MAX_LEAF_TRIS in march.wgsl");
        assert_eq!(leaf, manifold_assets::MAX_LEAF_TRIS);
    }

    #[test]
    fn custom_pbr_uniform_matches_wgsl() {
        let module = naga::front::wgsl::parse_str(&light_shader_source()).unwrap();
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (h, _) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("CustomPbrSlots"))
            .expect("CustomPbrSlots in light.wgsl");
        assert_eq!(layouter[h].size as usize, std::mem::size_of::<CustomPbrUniform>());
        assert_eq!(std::mem::size_of::<CustomPbrUniform>(), 9216);
        // Disabled slots: no emission, scale 1.0; enabled slots carry their scale, yzw = 0.
        let mut slots = [u32::MAX; 256];
        slots[3] = 0;
        slots[200] = 3;
        let mut scale = [0.25f32; 256];
        scale[3] = 0.5;
        let u = CustomPbrUniform::new(&slots, &[[1.0; 4]; 256], &scale);
        assert_eq!((u.params[3], u.params[4]), ([0.5, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]));
        assert_eq!((u.emissive[3], u.emissive[4]), ([1.0; 4], [0.0; 4]));
        assert_eq!((u.slots[200], u.params[200], u.emissive[200]), (3, [0.25, 0.0, 0.0, 0.0], [1.0; 4]));
        // Shorter tables (a 128-slot caller): the rest is procedural.
        let u = CustomPbrUniform::new(&slots[..128], &[[1.0; 4]; 128], &[]);
        assert_eq!((u.slots[3], u.params[3]), (0, [1.0, 0.0, 0.0, 0.0]));
        assert!(u.slots[128..].iter().all(|&s| s == u32::MAX));
        assert!(u.emissive[128..].iter().all(|e| *e == [0.0; 4]));
    }

    #[test]
    fn colour_layers_follow_the_slot_table() {
        // Slot 0 at layer 3, slot 7 at layer 0, slot 9 past the kept layers; layers 6..8 unnamed.
        let mut slots = [u32::MAX; 256];
        slots[0] = 3;
        slots[7] = 0;
        slots[9] = 12;
        let kinds = custom_pbr_colour_layers(&slots, 9);
        assert_eq!(kinds, vec![true, false, false, true, false, false, false, false, false]);
        assert!(custom_pbr_colour_layers(&[u32::MAX; 128], 0).is_empty());
        // Scales: enabled slots checked (out of range or NaN -> 1.0), disabled slots 1.0.
        let mut scale = [0.5f32; 256];
        scale[0] = 2.0;
        scale[9] = f32::NAN;
        let checked = checked_custom_pbr_scales(&slots, &scale);
        assert_eq!((checked[0], checked[7], checked[9], checked[1]), (1.0, 0.5, 1.0, 1.0));
    }

    #[test]
    fn all_render_shaders_validate_with_naga() {
        let mut cases = Vec::new();
        for m in [ShadingModel::Stylised, ShadingModel::Physical] {
            let tag = m.name();
            cases.push((format!("gbuffer:{tag}"), gbuffer_shader_source_for(m)));
            cases.push((format!("light:{tag}"), light_shader_source_for(m)));
            cases.push((format!("resolve:{tag}"), resolve_shader_source_for(m)));
        }
        cases.push(("post".to_string(), post_shader_source().to_string()));
        for (name, src) in cases {
            let module =
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{e}"));
            let mut validator =
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
            validator.validate(&module).unwrap_or_else(|e| panic!("Naga validation error in {name}:\n{e:?}"));
        }
    }

    #[test]
    fn sprites_are_capped_in_list_order_and_sorted_into_cell_runs() {
        let sprite = |cell: u32, tag: u8| SpriteInst {
            cell,
            pos: [0.5; 3],
            half_width: 0.1,
            height: 0.2,
            kind: tag,
            frame: 0,
            owner: 0,
            yaw: 0.0,
            glow: 0.0,
            alpha: 1.0,
            near_skip: 0.0,
            ..SpriteInst::default()
        };
        let cells = [7u32, 2, 7, 0, 9, 2, 2, 7, 5, 0, 9, 9, 1];
        let src: Vec<SpriteInst> = cells.iter().enumerate().map(|(k, &c)| sprite(c, k as u8)).collect();
        let mut packed = Vec::new();
        assert_eq!(pack_sprites(&src, &mut packed), 0);
        assert!(packed.windows(2).all(|w| w[0].ids[0] <= w[1].ids[0]));
        for cell in 0..11u32 {
            let lo = sprite_lower_bound(&packed, cell);
            let run: Vec<u32> = packed[lo..].iter().take_while(|s| s.ids[0] == cell).map(|s| s.ids[1] & 0xFF).collect();
            let expect: Vec<u32> = src.iter().filter(|s| s.cell == cell).map(|s| s.kind as u32).collect();
            assert_eq!(run, expect, "cell {cell}");
        }

        // Past the cap the end of the list is dropped, whatever the cells.
        let long: Vec<SpriteInst> = (0..MAX_SPRITES + 10).map(|k| sprite((MAX_SPRITES + 10 - k) as u32, 1)).collect();
        assert_eq!(pack_sprites(&long, &mut packed), 10);
        assert_eq!(packed.len(), MAX_SPRITES);
        assert_eq!(packed[0].ids[0], 11, "the 10 last sprites (cells 1..=10) are the dropped ones");
    }
}
