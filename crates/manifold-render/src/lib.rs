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
//! - **Headless & Verification Ready**: Offscreen PNG rendering, 10 diagnostic G-buffer/lighting debug
//!   views, CPU unfolded map rendering, and pixel-by-pixel CPU-vs-GPU ray-tracer parity verification.

#![forbid(unsafe_code)]

pub mod atmosphere;
mod bloom;
mod blue_noise;
#[doc(hidden)]
pub use blue_noise::{BLUE_NOISE_SEED, BLUE_NOISE_SIZE, blue_noise_data, generate_blue_noise};
mod cell_runs;
mod cell_tlas;
pub mod clouds;
pub mod debug_cpu;
mod denoise;
pub use denoise::Denoise;
#[doc(hidden)]
pub use denoise::{DenoiseReadback, DenoiseTuning};
pub mod device;
pub mod env;
pub mod env_map;
mod environment;
mod exposure;
#[doc(hidden)]
pub mod fixtures;
mod fog_shafts;
pub mod hdr;
mod instances;
mod light_profiles;
mod memory;
mod mesh_materials;
mod mesh_upload;
pub mod night_sky;
mod passes;
mod physical_options;
pub use physical_options::PhysicalOptions;
#[doc(hidden)]
pub mod probes;
mod readback;
pub mod realism_demo;
pub mod reference;
pub mod shading;
mod sky_build;
mod surface_params;
#[doc(hidden)]
pub mod test_support;
mod timing;
mod walk_cost;

pub use debug_cpu::{CpuPrimaryHit, trace_primary_with_meshes};
pub use debug_cpu::{
    PARITY_MAX_STEPS, PARITY_RANGE, PHYSICAL_PARITY_MAX_STEPS, PHYSICAL_PARITY_RANGE, trace_primary_with_mesh_layers,
    trace_primary_with_mesh_layers_physical,
};
pub use mesh_upload::{MeshUploadStats, mesh_buffer_capacity};
pub use readback::{GBufferReadback, GBufferSample, ResolvedReadback};
pub use sky_build::SkyUpdate;
pub use timing::{
    GpuTimer, MsStats, PassId, PassSpan, PassSummary, PassTimings, TIMER_QUERY_COUNT, summarize_pass_timings,
};

pub use atmosphere::{Atmosphere, AtmosphereParams, PhysicalSun, SkyViewLut, physical_sky_map};
pub use debug_cpu::{render_cpu_preview_png, render_unfolded_map_png};
pub use device::{
    BackendPreference, GpuAdapterReport, GpuContext, SOFTWARE_GPU_ENV, SoftwareGpuPolicy, TEXTURE_LAYERS_ENV,
    build_adapter_report, check_adapter_kind, create_headless_context, create_headless_context_with_storage_limit,
    create_headless_context_with_texture_layers, enumerate_adapters, request_adapter, request_adapter_with_policy,
    required_limits, texture_layers_to_request,
};
pub use device::{GPU_TIMESTAMPS_ENV, OPTIONAL_FEATURES, features_to_request, required_features};
pub use device::{NO_GPU_ENV, no_gpu_from_value};
pub use env::{
    DEFAULT_PHYSICAL_EV100, EV100_UNITY, EnvUniforms, MIN_PRIMARY_RANGE, MIN_SUN_SHADOW_REACH, PHYSICAL_MAX_RAY_STEPS,
    PHYSICAL_PRIMARY_RANGE, STYL_TO_NITS, STYLISED_PRIMARY_RANGE, SUN_SHADOW_REACH, ev100_to_exposure, gradient_sky_sh,
    sun_disc_radiance,
};
pub use env_map::{
    EnvironmentMap, ExtractedSun, GRADIENT_SKY_NITS_PER_LUX, PreparedEnvironment, load_environment_hdr,
    write_environment_hdr,
};
#[doc(hidden)]
pub use environment::{
    ENV_ALPHA_PER_TEXEL, ENV_GGX_LEVELS, ENV_MAP_HEIGHT, ENV_MAP_MIPS, ENV_MAP_WIDTH, ENV_PREFILTER_SAMPLES,
    ENV_STORE_TARGET, EnvMapTexture, EnvPrefilter, SUN_REBUILD_ANGLE, SkyFrameInfo, env_sampler,
};
pub use exposure::ExposureReadout;
pub use light_profiles::{
    DEFAULT_PANEL_COLOR, DEFAULT_PANEL_LUMENS, DEFAULT_PANEL_SIZE, LIGHT_PROFILE_FLAG_SCENE_TINT,
    LIGHT_PROFILE_FLAG_TWO_SIDED, LIGHT_PROFILES_BYTES, LightProfile, MAX_LIGHT_PROFILES,
};
pub use manifold_core::world::Backdrop;
pub use manifold_upscale::UpscaleTimestamps;
pub use manifold_upscale::{
    ActiveUpscaler, GpuVendor, PHYSICAL_RCAS_SHARPNESS, PHYSICAL_TSR_BLEND_BASE, QualityPreset,
    STYLISED_RCAS_SHARPNESS, STYLISED_TSR_BLEND_BASE, UpscaleMode,
};
pub use memory::{MemoryEntry, MemoryReport, texture_bytes, texture_footprint};
#[doc(hidden)]
pub use shading::{
    AUX_FLAG_REACTIVE, pack_aux_alpha, pack_aux_alpha_flags, pack_diff_alpha, unpack_aux_alpha, unpack_aux_alpha_flags,
    unpack_diff_alpha,
};
pub use shading::{
    CompileTimes, ShadingModel, denoise_shader_source, gbuffer_shader_source_for, gbuffer_shader_source_with,
    light_shader_source_for, light_shader_source_with, physical_mode_support, physical_mode_support_for_flags,
    probe_shader_source, resolve_shader_source_for,
};
#[doc(hidden)]
pub use walk_cost::decode_walk_cost_pixel;
pub use walk_cost::{
    GBUFFER_LOOP_BOUND, PHYSICAL_GBUFFER_LOOP_BOUND, PHYSICAL_LIGHT_LOOP_BOUND, STYLISED_LIGHT_LOOP_BOUND,
    WALK_COST_JOBS, WalkCostPixel, WalkCostPixels, WalkCostReport, walk_cost_job_name,
};

use bytemuck::{Pod, Zeroable};
use manifold_assets::INST_FLAG_VIEWMODEL;
use manifold_assets::{AssetRegistry, DecalLook, builtin_decal_look};
use manifold_assets::{
    AtlasRect, GpuBvhNode, GpuMeshInst, GpuMeshTri, MESH_TEX_SIZE, MeshGpuFrame, decal_atlas, decor_atlas, sprite_atlas,
};
use manifold_core::gpu::GpuCell;
use manifold_core::march::{Surf, march_physical, march_primary};
use manifold_core::view::{Camera, GpuSprite, HudState, MAX_SPRITES, PostEffectsState, SpriteInst};
use manifold_core::view::{MAX_DECALS_PER_CELL, MAX_PLACED_DECALS, PlacedDecal};
use manifold_core::world::{SkySettings, World};
use manifold_upscale::Upscaler;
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

/// Physical-mode cell count gate: returns `Err` when `cells > MAX_SHADED_CELLS` (`65,536`), since
/// physical shading packs 16-bit luminaire source cell ids and G-buffer cell ids.
pub fn check_physical_cell_count(cells: usize) -> Result<(), String> {
    if cells > MAX_SHADED_CELLS {
        Err(format!(
            "physical shading refuses worlds with {cells} cells (maximum is {MAX_SHADED_CELLS} due to 16-bit \
             cell ids in the G-buffer and luminaire profile packing)"
        ))
    } else {
        Ok(())
    }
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

/// Width (in cells) of what one traced pixel covers at `distance` cells along the view axis, for a
/// camera with vertical field of view `fov_y` (radians) traced at `render_height` pixels (the
/// traced height, before upscaling: `Renderer::render_size().1`). It is the expression the shaders
/// use for texture and grain footprints: `distance * 2 * tan(fov_y / 2) / render_height`. Returns
/// 0 for a non-finite or negative distance, a field of view outside `0..PI` or a zero height.
///
/// Use it to keep thin geometry visible: a part narrower than about one footprint (a wire of
/// radius below half of it) is hit by some pixels' rays and missed by others and breaks into dots,
/// so clamp `PartBuilder::add_wire`'s radius to `0.5 * pixel_footprint(..)` at the farthest
/// distance the wire should read as a line. At the default `Quality` preset in a 1920x1080 window
/// (720 traced rows) with a 60-degree view, a pixel is 0.0016 cells (3.2 mm) wide per cell (2 m)
/// of distance: about 8 mm at 5 m, so a 4 mm wire is thinner than a pixel beyond about 2.5 m.
pub fn pixel_footprint(distance: f32, fov_y: f32, render_height: u32) -> f32 {
    if !(distance.is_finite() && distance >= 0.0)
        || !(fov_y.is_finite() && fov_y > 0.0 && fov_y < std::f32::consts::PI)
        || render_height == 0
    {
        return 0.0;
    }
    distance * 2.0 * (fov_y * 0.5).tan() / render_height as f32
}

/// Total G-buffer MRT bytes/sample (`Rgba32Float` 16B + `Rg32Uint` 8B + `Rgba16Float` 8B = 32B).
pub const GBUFFER_BYTES_PER_SAMPLE: u32 = 32;

/// Ray-tracing secondary-ray budget tier.
///
/// In physical shading `High` is `Low` plus two ray features, traced reflections and near-field
/// GI; [`PhysicalOptions::reflections`] and [`PhysicalOptions::near_field_gi`] switch them one by
/// one (for example `High` with `near_field_gi: Some(false)` is a middle tier with reflections
/// only). At `Low` glossy surfaces reflect the light probes and, under open sky, the sky map.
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
    /// Walk-loop iterations per pixel (r: light loop, g: G-buffer loop, b: a job cut short); see
    /// [`Renderer::read_walk_cost`].
    WalkCost,
    /// Physical mode: each pixel's nearest light probe (irradiance over pi); blue = no data yet,
    /// magenta = invalid (inside geometry). Stylised mode has no probes and shows the diffuse
    /// irradiance.
    Probes,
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
            Self::WalkCost => 10,
            Self::Probes => 11,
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
            "walk_cost" | "walkcost" | "cost" => Some(Self::WalkCost),
            "probes" | "probe" => Some(Self::Probes),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderConfig {
    pub quality: RayQuality,
    pub upscale_mode: UpscaleMode,
    pub quality_preset: QualityPreset,
    /// RCAS sharpening after the upscaler, `0..=1`. Default `0.45`, the stylised default. Choose
    /// it with [`RenderConfig::set_rcas_sharpness`] / [`RenderConfig::with_rcas_sharpness`] (what
    /// `--sharpness` does): the value is then the one every frame uses, on either shading model.
    /// A value assigned to this field directly keeps its old meaning: used as it is, except that
    /// a physical frame reads exactly `0.45` as "not set" and uses `0.15`
    /// ([`RenderConfig::effective_rcas_sharpness`]). Sharpening that was never chosen follows the
    /// shading model: `0.45` stylised, `0.15` physical.
    pub rcas_sharpness: f32,
    /// `true` once the sharpness was chosen with [`RenderConfig::set_rcas_sharpness`] (or
    /// `--sharpness`): `rcas_sharpness` is then used exactly, whatever its value and whichever
    /// shading model draws, and switching models leaves it alone. `false` (the default, also for
    /// settings saved before this field existed) leaves the sharpness to follow the shading model.
    #[serde(default)]
    pub rcas_sharpness_explicit: bool,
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
    /// once. Changing it on a live renderer does not rebuild the uploaded mesh texture arrays;
    /// call the mesh texture upload functions again ([`Renderer::upload_mesh_textures`],
    /// [`Renderer::upload_large_mesh_textures`]) for colour mips of the new model.
    #[serde(default)]
    pub shading: ShadingModel,
    /// Physical mode only: whether lighting is denoised (default) or shown raw.
    #[serde(default)]
    pub denoise: Denoise,
    /// Physical mode only: per-feature switches (reflections, near-field GI, sky reflection) and
    /// budgets (probe updates, denoiser passes). The default follows `quality` and changes nothing.
    #[serde(default)]
    pub physical: PhysicalOptions,
    /// Physical mode only: shadow the fog's sun glow (`HeightFog::phase_g`) so haze in the shade
    /// does not glow and light shafts appear (default `true`). It adds a quarter-resolution pass
    /// that runs only with fog, a sun glow, the sun or moon up and ray quality `High` or `Ultra`
    /// (`--quality medium` is `High`, so it runs there too). Its shader is built when a physical
    /// renderer at one of those qualities is prepared, whether or not the level has fog, so that
    /// no frame waits for it: measured on one machine, about 40 ms more at start-up, and about 1 s
    /// more the first time after a shader or driver change. A game without fog avoids that with
    /// `fog_shafts = false`.
    #[serde(default = "default_fog_shafts")]
    pub fog_shafts: bool,
    /// Primary-ray range in cells: how far the camera sees before a ray "runs out". `0` (the
    /// default) means the shading model's own range, [`STYLISED_PRIMARY_RANGE`] (60) or
    /// [`PHYSICAL_PRIMARY_RANGE`] (160), which is also the largest value: the range can only be
    /// shortened (down to [`MIN_PRIMARY_RANGE`]), to save walk time in a foggy or enclosed level.
    /// Non-finite and negative values mean the default; [`RenderConfig::primary_range`] gives the
    /// range in use. A ray that runs out while level or rising under open sky is sky; any other is a miss
    /// (the fog colour in stylised shading, the far field in physical).
    #[serde(default)]
    pub view_range: f32,
    /// Physical shading only: how far a sun shadow ray is walked, in cells along the ray. `0`
    /// (the default) means [`SUN_SHADOW_REACH`] (96), which is also the largest value; smaller
    /// values (down to [`MIN_SUN_SHADOW_REACH`]) make a low sun cheaper, since the walk of a
    /// shadow ray grows with its horizontal run. An unblocked ray that runs out of reach is lit
    /// in an open-sky cell (sky ceiling or `flag::OPEN_BOUNDARY`) and shadowed elsewhere, so a
    /// shorter reach only drops the shadows of occluders farther away than the reach. It applies
    /// to the pixel, reflection and probe sun rays alike, and to the sun rays of the fog
    /// light-shaft pass ([`RenderConfig::fog_shafts`]). Non-finite and negative values mean
    /// the default; [`RenderConfig::effective_sun_shadow_reach`] gives the reach in use.
    #[serde(default)]
    pub sun_shadow_reach: f32,
}

fn default_fog_shafts() -> bool {
    true
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Auto,
            quality_preset: QualityPreset::Quality,
            rcas_sharpness: STYLISED_RCAS_SHARPNESS,
            rcas_sharpness_explicit: false,
            output_size: (1280, 720),
            max_render_height: 0,
            debug_view: DebugView::None,
            shading: ShadingModel::Stylised,
            denoise: Denoise::Filtered,
            physical: PhysicalOptions::default(),
            fog_shafts: true,
            view_range: 0.0,
            sun_shadow_reach: 0.0,
        }
    }
}

impl RenderConfig {
    /// The default settings for `shading`: [`RenderConfig::default`] with `shading` set and
    /// `rcas_sharpness` at that model's own default ([`STYLISED_RCAS_SHARPNESS`] `0.45`, or
    /// [`PHYSICAL_RCAS_SHARPNESS`] `0.15`).
    pub fn for_shading(shading: ShadingModel) -> Self {
        Self { shading, rcas_sharpness: Self::default_rcas_sharpness(shading), ..Self::default() }
    }

    /// The RCAS sharpening default of `shading`: `0.45` stylised, `0.15` physical (the physical
    /// image carries finer real detail and noise that stronger sharpening turns into grain).
    pub fn default_rcas_sharpness(shading: ShadingModel) -> f32 {
        match shading {
            ShadingModel::Physical => PHYSICAL_RCAS_SHARPNESS,
            ShadingModel::Stylised => STYLISED_RCAS_SHARPNESS,
        }
    }

    /// Choose the sharpening (what `--sharpness` does): `sharpness` is used as it is on every
    /// frame, on either shading model, whatever its value, and switching models leaves it alone.
    pub fn set_rcas_sharpness(&mut self, sharpness: f32) {
        self.rcas_sharpness = sharpness;
        self.rcas_sharpness_explicit = true;
    }

    /// [`RenderConfig::set_rcas_sharpness`] on a copy.
    #[must_use]
    pub fn with_rcas_sharpness(mut self, sharpness: f32) -> Self {
        self.set_rcas_sharpness(sharpness);
        self
    }

    /// Switch to `shading` (what `--shading` does): sets the model and, when the sharpness was
    /// not chosen ([`RenderConfig::set_rcas_sharpness`]) and `rcas_sharpness` is still at the
    /// default of either model, writes the new model's default, so the field says what the frame
    /// uses. A sharpness that was chosen, or set by hand to another value, is kept.
    pub fn set_shading(&mut self, shading: ShadingModel) {
        self.shading = shading;
        if self.rcas_sharpness_explicit {
            return;
        }
        let unset = [ShadingModel::Stylised, ShadingModel::Physical]
            .iter()
            .any(|&m| (self.rcas_sharpness - Self::default_rcas_sharpness(m)).abs() < 1.0e-6);
        if unset {
            self.rcas_sharpness = Self::default_rcas_sharpness(shading);
        }
    }

    /// For code that switched models by assigning `shading` (as a game's `adjust_render_config`
    /// may): when `shading` differs from `before.shading` and `rcas_sharpness` was left as it was
    /// in `before`, do what [`RenderConfig::set_shading`] does, so a sharpening default written
    /// for one model (`--shading physical` writes `0.15`) does not stay on the other model's
    /// frames. A sharpness the code changed in the same step is kept. The app runs this after
    /// every `adjust_render_config`.
    pub fn follow_shading_change(&mut self, before: &RenderConfig) {
        if self.shading != before.shading && self.rcas_sharpness.to_bits() == before.rcas_sharpness.to_bits() {
            self.set_shading(self.shading);
        }
    }

    /// RCAS sharpening strength handed to the upscaler for `shading`. A sharpness chosen with
    /// [`RenderConfig::set_rcas_sharpness`] is returned as it is, for either model. Otherwise
    /// (the default, and a value assigned to the field directly) physical mode uses
    /// [`PHYSICAL_RCAS_SHARPNESS`] (`0.15`) when `rcas_sharpness` is still at the stylised
    /// default ([`STYLISED_RCAS_SHARPNESS`], `0.45`) and every other value as it is. So with the
    /// field assigned directly `0.45` cannot be asked for in physical mode (it reads as "not
    /// set"): use [`RenderConfig::set_rcas_sharpness`].
    pub fn effective_rcas_sharpness(&self, shading: ShadingModel) -> f32 {
        if !self.rcas_sharpness_explicit
            && shading == ShadingModel::Physical
            && (self.rcas_sharpness - STYLISED_RCAS_SHARPNESS).abs() < 1.0e-6
        {
            PHYSICAL_RCAS_SHARPNESS
        } else {
            self.rcas_sharpness
        }
    }

    /// The primary-ray range in cells that `shading` traces with: [`RenderConfig::view_range`]
    /// clamped to [`MIN_PRIMARY_RANGE`]..=the model's default, or that default
    /// ([`STYLISED_PRIMARY_RANGE`], [`PHYSICAL_PRIMARY_RANGE`]) when `view_range` is 0, negative
    /// or not finite. Written to `EnvUniforms.ranges.x`; pass it to the CPU twins
    /// (`march_primary`, `march_physical`, [`trace_primary_with_mesh_layers`]).
    pub fn primary_range(&self, shading: ShadingModel) -> f32 {
        let default = match shading {
            ShadingModel::Stylised => STYLISED_PRIMARY_RANGE,
            ShadingModel::Physical => PHYSICAL_PRIMARY_RANGE,
        };
        if self.view_range.is_finite() && self.view_range > 0.0 {
            self.view_range.clamp(MIN_PRIMARY_RANGE, default)
        } else {
            default
        }
    }

    /// The reach in cells of physical sun shadow rays: [`RenderConfig::sun_shadow_reach`] clamped
    /// to [`MIN_SUN_SHADOW_REACH`]..=[`SUN_SHADOW_REACH`], or [`SUN_SHADOW_REACH`] when it is 0,
    /// negative or not finite. Written to `EnvUniforms.ranges.z`.
    pub fn effective_sun_shadow_reach(&self) -> f32 {
        if self.sun_shadow_reach.is_finite() && self.sun_shadow_reach > 0.0 {
            self.sun_shadow_reach.clamp(MIN_SUN_SHADOW_REACH, SUN_SHADOW_REACH)
        } else {
            SUN_SHADOW_REACH
        }
    }
}

/// The camera headlamp of a frame ([`FrameScene::flashlight`]): a spot light at the eye along
/// the view, analytic and unshadowed. Build it with `..FlashlightState::default()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashlightState {
    pub enabled: bool,
    /// Strength in stylised shading (stylised units, default 2.2). Physical shading ignores it
    /// and uses `candela`.
    pub intensity: f32,
    /// Reach in cells (default 12): the beam is windowed to nothing at this distance.
    pub range: f32,
    /// Cosine of the cone's half-angle where the beam starts (default 0.86, about 31 degrees);
    /// it reaches full strength 0.10 above that.
    pub spot_cos: f32,
    /// Beam colour, linear RGB (default a warm white, `[1.0, 0.94, 0.82]`), in both shading models.
    pub color: [f32; 3],
    /// Axial luminous intensity in candela used by physical shading (default
    /// [`DEFAULT_FLASHLIGHT_CANDELA`], a handheld LED torch). Stylised shading ignores it.
    pub candela: f32,
}

/// Default [`FlashlightState::candela`]: 2,000 cd, a handheld LED torch (about 220 lux at 3 m).
pub const DEFAULT_FLASHLIGHT_CANDELA: f32 = 2_000.0;

impl Default for FlashlightState {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 2.2,
            range: 12.0,
            spot_cos: 0.86,
            color: [1.0, 0.94, 0.82],
            candela: DEFAULT_FLASHLIGHT_CANDELA,
        }
    }
}

/// Emitter shape and photometric units of a [`DynamicLightInput`] (defined in `manifold-core`
/// so that `manifold_core::world::DynamicLightDef` can carry them).
pub use manifold_core::world::{LightShape, LightUnits};

/// Physical candela per unit of stylised [`DynamicLightInput::intensity`] (`DYN_CD_PER_UNIT` in WGSL).
pub const DYN_CD_PER_UNIT: f32 = 13_659.84;
/// Minimum illuminance threshold (lux) used to derive a light's reach radius (`sqrt(I_cd / E_min)`).
pub const LIGHT_MIN_ILLUMINANCE_LUX: f32 = 0.25;
/// Maximum reach radius in cells for intensity-derived and explicit dynamic lights (64 m).
pub const MAX_LIGHT_REACH_CELLS: f32 = 32.0;

pub const LIGHT_FLAG_SHAPE_MASK: u32 = 7;
pub const LIGHT_FLAG_TWO_SIDED: u32 = 1 << 3;
pub const LIGHT_FLAG_CASTS_SHADOW: u32 = 1 << 4;
pub const LIGHT_FLAG_SAMPLED_EMITTER: u32 = 1 << 5;
pub const LIGHT_FLAG_PHYSICAL_CD: u32 = 1 << 6;
pub const LIGHT_FLAG_REACTIVE: u32 = 1 << 7;
pub const LIGHT_FLAG_PROFILE_SHIFT: u32 = 8;
pub const LIGHT_FLAG_PROFILE_MASK: u32 = 0xFFFF;

/// Dynamic colored point, spot, or area light passed per-frame to [`Renderer::render_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicLightInput {
    pub cell: u32,
    pub pos: [f32; 3],
    /// Light colour: sRGB-like in [`LightUnits::Stylised`], linear RGB in [`LightUnits::Candela`] / [`LightUnits::Lumens`].
    pub color: [f32; 3],
    pub intensity: f32,
    /// Reach radius in cells. `<= 0.0` derives reach automatically from intensity and
    /// [`LIGHT_MIN_ILLUMINANCE_LUX`] (capped at [`MAX_LIGHT_REACH_CELLS`]).
    pub radius: f32,
    /// Optional spotlight direction or emitter normal for `Rect` / `Disc` (`[0, 0, 0]` = omnidirectional
    /// for `Point` / `Sphere`, `[0, 0, -1]` downward default for `Rect` / `Disc`).
    pub spot_dir: [f32; 3],
    /// Spotlight outer-cone cosine (`<= 0` = omnidirectional / area emitter without extra cone).
    pub spot_cos: f32,
    pub shape: LightShape,
    pub units: LightUnits,
    /// Half-extents in cells: `[radius, 0]` for `Sphere` / `Disc`, `[half_width, half_height]` for `Rect`.
    pub half_size: [f32; 2],
    /// Unit tangent `u` in `cell`'s chart for `Rect` / `Disc` (orthonormal basis derived if zero).
    pub axis_u: [f32; 3],
    /// Unit tangent `v` in `cell`'s chart for `Rect` / `Disc` (orthonormal basis derived if zero).
    pub axis_v: [f32; 3],
    /// When true, `Rect` and `Disc` emitters radiate from both faces.
    pub two_sided: bool,
    /// When true (default), physical mode shadows this light via RIS (`JOB_LIGHT0`/`JOB_LIGHT1`).
    /// Stylised mode is always unshadowed.
    pub casts_shadow: bool,
    /// Marks lights extracted from a mesh instance carrying `INST_FLAG_SAMPLED_EMITTER`.
    pub sampled_emitter: bool,
    /// Photometric profile index into `LightProfiles` (`0` = none / uniform).
    pub profile_id: u16,
    /// For a [`LightUnits::Candela`] / [`LightUnits::Lumens`] light: its strength in stylised
    /// units in a stylised frame, instead of the converted `intensity` (`<= 0`, the default,
    /// converts; see [`stylised_dynamic_light`]). For lights authored with one strength per
    /// shading model, such as the players' flashlight.
    pub stylised_intensity: f32,
}

impl Default for DynamicLightInput {
    fn default() -> Self {
        Self {
            cell: 0,
            pos: [0.5, 0.5, 0.8],
            color: [1.0, 1.0, 1.0],
            intensity: 0.0,
            radius: 0.0,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            shape: LightShape::Point,
            units: LightUnits::Stylised,
            half_size: [0.0; 2],
            axis_u: [0.0; 3],
            axis_v: [0.0; 3],
            two_sided: false,
            casts_shadow: true,
            sampled_emitter: false,
            profile_id: 0,
            stylised_intensity: 0.0,
        }
    }
}

pub const MAX_GPU_DYN_LIGHTS: usize = 4096;

/// Size in bytes of one `GpuDynamicLight` storage record (must match `light_decl.wgsl`).
#[doc(hidden)]
pub const GPU_DYNAMIC_LIGHT_BYTES: usize = std::mem::size_of::<GpuDynamicLight>();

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
    axis_u_half: [f32; 4],
    axis_v_half: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuDynamicLight>() == 96);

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
    /// rgb = [`FlashlightState::color`] (linear), w = [`FlashlightState::candela`].
    flash_color_cd: [f32; 4],
}

/// Cell-override region stored inside one of the three shared mesh texture array classes
/// (`t_mesh_tex` 256, `t_mesh_tex_large` 1024, `t_mesh_tex_huge` 2048). Mesh layers occupy
/// `[0..mesh_uploaded]`; override layers occupy `[base..base + uploaded]` with `base >= mesh_uploaded`.
#[derive(Clone, Debug, Default)]
struct OverridePoolState {
    base: usize,
    uploaded: usize,
    layer_revs: Vec<u64>,
}

/// `struct CustomPbrSlots` in `light_decl.wgsl`: tex-layer word per material id `0..=255`
/// (`u32::MAX` = procedural), per-slot emission (rgb linear x strength, `a = 1` when overridden),
/// per-slot parameters, secondary parameters (`params2`), and mean surface colour/roughness (`mean`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CustomPbrUniform {
    slots: [u32; 256],
    emissive: [[f32; 4]; 256],
    /// Per slot: `x` = size of one override image in cells (`scale`, `[0.001, 1]`);
    /// `y` = normal convention, 0 = DirectX (green down, -Y; the engine's own maps and the
    /// default), 1 = OpenGL (+Y) (R18a); `z` = image upright, 0 = today's orientation,
    /// 1 = upright (R18a); `w` = image drift along `u` in image repeats per second (0 = still).
    params: [[f32; 4]; 256],
    /// Secondary per-slot parameters (world-UV scale, macro strength and hue, anti-tiling and
    /// the triplanar flag, image drift along `v`); see [`surface_params`].
    params2: [[f32; 4]; 256],
    /// Mean linear base colour (rgb, exact sRGB EOTF) and mean roughness (a) for probe shading.
    mean: [[f32; 4]; 256],
}

const _: () = assert!(std::mem::size_of::<CustomPbrUniform>() == 17_408);

/// Byte size of `CustomPbrUniform` (`struct CustomPbrSlots` in WGSL), exposed for layout tests.
#[doc(hidden)]
pub const CUSTOM_PBR_UNIFORM_BYTES: usize = std::mem::size_of::<CustomPbrUniform>();

impl CustomPbrUniform {
    /// The first 256 entries of each table; missing entries and slots that are disabled
    /// (`u32::MAX`) get no emission override, and scale 1.0.
    fn new(slots: &[u32], emissive: &[[f32; 4]], scale: &[f32]) -> Self {
        let mut out = Self {
            slots: [u32::MAX; 256],
            emissive: [[0.0; 4]; 256],
            params: [[1.0, 0.0, 0.0, 0.0]; 256],
            params2: [[0.0; 4]; 256],
            mean: [[0.0; 4]; 256],
        };
        for (k, &s) in slots.iter().take(256).enumerate() {
            if s != u32::MAX {
                out.slots[k] = s;
                out.emissive[k] = emissive.get(k).copied().unwrap_or([0.0; 4]);
                out.params[k][0] = scale.get(k).copied().unwrap_or(1.0);
            }
        }
        out
    }

    fn fill_tables(&mut self, assets: &AssetRegistry) {
        let yz = surface_params::params_yz(assets);
        for (p, &[y, z]) in self.params.iter_mut().zip(&yz) {
            p[1] = y;
            p[2] = z;
        }
        for (p, rate) in self.params.iter_mut().zip(&surface_params::scroll_rates(assets)) {
            p[3] = rate[0];
        }
        self.params2 = surface_params::params2(assets);
        self.mean = probes::material_means(assets);
    }
}

pub(crate) const POST_FLAG_DITHER: u32 = 1;
pub(crate) const POST_FLAG_WHITE_BALANCE: u32 = 2;
pub(crate) const POST_FLAG_AUTO_EXPOSURE: u32 = 4;
pub(crate) const POST_FLAG_PHYSICAL_BLOOM: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PostUniforms {
    size_time_exp: [f32; 4],
    effects: [f32; 4],
    flags: [f32; 4],
    /// x = tone mapper (`ToneMapper::as_u32`); y = flag bits (`POST_FLAG_*`); z = dither seed
    /// (the renderer's frame index); w = 0 (reserved).
    tone: [u32; 4],
    /// White-balance matrix rows (xyz; w = 0). Identity rows when the flag is off.
    wb_row0: [f32; 4],
    wb_row1: [f32; 4],
    wb_row2: [f32; 4],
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
    diff_irrad: wgpu::Texture,
    diff_irrad_view: wgpu::TextureView,
    spec_em: wgpu::Texture,
    spec_em_view: wgpu::TextureView,
    albedo_rough: wgpu::Texture,
    albedo_rough_view: wgpu::TextureView,
    physical: Option<shading::PhysicalTargets>,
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
    fn new(device: &wgpu::Device, render_size: (u32, u32), output_size: (u32, u32), physical: bool) -> Self {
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
        let (diff_irrad, diff_irrad_view) =
            mk("manifold-diff-irrad", rw, rh, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::COPY_SRC);
        let (spec_em, spec_em_view) =
            mk("manifold-spec-em", rw, rh, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::COPY_SRC);
        let (albedo_rough, albedo_rough_view) =
            mk("manifold-albedo-rough", rw, rh, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::COPY_SRC);
        let physical = physical.then(|| shading::PhysicalTargets::new(device, (rw, rh)));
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
            diff_irrad,
            diff_irrad_view,
            spec_em,
            spec_em_view,
            albedo_rough,
            albedo_rough_view,
            physical,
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

pub fn post_shader_source() -> String {
    shading::post_shader_source()
}

/// Complete Manifold GPU Renderer + Upscaler + Post-Processor.
pub struct Renderer {
    pub config: RenderConfig,
    pub shader_compile_ms: f64,
    timer: timing::GpuTimer,
    walk_cost: walk_cost::WalkCostState,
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
    /// Original `frame.instances` index for each element of `mesh_insts_sorted`.
    mesh_inst_order: Vec<usize>,
    warned_mesh_limits: bool,
    /// Mesh instances left out of the last frame because the frame did not fit the buffers.
    dropped_mesh_instances: usize,
    warned_mesh_drop: bool,
    mesh_upload: mesh_upload::MeshUploadState,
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
    /// The huge (`2048x2048`) mesh texture array (lighting binding 22), its layer capacity,
    /// how many registry layers are in it, and the side its layers are stored at.
    huge_tex_view: wgpu::TextureView,
    huge_tex: Option<wgpu::Texture>,
    huge_tex_capacity: usize,
    huge_tex_uploaded: usize,
    huge_tex_size: u32,
    dyn_lights_buf: wgpu::Buffer,
    dyn_lights_scratch: Vec<GpuDynamicLight>,
    merged_dyn_lights: Vec<DynamicLightInput>,
    dropped_dyn_lights: usize,
    warned_dyn_light_cap: bool,
    custom_pbr_slots_buf: wgpu::Buffer,
    /// Un-rebased override table last uploaded (slots hold registry-local `tex_layer` words before
    /// adding each class's `OverridePoolState::base`), kept so mesh-array uploads after overrides
    /// can relocate override layers and rebase `custom_pbr_slots_buf` without re-reading assets.
    custom_pbr_uniform_local: CustomPbrUniform,
    /// `AssetRegistry::custom_pbr_revision` held in the pool (`u64::MAX` = unknown: the next
    /// [`Renderer::sync_material_overrides`] rebuilds it).
    custom_pbr_uploaded_rev: u64,
    custom_pbr_std: OverridePoolState,
    custom_pbr_large: OverridePoolState,
    custom_pbr_huge: OverridePoolState,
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
    env: env::EnvState,
    blue_noise: blue_noise::BlueNoise,
    mesh_materials: mesh_materials::MeshMaterialTable,
    environment: environment::Environment,
    probes: probes::Probes,
    fog_shafts: fog_shafts::FogShafts,
    light_profiles: light_profiles::LightProfiles,
    cell_runs: cell_runs::CellRuns,
    instances: instances::InstancePrep,
    denoise: denoise::DenoiseModule,
    exposure: exposure::Exposure,
    bloom: bloom::Bloom,
    /// Repeat + trilinear + 16x anisotropic sampler for physical primary surface sampling (binding 28).
    aniso_sampler: wgpu::Sampler,
    default_texture_view: wgpu::TextureView,
    mesh_prev_buf: wgpu::Buffer,
    mesh_prev_cap: usize,
    mesh_prev_dirty_elems: usize,
    mesh_prev_scratch: Vec<[f32; 4]>,

    gbuf_bgl: wgpu::BindGroupLayout,
    gbuf_pipe: wgpu::RenderPipeline,
    light_bgl: wgpu::BindGroupLayout,
    light_pipe: wgpu::RenderPipeline,
    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipe: wgpu::RenderPipeline,
    post_bgl: wgpu::BindGroupLayout,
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
            entries: &shading::gbuffer_layout_entries(),
        });
        let gbuf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-gbuf-pl"),
            bind_group_layouts: &[Some(&gbuf_bgl)],
            immediate_size: 0,
        });
        let gbuf_pipe = shading::gbuffer_pipeline(device, &gbuf_pl, &gbuf_sm, "manifold-gbuf-pipe");

        let light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-light-bgl"),
            entries: &shading::light_layout_entries(ShadingModel::Stylised),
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
            &shading::light_color_targets(ShadingModel::Stylised),
            "manifold-light-pipe",
        );

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-resolve-bgl"),
            entries: &shading::resolve_layout_entries(ShadingModel::Stylised),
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
                uniform_entry(5),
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
        let huge_tex_view = empty_huge_tex_array(device, queue);
        let dummy_dyn_lights = vec![GpuDynamicLight::zeroed(); MAX_GPU_DYN_LIGHTS];
        let dyn_lights_buf = create_storage_buf(device, "manifold-dyn-lights", bytemuck::cast_slice(&dummy_dyn_lights));
        let custom_pbr_slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-custom-pbr-slots"),
            size: std::mem::size_of::<CustomPbrUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut custom_pbr_uniform_local = CustomPbrUniform::new(&[], &[], &[]);
        custom_pbr_uniform_local.mean = probes::material_means(&AssetRegistry::empty());
        queue.write_buffer(&custom_pbr_slots_buf, 0, bytemuck::bytes_of(&custom_pbr_uniform_local));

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

        let env = env::EnvState::new(device, queue);
        let blue_noise = blue_noise::BlueNoise::new(device, queue);
        let mesh_materials = mesh_materials::MeshMaterialTable::new(device, queue);
        let environment = environment::Environment::new(device, queue);
        let probes = probes::Probes::new(device, queue);
        let fog_shafts = fog_shafts::FogShafts::new(device, queue);
        let light_profiles = light_profiles::LightProfiles::new(device, queue);
        let cell_runs = cell_runs::CellRuns::new(device, queue);
        let instances = instances::InstancePrep::default();
        let denoise = denoise::DenoiseModule::new(device, queue);
        let exposure = exposure::Exposure::new(device, queue);
        let bloom = bloom::Bloom::new_legacy(bloom_pipe);
        let aniso_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("manifold-aniso-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let default_texture_view = upload_rgba_tex(device, queue, "manifold-default-texture", 1, 1, &[0u8; 4]);
        let mesh_prev_buf = create_storage_buf(device, "manifold-mesh-prev", &[0u8; 16]);

        let upscaler = Upscaler::new(device, queue, adapter_info.vendor, adapter_info.backend);

        Self {
            config,
            shader_compile_ms,
            timer: timing::GpuTimer::new(device, queue),
            walk_cost: walk_cost::WalkCostState::new(),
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
            mesh_inst_order: Vec::new(),
            warned_mesh_limits: false,
            dropped_mesh_instances: 0,
            warned_mesh_drop: false,
            mesh_upload: Default::default(),
            mesh_tex_view,
            mesh_tex: None,
            mesh_tex_capacity: 0,
            mesh_tex_uploaded: 0,
            large_tex_view,
            large_tex: None,
            large_tex_capacity: 0,
            large_tex_uploaded: 0,
            large_tex_size: large_mesh_texture_size_for(&device.limits()),
            huge_tex_view,
            huge_tex: None,
            huge_tex_capacity: 0,
            huge_tex_uploaded: 0,
            huge_tex_size: huge_mesh_texture_size_for(&device.limits()),
            dyn_lights_buf,
            dyn_lights_scratch: Vec::new(),
            merged_dyn_lights: Vec::new(),
            dropped_dyn_lights: 0,
            warned_dyn_light_cap: false,
            custom_pbr_slots_buf,
            custom_pbr_uniform_local,
            custom_pbr_uploaded_rev: u64::MAX,
            custom_pbr_std: OverridePoolState::default(),
            custom_pbr_large: OverridePoolState::default(),
            custom_pbr_huge: OverridePoolState::default(),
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
            env,
            blue_noise,
            mesh_materials,
            environment,
            probes,
            fog_shafts,
            light_profiles,
            cell_runs,
            instances,
            denoise,
            exposure,
            bloom,
            aniso_sampler,
            default_texture_view,
            mesh_prev_buf,
            mesh_prev_cap: 1,
            mesh_prev_dirty_elems: 0,
            mesh_prev_scratch: Vec::new(),
            gbuf_bgl,
            gbuf_pipe,
            light_bgl,
            light_pipe,
            resolve_bgl,
            resolve_pipe,
            post_bgl,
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
    /// Upload the world's packed GPU cells. In physical mode, worlds exceeding [`MAX_SHADED_CELLS`]
    /// (`65,536`) are refused cleanly with an error; use [`Renderer::try_upload_cells`] to receive
    /// the error directly. In stylised mode, a level above [`MAX_SHADED_CELLS`] is uploaded with a
    /// warning. Cells past what one storage binding of the device holds are left out with a warning.
    pub fn upload_cells(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, cells: &[GpuCell]) {
        if let Err(msg) = self.try_upload_cells(device, queue, cells) {
            eprintln!("manifold-render: error: {msg}");
            self.prev_camera = None;
            self.cell_count = 0;
        }
    }

    /// Checked variant of [`Renderer::upload_cells`]: returns `Err` (without uploading) when
    /// physical shading is active and `cells.len() > MAX_SHADED_CELLS` (`65,536`).
    pub fn try_upload_cells(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cells: &[GpuCell],
    ) -> Result<(), String> {
        if self.config.shading == ShadingModel::Physical {
            check_physical_cell_count(cells.len())?;
        }
        self.prev_camera = None;
        self.probes.cells_uploaded(cells);
        if cells.is_empty() {
            self.cell_count = 0;
            return Ok(());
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
        Ok(())
    }

    /// Number of world cells currently resident on the GPU.
    pub fn uploaded_cell_count(&self) -> u32 {
        self.cell_count
    }

    /// Upload photometric luminaire profiles to the `LightProfiles` uniform table (binding 27,
    /// up to [`MAX_LIGHT_PROFILES`] entries). Unspecified slots retain the default ceiling panel
    /// profile (profile 0).
    pub fn upload_light_profiles(&mut self, queue: &wgpu::Queue, profiles: &[LightProfile]) {
        self.light_profiles.upload(queue, profiles);
    }

    pub fn update_cells_subrange(&self, queue: &wgpu::Queue, first: usize, cells: &[GpuCell]) {
        if cells.is_empty() || first + cells.len() > self.cells_cap {
            return;
        }
        let offset = (first * std::mem::size_of::<GpuCell>()) as u64;
        queue.write_buffer(&self.cells_buf, offset, bytemuck::cast_slice(cells));
    }

    /// Replace the mesh texture array with `layers` (an array sized for exactly these layers; all
    /// layers treated as [`manifold_assets::MeshLayerKind::Colour`]). Layers past the device's
    /// `max_texture_array_layers` are dropped with a warning; triangles using them render
    /// untextured.
    pub fn upload_mesh_textures<L: AsRef<[u8]>>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layers: &[L]) {
        self.upload_mesh_textures_with_kinds(device, queue, layers, &[]);
    }

    fn upload_mesh_textures_with_kinds<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
    ) {
        let keep = self.mesh_layers_that_fit(device, layers.len());
        self.realloc_mesh_textures(device, queue, &layers[..keep], kinds_slice(kinds, 0, keep), keep);
    }

    /// Upload every mesh texture array from `assets` with each layer's [`manifold_assets::MeshLayerKind`],
    /// and rewrite the GPU mesh material table from `assets.mesh_materials`. Arrays whose registry
    /// list is empty keep (or return to) their placeholder. Returns joined large/huge warnings, if any.
    pub fn upload_mesh_assets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        assets: &manifold_assets::AssetRegistry,
    ) -> Option<String> {
        self.mesh_materials.forget_revision();
        self.mesh_materials.write(queue, &assets.mesh_materials, assets.mesh_materials_revision());
        if !assets.mesh_textures.is_empty() {
            self.upload_mesh_textures_with_kinds(device, queue, &assets.mesh_textures, &assets.mesh_texture_kinds);
        }
        let large_warn = if !assets.large_mesh_textures.is_empty() || self.large_tex.is_some() {
            self.upload_large_mesh_textures_with_kinds(
                device,
                queue,
                &assets.large_mesh_textures,
                &assets.large_mesh_texture_kinds,
            )
        } else {
            None
        };
        let huge_warn = if !assets.huge_mesh_textures.is_empty() || self.huge_tex.is_some() {
            self.upload_huge_mesh_textures(device, queue, &assets.huge_mesh_textures, &assets.huge_mesh_texture_kinds)
        } else {
            None
        };
        join_warnings(large_warn, huge_warn)
    }

    /// Like [`Renderer::upload_mesh_assets`], uploading only layers added since the last upload
    /// (append paths; existing layers copied on the GPU if an array grows) and updating the mesh
    /// material table when its revision changed.
    pub fn append_mesh_assets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        assets: &manifold_assets::AssetRegistry,
    ) -> Option<String> {
        self.mesh_materials.write(queue, &assets.mesh_materials, assets.mesh_materials_revision());
        if !assets.mesh_textures.is_empty() {
            self.append_mesh_textures_with_kinds(device, queue, &assets.mesh_textures, &assets.mesh_texture_kinds);
        }
        let large_warn = if !assets.large_mesh_textures.is_empty() {
            self.append_large_mesh_textures_with_kinds(
                device,
                queue,
                &assets.large_mesh_textures,
                &assets.large_mesh_texture_kinds,
            )
        } else {
            None
        };
        let huge_warn = if !assets.huge_mesh_textures.is_empty() {
            self.append_huge_mesh_textures(device, queue, &assets.huge_mesh_textures, &assets.huge_mesh_texture_kinds)
        } else {
            None
        };
        join_warnings(large_warn, huge_warn)
    }

    /// CPU copy of the last written GPU mesh material table (1,024 entries; test support).
    #[doc(hidden)]
    pub fn mesh_material_table(&self) -> &[manifold_assets::GpuMeshMaterial] {
        self.mesh_materials.entries()
    }

    /// Read back tightly packed RGBA8 bytes of mip `level` of the mesh texture layer named by
    /// `word` (class `00` = 256 array, class `10` = large array, class `11` = huge array), or
    /// `None` when the layer or mip level does not exist.
    #[doc(hidden)]
    pub fn read_mesh_layer_level(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        word: u32,
        level: u32,
    ) -> Option<Vec<u8>> {
        let idx = manifold_assets::mesh_tex_index(word) as usize;
        let (tex, layer_idx, base_size) = match manifold_assets::mesh_tex_class(word)? {
            manifold_assets::MeshTexClass::Huge => {
                let tex = self.huge_tex.as_ref()?;
                let in_mesh = idx < self.huge_tex_uploaded;
                let in_ov =
                    idx >= self.custom_pbr_huge.base && idx < self.custom_pbr_huge.base + self.custom_pbr_huge.uploaded;
                if !in_mesh && !in_ov {
                    return None;
                }
                (tex, idx as u32, self.huge_tex_size)
            }
            manifold_assets::MeshTexClass::Large => {
                let tex = self.large_tex.as_ref()?;
                let in_mesh = idx < self.large_tex_uploaded;
                let in_ov = idx >= self.custom_pbr_large.base
                    && idx < self.custom_pbr_large.base + self.custom_pbr_large.uploaded;
                if !in_mesh && !in_ov {
                    return None;
                }
                (tex, idx as u32, self.large_tex_size)
            }
            manifold_assets::MeshTexClass::Standard => {
                let tex = self.mesh_tex.as_ref()?;
                let in_mesh = idx < self.mesh_tex_uploaded;
                let in_ov =
                    idx >= self.custom_pbr_std.base && idx < self.custom_pbr_std.base + self.custom_pbr_std.uploaded;
                if !in_mesh && !in_ov {
                    return None;
                }
                (tex, idx as u32, MESH_TEX_SIZE)
            }
        };
        if level >= tex.mip_level_count() {
            return None;
        }
        let side = (base_size >> level).max(1);
        let row_bytes = side * 4;
        let padded_row = row_bytes.div_ceil(256) * 256;
        let stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-mesh-layer-readback"),
            size: u64::from(padded_row) * u64::from(side),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("manifold-mesh-layer-readback-enc"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: level,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer_idx },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(side),
                },
            },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        stage.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll mesh layer readback");
        let mapped = stage.slice(..).get_mapped_range().expect(READBACK_FAILED);
        let mut out = Vec::with_capacity((row_bytes * side) as usize);
        for y in 0..side {
            let o = (y * padded_row) as usize;
            out.extend_from_slice(&mapped[o..o + row_bytes as usize]);
        }
        drop(mapped);
        stage.unmap();
        Some(out)
    }

    /// Upload only the layers added since the last upload: `layers` must start with the layers
    /// uploaded before, unchanged (the asset registry only ever appends). New layers go into the
    /// existing array while it has room; otherwise the array grows (by a quarter, within the
    /// device limit): the layers already uploaded are copied on the GPU with their mips and only
    /// the new layers are built on the CPU, so they are not read again from `layers`. A growth
    /// waits for its GPU copy to finish before returning (see `submit_layer_copies`). Use
    /// [`Renderer::upload_mesh_textures`] for an unrelated set.
    pub fn append_mesh_textures<L: AsRef<[u8]>>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layers: &[L]) {
        self.append_mesh_textures_with_kinds(device, queue, layers, &[]);
    }

    fn append_mesh_textures_with_kinds<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
    ) {
        let keep = self.mesh_layers_that_fit(device, layers.len());
        if self.mesh_tex.is_none() || keep < self.mesh_tex_uploaded {
            self.upload_mesh_textures_with_kinds(device, queue, layers, kinds);
            return;
        }
        if keep == self.mesh_tex_uploaded {
            return;
        }
        let ov_count = self.custom_pbr_std.uploaded;
        let in_place_limit = if ov_count > 0 { self.custom_pbr_std.base } else { self.mesh_tex_capacity };
        if keep <= in_place_limit
            && let Some(tex) = &self.mesh_tex
        {
            write_mipped_layers(
                queue,
                tex,
                &layers[self.mesh_tex_uploaded..keep],
                kinds_slice(kinds, self.mesh_tex_uploaded, keep),
                self.mesh_tex_uploaded as u32,
                MESH_TEX_SIZE,
                self.config.shading == ShadingModel::Physical,
            );
            self.mesh_tex_uploaded = keep;
            return;
        }
        let max = device.limits().max_texture_array_layers as usize;
        if ov_count > 0 {
            let avail = max.saturating_sub(keep);
            let kept_o = clamp_custom_pbr_layer_count(ov_count, avail as u32);
            if kept_o < ov_count {
                eprintln!(
                    "manifold-render: warning: {keep} mesh texture layers leave room for {kept_o} of {ov_count} \
                     256x256 override layers (limit {max}); dropped override slots use their procedural look"
                );
            }
            let new_base = (keep + keep / 4).min(max.saturating_sub(kept_o)).max(keep);
            let total_cap = (new_base + kept_o).min(max).max(1);
            let (tex, view) =
                create_mesh_layer_array(device, "manifold-mesh-tex-array", MESH_TEX_SIZE, total_cap as u32);
            if let Some(old) = &self.mesh_tex
                && (self.mesh_tex_uploaded > 0 || kept_o > 0)
            {
                let mut enc = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-mesh-tex-grow") });
                if self.mesh_tex_uploaded > 0 {
                    copy_texture_layer_range(&mut enc, old, 0, &tex, 0, self.mesh_tex_uploaded as u32, MESH_TEX_SIZE);
                }
                if kept_o > 0 {
                    copy_texture_layer_range(
                        &mut enc,
                        old,
                        self.custom_pbr_std.base as u32,
                        &tex,
                        new_base as u32,
                        kept_o as u32,
                        MESH_TEX_SIZE,
                    );
                }
                submit_layer_copies(device, queue, enc);
            }
            write_mipped_layers(
                queue,
                &tex,
                &layers[self.mesh_tex_uploaded..keep],
                kinds_slice(kinds, self.mesh_tex_uploaded, keep),
                self.mesh_tex_uploaded as u32,
                MESH_TEX_SIZE,
                self.config.shading == ShadingModel::Physical,
            );
            self.mesh_tex_view = view;
            self.mesh_tex = Some(tex);
            self.mesh_tex_capacity = total_cap;
            self.mesh_tex_uploaded = keep;
            self.custom_pbr_std.base = new_base;
            self.custom_pbr_std.uploaded = kept_o;
            self.custom_pbr_std.layer_revs.truncate(kept_o);
            self.write_custom_pbr_uniform(queue);
            return;
        }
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
                kinds_slice(kinds, self.mesh_tex_uploaded, keep),
                self.mesh_tex_uploaded as u32,
                MESH_TEX_SIZE,
                self.config.shading == ShadingModel::Physical,
            );
            self.mesh_tex_view = view;
            self.mesh_tex = Some(tex);
            self.mesh_tex_capacity = capacity;
            self.mesh_tex_uploaded = keep;
            return;
        }
        self.realloc_mesh_textures(device, queue, &layers[..keep], kinds_slice(kinds, 0, keep), capacity);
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

    fn realloc_mesh_textures<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
        capacity: usize,
    ) {
        let m = layers.len();
        let ov_count = self.custom_pbr_std.uploaded;
        if ov_count == 0 {
            let (tex, view) =
                create_mesh_layer_array(device, "manifold-mesh-tex-array", MESH_TEX_SIZE, capacity.max(1) as u32);
            let physical = self.config.shading == ShadingModel::Physical;
            if layers.is_empty() {
                write_mipped_layers(
                    queue,
                    &tex,
                    &[vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize]],
                    &[],
                    0,
                    MESH_TEX_SIZE,
                    physical,
                );
            } else {
                write_mipped_layers(queue, &tex, layers, kinds, 0, MESH_TEX_SIZE, physical);
            }
            self.mesh_tex_view = view;
            self.mesh_tex = Some(tex);
            self.mesh_tex_capacity = capacity.max(1);
            self.mesh_tex_uploaded = m;
            self.custom_pbr_std.base = m;
            return;
        }
        if m == 0 && self.mesh_tex_uploaded == 0 && self.custom_pbr_std.base == 0 && self.mesh_tex.is_some() {
            return;
        }
        let max = device.limits().max_texture_array_layers as usize;
        let avail = max.saturating_sub(m);
        let kept_o = clamp_custom_pbr_layer_count(ov_count, avail as u32);
        if kept_o < ov_count {
            eprintln!(
                "manifold-render: warning: {m} mesh texture layers leave room for {kept_o} of {ov_count} \
                 256x256 override layers (limit {max}); dropped override slots use their procedural look"
            );
        }
        let total_cap = capacity.max(m + kept_o).min(max).max(1);
        let (tex, view) = create_mesh_layer_array(device, "manifold-mesh-tex-array", MESH_TEX_SIZE, total_cap as u32);
        let physical = self.config.shading == ShadingModel::Physical;
        if m > 0 {
            write_mipped_layers(queue, &tex, layers, kinds, 0, MESH_TEX_SIZE, physical);
        }
        if kept_o > 0
            && let Some(old) = &self.mesh_tex
        {
            let mut enc = device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-mesh-tex-reloc") });
            copy_texture_layer_range(
                &mut enc,
                old,
                self.custom_pbr_std.base as u32,
                &tex,
                m as u32,
                kept_o as u32,
                MESH_TEX_SIZE,
            );
            submit_layer_copies(device, queue, enc);
        } else if m == 0 && kept_o == 0 {
            write_mipped_layers(
                queue,
                &tex,
                &[vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize]],
                &[],
                0,
                MESH_TEX_SIZE,
                physical,
            );
        }
        self.mesh_tex_view = view;
        self.mesh_tex = Some(tex);
        self.mesh_tex_capacity = total_cap;
        self.mesh_tex_uploaded = m;
        self.custom_pbr_std.base = m;
        self.custom_pbr_std.uploaded = kept_o;
        self.custom_pbr_std.layer_revs.truncate(kept_o);
        self.write_custom_pbr_uniform(queue);
    }

    /// Layers currently in the mesh texture array (uploaded, capacity).
    pub fn mesh_texture_layers(&self) -> (usize, usize) {
        (self.mesh_tex_uploaded, self.mesh_tex_capacity)
    }

    /// Replace the large mesh texture array with `layers` (`1024x1024` RGBA8 each, normally
    /// `AssetRegistry::large_mesh_textures`; triangles name them with `MESH_TEX_LARGE_BIT`), with
    /// full mip chains. On a device where [`large_mesh_texture_size_for`] is 256 every layer is
    /// stored reduced to `256x256` (area filter): still textured, only less detailed. Layers past
    /// what one array may hold ([`manifold_assets::MAX_CLASS_ARRAY_BYTES`] over 5.3 MiB per
    /// mipmapped layer, 288 layers, or the device's `max_texture_array_layers` if lower; the
    /// registry's own limit, [`manifold_assets::LARGE_MESH_TEXTURE_LAYERS`] by default, is
    /// smaller) are dropped and render untextured. Returns a warning (also printed) when layers
    /// were reduced or dropped.
    pub fn upload_large_mesh_textures<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
    ) -> Option<String> {
        self.upload_large_mesh_textures_with_kinds(device, queue, layers, &[])
    }

    fn upload_large_mesh_textures_with_kinds<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
    ) -> Option<String> {
        let keep = self.large_layers_that_fit(device, layers.len());
        self.realloc_large_textures(device, queue, &layers[..keep], kinds_slice(kinds, 0, keep), keep);
        self.large_texture_warning(device, layers.len(), keep)
    }

    /// Upload only the large layers added since the last upload (`layers` must start with the
    /// layers uploaded before, unchanged), growing the array by a quarter when it is full (old
    /// layers copied on the GPU and waited for, as in [`Renderer::append_mesh_textures`]). Same
    /// warnings as [`Renderer::upload_large_mesh_textures`], given when new layers arrive.
    pub fn append_large_mesh_textures<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
    ) -> Option<String> {
        self.append_large_mesh_textures_with_kinds(device, queue, layers, &[])
    }

    fn append_large_mesh_textures_with_kinds<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
    ) -> Option<String> {
        let keep = self.large_layers_that_fit(device, layers.len());
        if self.large_tex.is_none() || keep < self.large_tex_uploaded {
            return self.upload_large_mesh_textures_with_kinds(device, queue, layers, kinds);
        }
        if keep == self.large_tex_uploaded {
            return None;
        }
        let new_kinds = kinds_slice(kinds, self.large_tex_uploaded, keep);
        let ov_count = self.custom_pbr_large.uploaded;
        let in_place_limit = if ov_count > 0 { self.custom_pbr_large.base } else { self.large_tex_capacity };
        if keep <= in_place_limit
            && let Some(tex) = &self.large_tex
        {
            let stored = stored_large_layers(&layers[self.large_tex_uploaded..keep], new_kinds, self.large_tex_size);
            write_mipped_layers(
                queue,
                tex,
                &stored,
                new_kinds,
                self.large_tex_uploaded as u32,
                self.large_tex_size,
                self.config.shading == ShadingModel::Physical,
            );
            self.large_tex_uploaded = keep;
        } else {
            let cap = self.large_layer_guard(device);
            if ov_count > 0 {
                let size = self.large_tex_size;
                let avail = cap.saturating_sub(keep);
                let kept_o = clamp_custom_pbr_layer_count(ov_count, avail as u32);
                let new_base = (keep + keep / 4).min(cap.saturating_sub(kept_o)).max(keep);
                let total_cap = (new_base + kept_o).min(cap).max(1);
                let (tex, view) =
                    create_mesh_layer_array(device, "manifold-mesh-tex-large-array", size, total_cap as u32);
                if let Some(old) = &self.large_tex
                    && (self.large_tex_uploaded > 0 || kept_o > 0)
                {
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("manifold-mesh-tex-large-grow"),
                    });
                    if self.large_tex_uploaded > 0 {
                        copy_texture_layer_range(&mut enc, old, 0, &tex, 0, self.large_tex_uploaded as u32, size);
                    }
                    if kept_o > 0 {
                        copy_texture_layer_range(
                            &mut enc,
                            old,
                            self.custom_pbr_large.base as u32,
                            &tex,
                            new_base as u32,
                            kept_o as u32,
                            size,
                        );
                    }
                    submit_layer_copies(device, queue, enc);
                }
                let stored = stored_large_layers(&layers[self.large_tex_uploaded..keep], new_kinds, size);
                write_mipped_layers(
                    queue,
                    &tex,
                    &stored,
                    new_kinds,
                    self.large_tex_uploaded as u32,
                    size,
                    self.config.shading == ShadingModel::Physical,
                );
                self.large_tex_view = view;
                self.large_tex = Some(tex);
                self.large_tex_capacity = total_cap;
                self.large_tex_uploaded = keep;
                self.custom_pbr_large.base = new_base;
                self.custom_pbr_large.uploaded = kept_o;
                self.custom_pbr_large.layer_revs.truncate(kept_o);
                self.write_custom_pbr_uniform(queue);
                return self.large_texture_warning(device, layers.len(), keep);
            }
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
                let stored = stored_large_layers(&layers[self.large_tex_uploaded..keep], new_kinds, size);
                write_mipped_layers(
                    queue,
                    &tex,
                    &stored,
                    new_kinds,
                    self.large_tex_uploaded as u32,
                    size,
                    self.config.shading == ShadingModel::Physical,
                );
                self.large_tex_view = view;
                self.large_tex = Some(tex);
                self.large_tex_capacity = capacity;
                self.large_tex_uploaded = keep;
            } else {
                self.realloc_large_textures(device, queue, &layers[..keep], kinds_slice(kinds, 0, keep), capacity);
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

    fn large_layer_guard(&self, device: &wgpu::Device) -> usize {
        let max_large =
            (manifold_assets::MAX_CLASS_ARRAY_BYTES / manifold_assets::MeshTexClass::Large.bytes_with_mips()) as usize;
        max_large.min(device.limits().max_texture_array_layers as usize)
    }

    fn large_layers_that_fit(&self, device: &wgpu::Device, requested: usize) -> usize {
        requested.min(self.large_layer_guard(device))
    }

    fn realloc_large_textures<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
        capacity: usize,
    ) {
        self.large_tex_size = large_mesh_texture_size_for(&device.limits());
        let m = layers.len();
        let ov_count = self.custom_pbr_large.uploaded;
        if ov_count == 0 {
            if layers.is_empty() {
                self.large_tex_view = empty_large_tex_array(device, queue);
                self.large_tex = None;
                self.large_tex_capacity = 0;
                self.large_tex_uploaded = 0;
                self.custom_pbr_large.base = 0;
                return;
            }
            let (tex, view) = create_mesh_layer_array(
                device,
                "manifold-mesh-tex-large-array",
                self.large_tex_size,
                capacity.max(1) as u32,
            );
            write_mipped_layers(
                queue,
                &tex,
                &stored_large_layers(layers, kinds, self.large_tex_size),
                kinds,
                0,
                self.large_tex_size,
                self.config.shading == ShadingModel::Physical,
            );
            self.large_tex_view = view;
            self.large_tex = Some(tex);
            self.large_tex_capacity = capacity.max(1);
            self.large_tex_uploaded = m;
            self.custom_pbr_large.base = m;
            return;
        }
        if m == 0 && self.large_tex_uploaded == 0 && self.custom_pbr_large.base == 0 && self.large_tex.is_some() {
            return;
        }
        let guard = self.large_layer_guard(device);
        let avail = guard.saturating_sub(m);
        let kept_o = clamp_custom_pbr_layer_count(ov_count, avail as u32);
        let total_cap = capacity.max(m + kept_o).min(guard).max(1);
        let (tex, view) =
            create_mesh_layer_array(device, "manifold-mesh-tex-large-array", self.large_tex_size, total_cap as u32);
        if m > 0 {
            write_mipped_layers(
                queue,
                &tex,
                &stored_large_layers(layers, kinds, self.large_tex_size),
                kinds,
                0,
                self.large_tex_size,
                self.config.shading == ShadingModel::Physical,
            );
        }
        if kept_o > 0
            && let Some(old) = &self.large_tex
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("manifold-mesh-tex-large-reloc"),
            });
            copy_texture_layer_range(
                &mut enc,
                old,
                self.custom_pbr_large.base as u32,
                &tex,
                m as u32,
                kept_o as u32,
                self.large_tex_size,
            );
            submit_layer_copies(device, queue, enc);
        }
        self.large_tex_view = view;
        self.large_tex = Some(tex);
        self.large_tex_capacity = total_cap;
        self.large_tex_uploaded = m;
        self.custom_pbr_large.base = m;
        self.custom_pbr_large.uploaded = kept_o;
        self.custom_pbr_large.layer_revs.truncate(kept_o);
        self.write_custom_pbr_uniform(queue);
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

    /// Replace the huge (`2048x2048`) mesh texture array (lighting binding 22) with `layers` and
    /// their [`manifold_assets::MeshLayerKind`]s, with full mip chains. Capacity rounds up to the
    /// next power of two (within the class-array byte guard and device array limit). On baseline
    /// devices ([`huge_mesh_texture_size_for`] == 256) every layer is stored at `256x256` reduced
    /// by kind, with a warning.
    pub fn upload_huge_mesh_textures<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
    ) -> Option<String> {
        let keep = self.huge_layers_that_fit(device, layers.len());
        let cap = if keep == 0 { 0 } else { self.huge_capacity_for(device, keep) };
        self.realloc_huge_textures(device, queue, &layers[..keep], kinds_slice(kinds, 0, keep), cap);
        self.huge_texture_warning(device, layers.len(), keep, None)
    }

    /// Upload only the huge (`2048x2048`) layers added since the last upload, growing the array by
    /// doubling (copying already uploaded layers and mips on the GPU and waiting for the copy, with
    /// a warning reporting the copied bytes).
    pub fn append_huge_mesh_textures<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
    ) -> Option<String> {
        let keep = self.huge_layers_that_fit(device, layers.len());
        if self.huge_tex.is_none() || keep < self.huge_tex_uploaded {
            return self.upload_huge_mesh_textures(device, queue, layers, kinds);
        }
        if keep == self.huge_tex_uploaded {
            return None;
        }
        let new_kinds = kinds_slice(kinds, self.huge_tex_uploaded, keep);
        let mut growth_warning = None;
        let ov_count = self.custom_pbr_huge.uploaded;
        let in_place_limit = if ov_count > 0 { self.custom_pbr_huge.base } else { self.huge_tex_capacity };
        if keep <= in_place_limit
            && let Some(tex) = &self.huge_tex
        {
            let stored = stored_huge_layers(&layers[self.huge_tex_uploaded..keep], new_kinds, self.huge_tex_size);
            write_mipped_layers(
                queue,
                tex,
                &stored,
                new_kinds,
                self.huge_tex_uploaded as u32,
                self.huge_tex_size,
                self.config.shading == ShadingModel::Physical,
            );
            self.huge_tex_uploaded = keep;
        } else if ov_count > 0 {
            let guard = self.huge_layer_guard(device);
            let avail = guard.saturating_sub(keep);
            let kept_o = clamp_custom_pbr_layer_count(ov_count, avail as u32);
            let capacity = self.huge_capacity_for(device, keep + kept_o);
            let size = self.huge_tex_size;
            let old_cap = self.huge_tex_capacity;
            let copied_layers = self.huge_tex_uploaded + kept_o;
            if copied_layers > 0 {
                let per_layer = memory::texture_footprint(
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                    wgpu::TextureDimension::D2,
                    manifold_assets::mip_level_count(size),
                    1,
                );
                let copied_mib = (copied_layers as u64 * per_layer) as f64 / (1024.0 * 1024.0);
                growth_warning = Some(format!(
                    "growing the 2048 mesh texture array from {old_cap} to {capacity} layers ({copied_mib:.1} MiB copied on the GPU)"
                ));
            }
            let (tex, view) = create_mesh_layer_array(device, "manifold-mesh-tex-huge-array", size, capacity as u32);
            if let Some(old) = &self.huge_tex
                && copied_layers > 0
            {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("manifold-mesh-tex-huge-grow"),
                });
                if self.huge_tex_uploaded > 0 {
                    copy_texture_layer_range(&mut enc, old, 0, &tex, 0, self.huge_tex_uploaded as u32, size);
                }
                if kept_o > 0 {
                    copy_texture_layer_range(
                        &mut enc,
                        old,
                        self.custom_pbr_huge.base as u32,
                        &tex,
                        keep as u32,
                        kept_o as u32,
                        size,
                    );
                }
                submit_layer_copies(device, queue, enc);
            }
            let stored = stored_huge_layers(&layers[self.huge_tex_uploaded..keep], new_kinds, size);
            write_mipped_layers(
                queue,
                &tex,
                &stored,
                new_kinds,
                self.huge_tex_uploaded as u32,
                size,
                self.config.shading == ShadingModel::Physical,
            );
            self.huge_tex_view = view;
            self.huge_tex = Some(tex);
            self.huge_tex_capacity = capacity;
            self.huge_tex_uploaded = keep;
            self.custom_pbr_huge.base = keep;
            self.custom_pbr_huge.uploaded = kept_o;
            self.custom_pbr_huge.layer_revs.truncate(kept_o);
            self.write_custom_pbr_uniform(queue);
        } else {
            let capacity = self.huge_capacity_for(device, keep);
            if let Some(old) = &self.huge_tex
                && self.huge_tex_uploaded > 0
            {
                let size = self.huge_tex_size;
                let old_cap = self.huge_tex_capacity;
                let per_layer = memory::texture_footprint(
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                    wgpu::TextureDimension::D2,
                    manifold_assets::mip_level_count(size),
                    1,
                );
                let copied_mib = (self.huge_tex_uploaded as u64 * per_layer) as f64 / (1024.0 * 1024.0);
                growth_warning = Some(format!(
                    "growing the 2048 mesh texture array from {old_cap} to {capacity} layers ({copied_mib:.1} MiB copied on the GPU)"
                ));
                let (tex, view) = grown_mesh_layer_array(
                    device,
                    queue,
                    old,
                    self.huge_tex_uploaded as u32,
                    "manifold-mesh-tex-huge-array",
                    size,
                    capacity as u32,
                );
                let stored = stored_huge_layers(&layers[self.huge_tex_uploaded..keep], new_kinds, size);
                write_mipped_layers(
                    queue,
                    &tex,
                    &stored,
                    new_kinds,
                    self.huge_tex_uploaded as u32,
                    size,
                    self.config.shading == ShadingModel::Physical,
                );
                self.huge_tex_view = view;
                self.huge_tex = Some(tex);
                self.huge_tex_capacity = capacity;
                self.huge_tex_uploaded = keep;
            } else {
                self.realloc_huge_textures(device, queue, &layers[..keep], kinds_slice(kinds, 0, keep), capacity);
            }
        }
        self.huge_texture_warning(device, layers.len(), keep, growth_warning)
    }

    /// Huge (`2048x2048`) layers currently in binding 22 `(uploaded, capacity)`.
    pub fn huge_mesh_texture_layers(&self) -> (usize, usize) {
        (self.huge_tex_uploaded, self.huge_tex_capacity)
    }

    /// Side at which this renderer stores 2048-class layers (see [`huge_mesh_texture_size_for`]).
    pub fn huge_mesh_texture_size(&self) -> u32 {
        self.huge_tex_size
    }

    fn huge_layer_guard(&self, device: &wgpu::Device) -> usize {
        let max_huge =
            (manifold_assets::MAX_CLASS_ARRAY_BYTES / manifold_assets::MeshTexClass::Huge.bytes_with_mips()) as usize;
        max_huge.min(device.limits().max_texture_array_layers as usize)
    }

    fn huge_layers_that_fit(&self, device: &wgpu::Device, requested: usize) -> usize {
        requested.min(self.huge_layer_guard(device))
    }

    fn huge_capacity_for(&self, device: &wgpu::Device, keep: usize) -> usize {
        let guard = self.huge_layer_guard(device);
        keep.checked_next_power_of_two().unwrap_or(guard).min(guard).max(keep)
    }

    fn realloc_huge_textures<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[manifold_assets::MeshLayerKind],
        capacity: usize,
    ) {
        self.huge_tex_size = huge_mesh_texture_size_for(&device.limits());
        let m = layers.len();
        let ov_count = self.custom_pbr_huge.uploaded;
        if ov_count == 0 {
            if layers.is_empty() {
                self.huge_tex_view = empty_huge_tex_array(device, queue);
                self.huge_tex = None;
                self.huge_tex_capacity = 0;
                self.huge_tex_uploaded = 0;
                self.custom_pbr_huge.base = 0;
                return;
            }
            let (tex, view) = create_mesh_layer_array(
                device,
                "manifold-mesh-tex-huge-array",
                self.huge_tex_size,
                capacity.max(1) as u32,
            );
            write_mipped_layers(
                queue,
                &tex,
                &stored_huge_layers(layers, kinds, self.huge_tex_size),
                kinds,
                0,
                self.huge_tex_size,
                self.config.shading == ShadingModel::Physical,
            );
            self.huge_tex_view = view;
            self.huge_tex = Some(tex);
            self.huge_tex_capacity = capacity.max(1);
            self.huge_tex_uploaded = m;
            self.custom_pbr_huge.base = m;
            return;
        }
        if m == 0 && self.huge_tex_uploaded == 0 && self.custom_pbr_huge.base == 0 && self.huge_tex.is_some() {
            return;
        }
        let guard = self.huge_layer_guard(device);
        let avail = guard.saturating_sub(m);
        let kept_o = clamp_custom_pbr_layer_count(ov_count, avail as u32);
        let total_cap = self.huge_capacity_for(device, (m + kept_o).max(capacity)).max(1);
        let (tex, view) =
            create_mesh_layer_array(device, "manifold-mesh-tex-huge-array", self.huge_tex_size, total_cap as u32);
        if m > 0 {
            write_mipped_layers(
                queue,
                &tex,
                &stored_huge_layers(layers, kinds, self.huge_tex_size),
                kinds,
                0,
                self.huge_tex_size,
                self.config.shading == ShadingModel::Physical,
            );
        }
        if kept_o > 0
            && let Some(old) = &self.huge_tex
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("manifold-mesh-tex-huge-reloc"),
            });
            copy_texture_layer_range(
                &mut enc,
                old,
                self.custom_pbr_huge.base as u32,
                &tex,
                m as u32,
                kept_o as u32,
                self.huge_tex_size,
            );
            submit_layer_copies(device, queue, enc);
        }
        self.huge_tex_view = view;
        self.huge_tex = Some(tex);
        self.huge_tex_capacity = total_cap;
        self.huge_tex_uploaded = m;
        self.custom_pbr_huge.base = m;
        self.custom_pbr_huge.uploaded = kept_o;
        self.custom_pbr_huge.layer_revs.truncate(kept_o);
        self.write_custom_pbr_uniform(queue);
    }

    fn huge_texture_warning(
        &self,
        device: &wgpu::Device,
        requested: usize,
        kept: usize,
        growth: Option<String>,
    ) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(g) = growth {
            parts.push(g);
        }
        if kept < requested {
            parts.push(format!(
                "{requested} 2048-class mesh texture layers exceed the huge array's {kept} layers; layers {kept}.. are dropped and those triangles render untextured"
            ));
        }
        if kept > 0 && self.huge_tex_size < manifold_assets::HUGE_MESH_TEX_SIZE {
            let l = device.limits();
            parts.push(format!(
                "{kept} 2048-class mesh texture layer(s) are stored at {s}x{s}: this device offers only the baseline \
                 limits ({} texture-array layers, {} px textures), so 2048x2048 detail is not kept",
                l.max_texture_array_layers,
                l.max_texture_dimension_2d,
                s = self.huge_tex_size
            ));
        }
        if parts.is_empty() {
            return None;
        }
        let msg = parts.join("; ");
        eprintln!("manifold-render: warning: {msg}");
        Some(msg)
    }

    /// Rewrite `custom_pbr_slots_buf` from `custom_pbr_uniform_local`, rebasing each slot's
    /// registry-local layer index by its pool class's current override base offset.
    fn write_custom_pbr_uniform(&self, queue: &wgpu::Queue) {
        let mut rebased = self.custom_pbr_uniform_local;
        for slot in &mut rebased.slots {
            let word = *slot;
            let Some(cls) = manifold_assets::mesh_tex_class(word) else {
                *slot = u32::MAX;
                continue;
            };
            let idx = manifold_assets::mesh_tex_index(word) as usize;
            let (base, uploaded) = match cls {
                manifold_assets::MeshTexClass::Standard => (self.custom_pbr_std.base, self.custom_pbr_std.uploaded),
                manifold_assets::MeshTexClass::Large => (self.custom_pbr_large.base, self.custom_pbr_large.uploaded),
                manifold_assets::MeshTexClass::Huge => (self.custom_pbr_huge.base, self.custom_pbr_huge.uploaded),
            };
            if idx.saturating_add(3) <= uploaded {
                *slot = cls.word((base + idx) as u32);
            } else {
                *slot = u32::MAX;
            }
        }
        queue.write_buffer(&self.custom_pbr_slots_buf, 0, bytemuck::bytes_of(&rebased));
    }

    /// Upload custom image-based PBR surface textures (`256x256` RGBA8 albedo/normal/ORM layers)
    /// into the standard (`256`) mesh texture pool array, the slot map (per material id, up to 256
    /// entries; missing ones are procedural), and each slot's emission
    /// (`AssetRegistry::custom_pbr_emissive`: rgb = linear colour times strength, masked per texel
    /// by the ORM alpha; `a = 1` when the slot is overridden, which replaces the procedural
    /// material's emission). Returns how many material slots are overridden on this device (slots
    /// whose maps do not fit the remaining texture-array layers keep their procedural look, with a
    /// warning).
    ///
    /// Every image is one per cell (scale 1.0), DirectX normal convention, and legacy orientation
    /// (this slice-only method cannot declare an OpenGL normal map or an upright image; use
    /// [`AssetRegistry::set_material_override`] + [`Renderer::upload_material_overrides`]). Both
    /// build the layers' mip chains, so overrides are filtered. Existing mesh texture layers are
    /// preserved. The next [`Renderer::sync_material_overrides`] replaces what this uploaded with
    /// its registry's overrides.
    pub fn upload_custom_pbr_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[Vec<u8>],
        slots: &[u32],
        emissive: &[[f32; 4]],
    ) -> usize {
        self.clear_override_class_large(device, queue);
        self.clear_override_class_huge(device, queue);
        let max_layers = device.limits().max_texture_array_layers;
        let avail = (max_layers as usize).saturating_sub(self.mesh_tex_uploaded);
        let keep =
            custom_pbr_layers_that_fit_limit(layers.len(), avail as u32, manifold_assets::MeshTexClass::Standard);
        let kept_slots = custom_pbr_slots_within_classes(slots, keep, 0, 0);
        let kinds = custom_pbr_colour_layers_for_class(&kept_slots, manifold_assets::MeshTexClass::Standard, keep);
        self.upload_std_override_layers(device, queue, &layers[..keep], &kinds, None);
        let scale = checked_custom_pbr_scales(&kept_slots, &[], None);
        let mut u = CustomPbrUniform::new(&kept_slots, emissive, &scale);
        u.mean = probes::material_means(&AssetRegistry::empty());
        self.custom_pbr_uniform_local = u;
        self.custom_pbr_uploaded_rev = u64::MAX;
        self.write_custom_pbr_uniform(queue);
        kept_slots.iter().filter(|&&s| s != u32::MAX).count()
    }

    /// Upload the material overrides of `assets` across all three texture-pool classes (`256`,
    /// `1024`, `2048`), replacing whatever overrides were uploaded before while preserving already
    /// uploaded mesh textures. A registry without overrides clears them. Each layer gets a full
    /// mip chain (plain box averages, in linear light for albedo), and primary hits sample them
    /// bilinearly up close and trilinearly far away. On baseline devices, `1024` and `2048`
    /// override layers are stored reduced to `256` with a warning. Returns how many material slots
    /// are overridden on this device. Records the registry's revision and per-class layer stamps
    /// for [`Renderer::sync_material_overrides`].
    pub fn upload_material_overrides(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        assets: &AssetRegistry,
    ) -> usize {
        let std_avail = (device.limits().max_texture_array_layers as usize).saturating_sub(self.mesh_tex_uploaded);
        let large_avail = self.large_layer_guard(device).saturating_sub(self.large_tex_uploaded);
        let huge_avail = self.huge_layer_guard(device).saturating_sub(self.huge_tex_uploaded);

        let keep_std = custom_pbr_layers_that_fit_limit(
            assets.custom_pbr_layers.len(),
            std_avail as u32,
            manifold_assets::MeshTexClass::Standard,
        );
        let keep_large = custom_pbr_layers_that_fit_limit(
            assets.custom_pbr_large_layers.len(),
            large_avail as u32,
            manifold_assets::MeshTexClass::Large,
        );
        let keep_huge = custom_pbr_layers_that_fit_limit(
            assets.custom_pbr_huge_layers.len(),
            huge_avail as u32,
            manifold_assets::MeshTexClass::Huge,
        );

        let slots = custom_pbr_slots_within_classes(&assets.custom_pbr_slots, keep_std, keep_large, keep_huge);

        let std_kinds = custom_pbr_colour_layers_for_class(&slots, manifold_assets::MeshTexClass::Standard, keep_std);
        self.upload_std_override_layers(
            device,
            queue,
            &assets.custom_pbr_layers[..keep_std],
            &std_kinds,
            Some(assets.custom_pbr_layer_revisions()),
        );

        let large_kinds = custom_pbr_colour_layers_for_class(&slots, manifold_assets::MeshTexClass::Large, keep_large);
        self.upload_large_override_layers(
            device,
            queue,
            &assets.custom_pbr_large_layers[..keep_large],
            &large_kinds,
            Some(assets.custom_pbr_large_layer_revisions()),
        );

        let huge_kinds = custom_pbr_colour_layers_for_class(&slots, manifold_assets::MeshTexClass::Huge, keep_huge);
        self.upload_huge_override_layers(
            device,
            queue,
            &assets.custom_pbr_huge_layers[..keep_huge],
            &huge_kinds,
            Some(assets.custom_pbr_huge_layer_revisions()),
        );

        let scale = checked_custom_pbr_scales(&slots, &assets.custom_pbr_scale, Some(&assets.custom_pbr_layout));
        let mut u = CustomPbrUniform::new(&slots, &assets.custom_pbr_emissive, &scale);
        u.fill_tables(assets);
        self.custom_pbr_uniform_local = u;
        self.custom_pbr_uploaded_rev = assets.custom_pbr_revision();
        self.write_custom_pbr_uniform(queue);
        slots.iter().filter(|&&s| s != u32::MAX).count()
    }

    /// Bring the GPU copy of `assets`' material overrides up to date across all three pool classes.
    /// Returns how many texture layers were written (0 when nothing changed, which is the per-frame
    /// case).
    ///
    /// A change made with `AssetRegistry::set_material_override` / `clear_material_override` is
    /// uploaded layer by layer: only the layers whose stamp changed are written (three for one
    /// override; none for a clear), and the class array grows by a GPU copy when it needs more
    /// layers (preserving mesh textures in the same array; the call waits for that copy).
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
        let std_avail = (device.limits().max_texture_array_layers as usize).saturating_sub(self.mesh_tex_uploaded);
        let large_avail = self.large_layer_guard(device).saturating_sub(self.large_tex_uploaded);
        let huge_avail = self.huge_layer_guard(device).saturating_sub(self.huge_tex_uploaded);

        let keep_std = clamp_custom_pbr_layer_count(assets.custom_pbr_layers.len(), std_avail as u32);
        let keep_large = clamp_custom_pbr_layer_count(assets.custom_pbr_large_layers.len(), large_avail as u32);
        let keep_huge = clamp_custom_pbr_layer_count(assets.custom_pbr_huge_layers.len(), huge_avail as u32);

        let stamps_std = assets.custom_pbr_layer_revisions();
        let stamps_large = assets.custom_pbr_large_layer_revisions();
        let stamps_huge = assets.custom_pbr_huge_layer_revisions();

        let can_incremental = self.custom_pbr_uploaded_rev != u64::MAX
            && stamps_std.len() == assets.custom_pbr_layers.len()
            && stamps_large.len() == assets.custom_pbr_large_layers.len()
            && stamps_huge.len() == assets.custom_pbr_huge_layers.len()
            && keep_std >= self.custom_pbr_std.uploaded
            && keep_large >= self.custom_pbr_large.uploaded
            && keep_huge >= self.custom_pbr_huge.uploaded;

        if !can_incremental {
            self.upload_material_overrides(device, queue, assets);
            return self.custom_pbr_std.uploaded + self.custom_pbr_large.uploaded + self.custom_pbr_huge.uploaded;
        }

        let slots = custom_pbr_slots_within_classes(&assets.custom_pbr_slots, keep_std, keep_large, keep_huge);
        let mut written = 0usize;

        if keep_std > 0 {
            let kinds = custom_pbr_colour_layers_for_class(&slots, manifold_assets::MeshTexClass::Standard, keep_std);
            written += self.sync_std_override_layers(
                device,
                queue,
                &assets.custom_pbr_layers[..keep_std],
                &kinds,
                &stamps_std[..keep_std],
            );
        }
        if keep_large > 0 {
            let kinds = custom_pbr_colour_layers_for_class(&slots, manifold_assets::MeshTexClass::Large, keep_large);
            written += self.sync_large_override_layers(
                device,
                queue,
                &assets.custom_pbr_large_layers[..keep_large],
                &kinds,
                &stamps_large[..keep_large],
            );
        }
        if keep_huge > 0 {
            let kinds = custom_pbr_colour_layers_for_class(&slots, manifold_assets::MeshTexClass::Huge, keep_huge);
            written += self.sync_huge_override_layers(
                device,
                queue,
                &assets.custom_pbr_huge_layers[..keep_huge],
                &kinds,
                &stamps_huge[..keep_huge],
            );
        }

        let scale = checked_custom_pbr_scales(&slots, &assets.custom_pbr_scale, Some(&assets.custom_pbr_layout));
        let mut u = CustomPbrUniform::new(&slots, &assets.custom_pbr_emissive, &scale);
        u.fill_tables(assets);
        self.custom_pbr_uniform_local = u;
        self.custom_pbr_uploaded_rev = rev;
        self.write_custom_pbr_uniform(queue);
        written
    }

    fn upload_std_override_layers<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[bool],
        stamps: Option<&[u64]>,
    ) {
        let keep = layers.len();
        let m = self.mesh_tex_uploaded;
        if keep == 0 {
            self.custom_pbr_std.base = m;
            self.custom_pbr_std.uploaded = 0;
            self.custom_pbr_std.layer_revs.clear();
            return;
        }
        let max_layers = device.limits().max_texture_array_layers as usize;
        let avail = max_layers.saturating_sub(m);
        let o_cap = custom_pbr_capacity_for(keep, avail as u32) as usize;
        let needed_cap = (m + o_cap).min(max_layers).max(m + keep);
        let reuse_in_place = self.mesh_tex.is_some() && m + keep <= self.mesh_tex_capacity;
        if reuse_in_place && let Some(tex) = &self.mesh_tex {
            write_custom_pbr_layers(queue, tex, layers, kinds, m as u32, MESH_TEX_SIZE);
        } else {
            let (tex, view) =
                create_mesh_layer_array(device, "manifold-mesh-tex-array", MESH_TEX_SIZE, needed_cap as u32);
            if m > 0
                && let Some(old) = &self.mesh_tex
            {
                let mut enc = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-std-ov-grow") });
                copy_texture_layer_range(&mut enc, old, 0, &tex, 0, m as u32, MESH_TEX_SIZE);
                submit_layer_copies(device, queue, enc);
            }
            write_custom_pbr_layers(queue, &tex, layers, kinds, m as u32, MESH_TEX_SIZE);
            self.mesh_tex_view = view;
            self.mesh_tex = Some(tex);
            self.mesh_tex_capacity = needed_cap;
        }
        self.custom_pbr_std.base = m;
        self.custom_pbr_std.uploaded = keep;
        self.custom_pbr_std.layer_revs = match stamps {
            Some(st) => (0..keep).map(|i| st.get(i).copied().unwrap_or(u64::MAX)).collect(),
            None => vec![u64::MAX; keep],
        };
    }

    fn sync_std_override_layers<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[bool],
        stamps: &[u64],
    ) -> usize {
        let keep = layers.len();
        let m = self.mesh_tex_uploaded;
        let prev = self.custom_pbr_std.uploaded;
        let base = if prev > 0 { self.custom_pbr_std.base } else { m };
        if self.mesh_tex.is_none() || base + keep > self.mesh_tex_capacity {
            let max_layers = device.limits().max_texture_array_layers as usize;
            let avail = max_layers.saturating_sub(m);
            let o_cap = custom_pbr_capacity_for(keep, avail as u32) as usize;
            let needed_cap = (m + o_cap).min(max_layers).max(m + keep);
            let (tex, view) =
                create_mesh_layer_array(device, "manifold-mesh-tex-array", MESH_TEX_SIZE, needed_cap as u32);
            if let Some(old) = &self.mesh_tex
                && (m > 0 || prev > 0)
            {
                let mut enc = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-std-ov-sync") });
                if m > 0 {
                    copy_texture_layer_range(&mut enc, old, 0, &tex, 0, m as u32, MESH_TEX_SIZE);
                }
                if prev > 0 {
                    copy_texture_layer_range(
                        &mut enc,
                        old,
                        self.custom_pbr_std.base as u32,
                        &tex,
                        m as u32,
                        prev as u32,
                        MESH_TEX_SIZE,
                    );
                }
                submit_layer_copies(device, queue, enc);
            }
            self.mesh_tex_view = view;
            self.mesh_tex = Some(tex);
            self.mesh_tex_capacity = needed_cap;
            self.custom_pbr_std.base = m;
        } else if prev == 0 {
            self.custom_pbr_std.base = m;
        }
        let mut written = 0usize;
        if let Some(tex) = &self.mesh_tex {
            let base = self.custom_pbr_std.base;
            for i in 0..keep {
                if self.custom_pbr_std.layer_revs.get(i) != Some(&stamps[i]) {
                    write_custom_pbr_layers(
                        queue,
                        tex,
                        &layers[i..i + 1],
                        &kinds[i..i + 1],
                        (base + i) as u32,
                        MESH_TEX_SIZE,
                    );
                    written += 1;
                }
            }
        }
        self.custom_pbr_std.uploaded = keep;
        self.custom_pbr_std.layer_revs = stamps.to_vec();
        written
    }

    fn clear_override_class_large(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.custom_pbr_large.base = self.large_tex_uploaded;
        self.custom_pbr_large.uploaded = 0;
        self.custom_pbr_large.layer_revs.clear();
        if self.large_tex_uploaded == 0 && self.large_tex.is_some() {
            self.large_tex_view = empty_large_tex_array(device, queue);
            self.large_tex = None;
            self.large_tex_capacity = 0;
        }
    }

    fn upload_large_override_layers<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[bool],
        stamps: Option<&[u64]>,
    ) {
        let keep = layers.len();
        if keep == 0 {
            self.clear_override_class_large(device, queue);
            return;
        }
        self.large_tex_size = large_mesh_texture_size_for(&device.limits());
        let size = self.large_tex_size;
        let m = self.large_tex_uploaded;
        let guard = self.large_layer_guard(device);
        let needed_cap = (m + keep).min(guard).max(1);
        let stored = stored_override_layers(layers, manifold_assets::MeshTexClass::Large, kinds, size);
        if self.large_tex.is_some() && m + keep <= self.large_tex_capacity {
            if let Some(tex) = &self.large_tex {
                write_custom_pbr_layers(queue, tex, &stored, kinds, m as u32, size);
            }
        } else {
            let (tex, view) = create_mesh_layer_array(device, "manifold-mesh-tex-large-array", size, needed_cap as u32);
            if m > 0
                && let Some(old) = &self.large_tex
            {
                let mut enc = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-large-ov-grow") });
                copy_texture_layer_range(&mut enc, old, 0, &tex, 0, m as u32, size);
                submit_layer_copies(device, queue, enc);
            }
            write_custom_pbr_layers(queue, &tex, &stored, kinds, m as u32, size);
            self.large_tex_view = view;
            self.large_tex = Some(tex);
            self.large_tex_capacity = needed_cap;
        }
        if size < manifold_assets::LARGE_MESH_TEX_SIZE {
            let l = device.limits();
            eprintln!(
                "manifold-render: warning: {keep} 1024-class cell override layer(s) are stored at {size}x{size}: \
                 this device offers only the baseline limits ({} texture-array layers, {} px textures)",
                l.max_texture_array_layers, l.max_texture_dimension_2d
            );
        }
        self.custom_pbr_large.base = m;
        self.custom_pbr_large.uploaded = keep;
        self.custom_pbr_large.layer_revs = match stamps {
            Some(st) => (0..keep).map(|i| st.get(i).copied().unwrap_or(u64::MAX)).collect(),
            None => vec![u64::MAX; keep],
        };
    }

    fn sync_large_override_layers<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[bool],
        stamps: &[u64],
    ) -> usize {
        let keep = layers.len();
        self.large_tex_size = large_mesh_texture_size_for(&device.limits());
        let size = self.large_tex_size;
        let m = self.large_tex_uploaded;
        let prev = self.custom_pbr_large.uploaded;
        let base = if prev > 0 { self.custom_pbr_large.base } else { m };
        if self.large_tex.is_none() || base + keep > self.large_tex_capacity {
            let guard = self.large_layer_guard(device);
            let needed_cap = ((m + keep) + keep / 4).min(guard).max(m + keep).max(1);
            let (tex, view) = create_mesh_layer_array(device, "manifold-mesh-tex-large-array", size, needed_cap as u32);
            if let Some(old) = &self.large_tex
                && (m > 0 || prev > 0)
            {
                let mut enc = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-large-ov-sync") });
                if m > 0 {
                    copy_texture_layer_range(&mut enc, old, 0, &tex, 0, m as u32, size);
                }
                if prev > 0 {
                    copy_texture_layer_range(
                        &mut enc,
                        old,
                        self.custom_pbr_large.base as u32,
                        &tex,
                        m as u32,
                        prev as u32,
                        size,
                    );
                }
                submit_layer_copies(device, queue, enc);
            }
            self.large_tex_view = view;
            self.large_tex = Some(tex);
            self.large_tex_capacity = needed_cap;
            self.custom_pbr_large.base = m;
        } else if prev == 0 {
            self.custom_pbr_large.base = m;
        }
        let mut written = 0usize;
        if let Some(tex) = &self.large_tex {
            let base = self.custom_pbr_large.base;
            for i in 0..keep {
                if self.custom_pbr_large.layer_revs.get(i) != Some(&stamps[i]) {
                    let stored = stored_override_layer_one(
                        layers[i].as_ref(),
                        manifold_assets::MeshTexClass::Large,
                        kinds[i],
                        i > 0 && kinds[i - 1],
                        size,
                    );
                    write_custom_pbr_layers(queue, tex, &[stored], &kinds[i..i + 1], (base + i) as u32, size);
                    written += 1;
                }
            }
        }
        self.custom_pbr_large.uploaded = keep;
        self.custom_pbr_large.layer_revs = stamps.to_vec();
        written
    }

    fn clear_override_class_huge(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.custom_pbr_huge.base = self.huge_tex_uploaded;
        self.custom_pbr_huge.uploaded = 0;
        self.custom_pbr_huge.layer_revs.clear();
        if self.huge_tex_uploaded == 0 && self.huge_tex.is_some() {
            self.huge_tex_view = empty_huge_tex_array(device, queue);
            self.huge_tex = None;
            self.huge_tex_capacity = 0;
        }
    }

    fn upload_huge_override_layers<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[bool],
        stamps: Option<&[u64]>,
    ) {
        let keep = layers.len();
        if keep == 0 {
            self.clear_override_class_huge(device, queue);
            return;
        }
        self.huge_tex_size = huge_mesh_texture_size_for(&device.limits());
        let size = self.huge_tex_size;
        let m = self.huge_tex_uploaded;
        let needed_cap = self.huge_capacity_for(device, m + keep).max(1);
        let stored = stored_override_layers(layers, manifold_assets::MeshTexClass::Huge, kinds, size);
        if self.huge_tex.is_some() && m + keep <= self.huge_tex_capacity {
            if let Some(tex) = &self.huge_tex {
                write_custom_pbr_layers(queue, tex, &stored, kinds, m as u32, size);
            }
        } else {
            let (tex, view) = create_mesh_layer_array(device, "manifold-mesh-tex-huge-array", size, needed_cap as u32);
            if m > 0
                && let Some(old) = &self.huge_tex
            {
                let mut enc = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-huge-ov-grow") });
                copy_texture_layer_range(&mut enc, old, 0, &tex, 0, m as u32, size);
                submit_layer_copies(device, queue, enc);
            }
            write_custom_pbr_layers(queue, &tex, &stored, kinds, m as u32, size);
            self.huge_tex_view = view;
            self.huge_tex = Some(tex);
            self.huge_tex_capacity = needed_cap;
        }
        if size < manifold_assets::HUGE_MESH_TEX_SIZE {
            let l = device.limits();
            eprintln!(
                "manifold-render: warning: {keep} 2048-class cell override layer(s) are stored at {size}x{size}: \
                 this device offers only the baseline limits ({} texture-array layers, {} px textures)",
                l.max_texture_array_layers, l.max_texture_dimension_2d
            );
        }
        self.custom_pbr_huge.base = m;
        self.custom_pbr_huge.uploaded = keep;
        self.custom_pbr_huge.layer_revs = match stamps {
            Some(st) => (0..keep).map(|i| st.get(i).copied().unwrap_or(u64::MAX)).collect(),
            None => vec![u64::MAX; keep],
        };
    }

    fn sync_huge_override_layers<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[L],
        kinds: &[bool],
        stamps: &[u64],
    ) -> usize {
        let keep = layers.len();
        self.huge_tex_size = huge_mesh_texture_size_for(&device.limits());
        let size = self.huge_tex_size;
        let m = self.huge_tex_uploaded;
        let prev = self.custom_pbr_huge.uploaded;
        let base = if prev > 0 { self.custom_pbr_huge.base } else { m };
        if self.huge_tex.is_none() || base + keep > self.huge_tex_capacity {
            let needed_cap = self.huge_capacity_for(device, m + keep).max(1);
            let (tex, view) = create_mesh_layer_array(device, "manifold-mesh-tex-huge-array", size, needed_cap as u32);
            if let Some(old) = &self.huge_tex
                && (m > 0 || prev > 0)
            {
                let mut enc = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-huge-ov-sync") });
                if m > 0 {
                    copy_texture_layer_range(&mut enc, old, 0, &tex, 0, m as u32, size);
                }
                if prev > 0 {
                    copy_texture_layer_range(
                        &mut enc,
                        old,
                        self.custom_pbr_huge.base as u32,
                        &tex,
                        m as u32,
                        prev as u32,
                        size,
                    );
                }
                submit_layer_copies(device, queue, enc);
            }
            self.huge_tex_view = view;
            self.huge_tex = Some(tex);
            self.huge_tex_capacity = needed_cap;
            self.custom_pbr_huge.base = m;
        } else if prev == 0 {
            self.custom_pbr_huge.base = m;
        }
        let mut written = 0usize;
        if let Some(tex) = &self.huge_tex {
            let base = self.custom_pbr_huge.base;
            for i in 0..keep {
                if self.custom_pbr_huge.layer_revs.get(i) != Some(&stamps[i]) {
                    let stored = stored_override_layer_one(
                        layers[i].as_ref(),
                        manifold_assets::MeshTexClass::Huge,
                        kinds[i],
                        i > 0 && kinds[i - 1],
                        size,
                    );
                    write_custom_pbr_layers(queue, tex, &[stored], &kinds[i..i + 1], (base + i) as u32, size);
                    written += 1;
                }
            }
        }
        self.custom_pbr_huge.uploaded = keep;
        self.custom_pbr_huge.layer_revs = stamps.to_vec();
        written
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

    /// Counted mesh-buffer pool and dynamic-tail uploads since this renderer was created.
    #[doc(hidden)]
    pub fn mesh_upload_stats(&self) -> MeshUploadStats {
        self.mesh_upload.stats()
    }

    pub fn active_upscaler(&self) -> ActiveUpscaler {
        self.upscaler.active_upscaler()
    }

    /// Compile the physical pipeline set (once; later calls return `Ok(0.0)` immediately). Returns
    /// the milliseconds this call spent. `Err`, without compiling anything, when `downlevel` lacks
    /// `FRAGMENT_WRITABLE_STORAGE` (the refusal is remembered and returned again).
    pub fn prepare_physical(&mut self, device: &wgpu::Device, downlevel: wgpu::DownlevelFlags) -> Result<f64, String> {
        check_physical_cell_count(self.cell_count as usize)?;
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

        let light_bgl_phys = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-light-phys-bgl"),
            entries: &shading::light_layout_entries(ShadingModel::Physical),
        });
        let light_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-light-phys-pl"),
            bind_group_layouts: &[Some(&light_bgl_phys)],
            immediate_size: 0,
        });
        let light_pipe = shading::light_pipeline(
            device,
            &light_pl,
            &light_sm,
            &shading::light_color_targets(ShadingModel::Physical),
            "manifold-light-phys-pipe",
        );

        let resolve_bgl_phys = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-resolve-phys-bgl"),
            entries: &shading::resolve_layout_entries(ShadingModel::Physical),
        });
        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-resolve-phys-pl"),
            bind_group_layouts: &[Some(&resolve_bgl_phys)],
            immediate_size: 0,
        });
        let resolve_pipe = shading::resolve_pipeline(device, &resolve_pl, &resolve_sm, "manifold-resolve-phys-pipe");

        let t_pipe_end = Instant::now();
        let mut physical_naga_ms = physical_naga_ms;
        let mut physical_pipeline_ms = (t_pipe_end - t_naga_end).as_secs_f64() * 1000.0;

        let mut module_times = vec![
            self.probes.create_pipelines(device),
            self.denoise.create_pipelines(device),
            self.environment.create_pipelines(device),
            self.exposure.create_pipelines(device),
            self.bloom.create_pipelines(device),
        ];
        // The fog-shafts pipeline compiles the whole physical light shader a second time: build it
        // here, not in the middle of the first frame with fog, whenever the settings will use it.
        if fog_shafts::config_wants(&self.config) {
            module_times.push(self.fog_shafts.create_pipelines(device));
        }
        for (naga_ms, pipe_ms) in module_times {
            physical_naga_ms += naga_ms;
            physical_pipeline_ms += pipe_ms;
        }
        let total_ms = physical_naga_ms + physical_pipeline_ms;

        self.physical = Some(shading::PhysicalPipelines {
            gbuf_pipe,
            light_bgl: light_bgl_phys,
            light_pipe,
            resolve_bgl: resolve_bgl_phys,
            resolve_pipe,
        });
        self.compile_times.physical_naga_ms = Some(physical_naga_ms);
        self.compile_times.physical_pipeline_ms = Some(physical_pipeline_ms);
        Ok(total_ms)
    }

    /// Whether [`Renderer::prepare_physical`] succeeded.
    pub fn physical_ready(&self) -> bool {
        self.physical.is_some()
    }

    /// The shading model frames are drawn with right now: [`ShadingModel::Physical`] only when
    /// [`RenderConfig::shading`] asks for it and the physical pipelines are prepared, else
    /// [`ShadingModel::Stylised`] (`config.shading` alone is the model that was requested).
    pub fn active_shading(&self) -> ShadingModel {
        if self.config.shading == ShadingModel::Physical && self.physical.is_some() {
            ShadingModel::Physical
        } else {
            ShadingModel::Stylised
        }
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
        let phys = self.config.shading == ShadingModel::Physical && self.physical.is_some();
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
        let primary_range =
            self.config.primary_range(if phys { ShadingModel::Physical } else { ShadingModel::Stylised });
        let mut total = 0usize;
        let mut exact_matches = 0usize;
        let mut max_dist_diff = 0.0f32;
        let mut mismatches = ParityMismatches::default();

        for py in 0..rh {
            let ny = 1.0 - ((py as f32 + 0.5) / rh as f32) * 2.0;
            let p_row = &pos_map[(py * pos_row_bytes) as usize..];
            let i_row = &ids_map[(py * ids_row_bytes) as usize..];
            for px in 0..rw {
                let nx = ((px as f32 + 0.5) / rw as f32) * 2.0 - 1.0;
                let dir = camera.ray(nx, ny, aspect);
                let cpu_hit = if phys {
                    march_physical(world, camera.cell, camera.pos, dir, primary_range, PHYSICAL_MAX_RAY_STEPS)
                } else {
                    march_primary(world, camera.cell, camera.pos, dir, primary_range, PARITY_MAX_STEPS)
                };

                let p_off = (px * 16) as usize;
                let gpu_t = f32::from_le_bytes(p_row[p_off + 12..p_off + 16].try_into().unwrap());
                let i_off = (px * 8) as usize;
                let ids_x = u32::from_le_bytes(i_row[i_off..i_off + 4].try_into().unwrap());
                let ids_y = u32::from_le_bytes(i_row[i_off + 4..i_off + 8].try_into().unwrap());
                let gpu_cell = ids_x & 0xFFFF;
                let gpu_surf = ids_y & 0xF;

                let cpu_surf = surf_to_gpu_id(cpu_hit.surf);
                total += 1;
                if gpu_surf == GBufferSample::SURF_MISS && cpu_surf == GBufferSample::SURF_MISS {
                    exact_matches += 1;
                } else {
                    let dt = (gpu_t - cpu_hit.t).abs();
                    if gpu_surf == cpu_surf && gpu_cell == (cpu_hit.cell & 0xFFFF) && dt < PARITY_DISTANCE_TOLERANCE {
                        exact_matches += 1;
                        max_dist_diff = max_dist_diff.max(dt);
                    } else {
                        let kind = if gpu_surf != cpu_surf {
                            ParityMismatchKind::Surface
                        } else if gpu_cell != (cpu_hit.cell & 0xFFFF) {
                            ParityMismatchKind::Cell
                        } else {
                            ParityMismatchKind::Distance
                        };
                        mismatches.add(kind, gpu_surf == GBufferSample::SURF_MISS);
                    }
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
            mismatches,
        }
    }

    /// Like [`Renderer::check_cpu_gpu_parity`] with the frame's meshes: renders `world` with
    /// `meshes.frame` (unjittered: `UpscaleMode::Bilinear` and `DebugView::CellId` for the frame,
    /// then restored), reads the G-buffer back and compares every pixel with
    /// [`trace_primary_with_mesh_layers`] at `range` (use [`PARITY_RANGE`]; the G-buffer traces
    /// 60 cells) and [`PARITY_MAX_STEPS`], by [`mesh_parity_mismatch`]. The caller uploads the
    /// same texture layers to this renderer first. A frame larger than the device's buffers is
    /// trimmed by the renderer (`dropped_mesh_instances() > 0`) and then disagrees on the dropped
    /// instances: check that count.
    pub fn check_cpu_gpu_parity_with_meshes<L: AsRef<[u8]>>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &World,
        camera: Camera,
        meshes: &ParityMeshes<'_, L>,
        range: f32,
    ) -> ParityReport {
        let phys = self.config.shading == ShadingModel::Physical && self.physical.is_some();
        let saved_mode = self.config.upscale_mode;
        let saved_dbg = self.config.debug_view;
        let saved_cutout_override = self.instances.override_level;
        self.config.upscale_mode = UpscaleMode::Bilinear;
        self.config.debug_view = DebugView::CellId;
        self.instances.override_level = Some(0);

        let scene = FrameScene {
            world: Some(world),
            camera,
            meshes: Some(meshes.frame),
            reset_history: true,
            ..FrameScene::default()
        };
        let _ = self.render_to_rgba8(device, queue, &scene);
        self.config.upscale_mode = saved_mode;
        self.config.debug_view = saved_dbg;
        self.instances.override_level = saved_cutout_override;

        let g = self.read_gbuffer(device, queue).expect("targets allocated");
        let (rw, rh) = (g.width, g.height);
        let aspect = rw as f32 / rh as f32;
        let mut total = 0usize;
        let mut exact_matches = 0usize;
        let mut max_dist_diff = 0.0f32;
        let mut mismatches = ParityMismatches::default();

        for py in 0..rh {
            let ny = 1.0 - ((py as f32 + 0.5) / rh as f32) * 2.0;
            for px in 0..rw {
                let nx = ((px as f32 + 0.5) / rw as f32) * 2.0 - 1.0;
                let dir = camera.ray(nx, ny, aspect);
                let cpu = if phys {
                    trace_primary_with_mesh_layers_physical(
                        world,
                        meshes.frame,
                        meshes.textures,
                        meshes.large_textures,
                        camera.cell,
                        camera.pos,
                        dir,
                        range,
                    )
                } else {
                    trace_primary_with_mesh_layers(
                        world,
                        meshes.frame,
                        meshes.textures,
                        meshes.large_textures,
                        camera.cell,
                        camera.pos,
                        dir,
                        range,
                    )
                };
                let gpu = g.at(px, py);
                total += 1;
                match mesh_parity_mismatch(&cpu, gpu, &g.instances, meshes.frame) {
                    None => {
                        exact_matches += 1;
                        if cpu.surf != GBufferSample::SURF_MISS {
                            max_dist_diff = max_dist_diff.max((cpu.t - gpu.t).abs());
                        }
                    }
                    Some(kind) => mismatches.add(kind, gpu.surf == GBufferSample::SURF_MISS),
                }
            }
        }

        ParityReport {
            width: rw,
            height: rh,
            total_pixels: total,
            matching_pixels: exact_matches,
            agreement_ratio: if total > 0 { exact_matches as f64 / total as f64 } else { 1.0 },
            max_matched_distance_error: max_dist_diff,
            mismatches,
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
    #[serde(default)]
    pub mismatches: ParityMismatches,
}

/// A mesh frame and the texture layers its triangles index, for
/// [`Renderer::check_cpu_gpu_parity_with_meshes`].
#[derive(Clone, Copy, Debug)]
pub struct ParityMeshes<'a, L: AsRef<[u8]> = std::sync::Arc<[u8]>> {
    pub frame: &'a MeshGpuFrame,
    /// `AssetRegistry::mesh_textures` (also uploaded with `upload_mesh_textures`).
    pub textures: &'a [L],
    /// `AssetRegistry::large_mesh_textures` (also uploaded with `upload_large_mesh_textures`).
    pub large_textures: &'a [L],
}

/// Why one pixel of a parity check disagrees: the first check, in this order, that fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParityMismatchKind {
    Surface,
    Cell,
    Distance,
    Instance,
    Triangle,
}

/// Disagreeing pixels by kind (each counted once; the sum is `total_pixels - matching_pixels`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityMismatches {
    pub surface: usize,
    /// Of `surface`: the GPU saw nothing (`SURF_MISS`) where the CPU hit a surface. Typical
    /// cause: the G-buffer loop's iteration budget (384) ran out before the step limit or range
    /// did.
    pub gpu_miss: usize,
    pub cell: usize,
    pub distance: usize,
    pub instance: usize,
    pub triangle: usize,
}

impl ParityMismatches {
    pub fn total(&self) -> usize {
        self.surface + self.cell + self.distance + self.instance + self.triangle
    }

    pub fn add(&mut self, kind: ParityMismatchKind, gpu_missed: bool) {
        match kind {
            ParityMismatchKind::Surface => {
                self.surface += 1;
                if gpu_missed {
                    self.gpu_miss += 1;
                }
            }
            ParityMismatchKind::Cell => self.cell += 1,
            ParityMismatchKind::Distance => self.distance += 1,
            ParityMismatchKind::Instance => self.instance += 1,
            ParityMismatchKind::Triangle => self.triangle += 1,
        }
    }
}

/// Distance tolerance of every parity check, in cells.
pub const PARITY_DISTANCE_TOLERANCE: f32 = 0.02;

/// Compare one pixel of the mesh-aware check. `cpu` from [`trace_primary_with_mesh_layers`];
/// `gpu` from [`Renderer::read_gbuffer`]; `gpu_insts` = that readback's `instances` (the uploaded,
/// cell-sorted list the G-buffer's instance ids index); `frame` = the frame `cpu` traced
/// (`cpu.mesh.inst_idx` indexes its unsorted `instances`). `None` = the pixel agrees.
pub fn mesh_parity_mismatch(
    cpu: &CpuPrimaryHit,
    gpu: &GBufferSample,
    gpu_insts: &[GpuMeshInst],
    frame: &MeshGpuFrame,
) -> Option<ParityMismatchKind> {
    if cpu.surf != gpu.surf {
        return Some(ParityMismatchKind::Surface);
    }
    if cpu.surf == GBufferSample::SURF_MISS {
        return None;
    }
    if (cpu.cell & 0xFFFF) != gpu.cell {
        return Some(ParityMismatchKind::Cell);
    }
    if !cpu.t.is_finite() || !gpu.t.is_finite() || (cpu.t - gpu.t).abs() >= PARITY_DISTANCE_TOLERANCE {
        return Some(ParityMismatchKind::Distance);
    }
    if cpu.surf == GBufferSample::SURF_MESH {
        let Some((gi, rel_tri)) = gpu.mesh_hit() else {
            return Some(ParityMismatchKind::Instance);
        };
        let Some(gpu_inst) = gpu_insts.get(gi as usize) else {
            return Some(ParityMismatchKind::Instance);
        };
        let Some(cpu_mesh) = cpu.mesh.as_ref() else {
            return Some(ParityMismatchKind::Instance);
        };
        let Some(cpu_inst) = frame.instances.get(cpu_mesh.inst_idx as usize) else {
            return Some(ParityMismatchKind::Instance);
        };
        if bytemuck::bytes_of(gpu_inst) != bytemuck::bytes_of(cpu_inst) {
            return Some(ParityMismatchKind::Instance);
        }
        if u64::from(rel_tri) + u64::from(gpu_inst.meta[3]) != u64::from(cpu_mesh.tri_idx) {
            return Some(ParityMismatchKind::Triangle);
        }
    }
    None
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

/// Photometric divisor converting total luminous flux (lumens) to axial luminous intensity (candela).
pub fn light_flux_divisor(shape: LightShape, two_sided: bool) -> f32 {
    match shape {
        LightShape::Point | LightShape::Sphere => 4.0 * std::f32::consts::PI,
        LightShape::Rect | LightShape::Disc => {
            if two_sided {
                2.0 * std::f32::consts::PI
            } else {
                std::f32::consts::PI
            }
        }
    }
}

fn srgb_eotf_scalar(c: f32) -> f32 {
    let x = c.max(0.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

/// Peak axial luminous intensity (candela, max channel) of `dl`.
pub fn light_peak_candela(dl: &DynamicLightInput) -> f32 {
    if !dl.intensity.is_finite() || dl.intensity <= 0.0 || !dl.color.iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    match dl.units {
        LightUnits::Stylised => {
            let max_c = dl.color.iter().map(|&c| srgb_eotf_scalar(c)).fold(0.0f32, f32::max);
            max_c * dl.intensity * DYN_CD_PER_UNIT
        }
        LightUnits::Candela => {
            let max_c = dl.color.iter().map(|&c| c.max(0.0)).fold(0.0f32, f32::max);
            max_c * dl.intensity
        }
        LightUnits::Lumens => {
            let max_c = dl.color.iter().map(|&c| c.max(0.0)).fold(0.0f32, f32::max);
            max_c * dl.intensity / light_flux_divisor(dl.shape, dl.two_sided)
        }
    }
}

/// Reach radius in cells derived from `dl`'s luminous intensity and [`LIGHT_MIN_ILLUMINANCE_LUX`],
/// clamped to `[0.5, MAX_LIGHT_REACH_CELLS]`.
pub fn derived_light_reach(dl: &DynamicLightInput) -> f32 {
    const METRES_PER_CELL: f32 = 2.0;
    let cd = light_peak_candela(dl);
    if !cd.is_finite() || cd <= 0.0 {
        return 0.0;
    }
    ((cd / LIGHT_MIN_ILLUMINANCE_LUX).sqrt() / METRES_PER_CELL).clamp(0.5, MAX_LIGHT_REACH_CELLS)
}

/// Effective reach radius in cells used when unfolding and windowing `dl` (`0.0` = skip light).
pub fn effective_light_reach(dl: &DynamicLightInput) -> f32 {
    if !dl.intensity.is_finite() || dl.intensity <= 1.0e-4 || !dl.radius.is_finite() {
        return 0.0;
    }
    if dl.radius <= 0.0 {
        derived_light_reach(dl)
    } else if dl.radius <= 0.05 {
        0.0
    } else {
        dl.radius.min(MAX_LIGHT_REACH_CELLS)
    }
}

/// Normalised spot direction and cone cosine; a (near-)zero direction makes it a point light
/// (`spot_cos = 0`) instead of normalising a zero vector into NaN on the GPU.
fn spot_cone(dir: [f32; 3], cos: f32) -> ([f32; 3], f32) {
    if !dir.iter().all(|v| v.is_finite()) || !cos.is_finite() {
        return ([0.0; 3], 0.0);
    }
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if !len.is_finite() || len <= 1.0e-6 {
        return ([0.0; 3], 0.0);
    }
    ([dir[0] / len, dir[1] / len, dir[2] / len], cos)
}

fn dot3_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm3_opt(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v.iter().all(|c| c.is_finite()) {
        return None;
    }
    let len = dot3_f32(v, v).sqrt();
    if !len.is_finite() || len <= 1.0e-6 { None } else { Some([v[0] / len, v[1] / len, v[2] / len]) }
}

/// Resolve unit emitter normal, spot cosine, orthonormal tangent axes `(u, v)`, and half-extents.
fn light_geometry(dl: &DynamicLightInput) -> ([f32; 3], f32, [f32; 3], [f32; 3], f32, f32) {
    let pos_fin = |x: f32| if x.is_finite() && x > 0.0 { x } else { 0.0 };
    match dl.shape {
        LightShape::Point => {
            let (sd, sc) = spot_cone(dl.spot_dir, dl.spot_cos);
            (sd, sc, [0.0; 3], [0.0; 3], 0.0, 0.0)
        }
        LightShape::Sphere => {
            let (sd, sc) = spot_cone(dl.spot_dir, dl.spot_cos);
            (sd, sc, [0.0; 3], [0.0; 3], pos_fin(dl.half_size[0]), 0.0)
        }
        LightShape::Rect | LightShape::Disc => {
            let n = norm3_opt(dl.spot_dir).unwrap_or([0.0, 0.0, -1.0]);
            let sc = if dl.spot_cos.is_finite() && dl.spot_cos > 0.01 { dl.spot_cos } else { 0.0 };
            let u = norm3_opt(dl.axis_u)
                .and_then(|raw| {
                    let d = dot3_f32(raw, n);
                    norm3_opt([raw[0] - n[0] * d, raw[1] - n[1] * d, raw[2] - n[2] * d])
                })
                .unwrap_or_else(|| {
                    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    norm3_opt(cross3_f32(up, n)).unwrap_or([1.0, 0.0, 0.0])
                });
            let v = norm3_opt(dl.axis_v)
                .and_then(|raw| {
                    let dn = dot3_f32(raw, n);
                    let du = dot3_f32(raw, u);
                    norm3_opt([
                        raw[0] - n[0] * dn - u[0] * du,
                        raw[1] - n[1] * dn - u[1] * du,
                        raw[2] - n[2] * dn - u[2] * du,
                    ])
                })
                .unwrap_or_else(|| cross3_f32(n, u));
            let hw = pos_fin(dl.half_size[0]);
            let hh = if dl.shape == LightShape::Disc { hw } else { pos_fin(dl.half_size[1]) };
            (n, sc, u, v, hw, hh)
        }
    }
}

fn light_flags(dl: &DynamicLightInput) -> u32 {
    let mut flags = (dl.shape as u32) & LIGHT_FLAG_SHAPE_MASK;
    if dl.two_sided {
        flags |= LIGHT_FLAG_TWO_SIDED;
    }
    if dl.casts_shadow {
        flags |= LIGHT_FLAG_CASTS_SHADOW;
    }
    if dl.sampled_emitter {
        flags |= LIGHT_FLAG_SAMPLED_EMITTER;
    }
    if dl.units != LightUnits::Stylised {
        flags |= LIGHT_FLAG_PHYSICAL_CD;
    }
    flags |= (u32::from(dl.profile_id) & LIGHT_FLAG_PROFILE_MASK) << LIGHT_FLAG_PROFILE_SHIFT;
    flags
}

fn light_color_intensity(dl: &DynamicLightInput) -> [f32; 4] {
    match dl.units {
        LightUnits::Stylised => [dl.color[0], dl.color[1], dl.color[2], dl.intensity],
        LightUnits::Candela => [
            dl.color[0].max(0.0),
            dl.color[1].max(0.0),
            dl.color[2].max(0.0),
            dl.intensity.max(0.0),
        ],
        LightUnits::Lumens => {
            let cd = dl.intensity.max(0.0) / light_flux_divisor(dl.shape, dl.two_sided);
            [dl.color[0].max(0.0), dl.color[1].max(0.0), dl.color[2].max(0.0), cd]
        }
    }
}

fn pack_dynamic_lights_in_order(
    world: Option<&World>,
    lights: &[DynamicLightInput],
    order: &[usize],
    out: &mut Vec<GpuDynamicLight>,
) -> usize {
    out.clear();
    let mut dropped = 0;
    let mut images: Vec<GpuDynamicLight> = Vec::with_capacity(64);
    for &src_idx in order {
        let dl = &lights[src_idx];
        if !dl.pos.iter().all(|v| v.is_finite()) || !dl.color.iter().all(|v| v.is_finite()) {
            continue;
        }
        let reach = effective_light_reach(dl);
        if reach <= 0.0 {
            continue;
        }
        let (spot_dir, spot_cos, axis_u, axis_v, hw, hh) = light_geometry(dl);
        let flags = light_flags(dl);
        let color_intensity = light_color_intensity(dl);
        images.clear();
        if let Some(w) = world
            && (dl.cell as usize) < w.len()
        {
            let depth = ((reach * std::f32::consts::SQRT_2).ceil() as u32).clamp(1, 48);
            let unfolded =
                manifold_core::topo::unfold(w, dl.cell, depth, MAX_GPU_DYN_LIGHTS, manifold_core::topo::pass_sight);
            for u in unfolded {
                let inv = u.to_root.inverse();
                let lp = inv.point3(dl.pos);
                // Skip cells the light cannot reach: the shader ignores points past the reach radius.
                let nearest = [lp[0].clamp(0.0, 1.0), lp[1].clamp(0.0, 1.0)];
                let gap = ((lp[0] - nearest[0]).powi(2) + (lp[1] - nearest[1]).powi(2)).sqrt();
                if gap >= reach {
                    continue;
                }
                let ld = inv.dir3(spot_dir);
                let lu = inv.dir3(axis_u);
                let lv = inv.dir3(axis_v);
                images.push(GpuDynamicLight {
                    pos_radius: [lp[0], lp[1], lp[2], reach],
                    color_intensity,
                    spot_dir_cos: [ld[0], ld[1], ld[2], spot_cos],
                    cell_flags: [u.cell, flags, src_idx as u32, 0],
                    axis_u_half: [lu[0], lu[1], lu[2], hw],
                    axis_v_half: [lv[0], lv[1], lv[2], hh],
                });
            }
        } else {
            images.push(GpuDynamicLight {
                pos_radius: [dl.pos[0], dl.pos[1], dl.pos[2], reach],
                color_intensity,
                spot_dir_cos: [spot_dir[0], spot_dir[1], spot_dir[2], spot_cos],
                cell_flags: [dl.cell, flags, src_idx as u32, 0],
                axis_u_half: [axis_u[0], axis_u[1], axis_u[2], hw],
                axis_v_half: [axis_v[0], axis_v[1], axis_v[2], hh],
            });
        }
        if out.len() + images.len() > MAX_GPU_DYN_LIGHTS {
            dropped += 1;
            continue;
        }
        out.extend_from_slice(&images);
    }
    // Stable sort by ascending cell_id so `dyn_light_lower_bound` finds each cell's contiguous run
    // while preserving input order within every cell.
    out.sort_by_key(|g| g.cell_flags[0]);
    dropped
}

/// The [`LightUnits::Stylised`] light that stands for `dl` in a stylised frame.
///
/// The stylised lighting pass reads every dynamic light's colour as sRGB-like (raised to 2.2)
/// and its intensity in stylised units, whatever its units flag says, so a candela or lumen
/// light is converted before packing: axial candela divided by [`DYN_CD_PER_UNIT`], the linear
/// colour raised to 1/2.2, and a derived reach (`radius <= 0`) fixed at the physical light's own
/// reach. A light that is already stylised is returned unchanged. Shape, size and the shadow
/// switch are kept, although stylised shading lights from the centre and casts no shadows.
/// A positive [`DynamicLightInput::stylised_intensity`] is used as the strength instead.
pub fn stylised_dynamic_light(dl: &DynamicLightInput) -> DynamicLightInput {
    if dl.units == LightUnits::Stylised {
        return *dl;
    }
    let cd = match dl.units {
        LightUnits::Lumens => dl.intensity.max(0.0) / light_flux_divisor(dl.shape, dl.two_sided),
        _ => dl.intensity.max(0.0),
    };
    let to_srgb_like = |c: f32| if c.is_finite() { c.max(0.0).powf(1.0 / 2.2) } else { c };
    DynamicLightInput {
        color: dl.color.map(to_srgb_like),
        intensity: if dl.stylised_intensity.is_finite() && dl.stylised_intensity > 0.0 {
            dl.stylised_intensity
        } else {
            cd / DYN_CD_PER_UNIT
        },
        radius: if dl.radius.is_finite() && dl.radius <= 0.0 { derived_light_reach(dl) } else { dl.radius },
        units: LightUnits::Stylised,
        ..*dl
    }
}

/// Convert a fitted [`manifold_assets::EmissiveMeshLight`] into a physical [`DynamicLightInput`]
/// marked `sampled_emitter: true`, `casts_shadow: true`, `units: LightUnits::Lumens`, and
/// `radius: 0.0` (intensity-derived reach).
pub fn dynamic_light_from_emissive(e: &manifold_assets::EmissiveMeshLight) -> DynamicLightInput {
    let shape = match e.shape {
        manifold_assets::EmissiveLightShape::Sphere => LightShape::Sphere,
        manifold_assets::EmissiveLightShape::Rect => LightShape::Rect,
        manifold_assets::EmissiveLightShape::Disc => LightShape::Disc,
    };
    DynamicLightInput {
        cell: e.cell,
        pos: e.pos,
        color: e.color,
        intensity: e.lumens,
        radius: 0.0,
        spot_dir: e.normal,
        spot_cos: 0.0,
        shape,
        units: LightUnits::Lumens,
        half_size: e.half_size,
        axis_u: e.axis_u,
        axis_v: e.axis_v,
        two_sided: e.two_sided,
        casts_shadow: true,
        sampled_emitter: true,
        profile_id: 0,
        stylised_intensity: 0.0,
    }
}

/// CPU snapshot of one packed 96-byte `GpuDynamicLight` entry (test support).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PackedDynamicLight {
    pub pos_radius: [f32; 4],
    pub color_intensity: [f32; 4],
    pub spot_dir_cos: [f32; 4],
    pub cell_flags: [u32; 4],
    pub axis_u_half: [f32; 4],
    pub axis_v_half: [f32; 4],
}

/// Inspect packed dynamic-light cell ids and transformed geometry (test support).
#[doc(hidden)]
pub fn pack_dynamic_lights_summary(
    world: Option<&World>,
    view_cell: Option<u32>,
    lights: &[DynamicLightInput],
) -> (Vec<PackedDynamicLight>, usize) {
    let mut out = Vec::new();
    let dropped = pack_dynamic_lights(world, view_cell, lights, &mut out);
    let rows = out
        .into_iter()
        .map(|g| PackedDynamicLight {
            pos_radius: g.pos_radius,
            color_intensity: g.color_intensity,
            spot_dir_cos: g.spot_dir_cos,
            cell_flags: g.cell_flags,
            axis_u_half: g.axis_u_half,
            axis_v_half: g.axis_v_half,
        })
        .collect();
    (rows, dropped)
}

/// Copy `instances` into `out` in ascending cell order (stable, so same-cell order is kept),
/// with each cell's view-model instances ([`INST_FLAG_VIEWMODEL`]) at the head of its run: the
/// G-buffer's view-model test scans only that head. Records each sorted element's original index
/// into `order`. Returns whether any view model is present.
fn sort_instances_by_cell_with_order(
    instances: &[GpuMeshInst],
    out: &mut Vec<GpuMeshInst>,
    order: &mut Vec<usize>,
) -> bool {
    order.clear();
    order.extend(0..instances.len());
    order.sort_by_key(|&idx| {
        let i = &instances[idx];
        (i.cell, i.meta[2] & INST_FLAG_VIEWMODEL == 0)
    });
    out.clear();
    out.reserve(instances.len());
    let mut has_vm = false;
    for &idx in order.iter() {
        let inst = instances[idx];
        if inst.meta[2] & INST_FLAG_VIEWMODEL != 0 {
            has_vm = true;
        }
        out.push(inst);
    }
    has_vm
}

#[cfg(test)]
fn sort_instances_by_cell(instances: &[GpuMeshInst], out: &mut Vec<GpuMeshInst>) -> bool {
    let mut order = Vec::new();
    sort_instances_by_cell_with_order(instances, out, &mut order)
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

/// How many of `requested` custom PBR layers fit within `max_layers` available in `class`,
/// keeping whole albedo/normal/ORM triples and warning when some are dropped.
fn custom_pbr_layers_that_fit_limit(requested: usize, max_layers: u32, class: manifold_assets::MeshTexClass) -> usize {
    let keep = clamp_custom_pbr_layer_count(requested, max_layers);
    if keep < requested {
        eprintln!(
            "manifold-render: warning: {requested} {}px custom PBR layers ({} materials) exceed the available \
             {max_layers} texture-array layers; materials whose maps do not fit use their procedural look",
            class.side(),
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
/// (`u32::MAX`) whose three layers are not all within its pool class's kept layer count.
fn custom_pbr_slots_within_classes(slots: &[u32], kept_std: usize, kept_large: usize, kept_huge: usize) -> [u32; 256] {
    let mut out = [u32::MAX; 256];
    for (o, &s) in out.iter_mut().zip(slots) {
        let Some(cls) = manifold_assets::mesh_tex_class(s) else {
            continue;
        };
        let idx = manifold_assets::mesh_tex_index(s) as usize;
        let kept = match cls {
            manifold_assets::MeshTexClass::Standard => kept_std,
            manifold_assets::MeshTexClass::Large => kept_large,
            manifold_assets::MeshTexClass::Huge => kept_huge,
        };
        if idx.saturating_add(3) <= kept {
            *o = s;
        }
    }
    out
}

/// Standard-class shorthand used by unit tests.
#[cfg(test)]
fn custom_pbr_slots_within(slots: &[u32], kept_layers: usize) -> [u32; 256] {
    custom_pbr_slots_within_classes(slots, kept_layers, 0, 0)
}

/// Which of the first `layer_count` override layers in `class` hold colour (`true`: an enabled
/// slot's base layer, its albedo) rather than data (normal, ORM, and unnamed layers).
fn custom_pbr_colour_layers_for_class(
    slots: &[u32],
    class: manifold_assets::MeshTexClass,
    layer_count: usize,
) -> Vec<bool> {
    let mut colour = vec![false; layer_count];
    for &s in slots {
        if manifold_assets::mesh_tex_class(s) == Some(class) {
            let idx = manifold_assets::mesh_tex_index(s) as usize;
            if let Some(c) = colour.get_mut(idx) {
                *c = true;
            }
        }
    }
    colour
}

/// Standard-class shorthand used by unit tests.
#[cfg(test)]
fn custom_pbr_colour_layers(slots: &[u32], layer_count: usize) -> Vec<bool> {
    custom_pbr_colour_layers_for_class(slots, manifold_assets::MeshTexClass::Standard, layer_count)
}

/// Each enabled slot's override scale, checked with
/// [`manifold_assets::starter::checked_slot_scale`]: a value outside the slot's range (`[0.001, 1]`
/// for local slots, `[0.001, 64]` for `world_uv` slots) or not finite becomes 1.0, and the slots
/// that had one are named in one warning. Disabled slots, and slots past the end of `scale`, get
/// 1.0.
fn checked_custom_pbr_scales(
    slots: &[u32; 256],
    scale: &[f32],
    layouts: Option<&[manifold_assets::SurfaceLayout; 256]>,
) -> [f32; 256] {
    let mut out = [1.0f32; 256];
    let mut bad = Vec::new();
    for (k, &s) in slots.iter().enumerate() {
        if s == u32::MAX {
            continue;
        }
        let world_uv = layouts.is_some_and(|l| l[k].world_uv);
        match manifold_assets::starter::checked_slot_scale(scale.get(k).copied().unwrap_or(1.0), world_uv) {
            Ok(v) => out[k] = v,
            Err(e) => bad.push(format!("slot {k}: {e}")),
        }
    }
    if !bad.is_empty() {
        eprintln!("manifold-render: warning: invalid material override scale; using 1.0 for {}", bad.join(", "));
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

fn kinds_slice(kinds: &[manifold_assets::MeshLayerKind], from: usize, to: usize) -> &[manifold_assets::MeshLayerKind] {
    let s = from.min(kinds.len());
    let e = to.min(kinds.len());
    &kinds[s..e]
}

/// Write mesh texture `layers` (each `size`² RGBA8) with their full mip chain into `tex`
/// (created with every mip level of `size`) starting at array layer `first`. Each layer's mips
/// follow `kinds[i]` (missing = [`manifold_assets::MeshLayerKind::Colour`]): colour layers run
/// `layer_mip_chain`, normal layers average and renormalise vectors storing Toksvig length in
/// alpha, and data layers average bytes unweighted. A layer whose byte size is not `size`² RGBA8
/// is written white instead of failing validation.
fn write_mipped_layers<L: AsRef<[u8]>>(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layers: &[L],
    kinds: &[manifold_assets::MeshLayerKind],
    first: u32,
    size: u32,
    physical: bool,
) {
    let layer_bytes = (size * size * 4) as usize;
    let white = vec![255u8; layer_bytes];
    for (i, layer) in layers.iter().enumerate() {
        let z = first + i as u32;
        let layer = layer.as_ref();
        let (data, kind): (&[u8], manifold_assets::MeshLayerKind) = if layer.len() == layer_bytes {
            (layer, kinds.get(i).copied().unwrap_or(manifold_assets::MeshLayerKind::Colour))
        } else {
            eprintln!(
                "manifold-render: warning: mesh texture layer {z} has {} bytes, expected {layer_bytes} ({size}x{size}); using white",
                layer.len()
            );
            (&white, manifold_assets::MeshLayerKind::Colour)
        };
        for (level_idx, level_bytes) in
            manifold_assets::mesh_texture::layer_levels(data, size, kind, physical).iter().enumerate()
        {
            write_layer_level(queue, tex, z, level_idx as u32, (size >> level_idx).max(1), level_bytes);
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
fn write_custom_pbr_layers<L: AsRef<[u8]>>(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    layers: &[L],
    kinds: &[bool],
    first: u32,
    size: u32,
) {
    let layer_bytes = (size * size * 4) as usize;
    let white = vec![255u8; layer_bytes];
    for (i, layer) in layers.iter().enumerate() {
        let z = first + i as u32;
        let bytes = layer.as_ref();
        let data: &[u8] = if bytes.len() == layer_bytes {
            bytes
        } else {
            eprintln!(
                "manifold-render: warning: custom PBR texture layer {z} has {} bytes, expected {layer_bytes} ({size}x{size}); using white",
                bytes.len()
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

/// One cell-override layer (`class.side()`²) as stored at side `stored_size`: reduced by kind on
/// baseline devices (`stored_size < class.side()`), borrowed verbatim otherwise.
fn stored_override_layer_one<'a>(
    bytes: &'a [u8],
    class: manifold_assets::MeshTexClass,
    is_colour: bool,
    is_normal: bool,
    stored_size: u32,
) -> std::borrow::Cow<'a, [u8]> {
    let src_side = class.side();
    let expected = (src_side as usize) * (src_side as usize) * 4;
    if stored_size >= src_side || bytes.len() != expected {
        return std::borrow::Cow::Borrowed(bytes);
    }
    let kind = if is_colour {
        manifold_assets::MeshLayerKind::Colour
    } else if is_normal {
        manifold_assets::MeshLayerKind::Normal
    } else {
        manifold_assets::MeshLayerKind::Data
    };
    std::borrow::Cow::Owned(manifold_assets::mesh_texture::resample_layer_of_kind(
        src_side,
        src_side,
        bytes,
        stored_size,
        kind,
    ))
}

fn stored_override_layers<'a, L: AsRef<[u8]>>(
    layers: &'a [L],
    class: manifold_assets::MeshTexClass,
    kinds: &[bool],
    stored_size: u32,
) -> Vec<std::borrow::Cow<'a, [u8]>> {
    layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let is_colour = kinds.get(i).copied().unwrap_or(false);
            let is_normal = i > 0 && kinds.get(i - 1).copied().unwrap_or(false);
            stored_override_layer_one(l.as_ref(), class, is_colour, is_normal, stored_size)
        })
        .collect()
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

/// Side at which 2048-class mesh texture layers are stored on a device with `limits`:
/// [`manifold_assets::HUGE_MESH_TEX_SIZE`] (2048), or `MESH_TEX_SIZE` (256) on a device that
/// offers only the baseline texture-array layers ([`manifold_assets::BASELINE_TEXTURE_LAYERS`]) or
/// cannot hold 2048-texel textures (mirroring [`large_mesh_texture_size_for`]).
pub fn huge_mesh_texture_size_for(limits: &wgpu::Limits) -> u32 {
    let huge = manifold_assets::HUGE_MESH_TEX_SIZE;
    if limits.max_texture_dimension_2d < huge
        || limits.max_texture_array_layers as usize <= manifold_assets::BASELINE_TEXTURE_LAYERS
    {
        MESH_TEX_SIZE
    } else {
        huge
    }
}

fn join_warnings(a: Option<String>, b: Option<String>) -> Option<String> {
    match (a, b) {
        (Some(x), Some(y)) => Some(format!("{x}; {y}")),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// `layers` (`2048x2048`) as stored at side `size`: below 2048 each layer is reduced according to
/// its [`manifold_assets::MeshLayerKind`] (`reduce_layer_of_kind`).
fn stored_huge_layers<'a, L: AsRef<[u8]>>(
    layers: &'a [L],
    kinds: &[manifold_assets::MeshLayerKind],
    size: u32,
) -> Vec<std::borrow::Cow<'a, [u8]>> {
    let huge = manifold_assets::HUGE_MESH_TEX_SIZE;
    if size >= huge {
        return layers.iter().map(|l| std::borrow::Cow::Borrowed(l.as_ref())).collect();
    }
    layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let bytes = l.as_ref();
            if bytes.len() == manifold_assets::HUGE_MESH_TEX_BYTES {
                let kind = kinds.get(i).copied().unwrap_or(manifold_assets::MeshLayerKind::Colour);
                std::borrow::Cow::Owned(manifold_assets::reduce_layer_of_kind(bytes, huge, size, kind))
            } else {
                std::borrow::Cow::Borrowed(bytes)
            }
        })
        .collect()
}

/// `layers` (`1024x1024`) as stored at side `size`: below 1024 each layer is reduced according to
/// its [`manifold_assets::MeshLayerKind`] (`reduce_large_layer_of_kind`).
fn stored_large_layers<'a, L: AsRef<[u8]>>(
    layers: &'a [L],
    kinds: &[manifold_assets::MeshLayerKind],
    size: u32,
) -> Vec<std::borrow::Cow<'a, [u8]>> {
    let large = manifold_assets::LARGE_MESH_TEX_SIZE;
    if size >= large {
        return layers.iter().map(|l| std::borrow::Cow::Borrowed(l.as_ref())).collect();
    }
    layers
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let bytes = l.as_ref();
            if bytes.len() == manifold_assets::LARGE_MESH_TEX_BYTES {
                let kind = kinds.get(i).copied().unwrap_or(manifold_assets::MeshLayerKind::Colour);
                std::borrow::Cow::Owned(manifold_assets::mesh_texture::reduce_large_layer_of_kind(bytes, size, kind))
            } else {
                std::borrow::Cow::Borrowed(bytes) // wrong size: written white by `write_mipped_layers`, with a warning
            }
        })
        .collect()
}

/// The placeholder large array: one white 1x1 layer (no large layers uploaded).
fn empty_large_tex_array(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let (tex, view) = create_sized_layer_array(device, "manifold-mesh-tex-large-array", 1, 1, 1);
    write_mipped_layers(queue, &tex, &[vec![255u8; 4]], &[], 0, 1, false);
    view
}

/// The placeholder huge array: one white 1x1 layer (no 2048-class layers uploaded).
fn empty_huge_tex_array(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let (tex, view) = create_sized_layer_array(device, "manifold-mesh-tex-huge-array", 1, 1, 1);
    write_mipped_layers(queue, &tex, &[vec![255u8; 4]], &[], 0, 1, false);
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

/// Record GPU copies of `count` layers and every mip level from `src[src_first..]` to
/// `dst[dst_first..]` (same side `size`).
fn copy_texture_layer_range(
    enc: &mut wgpu::CommandEncoder,
    src: &wgpu::Texture,
    src_first: u32,
    dst: &wgpu::Texture,
    dst_first: u32,
    count: u32,
    size: u32,
) {
    if count == 0 {
        return;
    }
    let mips = manifold_assets::mip_level_count(size).min(src.mip_level_count()).min(dst.mip_level_count());
    for level in 0..mips {
        let side = (size >> level).max(1);
        enc.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: src,
                mip_level: level,
                origin: wgpu::Origin3d { x: 0, y: 0, z: src_first },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: dst,
                mip_level: level,
                origin: wgpu::Origin3d { x: 0, y: 0, z: dst_first },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: count },
        );
    }
}

/// Submit `enc`, which holds mesh texture array layer copies ([`copy_texture_layer_range`]), and
/// block until the GPU has finished it.
///
/// A large texture-to-texture copy that is still running when the next submission starts work
/// on a render-attachment texture (the next frame's targets, or a headless readback) can fault
/// the GPU and lose the device: on an RTX 5060 Ti under Vulkan, three 2048x2048 layers copied
/// this way and followed at once by a frame lost the device in about one run in three, with no
/// validation error (only a later submit reports it), while the same copy finished before the
/// frame never did, nor did an upload of the same bytes with `write_texture`. Array growth and
/// relocation happen on uploads, not every frame, so the wait costs little.
fn submit_layer_copies(device: &wgpu::Device, queue: &wgpu::Queue, enc: wgpu::CommandEncoder) {
    let index = queue.submit([enc.finish()]);
    if let Err(e) = device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }) {
        eprintln!("manifold-render: warning: waiting for a mesh texture array copy failed: {e}");
    }
}

/// A new mipmapped `size`² mesh texture array for `capacity` layers holding the first `count`
/// layers of `old` (same size, every mip level), copied on the GPU (waited for, see
/// [`submit_layer_copies`]).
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
    copy_texture_layer_range(&mut enc, old, 0, &tex, 0, count, size);
    submit_layer_copies(device, queue, enc);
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
            ..DynamicLightInput::default()
        }
    }

    #[test]
    fn dynamic_lights_are_packed_whole_or_not_at_all() {
        let (world, room) = grid_world(8, 8);
        // Each light with radius 2.5 produces ~21..29 cell images; 240 lights exceed 4096.
        let lights: Vec<DynamicLightInput> = (0..240u32).map(|k| light_at(room.at(k % 8, (k / 8) % 8), 2.5)).collect();
        let mut out = Vec::new();
        let dropped = pack_dynamic_lights(Some(&world), None, &lights, &mut out);
        assert!(out.len() <= MAX_GPU_DYN_LIGHTS);
        assert!(dropped > 0, "240 large lights should overflow the {MAX_GPU_DYN_LIGHTS}-entry table");
        assert!(out.windows(2).all(|w| w[0].cell_flags[0] <= w[1].cell_flags[0]), "output must be sorted by cell");

        // Replay first-fit with each light's own image count: the packed table (sorted by cell)
        // must equal the concatenation of the lights that fit.
        let mut expect = Vec::new();
        let mut expect_dropped = 0;
        let mut single = Vec::new();
        for (idx, l) in lights.iter().enumerate() {
            pack_dynamic_lights(Some(&world), None, std::slice::from_ref(l), &mut single);
            assert!(!single.is_empty());
            // Every image's cell is reachable within the radius (the centre cell is always included).
            assert!(single.iter().any(|g| g.cell_flags[0] == l.cell));
            for g in &mut single {
                g.cell_flags[2] = idx as u32;
            }
            if expect.len() + single.len() > MAX_GPU_DYN_LIGHTS {
                expect_dropped += 1;
            } else {
                expect.extend_from_slice(&single);
            }
        }
        expect.sort_by_key(|g| g.cell_flags[0]);
        assert_eq!(dropped, expect_dropped);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&out), bytemuck::cast_slice::<_, u8>(&expect));
    }

    #[test]
    fn dynamic_lights_nearest_the_view_are_kept_first() {
        let (world, room) = grid_world(40, 1);
        // 30 lights per cell (1200 lights x ~5 cell images = ~6000 > 4096), listed far-to-near.
        // `intensity` tags each light with its cell's x so the kept set can be read back.
        let lights: Vec<DynamicLightInput> = (0..1200u32)
            .rev()
            .map(|k| DynamicLightInput { intensity: 1.0 + (k / 30) as f32, ..light_at(room.at(k / 30, 0), 2.4) })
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

        let mut expected_src = String::from("const PHYSICAL: bool = false;\nconst WALK_COST: bool = false;");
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
        for physical in [false, true] {
            let mut src = format!("const PHYSICAL: bool = {physical};\n");
            src.push_str(&manifold_core::wgsl::prelude());
            let mut parts: Vec<&str> = vec![include_str!("march.wgsl"), include_str!("shade_common.wgsl")];
            if physical {
                parts.push(include_str!("env.wgsl"));
            }
            parts.push(include_str!("light_decl.wgsl"));
            if physical {
                parts.push(include_str!("light_phys.wgsl"));
            }
            parts.extend([
                include_str!("light_surface.wgsl"),
                include_str!("light_mesh.wgsl"),
                if physical { include_str!("light_mesh_phys.wgsl") } else { include_str!("light_mesh_styl.wgsl") },
                include_str!("light_brdf.wgsl"),
                include_str!("light_sky.wgsl"),
            ]);
            for part in parts {
                src.push('\n');
                src.push_str(part);
            }
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
                panic!("WGSL parse error in materials-free light subset (physical={physical}):\n{e}")
            });
            let mut validator =
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
            validator.validate(&module).unwrap_or_else(|e| {
                panic!("Naga validation error in materials-free light subset (physical={physical}):\n{e:?}")
            });
        }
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
        assert_eq!(std::mem::size_of::<CustomPbrUniform>(), 17_408);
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
    fn custom_pbr_tables_are_zero_at_stage_zero() {
        let reg = AssetRegistry::empty();
        let mut u = CustomPbrUniform::new(&[], &[], &[]);
        u.fill_tables(&reg);
        assert_eq!(u.params2, [[0.0; 4]; 256]);
        assert_eq!(u.mean, probes::material_means(&reg));
        assert_eq!(u.mean[255], [0.0; 4]);
        assert!(u.mean[0][0] > 0.0);
        for p in &u.params {
            assert_eq!(p[1], 0.0);
            assert_eq!(p[2], 0.0);
        }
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
        let checked = checked_custom_pbr_scales(&slots, &scale, None);
        assert_eq!((checked[0], checked[7], checked[9], checked[1]), (1.0, 0.5, 1.0, 1.0));
        let mut layouts = [manifold_assets::SurfaceLayout::default(); 256];
        layouts[0].world_uv = true;
        scale[0] = 4.0;
        let checked_w = checked_custom_pbr_scales(&slots, &scale, Some(&layouts));
        assert_eq!((checked_w[0], checked_w[7], checked_w[9], checked_w[1]), (4.0, 0.5, 1.0, 1.0));
    }

    #[test]
    fn all_render_shaders_validate_with_naga() {
        let mut cases = Vec::new();
        for m in [ShadingModel::Stylised, ShadingModel::Physical] {
            let tag = m.name();
            cases.push((format!("gbuffer:{tag}"), gbuffer_shader_source_for(m)));
            cases.push((format!("gbuffer:{tag}:walk_cost"), gbuffer_shader_source_with(m, true)));
            cases.push((format!("light:{tag}"), light_shader_source_for(m)));
            cases.push((format!("light:{tag}:walk_cost"), light_shader_source_with(m, true)));
            cases.push((format!("resolve:{tag}"), resolve_shader_source_for(m)));
        }
        cases.push(("probe".to_string(), probe_shader_source()));
        cases.push(("denoise".to_string(), denoise_shader_source()));
        cases.push(("post".to_string(), post_shader_source()));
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

    #[test]
    fn stage_zero_hooks_are_stubs() {
        let reg = AssetRegistry::empty();
        let means = probes::material_means(&reg);
        assert_eq!(means[255], [0.0; 4]);
        assert!(means[0][0] > 0.0);
        assert_eq!(surface_params::params_yz(&reg), [[0.0; 2]; 256]);
        assert_eq!(surface_params::params2(&reg), [[0.0; 4]; 256]);

        let mut insts = [inst(1, 10), inst(2, 20), inst(3, 30)];
        let before = bytemuck::cast_slice::<_, u8>(&insts).to_vec();
        let empty_frame = MeshGpuFrame::default();
        let ctx = instances::InstanceCtx {
            camera: Camera::default(),
            config: RenderConfig::default(),
            shading: ShadingModel::Stylised,
            render_size: (256, 144),
            output_size: (256, 144),
            world: None,
            frame: &empty_frame,
            large_tex_size: MESH_TEX_SIZE,
            reset: true,
        };
        instances::InstancePrep::default().prepare(&mut insts, &ctx);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&insts), before.as_slice());
    }

    #[test]
    fn memory_entries_name_every_dummy() {
        let Some(ctx) = crate::test_support::gpu_context_or_skip("memory_entries_name_every_dummy") else {
            return;
        };
        let r = crate::test_support::renderer_for(&ctx, RenderConfig::default());
        let expected = [
            ("env", r.env.memory_entries(), Some(512)),
            ("blue_noise", r.blue_noise.memory_entries(), Some(32_768)),
            ("mesh_materials", r.mesh_materials.memory_entries(), Some(65_536)),
            ("environment", r.environment.memory_entries(), Some(8)),
            ("probes", r.probes.memory_entries(), Some(8)),
            ("fog_shafts", r.fog_shafts.memory_entries(), Some(1)),
            ("light_profiles", r.light_profiles.memory_entries(), Some(LIGHT_PROFILES_BYTES)),
            ("cell_runs", r.cell_runs.memory_entries(), Some(16)),
            ("denoise", r.denoise.memory_entries(), None),
            ("bloom", r.bloom.memory_entries(), None),
        ];
        for (mod_name, entries, want_bytes) in expected {
            match want_bytes {
                Some(bytes) => {
                    assert_eq!(entries.len(), 1, "{mod_name}: expected 1 entry, got {entries:?}");
                    assert!(!entries[0].0.is_empty(), "{mod_name}: empty label");
                    assert_eq!(entries[0].1, bytes, "{mod_name}: unexpected byte size");
                }
                None => assert!(entries.is_empty(), "{mod_name}: expected empty entries, got {entries:?}"),
            }
        }
        assert_eq!(
            r.exposure.memory_entries(),
            vec![
                ("manifold-exposure-meter", 2_048),
                ("manifold-exposure-adapt", 32),
                ("manifold-exposure-uniforms", 48),
            ]
        );
    }
}
