//! Deterministic CPU path-traced reference renderer and GPU comparison harness for physical-unit
//! verification.
//!
//! Traces rectangular crops of any cell-and-portal world with optional mesh instances to linear
//! radiance in cd/m^2 (scene unit 1 = 1 cd/m^2) using one `manifold_core::Rng` stream per pixel,
//! independent of thread count and without a GPU.

pub mod brdf;
mod camera;
pub mod capture;
mod glass;
pub mod gpu;
mod integrator;
mod lights;
pub mod metrics;
pub mod pfm;
mod render;
mod sampling;
mod scene;
mod textures;
mod trace;
pub mod translate;

pub use camera::{PixelFilter, RefCamera, RefCrop};
pub use capture::{
    CAPTURE_EQUIRECT, CAPTURE_FACE_SIZE, capture_camera, capture_sky_and_sun_gpu, capture_sky_from_renderer,
    capture_sky_gpu, equirect_from_faces, mask_sun,
};
pub use gpu::{GpuCompareConfig, GpuLinear, pre_exposure, render_gpu_linear, render_gpu_linear_with};
pub use integrator::{override_macro_tint, override_slot_tiles};
pub use metrics::{
    CompareInput, CompareReport, RegionReport, box3, build_valid_mask, compare, hf_energy, mare_box3, mare_rgb_box3,
    region_mean_luminance, ssim_tonemapped,
};
pub use pfm::{read_pfm, write_diff_png, write_pfm, write_pfm_grey, write_png_preview};
pub use render::{
    AOV_MISS, AOV_NONFINITE, AOV_SUN, AOV_UNSUPPORTED, AOV_VIEW_MODEL, LightSampling, RefAov, RefConfig, RefImage,
    RefStats, SolidGlassShadows, render_reference,
};
pub use scene::{
    BsdfModel, REF_ARRIVAL_TOLERANCE, REF_DEFAULT_LIGHT_REACH, REF_LIGHT_UNFOLD_MAX_CELLS, REF_LUMA,
    REF_MAX_GLASS_CROSSINGS, REF_MAX_LIGHT_IMAGES_PER_VERTEX, REF_MESH_EMISSIVE_NITS, REF_RAY_OFFSET, RefCellOverride,
    RefCellWorldUv, RefConstMaterial, RefEnvironment, RefEquirect, RefLight, RefMeshes, RefScene, RefSky, RefSun,
    RefTextures, luminance,
};
pub use translate::{
    ENGINE_DYN_CD_PER_UNIT, ENGINE_LEGACY_EMIT_SCALE, ENGINE_MESH_EMISSIVE_NITS, ENGINE_SPOT_BAND, ENGINE_STYL_TO_NITS,
    EngineUnits, GPU_PRIMARY_RANGE, RefPose, Translated, light_flicker_level, ref_lights_from_dynamic,
    ref_lights_from_emissive_meshes, ref_lights_from_luminaires, ref_overrides_from_registry, ref_scene_from_pose,
    ref_scene_from_pose_with_sun, ref_sun_from_settings, ref_sun_from_sky_frame, ref_textures_from_registry,
    ref_world_uv_from_registry,
};
