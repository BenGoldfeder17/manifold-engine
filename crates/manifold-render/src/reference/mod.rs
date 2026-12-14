//! Deterministic CPU path-traced reference renderer for physical-unit verification.
//!
//! Traces rectangular crops of any cell-and-portal world with optional mesh instances to linear
//! radiance in cd/m^2 (scene unit 1 = 1 cd/m^2) using one `manifold_core::Rng` stream per pixel,
//! independent of thread count and without a GPU.

pub mod brdf;
mod camera;
mod glass;
mod integrator;
mod lights;
mod render;
mod sampling;
mod scene;
mod textures;
mod trace;

pub use camera::{PixelFilter, RefCamera, RefCrop};
pub use render::{
    AOV_MISS, AOV_NONFINITE, AOV_SUN, AOV_UNSUPPORTED, AOV_VIEW_MODEL, LightSampling, RefAov, RefConfig, RefImage,
    RefStats, SolidGlassShadows, render_reference,
};
pub use scene::{
    BsdfModel, REF_ARRIVAL_TOLERANCE, REF_DEFAULT_LIGHT_REACH, REF_LIGHT_UNFOLD_MAX_CELLS, REF_LUMA,
    REF_MAX_GLASS_CROSSINGS, REF_MAX_LIGHT_IMAGES_PER_VERTEX, REF_MESH_EMISSIVE_NITS, REF_RAY_OFFSET, RefCellOverride,
    RefConstMaterial, RefEnvironment, RefEquirect, RefLight, RefMeshes, RefScene, RefSky, RefSun, RefTextures,
    luminance,
};
