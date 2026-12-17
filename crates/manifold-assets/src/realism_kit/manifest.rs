//! TOML manifest (`kit.toml`) for the generated realism kit.

use super::{KIT_FORMAT_VERSION, KitProfile};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Top-level `kit.toml` manifest written alongside the kit's generated files.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitManifest {
    pub kit_version: u32,
    pub seed: u64,
    pub profile: KitProfile,
    pub generator: String,
    #[serde(default)]
    pub meshes: Vec<KitMeshEntry>,
    #[serde(default)]
    pub surfaces: Vec<KitSurfaceEntry>,
    #[serde(default)]
    pub layouts: Vec<KitLayoutEntry>,
    #[serde(default)]
    pub references: Vec<KitFileEntry>,
}

impl KitManifest {
    pub fn to_toml_string(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("failed to serialise kit.toml: {e}"))
    }

    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        let m: Self = toml::from_str(s).map_err(|e| format!("failed to parse kit.toml: {e}"))?;
        if m.kit_version != KIT_FORMAT_VERSION {
            return Err(format!("unsupported kit_version {} (expected {KIT_FORMAT_VERSION})", m.kit_version));
        }
        Ok(m)
    }

    pub fn mesh(&self, name: &str) -> Option<&KitMeshEntry> {
        self.meshes.iter().find(|m| m.name == name)
    }

    pub fn surface(&self, name: &str) -> Option<&KitSurfaceEntry> {
        self.surfaces.iter().find(|s| s.name == name)
    }

    pub fn layout(&self, name: &str) -> Option<&KitLayoutEntry> {
        self.layouts.iter().find(|l| l.name == name)
    }
}

/// Manifest entry describing one generated `.glb` mesh asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitMeshEntry {
    pub name: String,
    pub group: String,
    pub file: String,
    pub triangles: u64,
    pub vertices: u64,
    pub primitives: u32,
    pub materials: u32,
    pub bounds_min_m: [f64; 3],
    pub bounds_max_m: [f64; 3],
    pub origin: String,
    pub import: KitImportHints,
    pub maps: Vec<String>,
    pub tangents: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub facts: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clips: Vec<String>,
    #[serde(default)]
    pub notes: String,
}

/// Recommended import settings for a kit mesh.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitImportHints {
    pub real_scale: bool,
    pub keep_origin: bool,
    /// Largest image side carried by the file (256 when it has no image).
    pub texture_size: u32,
}

/// Manifest entry describing one tileable PBR surface material set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitSurfaceEntry {
    pub name: String,
    pub group: String,
    pub base_material: String,
    pub size_px: u32,
    pub tile_m: f64,
    pub height_range_m: f64,
    pub albedo: String,
    pub normal: String,
    pub orm: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<String>,
    pub normal_convention: String,
    pub upright: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_of: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub facts: BTreeMap<String, f64>,
    #[serde(default)]
    pub notes: String,
}

impl KitSurfaceEntry {
    /// The entry's normal-map convention as the override enum (`"directx"` / `"dx"` in any case is
    /// DirectX, anything else OpenGL, which is what the kit writes).
    pub fn override_convention(&self) -> crate::NormalConvention {
        if self.normal_convention.eq_ignore_ascii_case("directx") || self.normal_convention.eq_ignore_ascii_case("dx") {
            crate::NormalConvention::DirectX
        } else {
            crate::NormalConvention::OpenGl
        }
    }

    /// A [`crate::MaterialOverride`] for this surface's decoded maps with the entry's own
    /// conventions (`normal_convention`, `upright`) and world-UV sampling at the entry's tile
    /// size (`facts["world_uv_scale_cells"]`, else `tile_m / 2`, clamped to the valid range), so a
    /// game does not have to copy them by hand.
    pub fn material_override(
        &self,
        albedo: crate::AtlasImage,
        normal: crate::AtlasImage,
        orm: crate::AtlasImage,
    ) -> crate::MaterialOverride {
        let cells = self.facts.get("world_uv_scale_cells").copied().unwrap_or(self.tile_m / 2.0) as f32;
        let cells = if cells.is_finite() { cells } else { 1.0 };
        crate::MaterialOverride::new(albedo)
            .with_normal(normal)
            .with_orm(orm)
            .with_conventions(self.override_convention(), self.upright)
            .with_world_uv(cells.clamp(crate::starter::MIN_OVERRIDE_SCALE, crate::starter::MAX_WORLD_UV_SCALE))
    }
}

/// Manifest entry describing one generated TOML placement layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitLayoutEntry {
    pub name: String,
    pub group: String,
    pub file: String,
    pub placements: u64,
    pub trees: u64,
    pub cover: u64,
    pub meshes: Vec<String>,
    pub unique_triangles: u64,
    pub instanced_triangles: u64,
    #[serde(default)]
    pub notes: String,
}

/// Manifest entry for a non-mesh file (such as a reference PNG image).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitFileEntry {
    pub name: String,
    pub file: String,
    #[serde(default)]
    pub notes: String,
}

/// Round a kit-frame coordinate to `1e-6` metres for deterministic TOML round-tripping.
pub(crate) fn round_1e6(v: f32) -> f64 {
    ((f64::from(v)) * 1_000_000.0).round() / 1_000_000.0
}
