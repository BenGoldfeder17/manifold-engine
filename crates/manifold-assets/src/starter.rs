//! Asset Registry & Unreal-Style 837-File Starter Content Pack Baker.
//!
//! Manages 3D `.glb` meshes (200 built-in models across 9 categories), PBR `.toml` materials
//! (128), tileable `256x256` `_albedo.png` / `_normal.png` / `_orm.png` texture maps (384) plus 3
//! atlases, 16-bit PCM `.wav` audio (49 SFX + 16 music tracks), sky & atmosphere `.toml` presets
//! (20), NPC templates (20) and playable `.toml` level blueprints (10).
//!
//! Calling [`bake_starter_content`] materializes the complete, self-contained 837-file `assets/`
//! directory on disk ready for LLMs or human developers to inspect, remix, and extend; assets
//! registered by the Asset Forge in an existing directory are kept.

use crate::atlas::{AtlasImage, decal_atlas, decor_atlas, sprite_atlas};
use crate::atlas::{
    CustomDecal, CustomSpriteKind, DecalAtlas, DecalLook, SpriteAtlas, decal_atlas_with, decal_tile_from_image,
    sprite_atlas_with, sprite_sheet_from_image,
};
use crate::bvh::{MeshGpuFrame, MeshTilt, place_bvh_instance_in_world_tilted, place_view_model_instance};
use crate::gltf_mesh::{
    ImportReport, MeshAsset, MeshImportOptions, MeshOrigin, MeshSizing, TextureSize, TextureSizeKey,
    load_gltf_bytes_split_with_report, load_gltf_path_split_with_report,
};
use crate::materials::{MaterialAssetDef, bake_pbr_texture_maps, builtin_material_defs};
use crate::mesh_catalog::builtin_mesh_catalog;
use crate::mesh_texture::{
    HUGE_MESH_TEX_BYTES, HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_BYTES, LARGE_MESH_TEX_SIZE, MeshTexClass, is_shared_layer,
    mesh_tex_class, mesh_tex_index, reduce_layer_of_kind, resample_layer_of_kind, shared_layer_index,
};
use crate::starter_ext::{
    NpcTemplateManifestEntry, builtin_npc_templates, extended_audio_specs, extended_environment_presets,
    starter_arctic_observatory_blueprint, starter_nexus_citadel_blueprint,
};
use crate::starter_mega::{
    default_physics_proving_playtest_toml, mega_audio_specs, mega_environment_presets, mega_npc_templates,
    starter_physics_proving_grounds_blueprint, starter_zen_garden_blueprint,
};
use manifold_core::blueprint::{
    BlueprintActorDef, BlueprintDoorDef, BlueprintLightDef, BlueprintNpcDef, BlueprintTriggerDef, CardinalSide,
    ConnectionBlueprint, ExitBlueprint, LevelBlueprint, RoomBlueprint, RoomDecalDef, RoomPoseBlueprint, RoomPropDef,
    ShowcaseBlueprint, WallSignBlueprint,
};
use manifold_core::consts::CEIL;
use manifold_core::consts::decal;
use manifold_core::view::PostProfile;
use manifold_core::view::sprite_kind;
use manifold_core::world::{
    ActorPhysicsDef, DialogueChoiceDef, DialogueNodeDef, EdgeKind, EventRuleDef, GeometryMode, NpcBehavior,
    NpcDisposition, NpcRole, Pose, RuleAction, RuleCondition, SkySettings, World,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One mesh in `assets/assets.toml`. A hand-written entry needs only `id` (and usually
/// `target_height`); an empty `category` or `description`, or a missing or non-positive
/// `target_height`, keeps the value the mesh would have without the entry.
///
/// Optional sizing / origin keys (all off by default, which is the historical import): `scale`
/// (authored units times this are cells; wins over the other two; ignored with a warning when it
/// is not a positive number), `real_scale = true` (authored
/// metres become cells, one cell being `CELL_METERS` = 2 m), otherwise `target_height`; and
/// `keep_origin = true` (the authored origin stays the pivot instead of the model being grounded
/// and centred). See [`MeshManifestEntry::import_options`].
///
/// Optional `texture_size = 256 | 1024 | 2048 | "auto"` (default `256`): largest layer class the
/// importer gives this mesh's images (`1024` keeps images > 256 in the large array, `2048` keeps
/// images > 1024 in the huge array, `"auto"` picks 2048 for opaque base colour and normal maps and
/// 1024 for ORM, emissive and cut-out base colour).
/// Per-material settings of one mesh in `assets/assets.toml`:
/// ```toml
/// [[meshes.materials]]
/// name = "Leather"              # glTF material name; "*" = every material of the mesh
/// authored = true
/// grain = "off"                 # "auto" | "on" | "off"
/// transmission = 0.0            # 0..1
/// translucency = 0.35           # 0..1, light through thin sheets: leaves, cloth (physical shading)
/// subsurface = "none"           # "none" | "skin" | "wax" | "marble" (softer diffuse, physical shading)
/// normal_convention = "opengl"  # "gl" | "opengl" | "dx" | "directx"
/// casts_shadow = true           # false: shadow rays pass through this material
/// secondary = true              # false: reflection / GI / probe rays pass through it
/// sampled_emitter = false       # true: always fit an area light from this material's glow
/// emits_light = true            # false: the glow is seen but never lights the scene
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshMaterialKeys {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain: Option<crate::mesh_material::GrainMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transmission: Option<f32>,
    /// Thin-sheet translucency in `0..=1` ([`crate::MeshMaterial::translucency`]): the share of
    /// light a thin leaf, petal or cloth lets through to its far side. Shaded by the physical model
    /// only; ignored on a transmissive (glass) material.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translucency: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsurface: Option<crate::mesh_material::SubsurfaceClass>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_convention: Option<crate::mesh_material::MeshNormalConvention>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampled_emitter: Option<bool>,
    /// `false`: shadow rays pass through this material ([`crate::MeshMaterial::casts_shadow`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub casts_shadow: Option<bool>,
    /// `false`: reflection, GI and probe rays pass through this material
    /// ([`crate::MeshMaterial::visible_to_secondary`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary: Option<bool>,
    /// `false`: this material's glow is never fitted into an area light and adds no bounce light
    /// (see [`crate::mesh_material::MeshMaterial::emits_light`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emits_light: Option<bool>,
    /// Keys this engine does not know (kept on round-trip, warned about).
    #[serde(flatten)]
    pub unknown: std::collections::BTreeMap<String, toml::Value>,
}

/// Apply manifest per-material keys to `mesh.materials` in file order: `"*"` matches every
/// material of the mesh, any other name matches all materials with that exact glTF name. Returns a
/// warning for each specific name that matches no material.
pub fn apply_material_keys(mesh: &mut MeshAsset, keys: &[MeshMaterialKeys]) -> Vec<String> {
    let mut warnings = Vec::new();
    let apply_one = |m: &mut crate::mesh_material::MeshMaterial, mk: &MeshMaterialKeys| {
        if let Some(v) = mk.authored {
            m.authored = v;
        }
        if let Some(v) = mk.grain {
            m.grain = v;
        }
        if let Some(v) = mk.transmission {
            m.transmission = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        }
        if let Some(v) = mk.translucency {
            m.translucency = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        }
        if let Some(v) = mk.subsurface {
            m.subsurface = v;
        }
        if let Some(v) = mk.normal_convention {
            m.normal_convention = v;
        }
        if let Some(v) = mk.sampled_emitter {
            m.sampled_emitter = v;
        }
        if let Some(v) = mk.casts_shadow {
            m.casts_shadow = v;
        }
        if let Some(v) = mk.secondary {
            m.visible_to_secondary = v;
        }
        if let Some(v) = mk.emits_light {
            m.emits_light = v;
        }
    };
    for mk in keys {
        if mk.name == "*" {
            for m in &mut mesh.materials {
                apply_one(m, mk);
            }
        } else {
            let mut matched = false;
            for m in &mut mesh.materials {
                if m.name == mk.name {
                    apply_one(m, mk);
                    matched = true;
                }
            }
            if !matched {
                warnings.push(format!("mesh '{}': material '{}' not found in mesh", mesh.id, mk.name));
            }
        }
    }
    warnings
}

fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshManifestEntry {
    pub id: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub target_height: f32,
    #[serde(default)]
    pub animated: bool,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub real_scale: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keep_origin: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture_size: Option<TextureSizeKey>,
    /// Automatically split oversized meshes at import (`true` by default; `false` makes oversized
    /// meshes an error).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub split: bool,
    /// Parent group id for a chunk produced by automatic splitting (`<group>__k`), omitted on
    /// unsplit meshes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub materials: Vec<MeshMaterialKeys>,
    /// Path, relative to the assets directory, of the file the mesh was imported from
    /// (`assets/source/<slug>/..`); kept for re-imports, never loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// LOD chain: meshes drawn instead of this one from a distance on, nearest level first
    /// (`lods = [{ mesh = "pine_far", distance = 14.0 }, { mesh = "pine_card", distance = 40.0 }]`).
    /// See [`AssetRegistry::set_mesh_lods`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lods: Vec<crate::MeshLod>,
    /// Mesh that casts this mesh's shadow instead of it ([`AssetRegistry::set_shadow_proxy`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_proxy: Option<String>,
    /// Mesh that reflection, GI and probe rays see instead of this one
    /// ([`AssetRegistry::set_secondary_proxy`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_proxy: Option<String>,
    /// Force the direction-ordered BVH on or off for this mesh
    /// ([`AssetRegistry::set_ordered_bvh`]); without the key, meshes with alpha cut-out
    /// triangles get one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordered_bvh: Option<bool>,
}

impl Default for MeshManifestEntry {
    fn default() -> Self {
        Self {
            id: String::new(),
            category: String::new(),
            path: String::new(),
            target_height: 0.0,
            animated: false,
            description: String::new(),
            real_scale: false,
            scale: None,
            keep_origin: false,
            texture_size: None,
            split: true,
            group: None,
            materials: Vec::new(),
            source: None,
            lods: Vec::new(),
            shadow_proxy: None,
            secondary_proxy: None,
            ordered_bvh: None,
        }
    }
}

impl MeshManifestEntry {
    /// The import options this entry asks for; `fallback_height` is used when `target_height`
    /// is missing or not a positive number. A `scale` that is not a positive number is ignored
    /// (see [`MeshManifestEntry::import_warnings`]).
    pub fn import_options(&self, fallback_height: f32) -> MeshImportOptions {
        let height = if self.target_height.is_finite() && self.target_height > 0.0 {
            self.target_height
        } else {
            fallback_height
        };
        let tex_size = self.texture_size.as_ref().map_or(TextureSize::S256, |k| k.resolve().0);
        MeshImportOptions::from_keys(self.scale, self.real_scale, height, self.keep_origin)
            .with_texture_size(tex_size)
            .with_split(self.split)
    }

    /// Problems with this entry's import keys (the manifest is read leniently, so they are
    /// warnings): a `scale` that is not a positive number (ignored) and a `texture_size` other
    /// than 256, 1024, 2048 or `"auto"`.
    pub fn import_warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        if let Some(k) = self.scale
            && !(k.is_finite() && k > 0.0)
        {
            w.push(format!("mesh '{}': scale = {k} is not a positive number and is ignored", self.id));
        }
        if let Some(key) = &self.texture_size
            && let (_, Some(msg)) = key.resolve()
        {
            w.push(format!("mesh '{}': {msg}", self.id));
        }
        for mk in &self.materials {
            for k in mk.unknown.keys() {
                w.push(format!("mesh '{}' material '{}': unknown key '{k}' ignored", self.id, mk.name));
            }
            if let Some(tr) = mk.transmission
                && !(tr.is_finite() && (0.0..=1.0).contains(&tr))
            {
                w.push(format!(
                    "mesh '{}' material '{}': transmission = {tr} is outside [0, 1] and will be clamped",
                    self.id, mk.name
                ));
            }
        }
        w
    }

    /// Set the sizing / origin / texture-size / split keys from `options` (`target_height` is left alone).
    pub fn set_import_options(&mut self, options: &MeshImportOptions) {
        self.real_scale = options.sizing == MeshSizing::RealScale;
        self.scale = match options.sizing {
            MeshSizing::Scale(k) => Some(k),
            _ => None,
        };
        self.keep_origin = options.origin == MeshOrigin::Authored;
        self.texture_size = TextureSizeKey::from_size(options.texture_size);
        self.split = options.split;
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialManifestEntry {
    pub id: u8,
    pub slug: String,
    pub category: String,
    pub path: String,
    pub albedo_map: String,
    pub normal_map: String,
    pub orm_map: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioManifestEntry {
    pub id: String,
    pub category: String,
    pub path: String,
    pub duration_secs: f32,
    pub description: String,
}

/// Declarative sky, sun, fog, and post-processing lighting preset stored in `assets/environments/*.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentPreset {
    pub id: String,
    pub display_name: String,
    pub description: String,
    pub post_profile: PostProfile,
    pub sky: SkySettings,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub light_color: [f32; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentManifestEntry {
    pub id: String,
    pub path: String,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelManifestEntry {
    pub id: String,
    pub path: String,
    pub geometry_mode: GeometryMode,
    pub description: String,
}

/// Top-level `assets/assets.toml` manifest indexing all Starter & Custom Content in a project.
/// Every field is optional in the file: a game's manifest may hold only the entries it needs
/// (for example `[[meshes]]` with `id` and `target_height`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssetManifest {
    pub engine_version: String,
    pub total_files: usize,
    pub audio_center_manifest: String,
    pub level_playlist_manifest: String,
    pub meshes: Vec<MeshManifestEntry>,
    pub materials: Vec<MaterialManifestEntry>,
    pub atlases: Vec<String>,
    pub audio: Vec<AudioManifestEntry>,
    pub music: Vec<AudioManifestEntry>,
    pub environments: Vec<EnvironmentManifestEntry>,
    pub npcs: Vec<NpcTemplateManifestEntry>,
    pub levels: Vec<LevelManifestEntry>,
}

/// Texture-array layers every device has (wgpu's default `max_texture_array_layers`). Stock
/// Starter Content stays within this, so it renders on any GPU; every layer, stock or not, is
/// `256x256` RGBA8 (see [`crate::gltf_mesh::MESH_TEX_BYTES`]).
pub const BASELINE_TEXTURE_LAYERS: usize = 256;
/// Most layers one GPU texture array may hold in the engine (requested from the adapter up to this
/// value; a device with fewer gets the extra layers dropped with a warning by the renderer).
pub const MAX_TEXTURE_LAYERS: usize = 2048;
/// Maximum mesh texture layers the registry hands to the GPU mesh texture array.
pub const MAX_MESH_TEXTURE_LAYERS: usize = MAX_TEXTURE_LAYERS;
/// Maximum custom PBR override layers: albedo, normal and ORM for at most 128 overridden material
/// slots at once, built-in or game ids. Above [`BASELINE_TEXTURE_LAYERS`] this needs a GPU with
/// more texture-array layers; on a 256-layer device the renderer keeps the first 85 slots and
/// warns.
pub const MAX_CUSTOM_PBR_LAYERS: usize = 3 * 128;
/// First material id a game may define itself (`128..=254`; 255 is `mat::SKY`).
pub const GAME_MATERIAL_FIRST: u8 = 128;
/// Most `1024x1024` layers the large mesh texture array holds (the registry's default
/// [`AssetRegistry::large_texture_capacity`]; change it with
/// [`AssetRegistry::set_large_texture_capacity`]). Equal to [`BASELINE_TEXTURE_LAYERS`], so the
/// default fits every device. The GPU array grows with use: each layer takes 4 MiB, about
/// 5.3 MiB with its mips, so 64 layers are about 341 MiB and a full array about 1.37 GiB (the
/// registry's [`AssetRegistry::texture_budget`] bounds all classes together). Layers beyond the
/// capacity are stored as `256x256` layers with a warning, or refused under
/// [`crate::TextureOverflow::Error`].
pub const LARGE_MESH_TEXTURE_LAYERS: usize = 256;
/// Most `2048x2048` layers the huge mesh texture array holds by default (1.33 GiB with mips).
pub const HUGE_MESH_TEXTURE_LAYERS: usize = 64;
/// Default byte budget across all three mesh texture classes including mip chains (2 GiB).
pub const DEFAULT_TEXTURE_BUDGET: u64 = 2 << 30;
/// Hard byte ceiling per class array including mip chains (1.5 GiB; a class array never exceeds
/// this, below D3D12's per-resource size limit).
pub const MAX_CLASS_ARRAY_BYTES: u64 = 3 << 29;

/// Which way the green channel of a tangent-space normal map points (side-car key
/// `normal_convention`). The built-in materials' baked maps and `manifold make material` /
/// `manifold asset import` outputs are DirectX, which is the default; the realism kit's surfaces,
/// glTF and Blender maps are OpenGL (see [`MaterialOverride::gl_upright`]). A map read with the
/// wrong convention shades as if lit from the opposite side along the image's vertical axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormalConvention {
    /// Green points up the image (`+Y`; glTF, Blender, Unity, most libraries' "GL" maps).
    #[serde(rename = "gl", alias = "opengl")]
    OpenGl,
    /// Green points down the image (`-Y`; Unreal, "DX" maps, the engine's own bakes).
    #[default]
    #[serde(rename = "dx", alias = "directx")]
    DirectX,
}

impl NormalConvention {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::DirectX)
    }
}

/// How an override's images are laid on cell surfaces (per material id).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct SurfaceLayout {
    /// Normal-map convention (used in physical shading only; the stylised model keeps its legacy
    /// frame, in which the convention has no meaning).
    pub normal_convention: NormalConvention,
    /// `true`: rows run top-down and columns left to right as seen from the surface's front
    /// (floors: north at the top; ceilings: seen from below with north at the top; walls: seen from
    /// inside the cell). `false` (default): today's layout (rows bottom-up on walls, mirrored on
    /// floors). Both shading models.
    pub image_upright: bool,
    /// `true`: floors, ceilings and walls sample in the cell's patch-continuous texture space
    /// (`Cell::uv_origin`), allowing scales up to 64 cells without a 1-cell grid. Pillars and props
    /// keep their local coordinates. Both shading models.
    pub world_uv: bool,
    /// Two-octave slow variation on texture-space coordinates (`0..=1`, world-UV slots only):
    /// shifts albedo by up to +-25 % and roughness by up to +-0.1. Both shading models.
    pub macro_strength: f32,
    /// Stochastic tiling (`0..=1`, world-UV slots only; `0` = off): every lattice point of a
    /// triangle grid about one image wide shows the image shifted by a random offset of up to
    /// this fraction of the image, blended across each triangle, so the repeat is no longer
    /// visible on large surfaces. Costs three texture reads per map instead of one on the slots
    /// that use it. Both shading models.
    pub anti_tiling: f32,
    /// Drift of the image over its surfaces in cells per second along the surface's `u` and `v`
    /// (floors and ceilings: east and north in the cell's chart, or in texture space with
    /// `world_uv`; walls: along the wall and up), each within `+-MAX_OVERRIDE_SCROLL`. Driven by
    /// the frame's `time_secs`; any slot, world-UV or not. Both shading models. The
    /// `anti_tiling` grid drifts with the image; the `macro_strength` / `macro_hue` variation
    /// stays in place. `time_secs` is an `f32`, so the drift is placed to within about one step
    /// of it: 0.25 ms of motion after an hour, 0.002 cells at the fastest drift (8 cells per
    /// second), which is 1/64 of an image 1/8 cell wide.
    pub scroll: [f32; 2],
    /// Slow warm / cool colour variation (`0..=1`, world-UV slots only): the same two-octave
    /// noise as `macro_strength` with its own seed shifts red by up to +-30 % and blue the
    /// opposite way, so large surfaces vary in hue and not only in brightness. Both shading models.
    pub macro_hue: f32,
    /// `true` (world-UV slots only): floors and ceilings blend up to three projections by their
    /// slope (from above and from the two sides along the texture axes) instead of projecting
    /// from above only, so steep terrain does not stretch the image. Level and gently sloped
    /// surfaces (gradient below about 0.48) are unchanged. Both shading models.
    pub triplanar: bool,
}

const DEFAULT_LAYOUT: SurfaceLayout = SurfaceLayout {
    normal_convention: NormalConvention::DirectX,
    image_upright: false,
    world_uv: false,
    macro_strength: 0.0,
    anti_tiling: 0.0,
    scroll: [0.0; 2],
    macro_hue: 0.0,
    triplanar: false,
};

pub(crate) const CUSTOM_SLOT_META_KEYS: &[&str] = &[
    "source",
    "emissive",
    "emissive_strength",
    "scale",
    "normal_convention",
    "image_upright",
    "world_uv",
    "macro_strength",
    "anti_tiling",
    "scroll",
    "macro_hue",
    "triplanar",
];

/// Side-car metadata of a custom PBR slot override, stored next to its maps as
/// `assets/textures/custom/<slot>.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomSlotMeta {
    /// Forge material or imported image the maps came from.
    #[serde(default)]
    pub source: String,
    /// Linear emissive colour of the override, multiplied per texel by the ORM map's alpha.
    #[serde(default)]
    pub emissive: [f32; 3],
    /// Scalar applied to `emissive`.
    #[serde(default = "default_emissive_strength")]
    pub emissive_strength: f32,
    /// Size of one image in cells, `(0, 1]`; up to 64 with `world_uv` (1.0 = one image per cell face).
    #[serde(default = "default_override_scale", skip_serializing_if = "is_default_override_scale")]
    pub scale: f32,
    /// Tangent-space normal map green-channel convention (`"dx"` default, `"gl"` for OpenGL `+Y`).
    #[serde(default, skip_serializing_if = "NormalConvention::is_default")]
    pub normal_convention: NormalConvention,
    /// `true` to lay rows top-down and columns left to right as seen from the surface's front.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub image_upright: bool,
    /// `true` to sample floors, ceilings and walls in continuous patch texture space.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub world_uv: bool,
    /// Two-octave slow albedo/roughness variation in `0..=1` (world-UV slots only).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub macro_strength: f32,
    /// Stochastic tiling strength in `0..=1` (world-UV slots only; see [`SurfaceLayout::anti_tiling`]).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub anti_tiling: f32,
    /// Image drift in cells per second along the surface's `u` and `v` (see [`SurfaceLayout::scroll`]).
    #[serde(default, skip_serializing_if = "is_zero_scroll")]
    pub scroll: [f32; 2],
    /// Slow warm / cool colour variation in `0..=1` (world-UV slots only).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub macro_hue: f32,
    /// `true` to blend three projections on steep floors and ceilings (world-UV slots only).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub triplanar: bool,
}

fn is_zero_scroll(v: &[f32; 2]) -> bool {
    *v == [0.0, 0.0]
}

fn default_emissive_strength() -> f32 {
    1.0
}

fn default_override_scale() -> f32 {
    1.0
}

fn is_default_override_scale(v: &f32) -> bool {
    *v == 1.0
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

/// Smallest material override image size in cells (1/1000 of a cell): the renderer's shader
/// clamps the scale it reads to this value, so smaller ones are refused.
pub const MIN_OVERRIDE_SCALE: f32 = 1.0e-3;
/// Largest material override image size in cells for a world-UV slot.
pub const MAX_WORLD_UV_SCALE: f32 = 64.0;

/// `raw` as a material override's image size in cells ([`CustomSlotMeta::scale`],
/// [`AssetRegistry::custom_pbr_scale`]): an error for a value that is not finite or not in
/// `[MIN_OVERRIDE_SCALE, 1]` (cells have independent charts, so one image cannot span several
/// cells).
pub fn checked_override_scale(raw: f32) -> Result<f32, String> {
    if !raw.is_finite() {
        Err(format!("scale {raw} is not a finite number"))
    } else if !(MIN_OVERRIDE_SCALE..=1.0).contains(&raw) {
        Err(format!("scale {raw} is outside [{MIN_OVERRIDE_SCALE}, 1]"))
    } else {
        Ok(raw)
    }
}

/// Image size in cells for a slot: `world_uv = false` follows [`checked_override_scale`]
/// (`(0, 1]`); `true` accepts `(0, 64]`. `Err` (with the reason) for non-finite or out-of-range
/// values. A value accepted with `world_uv` whose `256 / scale` is not an integer (within `1e-3`)
/// is `Ok`, and [`scale_seam_warning`] says so.
pub fn checked_slot_scale(raw: f32, world_uv: bool) -> Result<f32, String> {
    if !world_uv {
        return checked_override_scale(raw);
    }
    if !raw.is_finite() {
        Err(format!("scale {raw} is not a finite number"))
    } else if !(MIN_OVERRIDE_SCALE..=MAX_WORLD_UV_SCALE).contains(&raw) {
        Err(format!("scale {raw} is outside [{MIN_OVERRIDE_SCALE}, {MAX_WORLD_UV_SCALE}]"))
    } else {
        Ok(raw)
    }
}

/// Warning when `scale` does not divide the tiling period cleanly (`1 / scale` for cell-local
/// slots, `256 / scale` for world-UV slots, within `1e-3`).
pub fn scale_seam_warning(scale: f32, world_uv: bool) -> Option<String> {
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    if world_uv {
        let r = 256.0 / scale;
        if (r - r.round()).abs() > 1.0e-3 {
            Some(format!(
                "scale {scale} does not divide 256 cells evenly (256 / scale is not a whole number), \
                 so the image shows a seam every 256 cells"
            ))
        } else {
            None
        }
    } else {
        let r = 1.0 / scale;
        if (r - r.round()).abs() > 1.0e-3 {
            Some(format!(
                "scale {scale} does not divide a cell evenly (1 / scale is not a whole number), \
                 so the image shows a seam at cell edges"
            ))
        } else {
            None
        }
    }
}

/// `Err` unless finite and in `0..=1`.
pub fn checked_macro_strength(raw: f32) -> Result<f32, String> {
    if !raw.is_finite() {
        Err(format!("macro_strength {raw} is not a finite number"))
    } else if !(0.0..=1.0).contains(&raw) {
        Err(format!("macro_strength {raw} is outside [0, 1]"))
    } else {
        Ok(raw)
    }
}

/// Fastest override image drift in cells per second per axis ([`SurfaceLayout::scroll`]).
pub const MAX_OVERRIDE_SCROLL: f32 = 8.0;

/// `Err` unless finite and in `0..=1` ([`SurfaceLayout::anti_tiling`]).
pub fn checked_anti_tiling(raw: f32) -> Result<f32, String> {
    if !raw.is_finite() {
        Err(format!("anti_tiling {raw} is not a finite number"))
    } else if !(0.0..=1.0).contains(&raw) {
        Err(format!("anti_tiling {raw} is outside [0, 1]"))
    } else {
        Ok(raw)
    }
}

/// `Err` unless finite and in `0..=1` ([`SurfaceLayout::macro_hue`]).
pub fn checked_macro_hue(raw: f32) -> Result<f32, String> {
    if !raw.is_finite() {
        Err(format!("macro_hue {raw} is not a finite number"))
    } else if !(0.0..=1.0).contains(&raw) {
        Err(format!("macro_hue {raw} is outside [0, 1]"))
    } else {
        Ok(raw)
    }
}

/// `Err` unless both components are finite and within `+-MAX_OVERRIDE_SCROLL`
/// ([`SurfaceLayout::scroll`]).
pub fn checked_scroll(raw: [f32; 2]) -> Result<[f32; 2], String> {
    if !raw.iter().all(|v| v.is_finite()) {
        Err(format!("scroll {raw:?} is not finite"))
    } else if raw.iter().any(|v| v.abs() > MAX_OVERRIDE_SCROLL) {
        Err(format!("scroll {raw:?} is outside [-{MAX_OVERRIDE_SCROLL}, {MAX_OVERRIDE_SCROLL}] cells per second"))
    } else {
        Ok(raw)
    }
}

impl Default for CustomSlotMeta {
    fn default() -> Self {
        Self {
            source: String::new(),
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            scale: 1.0,
            normal_convention: NormalConvention::DirectX,
            image_upright: false,
            world_uv: false,
            macro_strength: 0.0,
            anti_tiling: 0.0,
            scroll: [0.0; 2],
            macro_hue: 0.0,
            triplanar: false,
        }
    }
}

/// Borrowed `(albedo, normal, orm, side)` slices of one material override triple across any
/// texture-pool class (`256`, `1024`, or `2048`).
pub type CustomPbrLayerSlices<'a> = (&'a [u8], &'a [u8], &'a [u8], u32);

/// An image-based material for [`AssetRegistry::set_material_override`]. Build it with
/// [`MaterialOverride::new`] (the engine's own conventions: DirectX normals, legacy image layout)
/// or [`MaterialOverride::gl_upright`] (OpenGL normals, upright images: glTF, Blender and the
/// realism kit) and set fields or chain the `with_*` setters; it is `#[non_exhaustive]` so later
/// fields (more maps) do not break games.
///
/// Overrides share the registry's texture pools with mesh textures: three layers of the `256`,
/// `1024` or `2048` class per override, within that class's capacity and
/// [`AssetRegistry::texture_budget`]; see [`crate::texture_pools`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct MaterialOverride {
    /// Base colour, sRGB (any size; fitted to the matching `256` / `1024` / `2048` texture-pool
    /// class, keeping native square power-of-two detail up to `2048x2048` within
    /// [`AssetRegistry::texture_budget`]).
    pub albedo: AtlasImage,
    /// Tangent-space normal map (`None` = flat).
    pub normal: Option<AtlasImage>,
    /// Per-texel occlusion (r), roughness (g), metallic (b); alpha masks the emission.
    /// `None` = uniform: for a built-in slot (< 128) that material's own roughness and metallic
    /// (as for files), for a game id roughness 0.8, metallic 0.
    pub orm: Option<AtlasImage>,
    /// Linear emissive colour (default black), times `emissive_strength` (default 1.0).
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    /// Image size in cells, `(0, 1]`; up to 64 with `world_uv` (see [`CustomSlotMeta::scale`]; default 1.0).
    pub scale: f32,
    /// Tangent-space normal map convention (physical shading only; default [`NormalConvention::DirectX`]).
    pub normal_convention: NormalConvention,
    /// `true` to lay images upright on cell surfaces (both shading models; default `false`).
    pub image_upright: bool,
    /// `true` to sample floors, ceilings and walls in continuous patch texture space (default `false`).
    pub world_uv: bool,
    /// Two-octave slow albedo/roughness variation in `0..=1` (world-UV slots only; default `0.0`).
    pub macro_strength: f32,
    /// Stochastic tiling in `0..=1` that hides the repeat on large surfaces (world-UV slots only;
    /// default `0.0`; see [`SurfaceLayout::anti_tiling`]).
    pub anti_tiling: f32,
    /// Image drift in cells per second along the surface's `u` and `v`, for flowing water, lava,
    /// conveyor belts (default `[0.0, 0.0]`; see [`SurfaceLayout::scroll`]).
    pub scroll: [f32; 2],
    /// Slow warm / cool colour variation in `0..=1` (world-UV slots only; default `0.0`).
    pub macro_hue: f32,
    /// `true` to blend three projections on steep floors and ceilings, so cliffs do not stretch
    /// the image (see [`SurfaceLayout::triplanar`]; needs `world_uv`, otherwise
    /// [`AssetRegistry::set_material_override`] returns an error; default `false`).
    pub triplanar: bool,
}

impl MaterialOverride {
    /// `albedo` alone: flat normal, uniform ORM, no emission, one image per cell face.
    pub fn new(albedo: AtlasImage) -> Self {
        Self {
            albedo,
            normal: None,
            orm: None,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            scale: 1.0,
            normal_convention: NormalConvention::DirectX,
            image_upright: false,
            world_uv: false,
            macro_strength: 0.0,
            anti_tiling: 0.0,
            scroll: [0.0; 2],
            macro_hue: 0.0,
            triplanar: false,
        }
    }

    /// Like [`MaterialOverride::new`] for maps authored the way glTF, Blender and the realism kit
    /// (`KitSurfaceEntry`) write them: [`NormalConvention::OpenGl`] and `image_upright = true`
    /// (rows top-down, columns left to right as seen from the surface's front).
    pub fn gl_upright(albedo: AtlasImage) -> Self {
        Self { normal_convention: NormalConvention::OpenGl, image_upright: true, ..Self::new(albedo) }
    }

    /// Set the tangent-space normal map (read with `normal_convention`).
    pub fn with_normal(mut self, normal: AtlasImage) -> Self {
        self.normal = Some(normal);
        self
    }

    /// Set the occlusion / roughness / metallic map (alpha masks the emission).
    pub fn with_orm(mut self, orm: AtlasImage) -> Self {
        self.orm = Some(orm);
        self
    }

    /// Set the linear emissive colour and its strength.
    pub fn with_emissive(mut self, emissive: [f32; 3], strength: f32) -> Self {
        self.emissive = emissive;
        self.emissive_strength = strength;
        self
    }

    /// Set the image size in cells for a cell-local slot (`(0, 1]`).
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Sample floors, ceilings and walls in continuous patch texture space, one image every
    /// `scale` cells (`(0, 64]`).
    pub fn with_world_uv(mut self, scale: f32) -> Self {
        self.world_uv = true;
        self.scale = scale;
        self
    }

    /// Set the slow albedo / roughness variation (`0..=1`, world-UV slots only).
    pub fn with_macro_strength(mut self, macro_strength: f32) -> Self {
        self.macro_strength = macro_strength;
        self
    }

    /// Set the stochastic tiling strength (`0..=1`, world-UV slots only).
    pub fn with_anti_tiling(mut self, anti_tiling: f32) -> Self {
        self.anti_tiling = anti_tiling;
        self
    }

    /// Set the image drift in cells per second along the surface's `u` and `v`.
    pub fn with_scroll(mut self, scroll: [f32; 2]) -> Self {
        self.scroll = scroll;
        self
    }

    /// Set the slow warm / cool colour variation (`0..=1`, world-UV slots only).
    pub fn with_macro_hue(mut self, macro_hue: f32) -> Self {
        self.macro_hue = macro_hue;
        self
    }

    /// Blend three projections on steep floors and ceilings (world-UV slots only; see
    /// [`SurfaceLayout::triplanar`]).
    pub fn with_triplanar(mut self, triplanar: bool) -> Self {
        self.triplanar = triplanar;
        self
    }

    /// Set the normal map convention and the image layout explicitly.
    pub fn with_conventions(mut self, normal_convention: NormalConvention, image_upright: bool) -> Self {
        self.normal_convention = normal_convention;
        self.image_upright = image_upright;
        self
    }
}

/// Runtime asset registry holding loaded 3D meshes, `256x256` RGBA8 mesh texture layers,
/// optional custom image-based PBR wall/floor/ceiling texture overrides, and material metadata.
#[derive(Clone, Debug)]
pub struct AssetRegistry {
    pub root_dir: Option<PathBuf>,
    meshes: Vec<MeshAsset>,
    mesh_lookup: HashMap<String, usize>,
    /// Identity the [`crate::MeshHandle`]s of this registry carry (shared by its clones).
    handle_uid: u64,
    /// Split mesh groups (`<slug>` -> `["<slug>__0", "<slug>__1", ...]`), expanded transparently in
    /// [`AssetRegistry::build_gpu_frame`] / [`AssetRegistry::build_gpu_frame_with_clips`].
    mesh_groups: HashMap<String, Vec<String>>,
    /// Ids of meshes that left the registry (the chunks of a replaced split group, a single mesh a
    /// group replaced) and the slot of [`AssetRegistry::meshes`] each held. Adding a mesh under
    /// such an id again reuses its slot, so reloading a split group that comes out with another
    /// number of chunks each time does not grow the list.
    retired_meshes: HashMap<String, usize>,
    shadow_proxies: HashMap<usize, usize>,
    /// Mesh index -> the mesh reflection, GI and probe rays see in its place.
    secondary_proxies: HashMap<usize, usize>,
    /// Mesh index -> its LOD chain as `(distance, mesh index)`, distances ascending.
    mesh_lods: HashMap<usize, Vec<(f32, usize)>>,
    /// Mesh index -> direction-ordered BVH forced on or off ([`AssetRegistry::set_ordered_bvh`]).
    ordered_bvh: HashMap<usize, bool>,
    /// GPU mesh texture array layers (each mesh's own layers start at its `tex_base`, shared with
    /// [`MeshAsset::textures`] via `Arc`).
    pub mesh_textures: Vec<Arc<[u8]>>,
    pub materials: Vec<MaterialAssetDef>,
    /// Packed `256x256` RGBA8 layers (`3` layers per custom material: albedo, normal, ORM) in the
    /// standard (`256`) texture-pool class.
    /// A game that empties and refills this list itself must also set to `u32::MAX` the
    /// `custom_pbr_slots` entries of the slots it set before with
    /// [`AssetRegistry::set_material_override`], or those slots draw its new layers.
    pub custom_pbr_layers: Vec<Vec<u8>>,
    /// Packed `1024x1024` RGBA8 override layers (`3` layers per custom material: albedo, normal,
    /// ORM) in the large (`1024`) texture-pool class, sharing
    /// [`AssetRegistry::large_texture_capacity`] and [`AssetRegistry::texture_budget`].
    pub custom_pbr_large_layers: Vec<Arc<[u8]>>,
    /// Packed `2048x2048` RGBA8 override layers (`3` layers per custom material: albedo, normal,
    /// ORM) in the huge (`2048`) texture-pool class, sharing
    /// [`AssetRegistry::huge_texture_capacity`] and [`AssetRegistry::texture_budget`].
    pub custom_pbr_huge_layers: Vec<Arc<[u8]>>,
    /// Per material id `0..=254` (built-in `0..128`, game ids from [`GAME_MATERIAL_FIRST`]):
    /// `0xFFFF_FFFF` (`NO_MESH_TEX`) = procedural WGSL material, else a 32-bit `tex_layer` word
    /// (`00` = `custom_pbr_layers`, `10` = `custom_pbr_large_layers`, `11` =
    /// `custom_pbr_huge_layers`) naming the base of three contiguous layers (albedo, normal, ORM).
    pub custom_pbr_slots: [u32; 256],
    /// Per material id `0..=254`: `rgb` = linear emissive colour of the custom override
    /// (already multiplied by its strength; the shader multiplies it by the ORM map's alpha), `a` =
    /// `1.0` when the slot is overridden (the procedural emission of the slot must then be dropped),
    /// `0.0` otherwise.
    pub custom_pbr_emissive: [[f32; 4]; 256],
    /// Per material id `0..=254`: size of one override image in cells, `(0, 1]`, or up to 64 for
    /// slots with `world_uv` (1.0 = one image per cell face; 0.5 = the image repeats twice across a
    /// cell). Read from the `scale` key of `textures/custom/<slug>.toml`; the renderer treats a
    /// value outside the range as 1.0.
    pub custom_pbr_scale: [f32; 256],
    /// Per material id `0..=254`: how its override images are laid on surfaces (side-car keys
    /// `normal_convention`, `image_upright`, `world_uv`, `macro_strength`, `anti_tiling`,
    /// `scroll`, `macro_hue`, `triplanar`; `MaterialOverride` fields). Uploaded with the overrides.
    pub custom_pbr_layout: [SurfaceLayout; 256],
    /// Per material id: `tex_layer` word of the three layers
    /// [`AssetRegistry::set_material_override`] gave the slot, kept after a clear so the layers
    /// are reused (`u32::MAX` = none).
    custom_pbr_alloc: [u32; 256],
    /// Freed `tex_layer` triples from slots that switched texture-size class.
    custom_pbr_free: Vec<u32>,
    /// Revision of the last override change (see [`AssetRegistry::custom_pbr_revision`]).
    custom_pbr_revision: u64,
    /// Per `custom_pbr_layers` layer: the revision at which it was last written.
    custom_pbr_layer_revs: Vec<u64>,
    /// Per `custom_pbr_large_layers` layer: the revision at which it was last written.
    custom_pbr_large_layer_revs: Vec<u64>,
    /// Per `custom_pbr_huge_layers` layer: the revision at which it was last written.
    custom_pbr_huge_layer_revs: Vec<u64>,
    /// Problems found while loading (files skipped, limits reached); each is also printed once.
    pub warnings: Vec<String>,
    mesh_textures_revision: u64,
    /// `1024x1024` RGBA8 layers of the large mesh texture array (each mesh's own layers start at
    /// its `large_tex_base`, shared with [`MeshAsset::large_textures`] via `Arc`); at most
    /// [`AssetRegistry::large_texture_capacity`] of them.
    pub large_mesh_textures: Vec<Arc<[u8]>>,
    large_mesh_textures_revision: u64,
    large_texture_capacity: usize,
    /// Kind of each layer of [`AssetRegistry::mesh_textures`]; may be shorter than the list
    /// (games push layers directly): a missing entry is [`crate::MeshLayerKind::Colour`].
    pub mesh_texture_kinds: Vec<crate::MeshLayerKind>,
    /// Kind of each layer of [`AssetRegistry::large_mesh_textures`]; may be shorter than the list
    /// (games push layers directly): a missing entry is [`crate::MeshLayerKind::Colour`].
    pub large_mesh_texture_kinds: Vec<crate::MeshLayerKind>,
    /// Registry-wide GPU mesh material table (entry `0` = no material, at most
    /// [`crate::MESH_MATERIAL_COUNT`] entries). Materials whose records are identical share one
    /// entry, whichever meshes they belong to, and an entry is zeroed and reused once no
    /// registered mesh names it (see [`AssetRegistry::add_mesh`]). Editing a record in place
    /// therefore changes every mesh that shares it. Records a game pushes here itself are never
    /// shared, freed or reused.
    pub mesh_materials: Vec<crate::GpuMeshMaterial>,
    mesh_materials_revision: u64,
    /// `2048x2048` RGBA8 layers of the huge mesh texture array (each mesh's own layers start at
    /// its `huge_tex_base`, shared with [`MeshAsset::huge_textures`] via `Arc`); at most
    /// [`AssetRegistry::huge_texture_capacity`] of them.
    pub huge_mesh_textures: Vec<Arc<[u8]>>,
    /// Kind of each layer of [`AssetRegistry::huge_mesh_textures`]; missing entries default to
    /// [`crate::MeshLayerKind::Colour`].
    pub huge_mesh_texture_kinds: Vec<crate::MeshLayerKind>,
    huge_mesh_textures_revision: u64,
    huge_texture_capacity: usize,
    texture_budget: u64,
    /// What happens when a `1024` / `2048` layer added from code finds its class full (see
    /// [`AssetRegistry::set_texture_overflow`]).
    pub(crate) texture_overflow: crate::TextureOverflow,
    /// Sprite kinds added from data, ids `sprite_kind::COUNT..` in this order.
    custom_sprite_kinds: Vec<CustomSpriteKind>,
    /// Decals added from data, ids `decal::COUNT..` in this order.
    custom_decals: Vec<CustomDecal>,
    vfx_revision: u64,
    /// Persistent static-mesh geometry pool and per-registry frame builder state.
    frame_state: crate::frame_cache::FrameStateCell,
    /// Alpha pyramids of the layers classified last for opacity micro-maps (a speed-up only).
    omm_pyramids: crate::opacity_micromap::PyramidCache,
    /// Use counts of [`AssetRegistry::mesh_materials`] entries (sharing and reuse).
    mesh_material_slots: crate::mesh_material_slots::MeshMaterialSlots,
}

/// What [`AssetRegistry::add_mesh_group`] puts back when a chunk fails after earlier chunks of the
/// call were registered: the meshes it added go, the meshes it replaced come back with their
/// material table entries, and the layer arrays, warnings and material table are as they were.
struct GroupUndo {
    meshes: usize,
    /// Chunk ids that named no mesh before the call.
    new_ids: Vec<String>,
    /// Table entries of each mesh a chunk replaces, as they were before the call (a replace may
    /// cut the old mesh's list down before it hands the mesh back).
    material_ids: Vec<(usize, Vec<u16>)>,
    /// Meshes the call replaced, in the order it replaced them.
    replaced: Vec<(usize, MeshAsset)>,
    /// Groups named like a chunk, which a replacing `add_mesh` removes.
    groups: Vec<(String, Vec<String>)>,
    layers: [usize; 3],
    layer_kinds: [Vec<crate::MeshLayerKind>; 3],
    layer_revisions: [u64; 3],
    warnings: usize,
    mesh_materials: Vec<crate::GpuMeshMaterial>,
    mesh_materials_revision: u64,
    mesh_material_slots: crate::mesh_material_slots::MeshMaterialSlots,
    retired: HashMap<String, usize>,
}

impl GroupUndo {
    fn new(reg: &AssetRegistry, chunks: &[MeshAsset]) -> Self {
        let mut new_ids = Vec::new();
        let mut material_ids = Vec::new();
        let mut groups = Vec::new();
        for c in chunks {
            match reg.mesh_lookup.get(&c.id) {
                Some(&i) => material_ids.push((i, reg.meshes[i].material_ids.clone())),
                None => new_ids.push(c.id.clone()),
            }
            if let Some(g) = reg.mesh_groups.get(&c.id) {
                groups.push((c.id.clone(), g.clone()));
            }
        }
        Self {
            meshes: reg.meshes.len(),
            new_ids,
            material_ids,
            replaced: Vec::new(),
            groups,
            layers: [
                reg.mesh_textures.len(),
                reg.large_mesh_textures.len(),
                reg.huge_mesh_textures.len(),
            ],
            layer_kinds: [
                reg.mesh_texture_kinds.clone(),
                reg.large_mesh_texture_kinds.clone(),
                reg.huge_mesh_texture_kinds.clone(),
            ],
            layer_revisions: [
                reg.mesh_textures_revision,
                reg.large_mesh_textures_revision,
                reg.huge_mesh_textures_revision,
            ],
            warnings: reg.warnings.len(),
            mesh_materials: reg.mesh_materials.clone(),
            mesh_materials_revision: reg.mesh_materials_revision,
            mesh_material_slots: reg.mesh_material_slots.clone(),
            retired: reg.retired_meshes.clone(),
        }
    }

    /// Keep the mesh a chunk replaced at index `idx`, if it replaced one.
    fn replaced(&mut self, idx: u16, old: Option<MeshAsset>) {
        if let Some(old) = old {
            self.replaced.push((usize::from(idx), old));
        }
    }

    fn roll_back(self, reg: &mut AssetRegistry) {
        for (i, old) in self.replaced.into_iter().rev() {
            // Its pool entry, fitted lights and poses were dropped for the chunk; drop the chunk's.
            reg.invalidate_mesh_geometry(i);
            reg.meshes[i] = old;
        }
        for (i, ids) in self.material_ids {
            reg.meshes[i].material_ids = ids;
        }
        reg.meshes.truncate(self.meshes);
        for id in &self.new_ids {
            reg.mesh_lookup.remove(id);
        }
        // A slot a chunk took over from the retired ones is retired again (its mesh is unused).
        reg.retired_meshes = self.retired;
        for &i in reg.retired_meshes.values() {
            reg.meshes[i].material_ids.clear();
        }
        reg.mesh_groups.extend(self.groups);
        let [std, large, huge] = self.layers;
        reg.mesh_textures.truncate(std);
        reg.large_mesh_textures.truncate(large);
        reg.huge_mesh_textures.truncate(huge);
        [
            reg.mesh_texture_kinds,
            reg.large_mesh_texture_kinds,
            reg.huge_mesh_texture_kinds,
        ] = self.layer_kinds;
        [
            reg.mesh_textures_revision,
            reg.large_mesh_textures_revision,
            reg.huge_mesh_textures_revision,
        ] = self.layer_revisions;
        reg.warnings.truncate(self.warnings);
        reg.mesh_materials = self.mesh_materials;
        reg.mesh_materials_revision = self.mesh_materials_revision;
        reg.mesh_material_slots = self.mesh_material_slots;
    }
}

/// One mesh to draw this frame. Build it with `..Default::default()` so new fields keep working.
#[derive(Clone, Debug)]
pub struct MeshPlacement<'a> {
    pub mesh_id: &'a str,
    pub pose: Pose,
    /// Height of the mesh origin above the floor at `(pose.x, pose.y)`; with `absolute_z`, and
    /// for a view model (`view_model: true`), the absolute height in `pose.cell`'s chart instead.
    pub z_offset: f32,
    pub scale: f32,
    pub anim_time: f32,
    pub highlighted: bool,
    /// Pitch and roll after `pose.yaw` (visual only; see [`MeshTilt`]).
    pub tilt: MeshTilt,
    /// `z_offset` is the absolute height in `pose.cell`'s chart instead of a height above the floor
    /// at `(pose.x, pose.y)` (default `false`). Ignored for view models (always absolute).
    pub absolute_z: bool,
    /// The mesh casts shadows from area lights and the sun (default `true`). With `false` every
    /// instance of the placement, portal copies included, is flagged
    /// [`crate::INST_FLAG_NO_SHADOW`]: shadow rays pass through it, while camera, reflection and
    /// GI rays still see it. For foliage cards and small clutter. Ignored for view models (they
    /// never cast shadows).
    pub casts_shadow: bool,
    /// Which rays see the mesh (default [`crate::bvh::RayMask::ALL`]). `casts_shadow: false` and
    /// `ray_mask.shadow: false` both disable shadows. Ignored for view models.
    pub ray_mask: crate::bvh::RayMask,
    /// The mesh's glowing parts light the scene (default `true`). In physical shading a mesh
    /// brighter than [`crate::EMISSIVE_MESH_THRESHOLD_NITS`] is fitted with area lights
    /// (`MeshGpuFrame::emissive_lights`); with `false` this placement gets none, and its emission
    /// is also dropped on diffuse bounce, rough-reflection and probe hits, so it still glows to
    /// the camera and in sharp reflections but adds no light. For flames, LEDs and dials that the
    /// game lights itself. Unlike a `ray_mask` without `secondary`, the mesh stays visible in
    /// reflections and still blocks bounce rays.
    pub emits_light: bool,
    /// First-person view model: one instance flagged [`crate::INST_FLAG_VIEWMODEL`] at
    /// `(pose.x, pose.y, z_offset)` in `pose.cell` (the camera's cell), which may lie outside
    /// the cell; see [`crate::place_view_model_instance`]. `false` by default.
    pub view_model: bool,
    /// Persistent entity key for per-object motion vectors (`0` = untracked/static, default).
    /// Non-zero keys track the instance's previous local-to-cell transform per cell across frames
    /// so primary hits carry exact object-space motion vectors. Ignored for view models.
    ///
    /// Give each moving thing its own key, the same every frame, unique among all placements of
    /// the frame (the engine assigns none itself, so only a game's own keys can clash). Two
    /// placements with one key are told apart only by mesh and, for the same mesh in the same
    /// cell, by the nearest previous position; skinned or animated copies of one mesh under one
    /// key share one previous shape. A clash gives wrong motion vectors (smearing), never a crash.
    /// A keyed animated placement gets a posed copy of its own instead of sharing one with other
    /// placements at the same clip and time.
    pub motion_key: u64,
    /// Colour multiplied into the mesh's base colour (default `[1.0; 3]`, no change). Each
    /// component is `0.0..=2.0` and multiplies the sRGB-encoded base colour, as a glTF base
    /// colour factor does here; the result is clamped to a valid albedo, so values above 1
    /// brighten dark colours but cannot exceed white. Emission is not tinted. A non-finite or
    /// negative component counts as 1. Per placement, so many placements of one mesh still
    /// share its geometry.
    pub tint: [f32; 3],
    /// Opacity in `0.0..=1.0` (default `1.0`). Below 1 the camera sees the mesh as a stochastic
    /// cut-out: each pixel either hits it or passes through, with a pattern that changes every
    /// frame, which TSR blends over the frames into a steady translucency with a fine fixed
    /// grain left (without a temporal upscaler the mesh looks dithered). Shadow, reflection, GI and probe rays, and the CPU tracers, do not dither:
    /// they treat the mesh as solid at `0.5` and above and pass through it below. `0.0` places
    /// nothing. A non-finite value counts as 1.
    pub opacity: f32,
}

impl Default for MeshPlacement<'_> {
    fn default() -> Self {
        Self {
            mesh_id: "",
            pose: Pose::new(0, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            anim_time: 0.0,
            highlighted: false,
            tilt: MeshTilt::NONE,
            absolute_z: false,
            casts_shadow: true,
            ray_mask: crate::bvh::RayMask::ALL,
            emits_light: true,
            view_model: false,
            motion_key: 0,
            tint: [1.0; 3],
            opacity: 1.0,
        }
    }
}

/// Human-readable description of a mesh-local layer word for demotion warnings.
fn describe_mesh_layer(mesh: &MeshAsset, word: u32) -> String {
    for m in &mesh.materials {
        if m.base_layer == word {
            return format!("base colour of material '{}'", m.name);
        }
        if m.normal_layer == word {
            return format!("normal map of material '{}'", m.name);
        }
        if m.orm_layer == word {
            return format!("ORM of material '{}'", m.name);
        }
        if m.emissive_layer == word {
            return format!("emissive map of material '{}'", m.name);
        }
    }
    format!("texture layer {}", mesh_tex_index(word))
}

/// Rewrite every triangle and material layer word in `mesh` that currently belongs to `from_class`
/// using `remap[index]`.
fn rewrite_mesh_layer_words(mesh: &mut MeshAsset, from_class: MeshTexClass, remap: &[u32]) {
    let apply = |word: &mut u32| {
        if mesh_tex_class(*word) == Some(from_class)
            && let Some(&next) = remap.get(mesh_tex_index(*word) as usize)
        {
            *word = next;
        }
    };
    for t in mesh.parts.iter_mut().flat_map(|p| p.tris.iter_mut()) {
        apply(&mut t.tex_layer);
    }
    for m in &mut mesh.materials {
        apply(&mut m.base_layer);
        apply(&mut m.normal_layer);
        apply(&mut m.orm_layer);
        apply(&mut m.emissive_layer);
    }
}

impl AssetRegistry {
    /// Zero-IO in-memory registry loaded with all 200 built-in Starter Content 3D models & 128 PBR materials.
    pub fn builtin_starter() -> Self {
        let builtins = builtin_mesh_catalog();
        let mut mesh_lookup = HashMap::with_capacity(builtins.len());
        for (i, m) in builtins.iter().enumerate() {
            mesh_lookup.insert(m.id.clone(), i);
        }
        Self {
            root_dir: None,
            meshes: builtins,
            mesh_lookup,
            handle_uid: crate::mesh_handle::next_registry_uid(),
            mesh_groups: HashMap::new(),
            retired_meshes: HashMap::new(),
            shadow_proxies: HashMap::new(),
            secondary_proxies: HashMap::new(),
            mesh_lods: HashMap::new(),
            ordered_bvh: HashMap::new(),
            mesh_textures: Vec::new(),
            materials: builtin_material_defs(),
            custom_pbr_layers: Vec::new(),
            custom_pbr_large_layers: Vec::new(),
            custom_pbr_huge_layers: Vec::new(),
            custom_pbr_slots: [u32::MAX; 256],
            custom_pbr_emissive: [[0.0; 4]; 256],
            custom_pbr_scale: [1.0; 256],
            custom_pbr_layout: [DEFAULT_LAYOUT; 256],
            custom_pbr_alloc: [u32::MAX; 256],
            custom_pbr_free: Vec::new(),
            custom_pbr_revision: 0,
            custom_pbr_layer_revs: Vec::new(),
            custom_pbr_large_layer_revs: Vec::new(),
            custom_pbr_huge_layer_revs: Vec::new(),
            warnings: Vec::new(),
            mesh_textures_revision: 0,
            large_mesh_textures: Vec::new(),
            large_mesh_textures_revision: 0,
            large_texture_capacity: LARGE_MESH_TEXTURE_LAYERS,
            mesh_texture_kinds: Vec::new(),
            large_mesh_texture_kinds: Vec::new(),
            mesh_materials: vec![bytemuck::Zeroable::zeroed()],
            mesh_materials_revision: 0,
            huge_mesh_textures: Vec::new(),
            huge_mesh_texture_kinds: Vec::new(),
            huge_mesh_textures_revision: 0,
            huge_texture_capacity: HUGE_MESH_TEXTURE_LAYERS,
            texture_budget: DEFAULT_TEXTURE_BUDGET,
            texture_overflow: crate::TextureOverflow::Demote,
            custom_sprite_kinds: Vec::new(),
            custom_decals: Vec::new(),
            vfx_revision: 0,
            frame_state: crate::frame_cache::FrameStateCell::default(),
            omm_pyramids: Default::default(),
            mesh_material_slots: Default::default(),
        }
    }

    /// A registry with nothing in it, not even the built-in meshes and materials: a placeholder for
    /// moving a registry out of a struct (`std::mem::replace`). Not meant for rendering.
    pub fn empty() -> Self {
        Self {
            root_dir: None,
            meshes: Vec::new(),
            mesh_lookup: HashMap::new(),
            handle_uid: crate::mesh_handle::next_registry_uid(),
            mesh_groups: HashMap::new(),
            retired_meshes: HashMap::new(),
            shadow_proxies: HashMap::new(),
            secondary_proxies: HashMap::new(),
            mesh_lods: HashMap::new(),
            ordered_bvh: HashMap::new(),
            mesh_textures: Vec::new(),
            materials: Vec::new(),
            custom_pbr_layers: Vec::new(),
            custom_pbr_large_layers: Vec::new(),
            custom_pbr_huge_layers: Vec::new(),
            custom_pbr_slots: [u32::MAX; 256],
            custom_pbr_emissive: [[0.0; 4]; 256],
            custom_pbr_scale: [1.0; 256],
            custom_pbr_layout: [DEFAULT_LAYOUT; 256],
            custom_pbr_alloc: [u32::MAX; 256],
            custom_pbr_free: Vec::new(),
            custom_pbr_revision: 0,
            custom_pbr_layer_revs: Vec::new(),
            custom_pbr_large_layer_revs: Vec::new(),
            custom_pbr_huge_layer_revs: Vec::new(),
            warnings: Vec::new(),
            mesh_textures_revision: 0,
            large_mesh_textures: Vec::new(),
            large_mesh_textures_revision: 0,
            large_texture_capacity: LARGE_MESH_TEXTURE_LAYERS,
            mesh_texture_kinds: Vec::new(),
            large_mesh_texture_kinds: Vec::new(),
            mesh_materials: vec![bytemuck::Zeroable::zeroed()],
            mesh_materials_revision: 0,
            huge_mesh_textures: Vec::new(),
            huge_mesh_texture_kinds: Vec::new(),
            huge_mesh_textures_revision: 0,
            huge_texture_capacity: HUGE_MESH_TEXTURE_LAYERS,
            texture_budget: DEFAULT_TEXTURE_BUDGET,
            texture_overflow: crate::TextureOverflow::Demote,
            custom_sprite_kinds: Vec::new(),
            custom_decals: Vec::new(),
            vfx_revision: 0,
            frame_state: crate::frame_cache::FrameStateCell::default(),
            omm_pyramids: Default::default(),
            mesh_material_slots: Default::default(),
        }
    }

    fn warn(&mut self, msg: String) {
        eprintln!("manifold-assets: warning: {msg}");
        self.warnings.push(msg);
    }

    /// Why a `1024` / `2048` layer does not fit its class array, naming the setter that raises it.
    fn class_full_reason(&self, class: MeshTexClass) -> String {
        match class {
            MeshTexClass::Huge => format!(
                "the 2048 array is full ({} layers; raise it with AssetRegistry::set_huge_texture_capacity)",
                self.huge_texture_capacity
            ),
            _ => format!(
                "the 1024 array is full ({} layers; raise it with AssetRegistry::set_large_texture_capacity)",
                self.large_texture_capacity
            ),
        }
    }

    /// Why a layer does not fit [`AssetRegistry::texture_budget`], naming its setter.
    fn budget_used_reason(&self) -> String {
        format!(
            "the texture budget of {} MiB is used (raise it with AssetRegistry::set_texture_budget)",
            self.texture_budget / (1 << 20)
        )
    }

    /// Load from `assets_dir`: every `.glb`/`.gltf` in `assets/meshes/` (replacing a built-in
    /// mesh of the same id), every mesh recipe in `assets/recipes/meshes/` (a recipe may replace a
    /// built-in mesh only when it says `replace_builtin = true`), and every custom PBR override in
    /// `assets/textures/custom/`. Files that fail to load, and anything beyond the texture-layer
    /// limits, are skipped with a warning in [`AssetRegistry::warnings`].
    pub fn load_from_dir(assets_dir: &Path) -> Self {
        let mut reg = Self::builtin_starter();
        reg.root_dir = Some(assets_dir.to_path_buf());

        // Optional `assets/assets.toml` metadata so custom `.glb` models keep their exact
        // sizing / origin options, category and description.
        let manifest_mesh_meta: HashMap<String, MeshManifestEntry> = match crate::catalog_io::read_manifest(assets_dir)
        {
            Ok(m) => m.map(|m| m.meshes.into_iter().map(|e| (e.id.clone(), e)).collect()).unwrap_or_default(),
            Err(e) => {
                reg.warn(e);
                HashMap::new()
            }
        };

        // Mesh recipes are compiled first: `asset build` writes both `meshes/<id>.glb` and
        // `recipes/meshes/<id>.toml`, and the recipe wins, so the `.glb` of an id that a recipe
        // provides is not loaded (its texture layers would stay in the arrays unused). A recipe
        // that fails to compile or is skipped leaves its `.glb` in place.
        #[allow(clippy::type_complexity, reason = "used once, here; an alias would only move the type")]
        let mut compiled_recipes: Vec<(PathBuf, Result<(MeshAsset, bool), String>)> = Vec::new();
        if let Ok(entries) = fs::read_dir(assets_dir.join("recipes/meshes")) {
            let mut rpaths: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
                .collect();
            rpaths.sort();
            for rpath in rpaths {
                let compiled = fs::read_to_string(&rpath)
                    .map_err(|e| e.to_string())
                    .and_then(|raw| toml::from_str::<crate::forge::MeshRecipe>(&raw).map_err(|e| e.to_string()))
                    .and_then(|recipe| {
                        let replace = recipe.replace_builtin;
                        recipe.compile_in(assets_dir).map(|m| (m, replace))
                    });
                compiled_recipes.push((rpath, compiled));
            }
        }
        let recipe_ids: std::collections::HashSet<String> = compiled_recipes
            .iter()
            .filter_map(|(_, c)| c.as_ref().ok())
            .filter(|(m, replace)| *replace || !crate::forge::is_builtin_id(crate::forge::BuiltinKind::Mesh, &m.id))
            .map(|(m, _)| m.id.clone())
            .collect();

        let meshes_dir = assets_dir.join("meshes");
        if let Ok(entries) = fs::read_dir(&meshes_dir) {
            let mut paths: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf"))
                })
                .collect();
            paths.sort();

            for path in paths {
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()).map(str::to_string) else {
                    continue;
                };
                if recipe_ids.contains(&stem) {
                    continue;
                }
                for w in manifest_mesh_meta.get(&stem).map(|e| e.import_warnings()).unwrap_or_default() {
                    reg.warn(format!("assets.toml: {w}"));
                }
                // Without a manifest entry: the built-in mesh this file replaces, else the
                // custom-mesh defaults. An entry's empty category or description falls back too.
                let fallback = reg
                    .mesh(&stem)
                    .map(|m| (m.target_height, m.category.clone(), m.description.clone()))
                    .unwrap_or_else(|| (0.85, "custom".into(), format!("Custom glTF mesh '{stem}'")));
                let (options, cat, desc) = match manifest_mesh_meta.get(&stem) {
                    Some(e) => (
                        e.import_options(fallback.0),
                        if e.category.is_empty() { fallback.1 } else { e.category.clone() },
                        if e.description.is_empty() { fallback.2 } else { e.description.clone() },
                    ),
                    None => (MeshImportOptions::target_height(fallback.0), fallback.1, fallback.2),
                };
                match load_gltf_path_split_with_report(&stem, &path, &options) {
                    Ok((mut chunks, report)) => {
                        for loaded in &mut chunks {
                            loaded.category = cat.clone();
                            loaded.description = desc.clone();
                        }
                        if let Some(entry) = manifest_mesh_meta.get(&stem)
                            && !entry.materials.is_empty()
                        {
                            for (ci, loaded) in chunks.iter_mut().enumerate() {
                                let warnings = apply_material_keys(loaded, &entry.materials);
                                if ci == 0 {
                                    for w in warnings {
                                        reg.warn(format!("assets.toml: {w}"));
                                    }
                                }
                            }
                        }
                        for line in report.problems() {
                            reg.warn(format!("mesh '{}': {line}", path.display()));
                        }
                        if let Err(e) = reg.add_mesh_group(&stem, chunks, true) {
                            reg.warn(format!("mesh '{}': {e}", path.display()));
                        }
                    }
                    Err(e) => reg.warn(format!("skipped mesh '{}': {e}", path.display())),
                }
            }
        }

        // Wire any split mesh groups recorded in `assets/assets.toml` (`group = "<slug>"`) whose
        // pre-split `<slug>__k.glb` chunks were loaded above.
        {
            let mut grouped: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
            for entry in manifest_mesh_meta.values() {
                if let Some(group_id) = entry.group.as_deref().filter(|s| !s.is_empty())
                    && reg.mesh(&entry.id).is_some()
                {
                    grouped.entry(group_id.to_string()).or_default().push(entry.id.clone());
                }
            }
            for (group_id, mut chunk_ids) in grouped {
                chunk_ids.sort_by(|a, b| {
                    let suffix_num =
                        |s: &str| s.rsplit_once("__").and_then(|(_, n)| n.parse::<usize>().ok()).unwrap_or(usize::MAX);
                    suffix_num(a).cmp(&suffix_num(b)).then_with(|| a.cmp(b))
                });
                let _ = reg.register_mesh_group(group_id, chunk_ids);
            }
        }

        // Auto-compile any declarative mesh recipes in `assets/recipes/meshes/*.toml` so editing a
        // recipe TOML updates live animated geometry immediately with zero manual build step!
        // (Compiled above, before the `.glb` files.)
        {
            for (rpath, compiled) in compiled_recipes {
                match compiled {
                    Ok((mesh, replace_builtin)) => {
                        if !replace_builtin && crate::forge::is_builtin_id(crate::forge::BuiltinKind::Mesh, &mesh.id) {
                            reg.warn(format!(
                                "skipped recipe '{}': '{}' is a built-in mesh (set replace_builtin = true to replace it)",
                                rpath.display(),
                                mesh.id
                            ));
                            continue;
                        }
                        if let Err(e) = reg.add_mesh(mesh, true) {
                            reg.warn(format!("recipe '{}': {e}", rpath.display()));
                        }
                    }
                    Err(e) => reg.warn(format!("skipped recipe '{}': {e}", rpath.display())),
                }
            }
        }

        // Auto-discover custom image-based PBR surface overrides in `assets/textures/custom/<slug>_albedo.png`!
        let custom_dir = assets_dir.join("textures/custom");
        if custom_dir.is_dir() {
            let mat_defs = reg.materials.clone();
            for def in &mat_defs {
                let alb_path = custom_dir.join(format!("{}_albedo.png", def.slug));
                if !alb_path.is_file() {
                    continue;
                }
                if (def.id as usize) >= 128 {
                    continue;
                }
                let Ok(albedo) = read_png_image(&alb_path) else {
                    reg.warn(format!("skipped unreadable '{}'", alb_path.display()));
                    continue;
                };
                let norm_path = custom_dir.join(format!("{}_normal.png", def.slug));
                let orm_path = custom_dir.join(format!("{}_orm.png", def.slug));
                let normal = if norm_path.is_file() { read_png_image(&norm_path).ok() } else { None };
                let orm = if orm_path.is_file() { read_png_image(&orm_path).ok() } else { None };
                let meta_path = custom_dir.join(format!("{}.toml", def.slug));
                let meta = match fs::read_to_string(&meta_path) {
                    Ok(raw) => {
                        if let Ok(table) = raw.parse::<toml::Table>() {
                            let mut unknown: Vec<&str> = table
                                .keys()
                                .map(String::as_str)
                                .filter(|k| !CUSTOM_SLOT_META_KEYS.contains(k))
                                .collect();
                            unknown.sort_unstable();
                            for k in unknown {
                                reg.warn(format!(
                                    "unknown key '{k}' in '{}' (valid: {})",
                                    meta_path.display(),
                                    CUSTOM_SLOT_META_KEYS.join(", ")
                                ));
                            }
                        }
                        match toml::from_str::<CustomSlotMeta>(&raw) {
                            Ok(m) => Some(m),
                            Err(e) => {
                                reg.warn(format!("ignored '{}': {e}", meta_path.display()));
                                None
                            }
                        }
                    }
                    Err(_) => None,
                };
                let world_uv = meta.as_ref().is_some_and(|m| m.world_uv);
                let scale = match meta.as_ref().map(|m| checked_slot_scale(m.scale, world_uv)) {
                    None => 1.0,
                    Some(Ok(s)) => {
                        if let Some(msg) = scale_seam_warning(s, world_uv) {
                            reg.warn(format!("'{}': {msg}", meta_path.display()));
                        }
                        s
                    }
                    Some(Err(e)) => {
                        reg.warn(format!("'{}': {e}; using 1.0 (one image per cell)", meta_path.display()));
                        1.0
                    }
                };
                let macro_strength = match meta.as_ref().map(|m| checked_macro_strength(m.macro_strength)) {
                    None => 0.0,
                    Some(Ok(v)) => {
                        if v > 0.0 && !world_uv {
                            reg.warn(format!("'{}': macro_strength needs world_uv", meta_path.display()));
                        }
                        v
                    }
                    Some(Err(e)) => {
                        reg.warn(format!("'{}': {e}; using 0.0", meta_path.display()));
                        0.0
                    }
                };
                let mut world_only = |key: &str, checked: Option<Result<f32, String>>| match checked {
                    None => 0.0,
                    Some(Ok(v)) => {
                        if v > 0.0 && !world_uv {
                            reg.warn(format!("'{}': {key} needs world_uv", meta_path.display()));
                        }
                        v
                    }
                    Some(Err(e)) => {
                        reg.warn(format!("'{}': {e}; using 0.0", meta_path.display()));
                        0.0
                    }
                };
                let anti_tiling = world_only("anti_tiling", meta.as_ref().map(|m| checked_anti_tiling(m.anti_tiling)));
                let macro_hue = world_only("macro_hue", meta.as_ref().map(|m| checked_macro_hue(m.macro_hue)));
                let scroll = match meta.as_ref().map(|m| checked_scroll(m.scroll)) {
                    None => [0.0; 2],
                    Some(Ok(v)) => v,
                    Some(Err(e)) => {
                        reg.warn(format!("'{}': {e}; using [0, 0]", meta_path.display()));
                        [0.0; 2]
                    }
                };
                if meta.as_ref().is_some_and(|m| m.triplanar) && !world_uv {
                    reg.warn(format!("'{}': triplanar needs world_uv", meta_path.display()));
                }
                let layout = meta
                    .as_ref()
                    .map(|m| SurfaceLayout {
                        normal_convention: m.normal_convention,
                        image_upright: m.image_upright,
                        world_uv: m.world_uv,
                        macro_strength,
                        anti_tiling,
                        scroll,
                        macro_hue,
                        triplanar: m.triplanar && world_uv,
                    })
                    .unwrap_or(DEFAULT_LAYOUT);
                let (e, s) = meta.map(|m| (m.emissive, m.emissive_strength)).unwrap_or(([0.0; 3], 1.0));
                let emissive = [e[0] * s, e[1] * s, e[2] * s, 1.0];
                if let Err(e) = reg.put_override_images(
                    def.id,
                    &def.slug,
                    &albedo,
                    normal.as_ref(),
                    orm.as_ref(),
                    def.roughness,
                    def.metallic,
                    emissive,
                    scale,
                    layout,
                    crate::TextureOverflow::Demote,
                ) {
                    reg.warn(format!("skipped custom PBR override '{}': {e}", def.slug));
                }
            }
            // Maps whose name matches no material slot are never used: say so.
            if let Ok(rd) = fs::read_dir(&custom_dir) {
                let mut names: Vec<String> = rd
                    .flatten()
                    .filter_map(|e| e.file_name().to_str().map(str::to_string))
                    .filter_map(|n| n.strip_suffix("_albedo.png").map(str::to_string))
                    .filter(|slug| !mat_defs.iter().any(|d| &d.slug == slug))
                    .collect();
                names.sort();
                for slug in names {
                    reg.warn(format!(
                        "'textures/custom/{slug}_albedo.png' matches no built-in material slot and is not used"
                    ));
                }
            }
        }
        reg.load_custom_vfx(assets_dir);

        // LOD chains and ray proxies of `assets.toml`, once every mesh they may name is loaded
        // (in id order, so the warnings come out the same every run).
        let mut linked: Vec<&MeshManifestEntry> = manifest_mesh_meta
            .values()
            .filter(|e| {
                !e.lods.is_empty() || e.shadow_proxy.is_some() || e.secondary_proxy.is_some() || e.ordered_bvh.is_some()
            })
            .collect();
        linked.sort_by(|a, b| a.id.cmp(&b.id));
        for entry in linked {
            let mut problems = Vec::new();
            if !entry.lods.is_empty() {
                problems.extend(reg.set_mesh_lods(&entry.id, &entry.lods).err());
            }
            if let Some(proxy) = entry.shadow_proxy.as_deref() {
                problems.extend(reg.set_shadow_proxy(&entry.id, Some(proxy)).err());
            }
            if let Some(proxy) = entry.secondary_proxy.as_deref() {
                problems.extend(reg.set_secondary_proxy(&entry.id, Some(proxy)).err());
            }
            if entry.ordered_bvh.is_some() {
                problems.extend(reg.set_ordered_bvh(&entry.id, entry.ordered_bvh).err());
            }
            for problem in problems {
                reg.warn(format!("assets.toml: mesh '{}': {problem} (key ignored)", entry.id));
            }
        }
        reg
    }

    pub fn mesh(&self, id: &str) -> Option<&MeshAsset> {
        let &idx = self.mesh_lookup.get(id)?;
        self.meshes.get(idx)
    }

    /// Duration in seconds of an animation clip of mesh `mesh_id`: the clip called `clip`, or
    /// clip 0 (what plays by default) for `None`. `None` when the mesh is unknown, has no such
    /// clip, or has no clips at all. `anim_time` values wrap to this length. For more
    /// (`clip_count`, `clip_name`, `clip_index`) read the mesh with [`AssetRegistry::mesh`].
    pub fn clip_duration(&self, mesh_id: &str, clip: Option<&str>) -> Option<f32> {
        let mesh = self.mesh(mesh_id)?;
        let index = match clip {
            Some(name) => mesh.clip_index(name)?,
            None => 0,
        };
        mesh.animations.get(index).map(|c| c.duration)
    }

    pub fn mesh_index(&self, id: &str) -> Option<u16> {
        self.mesh_lookup.get(id).map(|&i| i as u16)
    }

    /// A `Copy` handle to mesh `id` of this registry (`None` for an unknown id), for code that
    /// names the same mesh every frame without building a `String` (`ExtraMesh::mesh`).
    pub fn mesh_handle(&self, id: &str) -> Option<crate::MeshHandle> {
        let &idx = self.mesh_lookup.get(id)?;
        Some(crate::MeshHandle { registry: self.handle_uid, index: idx as u32 })
    }

    /// The mesh `handle` names; `None` when the handle came from another registry (see
    /// [`crate::MeshHandle`]).
    pub fn mesh_by_handle(&self, handle: crate::MeshHandle) -> Option<&MeshAsset> {
        (handle.registry == self.handle_uid).then(|| self.meshes.get(handle.index())).flatten()
    }

    /// Chunk mesh ids registered under split group `id` (`<id>__0`, `<id>__1`, ...), or an empty
    /// slice when `id` is not a split group.
    pub fn mesh_group(&self, id: &str) -> &[String] {
        self.mesh_groups.get(id).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Register `group_id` as an alias expanding to `chunk_ids` in the frame builder. Every id in
    /// `chunk_ids` must already be present in the registry and `chunk_ids` must be non-empty.
    ///
    /// The group does not own its chunks' lifetime beyond what it was registered with: when a
    /// group (from [`AssetRegistry::add_mesh_group`]) that lists a chunk is replaced by one that
    /// does not, or by a single mesh, the chunk is freed (it leaves the registry), whichever
    /// aliases still name it.
    pub fn register_mesh_group(&mut self, group_id: impl Into<String>, chunk_ids: Vec<String>) -> Result<(), String> {
        let group_id = group_id.into();
        if chunk_ids.is_empty() {
            return Err(format!("mesh group '{group_id}' must contain at least one chunk"));
        }
        for cid in &chunk_ids {
            if !self.mesh_lookup.contains_key(cid) {
                return Err(format!("mesh group '{group_id}' references unknown chunk '{cid}'"));
            }
        }
        self.mesh_groups.insert(group_id, chunk_ids);
        Ok(())
    }

    /// Add one mesh or a split group of chunks (`<group_id>__0`, `<group_id>__1`, ...) to the
    /// registry.
    ///
    /// - When `chunks` has one mesh whose `id == group_id`, behaves like [`AssetRegistry::add_mesh`].
    /// - When `chunks` has multiple chunks (e.g. from [`crate::load_gltf_bytes_split_with_report`]),
    ///   registers every chunk (sharing chunk 0's uploaded GPU texture layers and material table
    ///   entries whenever chunks share identical `Arc` texture buffers and materials) and records
    ///   `group_id` in [`AssetRegistry::mesh_group`] so placements of `group_id` expand cleanly in
    ///   [`AssetRegistry::build_gpu_frame`].
    ///
    /// Replacing a group (`replace` is `true`) with fewer chunks, or with one mesh of the group's
    /// id, takes the chunks the new group no longer has out of the registry and gives back their
    /// material table entries ([`AssetRegistry::mesh`] no longer finds them).
    ///
    /// Errors: those of [`AssetRegistry::add_mesh`] for any chunk, or a chunk id or `group_id`
    /// that exists while `replace` is false. As with `add_mesh`, an error leaves the registry as it
    /// was: no chunk, layer, material table entry or group of the call stays, and a group or
    /// chunks it was to replace are kept.
    pub fn add_mesh_group(
        &mut self,
        group_id: impl Into<String>,
        chunks: Vec<MeshAsset>,
        replace: bool,
    ) -> Result<Vec<u16>, String> {
        let group_id = group_id.into();
        if chunks.is_empty() {
            return Err(format!("mesh group '{group_id}' must contain at least one mesh"));
        }
        if chunks.len() == 1 && chunks[0].id == group_id {
            let idx = self.add_mesh(chunks.into_iter().next().unwrap(), replace)?;
            return Ok(vec![idx]);
        }
        // Every chunk is checked before the first one is added (chunks that share chunk 0's
        // layers do not go through `add_mesh`).
        for c in &chunks {
            c.validate()?;
        }

        if !replace {
            if self.mesh_groups.contains_key(&group_id) || self.mesh_lookup.contains_key(&group_id) {
                return Err(format!("a mesh or group called '{group_id}' already exists"));
            }
            for c in &chunks {
                if self.mesh_lookup.contains_key(&c.id) {
                    return Err(format!("a mesh called '{}' already exists", c.id));
                }
            }
        }
        let new_meshes = chunks.iter().filter(|c| !self.mesh_lookup.contains_key(&c.id)).count();
        if self.meshes.len() + new_meshes > u16::MAX as usize {
            return Err("the registry holds the maximum of 65535 meshes".into());
        }

        // The layer checks of a chunk run against the registry as the chunks before it left it,
        // so they can fail only once earlier chunks are in: undo those then.
        let mut undo = GroupUndo::new(self, &chunks);
        let (indices, chunk_ids) = match self.add_group_chunks(chunks, replace, &mut undo) {
            Ok(added) => added,
            Err(e) => {
                undo.roll_back(self);
                return Err(e);
            }
        };

        if replace && let Some(old_idx) = self.mesh_lookup.remove(&group_id) {
            self.invalidate_mesh_geometry(old_idx);
            // The single mesh the group replaces leaves the registry: give its table entries back.
            if !indices.contains(&(old_idx as u16)) {
                let ids = std::mem::take(&mut self.meshes[old_idx].material_ids);
                self.release_mesh_materials(&ids);
                self.retired_meshes.insert(group_id.clone(), old_idx);
            }
        }
        // Chunks of a group this call replaced that the new group no longer has leave the registry.
        if let Some(old_chunks) = self.mesh_groups.insert(group_id, chunk_ids.clone()) {
            self.free_group_chunks(&old_chunks, &chunk_ids);
        }
        Ok(indices)
    }

    /// Take the chunks `old_chunks` of a replaced group, except the ids in `keep`, out of the
    /// registry and give back their material table entries (the meshes stay in
    /// [`AssetRegistry::meshes`] unused, like any replaced mesh's layers).
    fn free_group_chunks(&mut self, old_chunks: &[String], keep: &[String]) {
        for cid in old_chunks.iter().filter(|c| !keep.contains(c)) {
            if let Some(i) = self.mesh_lookup.remove(cid) {
                self.invalidate_mesh_geometry(i);
                let ids = std::mem::take(&mut self.meshes[i].material_ids);
                self.release_mesh_materials(&ids);
                self.retired_meshes.insert(cid.clone(), i);
            }
        }
    }

    /// Put a mesh whose id is not registered into [`AssetRegistry::meshes`]: in the slot a mesh of
    /// that id left, if one did, else at the end. Returns its index.
    fn place_new_mesh(&mut self, mesh: MeshAsset) -> usize {
        let i = match self.retired_meshes.remove(&mesh.id) {
            Some(i) => {
                self.invalidate_mesh_geometry(i);
                self.meshes[i] = mesh;
                i
            }
            None => {
                self.meshes.push(mesh);
                self.meshes.len() - 1
            }
        };
        self.mesh_lookup.insert(self.meshes[i].id.clone(), i);
        i
    }

    /// Register the chunks of [`AssetRegistry::add_mesh_group`] in order (chunk 0 through
    /// `add_mesh`, later chunks that share its layers and materials directly), handing every mesh
    /// they replace to `undo`. Returns their indices and ids.
    fn add_group_chunks(
        &mut self,
        chunks: Vec<MeshAsset>,
        replace: bool,
        undo: &mut GroupUndo,
    ) -> Result<(Vec<u16>, Vec<String>), String> {
        let mut iter = chunks.into_iter();
        let first = iter.next().unwrap();
        let orig_std: Vec<Arc<[u8]>> = first.textures.clone();
        let orig_large: Vec<Arc<[u8]>> = first.large_textures.clone();
        let orig_huge: Vec<Arc<[u8]>> = first.huge_textures.clone();
        let orig_mats = first.materials.clone();

        let first_id = first.id.clone();
        let (first_idx, old) = self.add_mesh_keeping_old(first, replace)?;
        undo.replaced(first_idx, old);
        let c0 = &self.meshes[first_idx as usize];
        let no_demotion = c0.textures.len() == orig_std.len()
            && c0.large_textures.len() == orig_large.len()
            && c0.huge_textures.len() == orig_huge.len();
        let shared_bases = (c0.tex_base, c0.large_tex_base, c0.huge_tex_base);
        let shared_mat_ids = c0.material_ids.clone();

        let mut indices = Vec::with_capacity(1 + iter.len());
        let mut chunk_ids = Vec::with_capacity(1 + iter.len());
        indices.push(first_idx);
        chunk_ids.push(first_id);

        let same_arcs =
            |a: &[Arc<[u8]>], b: &[Arc<[u8]>]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(x, y));

        for mut chunk in iter {
            let cid = chunk.id.clone();
            let shares_first = no_demotion
                && same_arcs(&chunk.textures, &orig_std)
                && same_arcs(&chunk.large_textures, &orig_large)
                && same_arcs(&chunk.huge_textures, &orig_huge)
                && chunk.materials == orig_mats;
            let idx = if shares_first {
                chunk.tex_base = shared_bases.0;
                chunk.large_tex_base = shared_bases.1;
                chunk.huge_tex_base = shared_bases.2;
                // The layer checks `add_mesh` runs, for this chunk's own triangles.
                self.check_flagged_shared_layers(&chunk)?;
                if chunk.textures.is_empty() {
                    self.check_shared_layers(&chunk, MeshTexClass::Standard)?;
                }
                if chunk.large_textures.is_empty() {
                    self.check_shared_layers(&chunk, MeshTexClass::Large)?;
                }
                if chunk.huge_textures.is_empty() {
                    self.check_shared_layers(&chunk, MeshTexClass::Huge)?;
                }
                self.warn_if_stale_clips(&chunk);
                chunk.material_ids = shared_mat_ids.clone();
                // Each chunk counts as a user of the entries it shares with chunk 0.
                for &id in &shared_mat_ids {
                    self.mesh_material_slots.retain(&self.mesh_materials, id);
                }
                chunk.rest_bvh = self.registry_rest_bvh(&chunk);
                let existing = self.mesh_lookup.get(&chunk.id).copied();
                match existing {
                    Some(i) => {
                        self.invalidate_mesh_geometry(i);
                        let old = std::mem::replace(&mut self.meshes[i], chunk);
                        self.release_mesh_materials(&old.material_ids);
                        undo.replaced(i as u16, Some(old));
                        i as u16
                    }
                    None => self.place_new_mesh(chunk) as u16,
                }
            } else {
                let (idx, old) = self.add_mesh_keeping_old(chunk, replace)?;
                undo.replaced(idx, old);
                idx
            };
            indices.push(idx);
            chunk_ids.push(cid);
        }
        Ok((indices, chunk_ids))
    }

    /// Import a glTF/GLB from memory, splitting oversized meshes automatically when
    /// `options.split` is `true`, and register the resulting mesh or split group under `id`.
    /// Returns the registered mesh ids (either `[id]` or `[id__0, id__1, ...]`) and the
    /// [`ImportReport`].
    pub fn import_gltf_bytes(
        &mut self,
        id: impl Into<String>,
        bytes: &[u8],
        options: &MeshImportOptions,
        replace: bool,
    ) -> Result<(Vec<String>, ImportReport), String> {
        let id = id.into();
        let (chunks, report) = load_gltf_bytes_split_with_report(&id, bytes, options)?;
        let ids: Vec<String> = chunks.iter().map(|c| c.id.clone()).collect();
        self.add_mesh_group(id, chunks, replace)?;
        Ok((ids, report))
    }

    /// Import a glTF/GLB from disk, splitting oversized meshes automatically when `options.split`
    /// is `true`, and register the resulting mesh or split group under `id`.
    pub fn import_gltf_path(
        &mut self,
        id: impl Into<String>,
        path: &Path,
        options: &MeshImportOptions,
        replace: bool,
    ) -> Result<(Vec<String>, ImportReport), String> {
        let id = id.into();
        let (chunks, report) = load_gltf_path_split_with_report(&id, path, options)?;
        let ids: Vec<String> = chunks.iter().map(|c| c.id.clone()).collect();
        self.add_mesh_group(id, chunks, replace)?;
        Ok((ids, report))
    }

    /// All registered meshes indexed by mesh index.
    ///
    /// Code inside `manifold-assets` that modifies a registered mesh's triangles or rest BVH
    /// outside [`AssetRegistry::add_mesh`] must call `invalidate_mesh_geometry` so the persistent
    /// static geometry pool drops the stale entry.
    pub fn meshes(&self) -> &[MeshAsset] {
        &self.meshes
    }

    /// Counter bumped whenever [`AssetRegistry::mesh_textures`] changes, so a renderer can tell
    /// when to upload the texture array again after a runtime [`AssetRegistry::add_mesh`] or
    /// [`AssetRegistry::add_texture_layer`].
    pub fn mesh_textures_revision(&self) -> u64 {
        self.mesh_textures_revision
    }

    /// Mark registry mesh `mesh`'s static pool entry dead so the next frame build appends its
    /// updated rest BVH, drop the emissive lights fitted to its old triangles and forget its cached
    /// poses. Must be called whenever a registered mesh's triangles or rest BVH change outside
    /// [`AssetRegistry::add_mesh`].
    pub(crate) fn invalidate_mesh_geometry(&self, mesh: usize) {
        let mut state = self.frame_state.lock();
        if state.pool.entry(mesh).is_some() {
            std::sync::Arc::make_mut(&mut state.pool).invalidate(mesh);
        }
        state.topologies.retain(|&(m, _), _| m != mesh);
        // A replace that only shares or keeps table entries changes no revision, so the fitted
        // lights of the mesh index must go here.
        state.emissive_cache.remove(&mesh);
        state.pose_cache.invalidate_mesh(mesh);
    }

    /// Counted work performed by the most recent [`AssetRegistry::build_gpu_frame`] /
    /// [`AssetRegistry::build_gpu_frame_with_clips`] call.
    pub fn frame_build_stats(&self) -> crate::FrameBuildStats {
        self.frame_state.lock().stats
    }

    /// Wall time of the most recent [`AssetRegistry::build_gpu_frame`] /
    /// [`AssetRegistry::build_gpu_frame_with_clips`] call, split by phase.
    pub fn frame_build_timings(&self) -> crate::FrameBuildTimings {
        self.frame_state.lock().timings
    }

    /// Most triangles the static-mesh pool keeps (default [`crate::DEFAULT_MESH_POOL_BUDGET_TRIS`]).
    /// Above it, frames drop pool entries no build has used in the last
    /// [`crate::CACHE_KEEP_BUILDS`] builds; entries in use are kept (with a warning). Set it to
    /// what your GPU binds, e.g. `manifold_render::mesh_buffer_capacity`, minus room for posed
    /// meshes. A value of `0` is clamped to `1`.
    pub fn set_mesh_pool_budget(&mut self, triangles: usize) {
        let st = self.frame_state.get_mut();
        st.pool_budget_tris = triangles.max(1);
        st.warned_pool_budget = false;
    }

    /// Current static-mesh pool triangle budget (see [`AssetRegistry::set_mesh_pool_budget`]).
    pub fn mesh_pool_budget(&self) -> usize {
        self.frame_state.lock().pool_budget_tris
    }

    /// Threads for posing animated meshes in [`AssetRegistry::build_gpu_frame`] /
    /// [`AssetRegistry::build_gpu_frame_with_clips`]: the calling thread and workers of one
    /// persistent pool shared by the process. `0` = automatic: one per
    /// [`crate::POSE_MIN_TRIS_PER_THREAD`] triangles to pose, capped at the core count and
    /// [`crate::MAX_POSE_THREADS`]. A build never uses more than [`crate::MAX_POSE_THREADS`]
    /// threads, so a larger count acts as that many. Frame contents are byte-identical regardless
    /// of thread count.
    pub fn set_pose_threads(&mut self, threads: usize) {
        self.frame_state.get_mut().pose_threads = threads;
    }

    /// Configured worker thread count for animated posing (`0` = automatic).
    pub fn pose_threads(&self) -> usize {
        self.frame_state.lock().pose_threads
    }

    /// Hand back a frame this registry built, once nothing reads it any more, so that the next
    /// [`AssetRegistry::build_gpu_frame`] / [`AssetRegistry::build_gpu_frame_with_clips`] writes
    /// into its allocations instead of making new ones. Optional: a frame that is simply dropped
    /// costs the next build a fresh allocation the size of its posed triangles (which the system
    /// has to page in again, about 0.6 ms for 77,000 posed triangles). Up to four frames
    /// are kept (one per split-screen view); a frame larger than
    /// [`AssetRegistry::mesh_pool_budget`] triangles is dropped.
    pub fn recycle_gpu_frame(&self, frame: MeshGpuFrame) {
        let mut state = self.frame_state.lock();
        if state.spare_frames.len() < crate::pose_pool::MAX_SPARE_FRAMES
            && frame.tris.capacity() <= state.pool_budget_tris
        {
            state.spare_frames.push(crate::pose_pool::emptied_for_reuse(frame));
        }
    }

    /// Triangles the frame builder holds between builds for animated meshes: the posed BVHs of
    /// the last [`crate::POSE_KEEP_BUILDS`] builds (a placement whose mesh, clip and wrapped time
    /// are unchanged reuses its pose instead of posing again) and spare buffers the next poses
    /// are written into. With everything moving that is about twice the posed triangles of one
    /// frame (96 bytes each), and the spare buffers shrink with the scene; never more than
    /// [`AssetRegistry::mesh_pool_budget`] (held apart from the static pool's own budget).
    pub fn pose_cache_tris(&self) -> usize {
        self.frame_state.lock().pose_cache.held_tris()
    }

    /// Current persistent static geometry pool shared by frames built from this registry.
    pub fn mesh_pool(&self) -> std::sync::Arc<crate::MeshPool> {
        self.frame_state.lock().pool.clone()
    }

    /// Add (or, with `replace`, replace) a mesh at runtime without going through files. The mesh's
    /// own [`MeshAsset::textures`] are appended to [`AssetRegistry::mesh_textures`] and its
    /// `tex_base` set to where they start, and likewise its [`MeshAsset::large_textures`] to
    /// [`AssetRegistry::large_mesh_textures`] (`large_tex_base`). Large layers beyond
    /// [`AssetRegistry::large_texture_capacity`] are reduced to `256x256` layers (area filter)
    /// with a warning in [`AssetRegistry::warnings`].
    ///
    /// **Shared layers.** A layer added once with [`AssetRegistry::add_texture_layer_of_kind`]
    /// (or its large / huge twin) can be used by any number of meshes: write
    /// [`crate::shared_layer`]`(word)` into the triangles
    /// ([`crate::PartBuilder::set_shared_texture`]) and into the layer fields of
    /// [`crate::MeshMaterial`]. Such a word names the registry layer as it is, whatever the mesh
    /// owns, so one mesh can own its leaf atlas and use a shared bark atlas of the same size.
    /// Cut-out triangles on shared `256` and `1024` layers get opacity micro-maps like those on
    /// own layers. Shared layers are not written by `export_glb` (the triangles export
    /// untextured).
    ///
    /// Older rule, still valid for words without the flag: for each array in which a mesh has no
    /// layers of its own it keeps that base (0 unless set by hand), and its triangles of that
    /// class name existing GPU layers by index plus that base. (A mesh whose large layers are
    /// reduced to `256x256` layers owns `256x256` layers from then on, so unflagged words of that
    /// class then mean its own layers.)
    /// Returns the mesh index.
    ///
    /// Errors: the id exists and `replace` is false; the texture layers would exceed
    /// [`MAX_MESH_TEXTURE_LAYERS`]; a layer has the wrong size; a triangle names a layer that
    /// does not exist; more than 65 535 meshes; a non-finite vertex position, texture
    /// coordinate, colour or tangent, triangle `metallic` or `alpha_cutoff`, node transform,
    /// clip key, skin value or normalisation, or a rest pose that overflows
    /// ([`MeshAsset::validate`]; the error names the mesh and the part and vertex or triangle,
    /// node or clip). An error leaves the registry as it was. Layers of
    /// a replaced mesh stay in the arrays (unused).
    ///
    /// A mesh whose clips were changed by hand after it was finished
    /// ([`MeshAsset::needs_refresh`]) is added with its rest BVH rebuilt for its current clips and
    /// a warning in [`AssetRegistry::warnings`]; its size and grounding stay as they were (call
    /// [`MeshAsset::refresh`], or add clips with [`MeshAsset::add_animation`], to measure again).
    ///
    /// **Material table.** Each material that needs one gets an entry of
    /// [`AssetRegistry::mesh_materials`] (1,023 usable). Materials with identical records
    /// (same factors, flags and absolute layer words, so untextured materials and materials on
    /// shared layers) share one entry across meshes, and a replaced mesh gives its entries back
    /// for reuse (at a full table, in time for its replacement's new materials; a mesh that
    /// replaces a split group of its id takes every chunk of the group out and gives theirs back);
    /// [`AssetRegistry::mesh_material_slots_used`] reports the count. A material that
    /// finds the table full renders without its maps, with a warning.
    pub fn add_mesh(&mut self, mesh: MeshAsset, replace: bool) -> Result<u16, String> {
        // A split group this mesh replaces (same id as the group) loses all its chunks.
        let old_group = if replace { self.mesh_groups.get(&mesh.id).cloned() } else { None };
        let idx = self.add_mesh_keeping_old(mesh, replace).map(|(idx, _)| idx)?;
        if let Some(old_chunks) = old_group {
            self.free_group_chunks(&old_chunks, &[]);
        }
        Ok(idx)
    }

    /// [`AssetRegistry::add_mesh`], also handing back the mesh it replaced (whose
    /// `material_ids` may have been cut down to the entries its replacement shares).
    fn add_mesh_keeping_old(&mut self, mut mesh: MeshAsset, replace: bool) -> Result<(u16, Option<MeshAsset>), String> {
        let existing = self.mesh_lookup.get(&mesh.id).copied();
        if existing.is_some() && !replace {
            return Err(format!("a mesh called '{}' already exists", mesh.id));
        }
        mesh.validate()?;
        if existing.is_none() && self.meshes.len() >= u16::MAX as usize {
            return Err("the registry holds the maximum of 65535 meshes".into());
        }
        if let Some(bad) = mesh.huge_textures.iter().find(|t| t.len() != HUGE_MESH_TEX_BYTES) {
            return Err(format!(
                "mesh '{}' has a huge texture layer of {} bytes (expected 2048x2048 RGBA8)",
                mesh.id,
                bad.len()
            ));
        }
        if let Some(bad) = mesh.large_textures.iter().find(|t| t.len() != LARGE_MESH_TEX_BYTES) {
            return Err(format!(
                "mesh '{}' has a large texture layer of {} bytes (expected 1024x1024 RGBA8)",
                mesh.id,
                bad.len()
            ));
        }
        if let Some(bad) = mesh.textures.iter().find(|t| t.len() != crate::gltf_mesh::MESH_TEX_BYTES) {
            return Err(format!(
                "mesh '{}' has a texture layer of {} bytes (expected 256x256 RGBA8)",
                mesh.id,
                bad.len()
            ));
        }
        self.check_flagged_shared_layers(&mesh)?;
        let has_own_layers =
            !mesh.textures.is_empty() || !mesh.large_textures.is_empty() || !mesh.huge_textures.is_empty();
        if !has_own_layers {
            self.check_shared_layers(&mesh, MeshTexClass::Standard)?;
            self.check_shared_layers(&mesh, MeshTexClass::Large)?;
            self.check_shared_layers(&mesh, MeshTexClass::Huge)?;
        } else {
            let (mut small_kinds, mut large_kinds, mut huge_kinds) = mesh.texture_kinds();
            let mut large_descs: Vec<String> = (0..mesh.large_textures.len())
                .map(|i| describe_mesh_layer(&mesh, MeshTexClass::Large.word(i as u32)))
                .collect();
            let huge_descs: Vec<String> = (0..mesh.huge_textures.len())
                .map(|i| describe_mesh_layer(&mesh, MeshTexClass::Huge.word(i as u32)))
                .collect();

            // 1. Cut-out rule: any huge layer used by a triangle with alpha_cutoff > 0 demotes to 1024.
            let mut cutout_huge = vec![false; mesh.huge_textures.len()];
            for t in mesh.parts.iter().flat_map(|p| p.tris.iter()) {
                if t.alpha_cutoff > 0.0 && mesh_tex_class(t.tex_layer) == Some(MeshTexClass::Huge) {
                    let i = mesh_tex_index(t.tex_layer) as usize;
                    if let Some(flag) = cutout_huge.get_mut(i) {
                        *flag = true;
                    }
                }
            }

            let base_bytes = self.texture_bytes();
            let mut pending_bytes = 0u64;
            let mut admission_warnings: Vec<String> = Vec::new();

            // 2. Huge (2048) layers in order: keep within huge capacity & texture budget, else demote to 1024.
            if !mesh.huge_textures.is_empty() {
                let old_huge = std::mem::take(&mut mesh.huge_textures);
                let mut new_huge: Vec<Arc<[u8]>> = Vec::new();
                let mut new_huge_kinds: Vec<crate::MeshLayerKind> = Vec::new();
                let mut huge_remap = vec![0u32; old_huge.len()];
                for (i, rgba) in old_huge.into_iter().enumerate() {
                    let kind = huge_kinds.get(i).copied().unwrap_or(crate::MeshLayerKind::Colour);
                    let what = &huge_descs[i];
                    let reason = if cutout_huge[i] {
                        Some("cut-out layers stay at 1024 or below".to_string())
                    } else if self.huge_mesh_textures.len() + self.custom_pbr_huge_layers.len() + new_huge.len()
                        >= self.huge_texture_capacity
                    {
                        Some(self.class_full_reason(MeshTexClass::Huge))
                    } else if base_bytes + pending_bytes + MeshTexClass::Huge.bytes_with_mips() > self.texture_budget {
                        Some(self.budget_used_reason())
                    } else {
                        None
                    };
                    if let Some(reason) = reason {
                        let reduced =
                            Arc::from(reduce_layer_of_kind(&rgba, HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_SIZE, kind));
                        let new_idx = mesh.large_textures.len() as u32;
                        mesh.large_textures.push(reduced);
                        large_kinds.push(kind);
                        large_descs.push(what.clone());
                        huge_remap[i] = MeshTexClass::Large.word(new_idx);
                        admission_warnings
                            .push(format!("mesh '{}': {what} 2048x2048 stored at 1024x1024: {reason}", mesh.id));
                    } else {
                        let new_idx = new_huge.len() as u32;
                        new_huge.push(rgba);
                        new_huge_kinds.push(kind);
                        pending_bytes += MeshTexClass::Huge.bytes_with_mips();
                        huge_remap[i] = MeshTexClass::Huge.word(new_idx);
                    }
                }
                rewrite_mesh_layer_words(&mut mesh, MeshTexClass::Huge, &huge_remap);
                mesh.huge_textures = new_huge;
                huge_kinds = new_huge_kinds;
            }

            // 3. Large (1024) layers in order (original + just demoted from 2048): keep within large
            //    capacity & texture budget, else demote to 256.
            if !mesh.large_textures.is_empty() {
                let old_large = std::mem::take(&mut mesh.large_textures);
                let mut new_large: Vec<Arc<[u8]>> = Vec::new();
                let mut new_large_kinds: Vec<crate::MeshLayerKind> = Vec::new();
                let mut large_remap = vec![0u32; old_large.len()];
                for (i, rgba) in old_large.into_iter().enumerate() {
                    let kind = large_kinds.get(i).copied().unwrap_or(crate::MeshLayerKind::Colour);
                    let what = &large_descs[i];
                    let reason = if self.large_mesh_textures.len()
                        + self.custom_pbr_large_layers.len()
                        + new_large.len()
                        >= self.large_texture_capacity
                    {
                        Some(self.class_full_reason(MeshTexClass::Large))
                    } else if base_bytes + pending_bytes + MeshTexClass::Large.bytes_with_mips() > self.texture_budget {
                        Some(self.budget_used_reason())
                    } else {
                        None
                    };
                    if let Some(reason) = reason {
                        let reduced = Arc::from(resample_layer_of_kind(
                            LARGE_MESH_TEX_SIZE,
                            LARGE_MESH_TEX_SIZE,
                            &rgba,
                            crate::bvh::MESH_TEX_SIZE,
                            kind,
                        ));
                        let new_idx = mesh.textures.len() as u32;
                        mesh.textures.push(reduced);
                        small_kinds.push(kind);
                        large_remap[i] = MeshTexClass::Standard.word(new_idx);
                        admission_warnings
                            .push(format!("mesh '{}': {what} 1024x1024 stored at 256x256: {reason}", mesh.id));
                    } else {
                        let new_idx = new_large.len() as u32;
                        new_large.push(rgba);
                        new_large_kinds.push(kind);
                        pending_bytes += MeshTexClass::Large.bytes_with_mips();
                        large_remap[i] = MeshTexClass::Large.word(new_idx);
                    }
                }
                rewrite_mesh_layer_words(&mut mesh, MeshTexClass::Large, &large_remap);
                mesh.large_textures = new_large;
                large_kinds = new_large_kinds;
            }

            // 4. Standard (256) layers: bounded only by MAX_MESH_TEXTURE_LAYERS (never refused by budget).
            let used_std = self.mesh_textures.len() + self.custom_pbr_layers.len();
            if used_std + mesh.textures.len() > MAX_MESH_TEXTURE_LAYERS {
                return Err(format!(
                    "mesh '{}' needs {} texture layers but only {} of {MAX_MESH_TEXTURE_LAYERS} are free",
                    mesh.id,
                    mesh.textures.len(),
                    MAX_MESH_TEXTURE_LAYERS.saturating_sub(used_std)
                ));
            }
            if mesh.textures.is_empty() {
                self.check_shared_layers(&mesh, MeshTexClass::Standard)?;
            } else {
                mesh.tex_base = self.mesh_textures.len() as u32;
            }
            if mesh.large_textures.is_empty() {
                self.check_shared_layers(&mesh, MeshTexClass::Large)?;
            } else {
                mesh.large_tex_base = self.large_mesh_textures.len() as u32;
            }
            if mesh.huge_textures.is_empty() {
                self.check_shared_layers(&mesh, MeshTexClass::Huge)?;
            } else {
                mesh.huge_tex_base = self.huge_mesh_textures.len() as u32;
            }

            for w in admission_warnings {
                self.warn(w);
            }
            if !mesh.textures.is_empty() {
                self.mesh_texture_kinds.resize(self.mesh_textures.len(), crate::MeshLayerKind::Colour);
                self.mesh_texture_kinds.extend(small_kinds);
                self.mesh_textures.extend(mesh.textures.iter().cloned());
                self.mesh_textures_revision += 1;
            }
            if !mesh.large_textures.is_empty() {
                self.large_mesh_texture_kinds.resize(self.large_mesh_textures.len(), crate::MeshLayerKind::Colour);
                self.large_mesh_texture_kinds.extend(large_kinds);
                self.large_mesh_textures.extend(mesh.large_textures.iter().cloned());
                self.large_mesh_textures_revision += 1;
            }
            if !mesh.huge_textures.is_empty() {
                self.huge_mesh_texture_kinds.resize(self.huge_mesh_textures.len(), crate::MeshLayerKind::Colour);
                self.huge_mesh_texture_kinds.extend(huge_kinds);
                self.huge_mesh_textures.extend(mesh.huge_textures.iter().cloned());
                self.huge_mesh_textures_revision += 1;
            }
        }
        // Assign registry-wide GPU mesh material table entries (entry 0 = none).
        // Identical records share one entry; entries freed by replaced meshes are used first.
        let mut assigned_ids = false;
        let mut pushed_materials = false;
        let mut mat_ids = Vec::with_capacity(mesh.materials.len());
        let mut overflow_warnings: Vec<String> = Vec::new();
        let records: Vec<Option<crate::GpuMeshMaterial>> = mesh
            .materials
            .iter()
            .map(|m| m.needs_table_entry().then(|| m.to_gpu(|w| mesh.absolute_layer(w))))
            .collect();
        let mut made_room = false;
        for (mat, record) in mesh.materials.iter().zip(&records) {
            let see_through = (mat.transmission.is_finite() && mat.transmission > 0.0)
                || (mat.translucency.is_finite() && mat.translucency > 0.0);
            if mat.subsurface != crate::mesh_material::SubsurfaceClass::None && see_through {
                overflow_warnings.push(format!(
                    "mesh '{}': material '{}' sets subsurface = {:?} together with transmission or translucency; the subsurface class is ignored (it applies to opaque materials only)",
                    mesh.id, mat.name, mat.subsurface
                ));
            }
            if let Some(gpu) = *record {
                let mut got = self.mesh_material_slots.acquire(&mut self.mesh_materials, gpu);
                if got.is_none()
                    && !made_room
                    && let Some(i) = existing
                {
                    // Full table: the mesh being replaced gives back first what its replacement
                    // does not use, so its new materials can take those entries.
                    made_room = true;
                    self.release_replaced_mesh_materials(i, &records);
                    got = self.mesh_material_slots.acquire(&mut self.mesh_materials, gpu);
                }
                if let Some((id, changed)) = got {
                    mat_ids.push(id);
                    assigned_ids = true;
                    pushed_materials |= changed;
                } else {
                    overflow_warnings.push(format!(
                        "mesh '{}': material '{}' did not fit the mesh material table ({} entries); it renders without its maps",
                        mesh.id,
                        mat.name,
                        crate::MESH_MATERIAL_COUNT - 1
                    ));
                    mat_ids.push(0);
                }
            } else {
                mat_ids.push(0);
            }
        }
        for w in overflow_warnings {
            self.warn(w);
        }
        mesh.material_ids = mat_ids;
        if pushed_materials {
            self.mesh_materials_revision += 1;
        }
        let stale_clips = self.warn_if_stale_clips(&mesh);
        let textured_cutout = mesh
            .parts
            .iter()
            .flat_map(|p| p.tris.iter())
            .any(|t| t.alpha_cutoff > 0.0 && t.tex_layer != crate::NO_MESH_TEX);
        let masked_material = mesh.materials.iter().any(|m| !m.casts_shadow || !m.visible_to_secondary);
        if has_own_layers || assigned_ids || textured_cutout || stale_clips || masked_material {
            // The cached rest pose holds absolute layers, material ids, per-material ray-mask
            // bits, the opacity micro-maps of cut-out triangles (read from the registry's layers,
            // own and shared) and the pose of the clips the mesh was finished with: rebuild it.
            mesh.rest_bvh = self.registry_rest_bvh(&mesh);
        }
        if replace {
            self.mesh_groups.remove(&mesh.id);
        }
        let (idx, old) = match existing {
            Some(i) => {
                self.invalidate_mesh_geometry(i);
                // The new mesh took its entries first, so materials it kept stay where they are.
                let old = std::mem::replace(&mut self.meshes[i], mesh);
                self.release_mesh_materials(&old.material_ids);
                (i, Some(old))
            }
            None => (self.place_new_mesh(mesh), None),
        };
        Ok((idx as u16, old))
    }

    /// Warn when `mesh`'s clips or skin were changed by hand after it was finished
    /// ([`MeshAsset::needs_refresh`]); `true` when they were (its rest BVH must be rebuilt).
    fn warn_if_stale_clips(&mut self, mesh: &MeshAsset) -> bool {
        let stale = mesh.needs_refresh();
        if stale {
            self.warn(format!(
                "mesh '{}': its animation clips or skin changed after it was finished; the rest BVH was rebuilt for them, but the size and grounding still come from the old ones (use MeshAsset::add_animation, or call MeshAsset::refresh() after editing)",
                mesh.id
            ));
        }
        stale
    }

    /// Give back the material table entries a mesh that left the registry held.
    fn release_mesh_materials(&mut self, ids: &[u16]) {
        let mut freed = false;
        for &id in ids {
            freed |= self.mesh_material_slots.release(&mut self.mesh_materials, id);
        }
        if freed {
            self.mesh_materials_revision += 1;
        }
    }

    /// Before registered mesh `i` is replaced, give back its entries whose records are not among
    /// `kept` (its replacement's records); the rest stay with it until the replace, so the
    /// replacement finds them where they are.
    fn release_replaced_mesh_materials(&mut self, i: usize, kept: &[Option<crate::GpuMeshMaterial>]) {
        let old = std::mem::take(&mut self.meshes[i].material_ids);
        let (release, keep): (Vec<u16>, Vec<u16>) = old.into_iter().partition(|&id| {
            // Compared byte for byte, as the table's lookup compares records.
            let record = self.mesh_materials.get(id as usize).map(bytemuck::bytes_of);
            !kept.iter().flatten().any(|r| Some(bytemuck::bytes_of(r)) == record)
        });
        self.meshes[i].material_ids = keep;
        self.release_mesh_materials(&release);
    }

    /// Number of [`AssetRegistry::mesh_materials`] entries in use, out of
    /// [`crate::MESH_MATERIAL_COUNT`]` - 1` (entry 0 means "no material"; entries freed by
    /// replaced meshes are not counted).
    pub fn mesh_material_slots_used(&self) -> usize {
        self.mesh_material_slots.used(&self.mesh_materials)
    }

    /// Rest-pose BVH of `mesh` (bases and material ids already assigned) with opacity micro-maps
    /// read from this registry's layers.
    fn registry_rest_bvh(&mut self, mesh: &MeshAsset) -> crate::BuiltBvh {
        let src = crate::opacity_micromap::LayerSource {
            std: &self.mesh_textures,
            std_kinds: &self.mesh_texture_kinds,
            large: &self.large_mesh_textures,
            large_kinds: &self.large_mesh_texture_kinds,
        };
        mesh.compute_rest_bvh_with(&src, &mut self.omm_pyramids)
    }

    /// Recompute the opacity micro-maps of registered mesh `mesh_id` (and of every chunk when it
    /// is a split group) from the registry's current layers. Call it after replacing the pixels of
    /// a layer that cut-out triangles of the mesh use (an entry of
    /// [`AssetRegistry::mesh_textures`] or [`AssetRegistry::large_mesh_textures`]): the words
    /// decide cut-outs without a texel fetch, so stale ones draw the old outline. Returns `false`
    /// for an unknown id.
    pub fn refresh_mesh_micromaps(&mut self, mesh_id: &str) -> bool {
        let indices: Vec<usize> = match self.mesh_groups.get(mesh_id) {
            Some(chunks) => chunks.iter().filter_map(|c| self.mesh_lookup.get(c).copied()).collect(),
            None => self.mesh_lookup.get(mesh_id).copied().into_iter().collect(),
        };
        if indices.is_empty() {
            return false;
        }
        for i in indices {
            let rebuilt = {
                let src = crate::opacity_micromap::LayerSource {
                    std: &self.mesh_textures,
                    std_kinds: &self.mesh_texture_kinds,
                    large: &self.large_mesh_textures,
                    large_kinds: &self.large_mesh_texture_kinds,
                };
                self.meshes[i].compute_rest_bvh_with(&src, &mut self.omm_pyramids)
            };
            self.meshes[i].rest_bvh = rebuilt;
            self.invalidate_mesh_geometry(i);
        }
        true
    }

    /// Shadow proxy for `mesh_id`: with `Some(proxy_id)`, every placement of the mesh that casts
    /// shadows is drawn without shadows and `proxy_id` is placed at the same pose, seen only by
    /// shadow rays ([`crate::bvh::RayMask::SHADOW_ONLY`]). `None` removes it. Errors: either id
    /// unknown, or `proxy_id == mesh_id`. A proxy's own proxy is not followed.
    pub fn set_shadow_proxy(&mut self, mesh_id: &str, proxy_id: Option<&str>) -> Result<(), String> {
        let Some(&idx) = self.mesh_lookup.get(mesh_id) else {
            return Err(format!("unknown mesh '{mesh_id}'"));
        };
        match proxy_id {
            None => {
                self.shadow_proxies.remove(&idx);
                Ok(())
            }
            Some(pid) => {
                if pid == mesh_id {
                    return Err(format!("mesh '{mesh_id}' cannot be its own shadow proxy"));
                }
                let Some(&pidx) = self.mesh_lookup.get(pid) else {
                    return Err(format!("unknown shadow proxy mesh '{pid}'"));
                };
                self.shadow_proxies.insert(idx, pidx);
                Ok(())
            }
        }
    }

    /// Shadow proxy mesh id registered for `mesh_id`, if any.
    pub fn shadow_proxy(&self, mesh_id: &str) -> Option<&str> {
        let &idx = self.mesh_lookup.get(mesh_id)?;
        let &pidx = self.shadow_proxies.get(&idx)?;
        self.meshes.get(pidx).map(|m| m.id.as_str())
    }

    /// Error when a triangle or material of `mesh` names, with [`crate::shared_layer`], a registry
    /// layer that does not exist, or a triangle uses such a huge layer with an alpha cut-off.
    fn check_flagged_shared_layers(&self, mesh: &MeshAsset) -> Result<(), String> {
        let check = |word: u32, what: &str| -> Result<(), String> {
            if !is_shared_layer(word) {
                return Ok(());
            }
            let index = shared_layer_index(word) as usize;
            let (have, kind) = match mesh_tex_class(word) {
                Some(MeshTexClass::Standard) => (self.mesh_textures.len(), ""),
                Some(MeshTexClass::Large) => (self.large_mesh_textures.len(), "large "),
                Some(MeshTexClass::Huge) => (self.huge_mesh_textures.len(), "huge "),
                None => return Ok(()),
            };
            if index >= have {
                return Err(format!(
                    "mesh '{}': {what} uses shared {kind}texture layer {index} but only {have} {kind}layers exist",
                    mesh.id
                ));
            }
            Ok(())
        };
        for t in mesh.parts.iter().flat_map(|p| p.tris.iter()) {
            check(t.tex_layer, "a triangle")?;
            if t.alpha_cutoff > 0.0
                && is_shared_layer(t.tex_layer)
                && mesh_tex_class(t.tex_layer) == Some(MeshTexClass::Huge)
            {
                return Err(format!(
                    "mesh '{}' uses a huge (2048x2048) texture layer on an alpha-cutout triangle (cut-out layers stay at 1024 or below)",
                    mesh.id
                ));
            }
        }
        for m in &mesh.materials {
            let what = format!("material '{}'", m.name);
            for word in [m.base_layer, m.normal_layer, m.orm_layer, m.emissive_layer] {
                check(word, &what)?;
            }
        }
        Ok(())
    }

    /// Secondary-ray proxy for `mesh_id`: with `Some(proxy_id)`, every placement of the mesh that
    /// secondary rays see is hidden from them ([`crate::bvh::RayMask::secondary`] off) and
    /// `proxy_id` is placed at the same pose, seen only by reflection, GI, near-field,
    /// transmission and probe rays ([`crate::bvh::RayMask::SECONDARY_ONLY`]), with the placement's
    /// tint and opacity. A cheap stand-in (a few opaque boxes, one alpha card) keeps an expensive
    /// mesh in water reflections and bounce light without those rays walking its full detail.
    /// When the mesh's shadow proxy is the same mesh, one proxy placement serves both
    /// ([`crate::bvh::RayMask::NO_PRIMARY`]). `None` removes it. Errors: either id unknown, or
    /// `proxy_id == mesh_id`. A proxy's own proxy is not followed. A proxied placement is not
    /// extracted as an emissive area light.
    pub fn set_secondary_proxy(&mut self, mesh_id: &str, proxy_id: Option<&str>) -> Result<(), String> {
        let Some(&idx) = self.mesh_lookup.get(mesh_id) else {
            return Err(format!("unknown mesh '{mesh_id}'"));
        };
        match proxy_id {
            None => {
                self.secondary_proxies.remove(&idx);
                Ok(())
            }
            Some(pid) => {
                if pid == mesh_id {
                    return Err(format!("mesh '{mesh_id}' cannot be its own secondary proxy"));
                }
                let Some(&pidx) = self.mesh_lookup.get(pid) else {
                    return Err(format!("unknown secondary proxy mesh '{pid}'"));
                };
                self.secondary_proxies.insert(idx, pidx);
                Ok(())
            }
        }
    }

    /// Secondary-ray proxy mesh id registered for `mesh_id`, if any.
    pub fn secondary_proxy(&self, mesh_id: &str) -> Option<&str> {
        let &idx = self.mesh_lookup.get(mesh_id)?;
        let &pidx = self.secondary_proxies.get(&idx)?;
        self.meshes.get(pidx).map(|m| m.id.as_str())
    }

    /// LOD chain of `mesh_id`: from each level's `distance` (cells from the view's camera) on,
    /// that level's mesh is drawn instead of `mesh_id`, until the next level's distance. An
    /// impostor is simply the last level (a mesh of a few alpha cards). An empty list removes the
    /// chain. `GameSession` applies the chain to NPCs, actors and `extra_meshes`
    /// ([`AssetRegistry::lod_mesh`] does the lookup for other callers); the frame builder itself
    /// places exactly the mesh a [`MeshPlacement`] names.
    ///
    /// Errors (nothing is changed): an unknown id, a level naming `mesh_id` itself, a distance
    /// that is not a positive finite number, distances not strictly ascending, or more than
    /// [`crate::MAX_MESH_LODS`] levels. A level's own chain is not followed.
    pub fn set_mesh_lods(&mut self, mesh_id: &str, lods: &[crate::MeshLod]) -> Result<(), String> {
        let Some(&idx) = self.mesh_lookup.get(mesh_id) else {
            return Err(format!("unknown mesh '{mesh_id}'"));
        };
        if lods.len() > crate::MAX_MESH_LODS {
            return Err(format!(
                "mesh '{mesh_id}': {} LOD levels, at most {} are allowed",
                lods.len(),
                crate::MAX_MESH_LODS
            ));
        }
        let mut chain = Vec::with_capacity(lods.len());
        let mut prev = 0.0f32;
        for lod in lods {
            if lod.mesh == mesh_id {
                return Err(format!("mesh '{mesh_id}' cannot be its own LOD"));
            }
            let Some(&lidx) = self.mesh_lookup.get(lod.mesh.as_str()) else {
                return Err(format!("mesh '{mesh_id}': unknown LOD mesh '{}'", lod.mesh));
            };
            if !(lod.distance.is_finite() && lod.distance > 0.0) {
                return Err(format!(
                    "mesh '{mesh_id}': LOD '{}' distance {} is not a positive number",
                    lod.mesh, lod.distance
                ));
            }
            if lod.distance <= prev {
                return Err(format!(
                    "mesh '{mesh_id}': LOD '{}' distance {} is not above the previous level's {prev}",
                    lod.mesh, lod.distance
                ));
            }
            prev = lod.distance;
            chain.push((lod.distance, lidx));
        }
        if chain.is_empty() {
            self.mesh_lods.remove(&idx);
        } else {
            self.mesh_lods.insert(idx, chain);
        }
        Ok(())
    }

    /// The LOD chain registered for `mesh_id` (empty when it has none or is unknown).
    pub fn mesh_lods(&self, mesh_id: &str) -> Vec<crate::MeshLod> {
        let chain = self.mesh_lookup.get(mesh_id).and_then(|idx| self.mesh_lods.get(idx));
        chain
            .into_iter()
            .flatten()
            .filter_map(|&(distance, i)| Some(crate::MeshLod { mesh: self.meshes.get(i)?.id.clone(), distance }))
            .collect()
    }

    /// The mesh to draw for `mesh` seen from `distance` cells away: `mesh` itself without a chain
    /// or nearer than its first level, else the level that applies. `distance: None` means
    /// "farther than anything measured" and gives the last level.
    pub fn lod_mesh<'a>(&'a self, mesh: &'a MeshAsset, distance: Option<f32>) -> &'a MeshAsset {
        let chain = self.mesh_lookup.get(mesh.id.as_str()).and_then(|idx| self.mesh_lods.get(idx));
        let Some(chain) = chain else {
            return mesh;
        };
        crate::mesh_lod::lod_level(chain.iter().map(|&(d, _)| d), distance)
            .and_then(|level| self.meshes.get(chain[level].1))
            .unwrap_or(mesh)
    }

    /// Direction-ordered BVH of `mesh_id` ([`crate::bvh_ordered`]): `Some(true)` / `Some(false)`
    /// force it on or off, `None` restores the default, which orders the BVH of a static mesh
    /// that has alpha cut-out triangles (foliage cards), where rays cross many overlapping boxes.
    /// An ordered BVH lets a ray reach the near side of the mesh first whatever its direction,
    /// for eight times the mesh's BVH nodes in memory (32 bytes each), sixteen times for the
    /// default layout of a mesh whose cut-out cards have transparent areas (the boxes are also
    /// clipped to the opaque part, [`crate::bvh_clip::CLIPPED_BVH_COPIES`]); animated meshes and trees
    /// with more than [`crate::bvh_ordered::ORDERED_BVH_MAX_NODES`] nodes are never ordered.
    /// Takes effect in the next frame built. Error: an unknown id.
    pub fn set_ordered_bvh(&mut self, mesh_id: &str, ordered: Option<bool>) -> Result<(), String> {
        let Some(&idx) = self.mesh_lookup.get(mesh_id) else {
            return Err(format!("unknown mesh '{mesh_id}'"));
        };
        let before = self.ordered_bvh.get(&idx).copied();
        match ordered {
            Some(on) => self.ordered_bvh.insert(idx, on),
            None => self.ordered_bvh.remove(&idx),
        };
        if before != ordered {
            // The pooled copy of the mesh's nodes has the old layout.
            self.invalidate_mesh_geometry(idx);
        }
        Ok(())
    }

    /// Whether the rest BVH `bvh` of mesh `idx` goes into the pool direction-ordered.
    fn wants_ordered_bvh(&self, idx: usize, bvh: &crate::bvh::BuiltBvh) -> bool {
        match self.ordered_bvh.get(&idx) {
            Some(&forced) => forced,
            None => bvh.tris.iter().any(|t| t.alpha_cutoff() > 0.0),
        }
    }

    /// Whether `mesh` has a LOD chain.
    pub fn has_mesh_lods(&self, mesh: &MeshAsset) -> bool {
        self.mesh_lookup.get(mesh.id.as_str()).is_some_and(|idx| self.mesh_lods.contains_key(idx))
    }

    /// The largest distance of any registered LOD level (`0.0` without chains): how far a caller
    /// has to measure to pick every level.
    pub fn max_lod_distance(&self) -> f32 {
        self.mesh_lods.values().filter_map(|c| c.last()).map(|&(d, _)| d).fold(0.0, f32::max)
    }

    /// Error when a triangle of `mesh` names a layer of `class` (relative to the mesh's base for
    /// that class) that the registry does not hold, or uses a shared huge layer on an alpha-cutout
    /// triangle. Words made with [`crate::shared_layer`] are checked by
    /// `check_flagged_shared_layers` instead.
    fn check_shared_layers(&self, mesh: &MeshAsset, class: MeshTexClass) -> Result<(), String> {
        if class == MeshTexClass::Huge
            && mesh
                .parts
                .iter()
                .flat_map(|p| p.tris.iter())
                .any(|t| t.alpha_cutoff > 0.0 && mesh_tex_class(t.tex_layer) == Some(MeshTexClass::Huge))
        {
            return Err(format!(
                "mesh '{}' uses a huge (2048x2048) texture layer on an alpha-cutout triangle (cut-out layers stay at 1024 or below)",
                mesh.id
            ));
        }
        let base = match class {
            MeshTexClass::Standard => mesh.tex_base as u64,
            MeshTexClass::Large => mesh.large_tex_base as u64,
            MeshTexClass::Huge => mesh.huge_tex_base as u64,
        };
        let used = mesh
            .parts
            .iter()
            .flat_map(|p| p.tris.iter())
            .filter(|t| mesh_tex_class(t.tex_layer) == Some(class) && !is_shared_layer(t.tex_layer))
            .map(|t| mesh_tex_index(t.tex_layer) as u64 + base)
            .max();
        let (have, kind) = match class {
            MeshTexClass::Standard => (self.mesh_textures.len(), ""),
            MeshTexClass::Large => (self.large_mesh_textures.len(), "large "),
            MeshTexClass::Huge => (self.huge_mesh_textures.len(), "huge "),
        };
        match used {
            Some(l) if l >= have as u64 => {
                Err(format!("mesh '{}' uses {kind}texture layer {l} but only {have} {kind}layers exist", mesh.id))
            }
            _ => Ok(()),
        }
    }

    /// Append one `256x256` RGBA8 colour layer to the GPU mesh texture array and return its layer
    /// index ([`AssetRegistry::add_texture_layer_of_kind`] with [`crate::MeshLayerKind::Colour`]).
    pub fn add_texture_layer(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        self.add_texture_layer_of_kind(rgba, crate::MeshLayerKind::Colour)
    }

    /// Append one `256x256` RGBA8 layer holding `kind` to the GPU mesh texture array and return
    /// its layer word (the plain layer index). The kind decides how the renderer filters the
    /// layer into mips: [`crate::MeshLayerKind::Colour`] (base colour, emissive) in linear light,
    /// [`crate::MeshLayerKind::Normal`] as vectors with the mean length in alpha (Toksvig), and
    /// [`crate::MeshLayerKind::Data`] (ORM) byte by byte. The bytes are stored as given: a normal
    /// layer holds unit vectors in `rgb` and `255` in alpha (alpha is the length of the mean, so a
    /// smaller value reads as a rougher surface).
    ///
    /// The layer belongs to no mesh. Any number of meshes name it with
    /// [`crate::shared_layer`]`(word)` in their triangles ([`crate::PartBuilder::set_shared_texture`])
    /// and materials, next to layers of their own. Errors: wrong byte size, or the array is full.
    pub fn add_texture_layer_of_kind(&mut self, rgba: Vec<u8>, kind: crate::MeshLayerKind) -> Result<u32, String> {
        if rgba.len() != crate::gltf_mesh::MESH_TEX_BYTES {
            return Err(format!(
                "texture layers must be 256x256 RGBA8 ({} bytes), got {} bytes",
                crate::gltf_mesh::MESH_TEX_BYTES,
                rgba.len()
            ));
        }
        if self.mesh_textures.len() + self.custom_pbr_layers.len() >= MAX_MESH_TEXTURE_LAYERS {
            return Err(format!("all {MAX_MESH_TEXTURE_LAYERS} mesh texture layers are in use"));
        }
        self.mesh_texture_kinds.resize(self.mesh_textures.len(), crate::MeshLayerKind::Colour);
        self.mesh_texture_kinds.push(kind);
        self.mesh_textures.push(Arc::from(rgba));
        self.mesh_textures_revision += 1;
        Ok((self.mesh_textures.len() - 1) as u32)
    }

    /// Append one `1024x1024` RGBA8 colour layer to the large mesh texture array
    /// ([`AssetRegistry::add_large_texture_layer_of_kind`] with [`crate::MeshLayerKind::Colour`])
    /// and return the value a triangle's `tex_layer` should hold: the layer index with
    /// [`crate::mesh_texture::MESH_TEX_LARGE_BIT`] set. When the large array is at
    /// [`AssetRegistry::large_texture_capacity`], the picture is reduced to a `256x256` layer
    /// instead (area filter, with a warning in [`AssetRegistry::warnings`]) and that layer's
    /// plain index is returned (a new `256x256` layer of its own; test the result with
    /// [`crate::is_large_layer`] to see which it was). Under
    /// [`crate::TextureOverflow::Error`] ([`AssetRegistry::set_texture_overflow`]), and always
    /// with [`AssetRegistry::try_add_large_texture_layer`], a full array or a used-up
    /// [`AssetRegistry::texture_budget`] is an error instead and nothing is stored. Errors: wrong
    /// byte size, or no room in either array.
    pub fn add_large_texture_layer(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        self.add_large_texture_layer_of_kind(rgba, crate::MeshLayerKind::Colour)
    }

    /// [`AssetRegistry::add_texture_layer_of_kind`] for one `1024x1024` RGBA8 layer of the large
    /// array. Returns the layer word (class bits and index): use it as returned, because a layer
    /// that did not fit the large array or the texture budget is reduced to a `256x256` layer with
    /// the filter of its kind (a normal layer stays a normal layer, with the mean length in alpha)
    /// and the word then names that layer. Under [`crate::TextureOverflow::Error`] that is an error
    /// instead and nothing is stored.
    pub fn add_large_texture_layer_of_kind(
        &mut self,
        rgba: Vec<u8>,
        kind: crate::MeshLayerKind,
    ) -> Result<u32, String> {
        self.add_large_texture_layer_with(rgba, kind, self.texture_overflow)
    }

    pub(crate) fn add_large_texture_layer_with(
        &mut self,
        rgba: Vec<u8>,
        kind: crate::MeshLayerKind,
        overflow: crate::TextureOverflow,
    ) -> Result<u32, String> {
        if rgba.len() != LARGE_MESH_TEX_BYTES {
            return Err(format!(
                "large texture layers must be 1024x1024 RGBA8 ({LARGE_MESH_TEX_BYTES} bytes), got {} bytes",
                rgba.len()
            ));
        }
        if self.large_mesh_textures.len() + self.custom_pbr_large_layers.len() < self.large_texture_capacity
            && self.texture_bytes() + MeshTexClass::Large.bytes_with_mips() <= self.texture_budget
        {
            self.large_mesh_texture_kinds.resize(self.large_mesh_textures.len(), crate::MeshLayerKind::Colour);
            self.large_mesh_texture_kinds.push(kind);
            self.large_mesh_textures.push(Arc::from(rgba));
            self.large_mesh_textures_revision += 1;
            return Ok(MeshTexClass::Large.word((self.large_mesh_textures.len() - 1) as u32));
        }
        let reason =
            if self.large_mesh_textures.len() + self.custom_pbr_large_layers.len() >= self.large_texture_capacity {
                self.class_full_reason(MeshTexClass::Large)
            } else {
                self.budget_used_reason()
            };
        if overflow == crate::TextureOverflow::Error {
            return Err(format!("large texture layer 1024x1024 not stored: {reason}"));
        }
        let small =
            resample_layer_of_kind(LARGE_MESH_TEX_SIZE, LARGE_MESH_TEX_SIZE, &rgba, crate::bvh::MESH_TEX_SIZE, kind);
        let layer = self.add_texture_layer_of_kind(small, kind)?;
        self.warn(format!("large texture layer 1024x1024 stored at 256x256 (layer {layer}): {reason}"));
        Ok(layer)
    }

    /// Append one `2048x2048` RGBA8 colour layer to the huge mesh texture array and return its
    /// class-`11` layer word ([`AssetRegistry::add_huge_texture_layer_of_kind`] with
    /// [`crate::MeshLayerKind::Colour`]). Demotes to `1024x1024` (and `256x256` if needed) with
    /// warnings when the huge array capacity or texture budget would be exceeded; under
    /// [`crate::TextureOverflow::Error`], and always with
    /// [`AssetRegistry::try_add_huge_texture_layer`], that is an error and nothing is stored.
    pub fn add_huge_texture_layer(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        self.add_huge_texture_layer_of_kind(rgba, crate::MeshLayerKind::Colour)
    }

    /// [`AssetRegistry::add_texture_layer_of_kind`] for one `2048x2048` RGBA8 layer of the huge
    /// array. A layer that does not fit is reduced to `1024x1024` (and `256x256` if needed) with
    /// the filter of its kind and a warning (an error, with nothing stored, under
    /// [`crate::TextureOverflow::Error`]); use the returned word. Huge layers cannot be used on
    /// alpha-cut-out triangles.
    pub fn add_huge_texture_layer_of_kind(&mut self, rgba: Vec<u8>, kind: crate::MeshLayerKind) -> Result<u32, String> {
        self.add_huge_texture_layer_with(rgba, kind, self.texture_overflow)
    }

    pub(crate) fn add_huge_texture_layer_with(
        &mut self,
        rgba: Vec<u8>,
        kind: crate::MeshLayerKind,
        overflow: crate::TextureOverflow,
    ) -> Result<u32, String> {
        if rgba.len() != HUGE_MESH_TEX_BYTES {
            return Err(format!(
                "huge texture layers must be 2048x2048 RGBA8 ({HUGE_MESH_TEX_BYTES} bytes), got {} bytes",
                rgba.len()
            ));
        }
        if self.huge_mesh_textures.len() + self.custom_pbr_huge_layers.len() < self.huge_texture_capacity
            && self.texture_bytes() + MeshTexClass::Huge.bytes_with_mips() <= self.texture_budget
        {
            self.huge_mesh_texture_kinds.resize(self.huge_mesh_textures.len(), crate::MeshLayerKind::Colour);
            self.huge_mesh_texture_kinds.push(kind);
            self.huge_mesh_textures.push(Arc::from(rgba));
            self.huge_mesh_textures_revision += 1;
            return Ok(MeshTexClass::Huge.word((self.huge_mesh_textures.len() - 1) as u32));
        }
        let reason = if self.huge_mesh_textures.len() + self.custom_pbr_huge_layers.len() >= self.huge_texture_capacity
        {
            self.class_full_reason(MeshTexClass::Huge)
        } else {
            self.budget_used_reason()
        };
        if overflow == crate::TextureOverflow::Error {
            return Err(format!("huge texture layer 2048x2048 not stored: {reason}"));
        }
        self.warn(format!("huge texture layer 2048x2048 stored at 1024x1024: {reason}"));
        let large = reduce_layer_of_kind(&rgba, HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_SIZE, kind);
        self.add_large_texture_layer_with(large, kind, overflow)
    }

    /// Set the kind of the registry layer `word` (a layer word as the `add_*_texture_layer`
    /// functions return it), for a layer whose kind was not given when it was added. A layer the
    /// renderer has already uploaded keeps its old mips until the next full upload (a level load,
    /// or `Renderer::upload_mesh_assets`), because the per-frame upload only appends layers.
    /// Errors: `word` names no layer of the registry.
    pub fn set_mesh_layer_kind(&mut self, word: u32, kind: crate::MeshLayerKind) -> Result<(), String> {
        let index = mesh_tex_index(word) as usize;
        let (kinds, have, revision) = match mesh_tex_class(word) {
            Some(MeshTexClass::Standard) => {
                (&mut self.mesh_texture_kinds, self.mesh_textures.len(), &mut self.mesh_textures_revision)
            }
            Some(MeshTexClass::Large) => (
                &mut self.large_mesh_texture_kinds,
                self.large_mesh_textures.len(),
                &mut self.large_mesh_textures_revision,
            ),
            Some(MeshTexClass::Huge) => (
                &mut self.huge_mesh_texture_kinds,
                self.huge_mesh_textures.len(),
                &mut self.huge_mesh_textures_revision,
            ),
            None => return Err(format!("layer word {word:#010x} names no texture layer")),
        };
        if index >= have {
            return Err(format!("texture layer {index} does not exist (the array holds {have} layers)"));
        }
        if kinds.len() < have {
            kinds.resize(have, crate::MeshLayerKind::Colour);
        }
        if kinds[index] != kind {
            kinds[index] = kind;
            *revision += 1;
        }
        Ok(())
    }

    /// Override material `slot` (`0..=254`) with images, in this registry only (a built-in slot
    /// changes for this registry, not for other games or registries). Native sizes above `256`
    /// enter the `1024` or `2048` texture-pool class (`custom_pbr_large_layers` /
    /// `custom_pbr_huge_layers`), demoting with a warning if the class capacity or
    /// [`AssetRegistry::texture_budget`] would be exceeded (an error under
    /// [`crate::TextureOverflow::Error`]; [`AssetRegistry::material_override_side`] tells what a
    /// slot got); re-setting a slot reuses its layers.
    /// Overrides set on `GameSession::assets` last for that session; set them on
    /// `LevelManager::assets_mut()` to keep them across level loads. Errors: slot 255; no free
    /// layers (`MAX_CUSTOM_PBR_LAYERS`); an image with zero size or whose `rgba` length is not
    /// `width * height * 4`; non-finite `emissive`, a negative or non-finite `emissive_strength`; a
    /// `scale` outside `[0.001, 1]` (or `[0.001, 64]` with `world_uv`); a `macro_strength`,
    /// `anti_tiling` or `macro_hue` outside `[0, 1]`; a `scroll` component that is not finite or
    /// beyond `+-MAX_OVERRIDE_SCROLL`. On an error the registry is unchanged.
    ///
    /// `macro_strength`, `anti_tiling` and `macro_hue` act on world-UV slots only: set above `0` on
    /// a slot without `world_uv` they do nothing, and the call adds a warning for each to
    /// [`AssetRegistry::warnings`] (of the form `material slot N: macro_strength needs world_uv and
    /// is ignored`) and still succeeds, as a side-car file does.
    ///
    /// Game ids (`GAME_MATERIAL_FIRST..=254`) can be any cell's `floor_mat`, `wall_mat` or
    /// `ceil_mat` (not a per-edge `EdgeVisuals::wall_mat`, which takes built-in ids only);
    /// without an override they render with built-in material 127's look and metallic 0 (a game id
    /// never takes a built-in material's metallic; with an override and no ORM map it is roughness
    /// 0.8, metallic 0, so an ORM map is only needed for per-texel values). The renderer picks a
    /// change up on the app's next frame (`Renderer::sync_material_overrides`), writing only this
    /// slot's three layers.
    pub fn set_material_override(&mut self, slot: u8, o: MaterialOverride) -> Result<(), String> {
        if slot == manifold_core::consts::mat::SKY {
            return Err(format!("material slot {slot} is the sky and cannot be overridden"));
        }
        check_override_image("albedo", &o.albedo)?;
        if let Some(n) = &o.normal {
            check_override_image("normal", n)?;
        }
        if let Some(orm) = &o.orm {
            check_override_image("ORM", orm)?;
        }
        if !o.emissive.iter().all(|e| e.is_finite()) {
            return Err(format!("emissive {:?} is not finite", o.emissive));
        }
        if !o.emissive_strength.is_finite() || o.emissive_strength < 0.0 {
            return Err(format!("emissive_strength {} is negative or not finite", o.emissive_strength));
        }
        let scale = checked_slot_scale(o.scale, o.world_uv)?;
        let macro_strength = checked_macro_strength(o.macro_strength)?;
        let anti_tiling = checked_anti_tiling(o.anti_tiling)?;
        let scroll = checked_scroll(o.scroll)?;
        let macro_hue = checked_macro_hue(o.macro_hue)?;
        if o.triplanar && !o.world_uv {
            return Err("triplanar needs world_uv".into());
        }
        let own = self.materials.iter().find(|d| d.id == slot && slot < GAME_MATERIAL_FIRST);
        let (default_rough, default_metal) = own.map(|d| (d.roughness, d.metallic)).unwrap_or((0.8, 0.0));
        let (e, s) = (o.emissive, o.emissive_strength);
        let layout = SurfaceLayout {
            normal_convention: o.normal_convention,
            image_upright: o.image_upright,
            world_uv: o.world_uv,
            macro_strength,
            anti_tiling,
            scroll,
            macro_hue,
            triplanar: o.triplanar,
        };
        let label = format!("slot {slot}");
        self.put_override_images(
            slot,
            &label,
            &o.albedo,
            o.normal.as_ref(),
            o.orm.as_ref(),
            default_rough,
            default_metal,
            [e[0] * s, e[1] * s, e[2] * s, 1.0],
            scale,
            layout,
            self.texture_overflow,
        )
        .map_err(|e| format!("material slot {slot}: {e}"))?;
        // As for side-car files: the world-UV-only fields do nothing on a cell-local slot.
        if !o.world_uv {
            for (key, v) in [
                ("macro_strength", macro_strength),
                ("anti_tiling", anti_tiling),
                ("macro_hue", macro_hue),
            ] {
                if v > 0.0 {
                    self.warn(format!("material slot {slot}: {key} needs world_uv and is ignored"));
                }
            }
        }
        Ok(())
    }

    /// Back to the procedural material; `false` when the slot had no override. Its layers stay
    /// allocated: the next `set_material_override` of that slot, or of any slot without layers,
    /// reuses them (unless the game has since pointed another slot's `custom_pbr_slots` entry at
    /// them).
    pub fn clear_material_override(&mut self, slot: u8) -> bool {
        let s = slot as usize;
        if self.custom_pbr_slots[s] == u32::MAX {
            return false;
        }
        self.custom_pbr_slots[s] = u32::MAX;
        self.custom_pbr_emissive[s] = [0.0; 4];
        self.custom_pbr_scale[s] = 1.0;
        self.custom_pbr_layout[s] = DEFAULT_LAYOUT;
        self.custom_pbr_revision = next_custom_pbr_revision();
        true
    }

    /// Changes whenever overrides change (load, set, clear, migrate). Values come from one
    /// process-wide counter, so two registries that differ never report the same value. Direct
    /// edits of the public `custom_pbr_*` fields do not change it.
    pub fn custom_pbr_revision(&self) -> u64 {
        self.custom_pbr_revision
    }

    /// One entry per `custom_pbr_layers` (`256`) layer: the revision at which it was last written
    /// (the list is shorter or longer than the layers when a game edited them directly; the next
    /// `set_material_override` stamps them all again).
    pub fn custom_pbr_layer_revisions(&self) -> &[u64] {
        &self.custom_pbr_layer_revs
    }

    /// One entry per `custom_pbr_large_layers` (`1024`) layer: the revision at which it was last
    /// written.
    pub fn custom_pbr_large_layer_revisions(&self) -> &[u64] {
        &self.custom_pbr_large_layer_revs
    }

    /// One entry per `custom_pbr_huge_layers` (`2048`) layer: the revision at which it was last
    /// written.
    pub fn custom_pbr_huge_layer_revisions(&self) -> &[u64] {
        &self.custom_pbr_huge_layer_revs
    }

    /// `true` when this registry holds any custom PBR override layers (in any pool class) or any
    /// enabled slot in `custom_pbr_slots`.
    pub fn has_material_overrides(&self) -> bool {
        !self.custom_pbr_layers.is_empty()
            || !self.custom_pbr_large_layers.is_empty()
            || !self.custom_pbr_huge_layers.is_empty()
            || self.custom_pbr_slots.iter().any(|&s| s != u32::MAX)
    }

    /// Look up the `(albedo, normal, orm, side)` RGBA8 slices of override layer word `word` (from
    /// `custom_pbr_slots[id]`) across all three pool classes (`256`, `1024`, `2048`), or `None`
    /// when `word` is `NO_MESH_TEX` or out of bounds.
    pub fn custom_pbr_layer_slices(&self, word: u32) -> Option<CustomPbrLayerSlices<'_>> {
        let class = mesh_tex_class(word)?;
        let base = mesh_tex_index(word) as usize;
        let end = base.checked_add(2)?;
        match class {
            MeshTexClass::Standard => {
                if end >= self.custom_pbr_layers.len() {
                    return None;
                }
                Some((
                    self.custom_pbr_layers[base].as_slice(),
                    self.custom_pbr_layers[base + 1].as_slice(),
                    self.custom_pbr_layers[base + 2].as_slice(),
                    class.side(),
                ))
            }
            MeshTexClass::Large => {
                if end >= self.custom_pbr_large_layers.len() {
                    return None;
                }
                Some((
                    self.custom_pbr_large_layers[base].as_ref(),
                    self.custom_pbr_large_layers[base + 1].as_ref(),
                    self.custom_pbr_large_layers[base + 2].as_ref(),
                    class.side(),
                ))
            }
            MeshTexClass::Huge => {
                if end >= self.custom_pbr_huge_layers.len() {
                    return None;
                }
                Some((
                    self.custom_pbr_huge_layers[base].as_ref(),
                    self.custom_pbr_huge_layers[base + 1].as_ref(),
                    self.custom_pbr_huge_layers[base + 2].as_ref(),
                    class.side(),
                ))
            }
        }
    }

    /// Migration helper for callers that populated `custom_pbr_layers` and `custom_pbr_slots`
    /// directly without calling [`AssetRegistry::set_material_override`]: validates every slot word,
    /// clears dangling slots pointing past their class list, promotes any `1024x1024` or
    /// `2048x2048` triples placed in `custom_pbr_layers` into their matching pool class (subject
    /// to class capacity and [`AssetRegistry::texture_budget`]), and syncs revision stamps so
    /// `Renderer::sync_material_overrides` picks them up. Returns the number of active slots.
    pub fn migrate_legacy_custom_pbr(&mut self) -> usize {
        struct PromotedOverride {
            slot: u8,
            side: u32,
            alb: Vec<u8>,
            nrm: Vec<u8>,
            orm: Vec<u8>,
        }
        let mut active = 0usize;
        let mut promoted: Vec<PromotedOverride> = Vec::new();
        for id in 0..255usize {
            let word = self.custom_pbr_slots[id];
            if word == u32::MAX {
                continue;
            }
            match mesh_tex_class(word) {
                Some(MeshTexClass::Standard) => {
                    let base = mesh_tex_index(word) as usize;
                    if base.saturating_add(3) > self.custom_pbr_layers.len() {
                        self.custom_pbr_slots[id] = u32::MAX;
                        self.custom_pbr_emissive[id] = [0.0; 4];
                        self.custom_pbr_scale[id] = 1.0;
                        self.custom_pbr_layout[id] = DEFAULT_LAYOUT;
                        continue;
                    }
                    let a_len = self.custom_pbr_layers[base].len();
                    let n_len = self.custom_pbr_layers[base + 1].len();
                    let o_len = self.custom_pbr_layers[base + 2].len();
                    if a_len == HUGE_MESH_TEX_BYTES && n_len == HUGE_MESH_TEX_BYTES && o_len == HUGE_MESH_TEX_BYTES {
                        promoted.push(PromotedOverride {
                            slot: id as u8,
                            side: HUGE_MESH_TEX_SIZE,
                            alb: self.custom_pbr_layers[base].clone(),
                            nrm: self.custom_pbr_layers[base + 1].clone(),
                            orm: self.custom_pbr_layers[base + 2].clone(),
                        });
                    } else if a_len == LARGE_MESH_TEX_BYTES
                        && n_len == LARGE_MESH_TEX_BYTES
                        && o_len == LARGE_MESH_TEX_BYTES
                    {
                        promoted.push(PromotedOverride {
                            slot: id as u8,
                            side: LARGE_MESH_TEX_SIZE,
                            alb: self.custom_pbr_layers[base].clone(),
                            nrm: self.custom_pbr_layers[base + 1].clone(),
                            orm: self.custom_pbr_layers[base + 2].clone(),
                        });
                    } else {
                        self.custom_pbr_alloc[id] = MeshTexClass::Standard.word(base as u32);
                        active += 1;
                    }
                }
                Some(MeshTexClass::Large) => {
                    let base = mesh_tex_index(word) as usize;
                    if base.saturating_add(3) > self.custom_pbr_large_layers.len() {
                        self.custom_pbr_slots[id] = u32::MAX;
                        self.custom_pbr_emissive[id] = [0.0; 4];
                        self.custom_pbr_scale[id] = 1.0;
                        self.custom_pbr_layout[id] = DEFAULT_LAYOUT;
                    } else {
                        self.custom_pbr_alloc[id] = word;
                        active += 1;
                    }
                }
                Some(MeshTexClass::Huge) => {
                    let base = mesh_tex_index(word) as usize;
                    if base.saturating_add(3) > self.custom_pbr_huge_layers.len() {
                        self.custom_pbr_slots[id] = u32::MAX;
                        self.custom_pbr_emissive[id] = [0.0; 4];
                        self.custom_pbr_scale[id] = 1.0;
                        self.custom_pbr_layout[id] = DEFAULT_LAYOUT;
                    } else {
                        self.custom_pbr_alloc[id] = word;
                        active += 1;
                    }
                }
                None => {
                    self.custom_pbr_slots[id] = u32::MAX;
                    self.custom_pbr_emissive[id] = [0.0; 4];
                    self.custom_pbr_scale[id] = 1.0;
                    self.custom_pbr_layout[id] = DEFAULT_LAYOUT;
                }
            }
        }
        for p in promoted {
            let s = p.slot as usize;
            let emissive = self.custom_pbr_emissive[s];
            let scale = self.custom_pbr_scale[s];
            let layout = self.custom_pbr_layout[s];
            let a_img = AtlasImage { width: p.side, height: p.side, rgba: p.alb };
            let n_img = AtlasImage { width: p.side, height: p.side, rgba: p.nrm };
            let o_img = AtlasImage { width: p.side, height: p.side, rgba: p.orm };
            let label = format!("slot {}", p.slot);
            if self
                .put_override_images(
                    p.slot,
                    &label,
                    &a_img,
                    Some(&n_img),
                    Some(&o_img),
                    0.8,
                    0.0,
                    emissive,
                    scale,
                    layout,
                    crate::TextureOverflow::Demote,
                )
                .is_ok()
            {
                active += 1;
            }
        }
        let rev = next_custom_pbr_revision();
        self.custom_pbr_layer_revs = vec![rev; self.custom_pbr_layers.len()];
        self.custom_pbr_large_layer_revs = vec![rev; self.custom_pbr_large_layers.len()];
        self.custom_pbr_huge_layer_revs = vec![rev; self.custom_pbr_huge_layers.len()];
        self.custom_pbr_revision = rev;
        active
    }

    fn override_class_len(&self, class: MeshTexClass) -> usize {
        match class {
            MeshTexClass::Standard => self.custom_pbr_layers.len(),
            MeshTexClass::Large => self.custom_pbr_large_layers.len(),
            MeshTexClass::Huge => self.custom_pbr_huge_layers.len(),
        }
    }

    fn find_reusable_override_triple(&self, slot: usize, class: MeshTexClass) -> Option<(usize, OverrideReuse)> {
        let len = self.override_class_len(class);
        let fits =
            |word: u32| mesh_tex_class(word) == Some(class) && (mesh_tex_index(word) as usize).saturating_add(3) <= len;
        let mut claimed = vec![false; len];
        for (k, &w) in self.custom_pbr_slots.iter().enumerate() {
            if k != slot && mesh_tex_class(w) == Some(class) {
                let b = mesh_tex_index(w) as usize;
                claimed[b.min(len)..b.saturating_add(3).min(len)].fill(true);
            }
        }
        let usable = |word: u32| {
            if !fits(word) {
                return false;
            }
            let b = mesh_tex_index(word) as usize;
            !claimed[b..b + 3].contains(&true)
        };
        if usable(self.custom_pbr_alloc[slot]) {
            return Some((mesh_tex_index(self.custom_pbr_alloc[slot]) as usize, OverrideReuse::Own));
        }
        if let Some(k) = (0..self.custom_pbr_alloc.len())
            .find(|&k| k != slot && usable(self.custom_pbr_alloc[k]) && self.custom_pbr_slots[k] == u32::MAX)
        {
            return Some((mesh_tex_index(self.custom_pbr_alloc[k]) as usize, OverrideReuse::ClearedSlot(k)));
        }
        if let Some((fi, &w)) = self.custom_pbr_free.iter().enumerate().find(|(_, w)| usable(**w)) {
            return Some((mesh_tex_index(w) as usize, OverrideReuse::FreeList(fi)));
        }
        None
    }

    /// Store one override's three maps for `slot` (shared by the file loader and
    /// [`AssetRegistry::set_material_override`]): picks the matching `256` / `1024` / `2048` class
    /// from the native image sizes, demoting with a warning if the class capacity or
    /// [`AssetRegistry::texture_budget`] would be exceeded, reuses the slot's own or a freed triple
    /// in that class when available, and stamps the registry and layers with one new revision. On
    /// an error (no free layers in the standard class, or a demotion under
    /// `TextureOverflow::Error`) nothing changes.
    #[allow(clippy::too_many_arguments)]
    fn put_override_images(
        &mut self,
        slot: u8,
        label: &str,
        albedo: &AtlasImage,
        normal: Option<&AtlasImage>,
        orm: Option<&AtlasImage>,
        default_rough: f32,
        default_metal: f32,
        emissive: [f32; 4],
        scale: f32,
        layout: SurfaceLayout,
        overflow: crate::TextureOverflow,
    ) -> Result<(), String> {
        let s = slot as usize;
        let requested = override_target_class(albedo, normal, orm);
        let mut class = requested;
        let mut reuse: Option<(usize, OverrideReuse)> = None;
        let mut demote_warnings: Vec<String> = Vec::new();

        if class == MeshTexClass::Huge {
            if let Some(r) = self.find_reusable_override_triple(s, MeshTexClass::Huge) {
                reuse = Some(r);
            } else if self.huge_mesh_textures.len() + self.custom_pbr_huge_layers.len() + 3 > self.huge_texture_capacity
            {
                demote_warnings.push(format!(
                    "material override '{label}': 2048x2048 stored at 1024x1024: {}",
                    self.class_full_reason(MeshTexClass::Huge)
                ));
                class = MeshTexClass::Large;
            } else if self.texture_bytes() + 3 * MeshTexClass::Huge.bytes_with_mips() > self.texture_budget {
                demote_warnings.push(format!(
                    "material override '{label}': 2048x2048 stored at 1024x1024: {}",
                    self.budget_used_reason()
                ));
                class = MeshTexClass::Large;
            }
        }
        if class == MeshTexClass::Large {
            if let Some(r) = self.find_reusable_override_triple(s, MeshTexClass::Large) {
                reuse = Some(r);
            } else if self.large_mesh_textures.len() + self.custom_pbr_large_layers.len() + 3
                > self.large_texture_capacity
            {
                demote_warnings.push(format!(
                    "material override '{label}': 1024x1024 stored at 256x256: {}",
                    self.class_full_reason(MeshTexClass::Large)
                ));
                class = MeshTexClass::Standard;
            } else if self.texture_bytes() + 3 * MeshTexClass::Large.bytes_with_mips() > self.texture_budget {
                demote_warnings.push(format!(
                    "material override '{label}': 1024x1024 stored at 256x256: {}",
                    self.budget_used_reason()
                ));
                class = MeshTexClass::Standard;
            }
        }
        if overflow == crate::TextureOverflow::Error
            && let Some(first) = demote_warnings.first()
        {
            // "... stored at ..." names what the lenient policy would have done.
            return Err(first.replacen(" stored at ", " does not fit (it would be stored at ", 1) + ")");
        }
        if class == MeshTexClass::Standard {
            if let Some(r) = self.find_reusable_override_triple(s, MeshTexClass::Standard) {
                reuse = Some(r);
            } else if self.custom_pbr_layers.len() + 3 > MAX_CUSTOM_PBR_LAYERS {
                return Err(format!(
                    "at most {} overridden material slots fit the GPU texture array",
                    MAX_CUSTOM_PBR_LAYERS / 3
                ));
            }
        }

        for msg in demote_warnings {
            self.warn(msg);
        }

        let side = class.side();
        let alb_bytes = override_image_sized(albedo, side);
        let nrm_bytes = normal.map(|n| override_image_sized(n, side)).unwrap_or_else(|| flat_normal_sized(side));
        let orm_bytes = orm
            .map(|o| override_image_sized(o, side))
            .unwrap_or_else(|| default_orm_sized(default_rough, default_metal, side));

        let rev = next_custom_pbr_revision();
        let len = self.override_class_len(class);
        let revs_len = match class {
            MeshTexClass::Standard => self.custom_pbr_layer_revs.len(),
            MeshTexClass::Large => self.custom_pbr_large_layer_revs.len(),
            MeshTexClass::Huge => self.custom_pbr_huge_layer_revs.len(),
        };
        if revs_len != len {
            let fits = |word: u32| {
                mesh_tex_class(word) != Some(class) || (mesh_tex_index(word) as usize).saturating_add(3) <= len
            };
            for a in self.custom_pbr_alloc.iter_mut() {
                if *a != u32::MAX && !fits(*a) {
                    *a = u32::MAX;
                }
            }
            for k in 0..self.custom_pbr_slots.len() {
                let b = self.custom_pbr_slots[k];
                if b != u32::MAX && !fits(b) {
                    self.custom_pbr_slots[k] = u32::MAX;
                    self.custom_pbr_emissive[k] = [0.0; 4];
                    self.custom_pbr_scale[k] = 1.0;
                    self.custom_pbr_layout[k] = DEFAULT_LAYOUT;
                }
            }
            self.custom_pbr_free.retain(|&w| fits(w));
            match class {
                MeshTexClass::Standard => self.custom_pbr_layer_revs = vec![rev; len],
                MeshTexClass::Large => self.custom_pbr_large_layer_revs = vec![rev; len],
                MeshTexClass::Huge => self.custom_pbr_huge_layer_revs = vec![rev; len],
            }
        }

        let prev_alloc = self.custom_pbr_alloc[s];
        if prev_alloc != u32::MAX && mesh_tex_class(prev_alloc) != Some(class) {
            self.custom_pbr_free.push(prev_alloc);
        }

        let base = match reuse {
            Some((b, OverrideReuse::Own)) => b,
            Some((b, OverrideReuse::ClearedSlot(k))) => {
                self.custom_pbr_alloc[k] = u32::MAX;
                b
            }
            Some((b, OverrideReuse::FreeList(fi))) => {
                self.custom_pbr_free.swap_remove(fi);
                b
            }
            None => {
                match class {
                    MeshTexClass::Standard => {
                        self.custom_pbr_layers.resize(len + 3, Vec::new());
                        self.custom_pbr_layer_revs.resize(len + 3, rev);
                    }
                    MeshTexClass::Large => {
                        self.custom_pbr_large_layers.resize_with(len + 3, || Arc::from(Vec::new()));
                        self.custom_pbr_large_layer_revs.resize(len + 3, rev);
                    }
                    MeshTexClass::Huge => {
                        self.custom_pbr_huge_layers.resize_with(len + 3, || Arc::from(Vec::new()));
                        self.custom_pbr_huge_layer_revs.resize(len + 3, rev);
                    }
                }
                len
            }
        };

        match class {
            MeshTexClass::Standard => {
                self.custom_pbr_layers[base] = alb_bytes;
                self.custom_pbr_layers[base + 1] = nrm_bytes;
                self.custom_pbr_layers[base + 2] = orm_bytes;
                self.custom_pbr_layer_revs[base..base + 3].fill(rev);
            }
            MeshTexClass::Large => {
                self.custom_pbr_large_layers[base] = Arc::from(alb_bytes);
                self.custom_pbr_large_layers[base + 1] = Arc::from(nrm_bytes);
                self.custom_pbr_large_layers[base + 2] = Arc::from(orm_bytes);
                self.custom_pbr_large_layer_revs[base..base + 3].fill(rev);
            }
            MeshTexClass::Huge => {
                self.custom_pbr_huge_layers[base] = Arc::from(alb_bytes);
                self.custom_pbr_huge_layers[base + 1] = Arc::from(nrm_bytes);
                self.custom_pbr_huge_layers[base + 2] = Arc::from(orm_bytes);
                self.custom_pbr_huge_layer_revs[base..base + 3].fill(rev);
            }
        }
        let word = class.word(base as u32);
        self.custom_pbr_alloc[s] = word;
        self.custom_pbr_slots[s] = word;
        self.custom_pbr_emissive[s] = emissive;
        self.custom_pbr_scale[s] = scale;
        self.custom_pbr_layout[s] = layout;
        self.custom_pbr_revision = rev;
        Ok(())
    }

    /// Counter bumped whenever [`AssetRegistry::large_mesh_textures`] changes (see
    /// [`AssetRegistry::mesh_textures_revision`]).
    pub fn large_mesh_textures_revision(&self) -> u64 {
        self.large_mesh_textures_revision
    }

    /// Counter bumped whenever [`AssetRegistry::huge_mesh_textures`] changes.
    pub fn huge_mesh_textures_revision(&self) -> u64 {
        self.huge_mesh_textures_revision
    }

    /// Counter bumped whenever the registry changes [`AssetRegistry::mesh_materials`] (a record
    /// added, or an entry freed or reused; not when a mesh shares an existing entry).
    pub fn mesh_materials_revision(&self) -> u64 {
        self.mesh_materials_revision
    }

    /// Most layers the large (`1024x1024`) mesh texture array may hold (default
    /// [`LARGE_MESH_TEXTURE_LAYERS`]).
    pub fn large_texture_capacity(&self) -> usize {
        self.large_texture_capacity
    }

    /// Most layers the huge (`2048x2048`) mesh texture array may hold (default
    /// [`HUGE_MESH_TEXTURE_LAYERS`]).
    pub fn huge_texture_capacity(&self) -> usize {
        self.huge_texture_capacity
    }

    /// Kind of mesh texture layer `index` (`large = false` -> `mesh_textures`, `true` ->
    /// `large_mesh_textures`). Missing entries default to [`crate::MeshLayerKind::Colour`].
    pub fn mesh_layer_kind(&self, large: bool, index: usize) -> crate::MeshLayerKind {
        let kinds = if large { &self.large_mesh_texture_kinds } else { &self.mesh_texture_kinds };
        kinds.get(index).copied().unwrap_or(crate::MeshLayerKind::Colour)
    }

    /// Kind of mesh texture layer `index` in class `class`. Missing entries default to
    /// [`crate::MeshLayerKind::Colour`].
    pub fn mesh_layer_kind_class(&self, class: MeshTexClass, index: usize) -> crate::MeshLayerKind {
        let kinds = match class {
            MeshTexClass::Standard => &self.mesh_texture_kinds,
            MeshTexClass::Large => &self.large_mesh_texture_kinds,
            MeshTexClass::Huge => &self.huge_mesh_texture_kinds,
        };
        kinds.get(index).copied().unwrap_or(crate::MeshLayerKind::Colour)
    }

    /// Set the large-array (`1024x1024`) layer capacity used for meshes and layers added from now
    /// on, clamped to [`MAX_CLASS_ARRAY_BYTES`] / `MeshTexClass::Large.bytes_with_mips()`.
    pub fn set_large_texture_capacity(&mut self, layers: usize) {
        let max = (MAX_CLASS_ARRAY_BYTES / MeshTexClass::Large.bytes_with_mips()) as usize;
        self.large_texture_capacity = layers.min(max);
    }

    /// Set the huge-array (`2048x2048`) layer capacity used for meshes and layers added from now
    /// on, clamped to [`MAX_CLASS_ARRAY_BYTES`] / `MeshTexClass::Huge.bytes_with_mips()`.
    pub fn set_huge_texture_capacity(&mut self, layers: usize) {
        let max = (MAX_CLASS_ARRAY_BYTES / MeshTexClass::Huge.bytes_with_mips()) as usize;
        self.huge_texture_capacity = layers.min(max);
    }

    /// Set the byte budget (including mip chains) bounding all registry texture layers added from
    /// now on (default [`DEFAULT_TEXTURE_BUDGET`]).
    pub fn set_texture_budget(&mut self, bytes: u64) {
        self.texture_budget = bytes;
    }

    /// Current byte budget (including mip chains) across all three mesh texture classes.
    pub fn texture_budget(&self) -> u64 {
        self.texture_budget
    }

    /// Total bytes (including mip chains) of every mesh texture and material-override layer
    /// currently held across all three texture-pool classes.
    pub fn texture_bytes(&self) -> u64 {
        (self.mesh_textures.len() + self.custom_pbr_layers.len()) as u64 * MeshTexClass::Standard.bytes_with_mips()
            + (self.large_mesh_textures.len() + self.custom_pbr_large_layers.len()) as u64
                * MeshTexClass::Large.bytes_with_mips()
            + (self.huge_mesh_textures.len() + self.custom_pbr_huge_layers.len()) as u64
                * MeshTexClass::Huge.bytes_with_mips()
    }

    /// Build a per-frame [`MeshGpuFrame`] for GPU & CPU ray tracing from active world placements
    /// (every placement plays animation clip 0).
    pub fn build_gpu_frame(&self, world: &World, placements: &[MeshPlacement<'_>]) -> MeshGpuFrame {
        self.build_gpu_frame_with_clips(world, placements, &[])
    }

    /// Like [`AssetRegistry::build_gpu_frame`], with placement `i` playing animation clip
    /// `clips[i]` (clip 0 when `clips` is shorter; an index the mesh does not have gives its rest
    /// pose). See [`MeshAsset::clip_index`] to look clips up by name.
    ///
    /// Static meshes (those with a cached rest BVH) are stored once in this registry's persistent
    /// [`crate::MeshPool`] and shared by `Arc` across frames, so [`MeshGpuFrame::nodes`] and
    /// [`MeshGpuFrame::tris`] hold only the dynamic tail (animated meshes, plus any static mesh
    /// whose rest BVH could not enter the pool). Drop frames you no longer need before building the
    /// next: a still-live frame forces copy-on-write cloning of the pool when the next build
    /// appends a new static mesh or compacts dead space.
    ///
    /// Animated placements of one mesh in one pose share one copy in the dynamic tail (same clip
    /// and wrapped animation time, appended where the pose first appears in `placements`). A
    /// placement (not a view model) whose cell does not exist is skipped and adds nothing to the
    /// pool or the frame.
    /// `INST_FLAG_*` bits a placement's mask and `casts_shadow` give its instances.
    fn placement_inst_flags(p: &MeshPlacement<'_>) -> u32 {
        let mut flags = p.ray_mask.inst_flags();
        if !p.casts_shadow {
            flags |= crate::INST_FLAG_NO_SHADOW;
        }
        flags
    }

    /// `None` when no placement needs a proxy (no allocation). Otherwise the placements with every
    /// proxied, non-view-model placement adjusted (`casts_shadow: false` when its mesh has a shadow
    /// proxy and it casts shadows; `ray_mask.secondary: false` when it has a secondary proxy and
    /// secondary rays see it), followed by the proxy placements of each such placement in the same
    /// order (same pose, z_offset, absolute_z, scale, tilt, anim_time, opacity, emits_light; highlighted false;
    /// no motion key): the shadow proxy with `RayMask::SHADOW_ONLY` and no tint, then the
    /// secondary proxy with `RayMask::SECONDARY_ONLY` and the placement's tint, or, when both are
    /// the same mesh, one placement with `RayMask::NO_PRIMARY` and the tint. The clips list is
    /// extended with each original's clip for its proxies.
    fn with_ray_proxies<'p>(
        &'p self,
        placements: &[MeshPlacement<'p>],
        clips: &[usize],
    ) -> Option<(Vec<MeshPlacement<'p>>, Vec<usize>)> {
        if self.shadow_proxies.is_empty() && self.secondary_proxies.is_empty() {
            return None;
        }
        // (shadow proxy, secondary proxy) mesh indices of a placement.
        let proxies_of = |p: &MeshPlacement<'_>| -> (Option<usize>, Option<usize>) {
            if p.view_model {
                return (None, None);
            }
            let Some(&idx) = self.mesh_lookup.get(p.mesh_id) else {
                return (None, None);
            };
            let shadow = (p.casts_shadow && p.ray_mask.shadow).then(|| self.shadow_proxies.get(&idx).copied());
            let secondary = p.ray_mask.secondary.then(|| self.secondary_proxies.get(&idx).copied());
            (shadow.flatten(), secondary.flatten())
        };
        let proxy_count = |(shadow, secondary): (Option<usize>, Option<usize>)| match (shadow, secondary) {
            (Some(a), Some(b)) if a == b => 1,
            (a, b) => usize::from(a.is_some()) + usize::from(b.is_some()),
        };
        let extra_count: usize = placements.iter().map(|p| proxy_count(proxies_of(p))).sum();
        if extra_count == 0 {
            return None;
        }
        let mut out_p = Vec::with_capacity(placements.len() + extra_count);
        let mut proxies = Vec::with_capacity(extra_count);
        let has_clips = !clips.is_empty();
        let mut out_c = if has_clips { Vec::with_capacity(placements.len() + extra_count) } else { Vec::new() };
        let mut proxy_clips = if has_clips { Vec::with_capacity(extra_count) } else { Vec::new() };
        for (i, p) in placements.iter().enumerate() {
            let clip = clips.get(i).copied().unwrap_or(0);
            if has_clips {
                out_c.push(clip);
            }
            let (shadow, secondary) = proxies_of(p);
            if shadow.is_none() && secondary.is_none() {
                out_p.push(p.clone());
                continue;
            }
            let mut orig = p.clone();
            if shadow.is_some() {
                orig.casts_shadow = false;
            }
            if secondary.is_some() {
                orig.ray_mask.secondary = false;
            }
            out_p.push(orig);
            let mut push_proxy = |pidx: usize, ray_mask: crate::bvh::RayMask, tinted: bool| {
                proxies.push(MeshPlacement {
                    mesh_id: self.meshes[pidx].id.as_str(),
                    pose: p.pose,
                    z_offset: p.z_offset,
                    scale: p.scale,
                    anim_time: p.anim_time,
                    highlighted: false,
                    tilt: p.tilt,
                    absolute_z: p.absolute_z,
                    casts_shadow: true,
                    ray_mask,
                    emits_light: p.emits_light,
                    view_model: false,
                    motion_key: 0,
                    tint: if tinted { p.tint } else { [1.0; 3] },
                    opacity: p.opacity,
                });
                if has_clips {
                    proxy_clips.push(clip);
                }
            };
            match (shadow, secondary) {
                (Some(a), Some(b)) if a == b => push_proxy(a, crate::bvh::RayMask::NO_PRIMARY, true),
                (shadow, secondary) => {
                    if let Some(a) = shadow {
                        push_proxy(a, crate::bvh::RayMask::SHADOW_ONLY, false);
                    }
                    if let Some(b) = secondary {
                        push_proxy(b, crate::bvh::RayMask::SECONDARY_ONLY, true);
                    }
                }
            }
        }
        out_p.extend(proxies);
        out_c.extend(proxy_clips);
        Some((out_p, out_c))
    }

    /// `None` when no placement names a registered split group (zero allocation). Otherwise
    /// expands each group placement into one placement per chunk (`<slug>__0`, `<slug>__1`, ...)
    /// in deterministic order with the exact same pose, scale, tilt, flags, and clip.
    fn expand_mesh_groups<'p>(
        &'p self,
        placements: &[MeshPlacement<'p>],
        clips: &[usize],
    ) -> Option<(Vec<MeshPlacement<'p>>, Vec<usize>)> {
        if self.mesh_groups.is_empty() || !placements.iter().any(|p| self.mesh_groups.contains_key(p.mesh_id)) {
            return None;
        }
        let extra: usize = placements.iter().map(|p| self.mesh_groups.get(p.mesh_id).map_or(1, Vec::len)).sum();
        let has_clips = !clips.is_empty();
        let mut out_p = Vec::with_capacity(extra);
        let mut out_c = if has_clips { Vec::with_capacity(extra) } else { Vec::new() };
        for (i, p) in placements.iter().enumerate() {
            let clip = clips.get(i).copied().unwrap_or(0);
            if let Some(chunks) = self.mesh_groups.get(p.mesh_id) {
                for cid in chunks {
                    let mut expanded = p.clone();
                    expanded.mesh_id = cid.as_str();
                    out_p.push(expanded);
                    if has_clips {
                        out_c.push(clip);
                    }
                }
            } else {
                out_p.push(p.clone());
                if has_clips {
                    out_c.push(clip);
                }
            }
        }
        Some((out_p, out_c))
    }

    /// Mean linear RGB of an sRGB RGBA8 mesh texture layer (cached in `FrameState`).
    fn mean_linear_rgb_for_layer(&self, word: u32, cache: &mut HashMap<u32, [f32; 3]>) -> [f32; 3] {
        if let Some(&cached) = cache.get(&word) {
            return cached;
        }
        let Some(class) = mesh_tex_class(word) else {
            return [1.0; 3];
        };
        let idx = mesh_tex_index(word) as usize;
        let (bytes, stride_px): (Option<&[u8]>, usize) = match class {
            MeshTexClass::Standard => (self.mesh_textures.get(idx).map(|b| b.as_ref()), 1),
            MeshTexClass::Large => (self.large_mesh_textures.get(idx).map(|b| b.as_ref()), 4),
            MeshTexClass::Huge => (self.huge_mesh_textures.get(idx).map(|b| b.as_ref()), 8),
        };
        let mean = if let Some(data) = bytes
            && data.len() >= 4
        {
            let lut: [f32; 256] = std::array::from_fn(|i| crate::math::srgb_to_linear(i as f32 / 255.0));
            let step = stride_px * 4;
            let mut sum = [0.0f64; 3];
            let mut count = 0u64;
            let mut off = 0usize;
            while off + 3 < data.len() {
                sum[0] += f64::from(lut[data[off] as usize]);
                sum[1] += f64::from(lut[data[off + 1] as usize]);
                sum[2] += f64::from(lut[data[off + 2] as usize]);
                count += 1;
                off += step;
            }
            if count > 0 {
                let inv = 1.0 / count as f64;
                [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32]
            } else {
                [1.0; 3]
            }
        } else {
            [1.0; 3]
        };
        cache.insert(word, mean);
        mean
    }

    pub fn build_gpu_frame_with_clips(
        &self,
        world: &World,
        placements: &[MeshPlacement<'_>],
        clips: &[usize],
    ) -> MeshGpuFrame {
        let build_start = std::time::Instant::now();
        let group_expanded = self.expand_mesh_groups(placements, clips);
        let (placements, clips) = match &group_expanded {
            Some((p, c)) => (p.as_slice(), c.as_slice()),
            None => (placements, clips),
        };
        let expanded = self.with_ray_proxies(placements, clips);
        let (placements, clips) = match &expanded {
            Some((p, c)) => (p.as_slice(), c.as_slice()),
            None => (placements, clips),
        };
        let mut state = self.frame_state.lock();
        state.builds += 1;
        let build_num = state.builds;
        state.instance_cache.begin(world.len());
        let mut stats = crate::FrameBuildStats { placements: placements.len(), ..Default::default() };
        let pool_start = std::time::Instant::now();

        // 1. Pool pass (placement order): collect missing static meshes and mark every used
        //    static mesh with the current build number before checking pool budget eviction.
        let mut to_insert: Vec<usize> = Vec::new();
        let mut insert_seen: Vec<bool> = Vec::new();
        let mut used_static: Vec<usize> = Vec::new();
        for p in placements {
            if (!p.view_model && !p.ray_mask.any()) || crate::inst_tint::sanitize_opacity(p.opacity) <= 0.0 {
                continue;
            }
            let Some(&idx) = self.mesh_lookup.get(p.mesh_id) else {
                continue;
            };
            if !p.view_model && p.pose.cell as usize >= world.len() {
                continue;
            }
            if self.meshes[idx].rest_bvh_ref().is_none() {
                continue;
            }
            used_static.push(idx);
            if state.pool.entry(idx).is_none() {
                if insert_seen.len() <= idx {
                    insert_seen.resize(idx + 1, false);
                }
                if !insert_seen[idx] {
                    insert_seen[idx] = true;
                    to_insert.push(idx);
                }
            }
        }
        for &idx in &used_static {
            if state.pool_last_used.len() <= idx {
                state.pool_last_used.resize(idx + 1, 0);
            }
            state.pool_last_used[idx] = build_num;
        }

        let new_tris: usize =
            to_insert.iter().filter_map(|&idx| self.meshes[idx].rest_bvh_ref()).map(|bvh| bvh.tris.len()).sum();
        let need_tris = state.pool.live_tris() + state.pool.dead_tris() + new_tris;
        let over_budget = need_tris > state.pool_budget_tris;
        let evict_count = if over_budget {
            (0..self.meshes.len())
                .filter(|&m| {
                    state.pool.entry(m).is_some()
                        && build_num.saturating_sub(state.pool_last_used.get(m).copied().unwrap_or(0))
                            >= crate::CACHE_KEEP_BUILDS
                })
                .count()
        } else {
            0
        };
        let need_dead_compact = state.pool.dead_tris() >= crate::POOL_COMPACT_MIN_DEAD_TRIS
            && state.pool.dead_tris() > state.pool.live_tris();
        let need_budget_compact = over_budget && (evict_count > 0 || state.pool.dead_tris() > 0);
        let need_compact = need_dead_compact || need_budget_compact;
        if !to_insert.is_empty() || need_compact {
            let st = &mut *state;
            let last_used = &st.pool_last_used;
            let pool = std::sync::Arc::make_mut(&mut st.pool);
            if need_compact {
                if need_budget_compact {
                    pool.compact(|m| {
                        build_num.saturating_sub(last_used.get(m).copied().unwrap_or(0)) < crate::CACHE_KEEP_BUILDS
                    });
                    stats.pool_evictions += evict_count;
                } else {
                    pool.compact(|_| true);
                }
                stats.pool_compactions += 1;
            }
            let node_budget = crate::bvh_clip::pool_node_budget(st.pool_budget_tris);
            for idx in to_insert {
                if let Some(bvh) = self.meshes[idx].rest_bvh_ref() {
                    // Foliage-like meshes enter the pool with their nodes in direction-ordered
                    // copies (same triangles), clipped where their cards are transparent.
                    let (layout, flags) = if self.wants_ordered_bvh(idx, bvh) {
                        crate::bvh_clip::pooled_bvh_layout(bvh, node_budget.saturating_sub(pool.nodes().len()))
                    } else {
                        (None, 0)
                    };
                    if pool.insert(idx, layout.as_ref().unwrap_or(bvh)).is_some() {
                        stats.pool_appends += 1;
                        if st.pool_layout.len() <= idx {
                            st.pool_layout.resize(idx + 1, 0);
                        }
                        st.pool_layout[idx] = flags;
                    }
                }
            }
        }
        if state.pool.tris().len() > state.pool_budget_tris && !state.warned_pool_budget {
            state.warned_pool_budget = true;
            eprintln!(
                "manifold-assets: warning: the visible static meshes need {} pool triangles, more than the mesh pool \
                 budget of {}; raise it with AssetRegistry::set_mesh_pool_budget (warned once)",
                state.pool.tris().len(),
                state.pool_budget_tris
            );
        }

        let mut frame = MeshGpuFrame { pool: Some(state.pool.clone()), ..state.spare_frames.pop().unwrap_or_default() };
        let pose_start = std::time::Instant::now();

        // 2. Dynamic posing: plan distinct poses in first-appearance order, take the ones an
        //    earlier build already posed from the pose cache, pose the rest on the posing pool
        //    (costliest first, each thread claiming the next), then append everything to the
        //    dynamic tail in job order so output bytes are independent of thread count.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PoseSource {
            /// A mesh without animation that the pool refused: its rest BVH.
            Rest,
            /// Posed by an earlier build.
            Cached,
            /// Posed by this build (index into `work`).
            Posed(usize),
        }
        struct PoseJob {
            mesh: usize,
            clip: usize,
            time: f32,
            key: (usize, u32, u32),
            tkey: (usize, u32),
            rebuild: bool,
            source: PoseSource,
        }
        let mut jobs: Vec<PoseJob> = Vec::new();
        let mut planned: std::collections::HashSet<(usize, u32, u32)> = std::collections::HashSet::new();
        let mut tracked_pose_keys: std::collections::HashSet<(usize, u32, u32)> = std::collections::HashSet::new();
        for (i, p) in placements.iter().enumerate() {
            if (!p.view_model && !p.ray_mask.any()) || crate::inst_tint::sanitize_opacity(p.opacity) <= 0.0 {
                continue;
            }
            let Some(&idx) = self.mesh_lookup.get(p.mesh_id) else {
                continue;
            };
            if !p.view_model && p.pose.cell as usize >= world.len() {
                continue;
            }
            let asset = &self.meshes[idx];
            if asset.rest_bvh_ref().is_some() && state.pool.entry(idx).is_some() {
                continue;
            }
            let clip = clips.get(i).copied().unwrap_or(0);
            let (key_clip, key_time) = asset.pose_key(clip, p.anim_time);
            let key = (idx, key_clip, key_time);
            if !p.view_model && p.motion_key != 0 && asset.is_animated() {
                tracked_pose_keys.insert(key);
            }
            if planned.insert(key) {
                jobs.push(PoseJob {
                    mesh: idx,
                    clip,
                    time: p.anim_time,
                    key,
                    tkey: (idx, key_clip),
                    rebuild: false,
                    source: PoseSource::Rest,
                });
            }
        }

        let meshes = &self.meshes;
        let st = &mut *state;
        st.pose_cache.begin(build_num);
        // Jobs this build has to pose, with the signature their pose is cached under.
        let mut work: Vec<(usize, u64)> = Vec::new();
        for (ji, job) in jobs.iter_mut().enumerate() {
            let asset = &meshes[job.mesh];
            if asset.rest_bvh_ref().is_some() {
                continue;
            }
            let signature = crate::pose_pool::pose_signature(asset);
            if st.pose_cache.reuse(job.key, signature, build_num) {
                job.source = PoseSource::Cached;
            } else {
                job.source = PoseSource::Posed(work.len());
                work.push((ji, signature));
            }
        }
        st.pose_cache.retire_unreachable(build_num);
        let mut rebuild_marked: std::collections::HashSet<(usize, u32)> = std::collections::HashSet::new();
        for &(ji, _) in &work {
            let job = &mut jobs[ji];
            if !meshes[job.mesh].is_animated() {
                continue;
            }
            let is_current = st
                .topologies
                .get(&job.tkey)
                .is_some_and(|top| build_num.saturating_sub(top.built_at) < crate::TOPOLOGY_MAX_AGE_BUILDS);
            if !is_current && rebuild_marked.insert(job.tkey) {
                job.rebuild = true;
            }
        }

        let work_tris = |ji: usize| meshes[jobs[ji].mesh].rest_bvh.tris.len();
        let total_pose_tris: usize = work.iter().map(|&(ji, _)| work_tris(ji)).sum();
        let threads = if work.len() < 2 || total_pose_tris < crate::POSE_PARALLEL_MIN_TRIS {
            1
        } else if st.pose_threads == 0 {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            crate::pose_pool::auto_pose_threads(work.len(), total_pose_tris, cores)
        } else {
            st.pose_threads.min(work.len())
        };

        // A SAH build costs several refits: hand those out first.
        let mut claim_order: Vec<usize> = (0..work.len()).collect();
        let cost = |wi: usize| {
            let job = &jobs[work[wi].0];
            let heavy = job.rebuild || !meshes[job.mesh].is_animated();
            work_tris(work[wi].0) * if heavy { 8 } else { 1 }
        };
        claim_order.sort_by_key(|&wi| std::cmp::Reverse(cost(wi)));
        let outputs: Vec<std::sync::Mutex<crate::pose_pool::PoseOutput>> = work
            .iter()
            .map(|&(ji, _)| {
                std::sync::Mutex::new(crate::pose_pool::PoseOutput {
                    bvh: st.pose_cache.take_buffer(work_tris(ji)),
                    kind: crate::gltf_mesh::PoseKind::Rigid,
                })
            })
            .collect();
        let threads = {
            let topologies = &st.topologies;
            crate::pose_pool::run_claimed(threads, work.len(), &|n| {
                let wi = claim_order[n];
                let job = &jobs[work[wi].0];
                let top = topologies.get(&job.tkey).map(|t| &t.bvh);
                let mut out = outputs[wi].lock().unwrap_or_else(|e| e.into_inner());
                let out = &mut *out;
                out.kind = crate::pose_eval::with_pose_scratch(|scratch| {
                    meshes[job.mesh].pose_for_frame_into(job.clip, job.time, top, job.rebuild, scratch, &mut out.bvh)
                });
            })
        };

        // Keep this build's poses for the next one and update per-clip refit topologies (in job
        // order: the first rebuilt pose of a clip becomes its topology).
        let mut kinds: Vec<crate::gltf_mesh::PoseKind> = Vec::with_capacity(work.len());
        for (&(ji, signature), output) in work.iter().zip(outputs) {
            let output = output.into_inner().unwrap_or_else(|e| e.into_inner());
            kinds.push(output.kind);
            st.pose_cache.insert(jobs[ji].key, output.bvh, signature, build_num);
        }
        let mut adopted: std::collections::HashSet<(usize, u32)> = std::collections::HashSet::new();
        for job in &jobs {
            match job.source {
                PoseSource::Rest => stats.poses_rigid += 1,
                PoseSource::Cached => stats.poses_reused += 1,
                PoseSource::Posed(wi) => match kinds[wi] {
                    crate::gltf_mesh::PoseKind::Rigid => stats.poses_rigid += 1,
                    crate::gltf_mesh::PoseKind::Refit => stats.poses_refit += 1,
                    crate::gltf_mesh::PoseKind::Rebuilt => stats.poses_rebuilt += 1,
                },
            }
            if !meshes[job.mesh].is_animated() {
                continue;
            }
            let rebuilt =
                matches!(job.source, PoseSource::Posed(wi) if kinds[wi] == crate::gltf_mesh::PoseKind::Rebuilt);
            if rebuilt
                && adopted.insert(job.tkey)
                && let Some(bvh) = st.pose_cache.get(&job.key)
            {
                match st.topologies.get_mut(&job.tkey) {
                    Some(top) => {
                        top.bvh.clone_from(bvh);
                        top.built_at = build_num;
                        top.last_used = build_num;
                    }
                    None => {
                        st.topologies.insert(
                            job.tkey,
                            crate::frame_cache::PoseTopology {
                                bvh: bvh.clone(),
                                built_at: build_num,
                                last_used: build_num,
                            },
                        );
                    }
                }
            } else if let Some(top) = st.topologies.get_mut(&job.tkey) {
                top.last_used = build_num;
            }
        }
        st.topologies.retain(|_, t| build_num.saturating_sub(t.last_used) < crate::CACHE_KEEP_BUILDS);

        // Append posed BVHs in job (first-appearance) order. `posed` is only looked up, never
        // iterated.
        #[derive(Clone, Copy)]
        struct PosedSpan {
            root: u32,
            count: u32,
            first_tri: u32,
            tri_count: usize,
            aabb_min: [f32; 3],
            aabb_max: [f32; 3],
        }
        let mut posed: HashMap<(usize, u32, u32), PosedSpan> = HashMap::with_capacity(jobs.len());
        let mut cached_tail_tris = 0usize;
        {
            let empty = crate::BuiltBvh::empty();
            let sources: Vec<&crate::BuiltBvh> = jobs
                .iter()
                .map(|job| match job.source {
                    PoseSource::Rest => meshes[job.mesh].rest_bvh_ref().unwrap_or(&empty),
                    PoseSource::Cached | PoseSource::Posed(_) => st.pose_cache.get(&job.key).unwrap_or(&empty),
                })
                .collect();
            let append_threads = if st.pose_threads == 0 {
                std::thread::available_parallelism().map_or(1, |n| n.get()).min(crate::MAX_POSE_THREADS)
            } else {
                st.pose_threads
            };
            let spans = crate::pose_pool::fill_frame_tail(&mut frame, &sources, append_threads);
            for ((job, bvh), (root, first_tri)) in jobs.iter().zip(&sources).zip(spans) {
                let tri_count = bvh.tris.len();
                stats.tail_bvhs += 1;
                stats.tail_tris += tri_count;
                if job.source != PoseSource::Rest {
                    cached_tail_tris += tri_count;
                }
                posed.insert(
                    job.key,
                    PosedSpan {
                        root,
                        count: bvh.nodes.len() as u32,
                        first_tri,
                        tri_count,
                        aabb_min: bvh.aabb_min,
                        aabb_max: bvh.aabb_max,
                    },
                );
                if tracked_pose_keys.contains(&job.key) && !bvh.tris.is_empty() && bvh.order.len() == bvh.tris.len() {
                    frame.deform_bvhs.push(crate::DeformBvhMeta {
                        first_tri,
                        tri_count: bvh.tris.len() as u32,
                        order: bvh.order.clone(),
                    });
                }
            }
        }
        st.pose_cache.end(build_num, st.pool_budget_tris, cached_tail_tris);
        stats.poses = jobs.len();
        stats.pose_threads = threads;
        let instances_start = std::time::Instant::now();

        // 3. Placement pass: static meshes read from the pool and reuse cached instances when
        //    unchanged; animated meshes (and any static mesh whose pool insert was refused) read
        //    from `posed`.
        let tex_revs =
            (self.mesh_textures_revision, self.large_mesh_textures_revision, self.huge_mesh_textures_revision);
        if state.tex_mean_cache_rev != tex_revs {
            state.tex_mean_cache.clear();
            state.tex_mean_cache_rev = tex_revs;
            state.emissive_cache.clear();
            state.emissive_cache_rev = u64::MAX;
        }
        if state.emissive_cache_rev != self.mesh_materials_revision {
            state.emissive_cache.clear();
            state.emissive_cache_rev = self.mesh_materials_revision;
        }
        let (_, dyn_tri_base) = frame.dynamic_base();
        let any_motion_key = placements.iter().any(|p| p.motion_key != 0 && !p.view_model);
        let mut visited: Vec<manifold_core::world::CellId> = Vec::new();
        for (i, p) in placements.iter().enumerate() {
            if (!p.view_model && !p.ray_mask.any()) || crate::inst_tint::sanitize_opacity(p.opacity) <= 0.0 {
                continue;
            }
            let Some(&idx) = self.mesh_lookup.get(p.mesh_id) else {
                continue;
            };
            if !p.view_model && p.pose.cell as usize >= world.len() {
                continue;
            }
            let asset = &self.meshes[idx];
            let pool_entry = if asset.rest_bvh_ref().is_some() { state.pool.entry(idx) } else { None };
            // How the pool entry's nodes are laid out (direction-ordered, clipped).
            let ordered_flag = if pool_entry.is_some() { state.pool_layout.get(idx).copied().unwrap_or(0) } else { 0 };
            let (from_pool, root, count, first_tri, tri_count, aabb_min, aabb_max) = match pool_entry {
                Some(entry) => (
                    true,
                    entry.root,
                    entry.node_count,
                    entry.first_tri,
                    asset.rest_bvh_ref().map_or(0, |b| b.tris.len()),
                    entry.aabb_min,
                    entry.aabb_max,
                ),
                None => {
                    let clip = clips.get(i).copied().unwrap_or(0);
                    let (key_clip, key_time) = asset.pose_key(clip, p.anim_time);
                    let span = *posed
                        .get(&(idx, key_clip, key_time))
                        .expect("every non-pooled placement was planned into posed");
                    (false, span.root, span.count, span.first_tri, span.tri_count, span.aabb_min, span.aabb_max)
                }
            };
            if p.view_model {
                let first_inst = frame.instances.len();
                place_view_model_instance(
                    &mut frame,
                    p.pose.cell,
                    [p.pose.x, p.pose.y, p.z_offset],
                    p.pose.yaw,
                    p.tilt,
                    p.pose.mirror,
                    p.scale,
                    root,
                    count,
                    first_tri,
                    aabb_min,
                    aabb_max,
                    idx as u16,
                );
                if any_motion_key {
                    frame.instance_motion_keys.resize(frame.instances.len(), 0);
                }
                let tint_word = crate::inst_tint::pack_inst_tint(p.tint, p.opacity);
                if tint_word != 0 || ordered_flag != 0 {
                    for inst in &mut frame.instances[first_inst..] {
                        inst.extra[0] = tint_word;
                        inst.meta[2] |= ordered_flag;
                    }
                }
                continue;
            }
            let floor_z = world.cell(p.pose.cell).floor.at(p.pose.x, p.pose.y);
            let z_base = if p.absolute_z { p.z_offset - floor_z } else { p.z_offset };
            let first_inst = frame.instances.len();
            if from_pool {
                let key = crate::frame_cache::PlacementKey {
                    mesh_id: idx as u16,
                    bvh_root: root,
                    node_count: count,
                    first_tri,
                    aabb: [
                        aabb_min[0].to_bits(),
                        aabb_min[1].to_bits(),
                        aabb_min[2].to_bits(),
                        aabb_max[0].to_bits(),
                        aabb_max[1].to_bits(),
                        aabb_max[2].to_bits(),
                    ],
                    cell: p.pose.cell,
                    x: p.pose.x.to_bits(),
                    y: p.pose.y.to_bits(),
                    yaw: p.pose.yaw.to_bits(),
                    mirror: p.pose.mirror,
                    z_base: z_base.to_bits(),
                    floor_z: floor_z.to_bits(),
                    scale: p.scale.to_bits(),
                    pitch: p.tilt.pitch.to_bits(),
                    roll: p.tilt.roll.to_bits(),
                    highlighted: p.highlighted,
                };
                if let Some(cached) = state.instance_cache.lookup(key, world, build_num) {
                    frame.instances.extend_from_slice(cached);
                    stats.instances_reused += 1;
                } else {
                    crate::bvh::place_bvh_instance_in_world_tilted_visited(
                        &mut frame,
                        world,
                        root,
                        count,
                        first_tri,
                        aabb_min,
                        aabb_max,
                        idx as u16,
                        p.pose,
                        z_base,
                        p.scale,
                        p.tilt,
                        p.highlighted,
                        &mut visited,
                    );
                    state.instance_cache.store(key, &frame.instances[first_inst..], &visited, world, build_num);
                    stats.instances_rebuilt += 1;
                }
            } else {
                place_bvh_instance_in_world_tilted(
                    &mut frame,
                    world,
                    root,
                    count,
                    first_tri,
                    aabb_min,
                    aabb_max,
                    idx as u16,
                    p.pose,
                    z_base,
                    p.scale,
                    p.tilt,
                    p.highlighted,
                );
            }
            if !p.casts_shadow || p.ray_mask != crate::bvh::RayMask::ALL {
                let flags = Self::placement_inst_flags(p);
                for inst in &mut frame.instances[first_inst..] {
                    inst.meta[2] = (inst.meta[2]
                        & !(crate::bvh::INST_RAY_MASK_BITS | crate::bvh::INST_FLAG_SAMPLED_EMITTER))
                        | flags;
                }
            } else {
                for inst in &mut frame.instances[first_inst..] {
                    inst.meta[2] &= !(crate::bvh::INST_RAY_MASK_BITS | crate::bvh::INST_FLAG_SAMPLED_EMITTER);
                }
            }
            // Stamped after the instance cache, like the mask bits, so a changing tint does not
            // miss the cache (cached instances always hold `extra[0] == 0`).
            let tint_word = crate::inst_tint::pack_inst_tint(p.tint, p.opacity);
            if tint_word != 0 || ordered_flag != 0 {
                for inst in &mut frame.instances[first_inst..] {
                    inst.extra[0] = tint_word;
                    inst.meta[2] |= ordered_flag;
                }
            }
            // Area lights come from placements the camera and secondary rays both see. One that
            // only secondary rays see (a secondary proxy, `RayMask::SECONDARY_ONLY`) and that opts
            // out of lighting is still flagged, so its glow is dropped on bounce hits too.
            if p.ray_mask.secondary && (p.ray_mask.primary || !p.emits_light) && first_inst < frame.instances.len() {
                let fit_owned: Option<crate::bvh::EmissiveFit> = if from_pool {
                    if !state.emissive_cache.contains_key(&idx) {
                        let st = &mut *state;
                        let tex_cache = &mut st.tex_mean_cache;
                        let mut tex_mean = |w: u32| self.mean_linear_rgb_for_layer(w, tex_cache);
                        let fitted = asset
                            .rest_bvh_ref()
                            .map(|bvh| {
                                crate::bvh::analyze_emissive_mesh_tris(&bvh.tris, &self.mesh_materials, &mut tex_mean)
                            })
                            .unwrap_or_default();
                        st.emissive_cache.insert(idx, fitted);
                    }
                    None
                } else {
                    let rel = (first_tri as usize).saturating_sub(dyn_tri_base as usize);
                    let end = (rel + tri_count).min(frame.tris.len());
                    if rel < end {
                        let st = &mut *state;
                        let tex_cache = &mut st.tex_mean_cache;
                        let mut tex_mean = |w: u32| self.mean_linear_rgb_for_layer(w, tex_cache);
                        Some(crate::bvh::analyze_emissive_mesh_tris(
                            &frame.tris[rel..end],
                            &self.mesh_materials,
                            &mut tex_mean,
                        ))
                    } else {
                        None
                    }
                };
                let fit: Option<&crate::bvh::EmissiveFit> = match &fit_owned {
                    Some(v) => Some(v),
                    None => state.emissive_cache.get(&idx),
                };
                if fit.is_some_and(|f| f.flags_instances(p.emits_light)) {
                    for inst in &mut frame.instances[first_inst..] {
                        inst.meta[2] |= crate::bvh::INST_FLAG_SAMPLED_EMITTER;
                    }
                }
                let locals: &[crate::bvh::EmissiveMeshLocal] = match fit {
                    Some(f) if p.emits_light => f.lights.as_slice(),
                    _ => &[],
                };
                if !locals.is_empty() {
                    let eff_scale = p.scale.max(0.05);
                    let eff_tilt = if p.tilt.is_none() { MeshTilt::NONE } else { p.tilt };
                    let axes = crate::bvh::mesh_axes(p.pose.yaw, eff_tilt, p.pose.mirror);
                    let origin = [p.pose.x, p.pose.y, floor_z + z_base];
                    for loc in locals {
                        frame.emissive_lights.push(crate::bvh::transform_emissive_local(
                            loc,
                            p.pose.cell,
                            origin,
                            axes,
                            eff_scale,
                        ));
                    }
                }
            }
            if any_motion_key {
                frame.instance_motion_keys.resize(frame.instances.len(), p.motion_key);
            }
        }
        state.instance_cache.end(build_num);
        state.stats = stats;
        let build_end = std::time::Instant::now();
        let ns = |from: std::time::Instant, to: std::time::Instant| {
            u64::try_from(to.saturating_duration_since(from).as_nanos()).unwrap_or(u64::MAX)
        };
        state.timings = crate::FrameBuildTimings {
            total_ns: ns(build_start, build_end),
            pool_ns: ns(pool_start, pose_start),
            pose_ns: ns(pose_start, instances_start),
            instances_ns: ns(instances_start, build_end),
        };
        frame
    }
}

#[derive(Clone, Debug)]
pub struct BakedAssetSummary {
    pub files_written: usize,
    pub meshes: usize,
    pub materials: usize,
    pub textures: usize,
    pub audio_wavs: usize,
    pub music_tracks: usize,
    pub environments: usize,
    pub npc_templates: usize,
    pub blueprints: usize,
}

/// Materialize the complete 837-file Unreal-style Starter Content directory onto disk under `assets_dir`.
pub fn bake_starter_content(assets_dir: &Path) -> Result<BakedAssetSummary, String> {
    let meshes_dir = assets_dir.join("meshes");
    let materials_dir = assets_dir.join("materials");
    let textures_dir = assets_dir.join("textures");
    let audio_dir = assets_dir.join("audio");
    let music_dir = assets_dir.join("music");
    let environments_dir = assets_dir.join("environments");
    let npcs_dir = assets_dir.join("npcs");
    let levels_dir = assets_dir.join("levels");
    let config_dir = assets_dir.join("config");
    let playtests_dir = assets_dir.join("playtests");
    let custom_tex_dir = textures_dir.join("custom");

    for dir in [
        assets_dir,
        &meshes_dir,
        &materials_dir,
        &textures_dir,
        &custom_tex_dir,
        &audio_dir,
        &music_dir,
        &environments_dir,
        &npcs_dir,
        &levels_dir,
        &config_dir,
        &playtests_dir,
    ] {
        fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {e}", dir.display()))?;
    }

    // Existing catalogs may hold assets registered by the Asset Forge: read them first (a catalog
    // that does not parse is an error, before anything is written) so they can be merged back.
    let prev_manifest = crate::catalog_io::read_manifest(assets_dir)?;
    let prev_audio = crate::catalog_io::read_audio_center(assets_dir)?;
    let prev_playlist = crate::catalog_io::read_playlist(assets_dir)?;

    let mut files_written = 0usize;
    let reg = AssetRegistry::builtin_starter();

    // 1. Export all 200 standard binary glTF 2.0 `.glb` 3D models
    let mut mesh_entries = Vec::with_capacity(reg.meshes().len());
    for m in reg.meshes() {
        let rel = format!("meshes/{}.glb", m.id);
        let glb = m.export_glb_bytes();
        fs::write(assets_dir.join(&rel), glb).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;
        mesh_entries.push(MeshManifestEntry {
            id: m.id.clone(),
            category: m.category.clone(),
            path: rel,
            target_height: m.target_height,
            animated: m.is_animated(),
            description: m.description.clone(),
            ..Default::default()
        });
    }

    // 2. Export all 128 `.toml` PBR material definitions + 384 `256x256` PBR `.png` maps (Albedo, Normal, ORM)
    let mut mat_entries = Vec::with_capacity(reg.materials.len());
    let mut textures_count = 0usize;
    for def in &reg.materials {
        let rel = format!("materials/{}.toml", def.slug);
        let toml_s = toml::to_string_pretty(def).map_err(|e| format!("material TOML serialize error: {e}"))?;
        fs::write(assets_dir.join(&rel), toml_s).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;

        let maps = bake_pbr_texture_maps(def, 256);
        for (map_rel, rgba) in [
            (&def.albedo_map, maps.albedo_rgba),
            (&def.normal_map, maps.normal_rgba),
            (&def.orm_map, maps.orm_rgba),
        ] {
            let img = AtlasImage { width: maps.size, height: maps.size, rgba };
            fs::write(assets_dir.join(map_rel), img.encode_png()?)
                .map_err(|e| format!("failed writing '{map_rel}': {e}"))?;
            files_written += 1;
            textures_count += 1;
        }

        mat_entries.push(MaterialManifestEntry {
            id: def.id,
            slug: def.slug.clone(),
            category: def.category.clone(),
            path: rel,
            albedo_map: def.albedo_map.clone(),
            normal_map: def.normal_map.clone(),
            orm_map: def.orm_map.clone(),
        });
    }

    // 3. Export engine atlases (`decor_atlas.png`, `decal_atlas.png`, `sprite_atlas.png`)
    let (decor_img, _) = decor_atlas();
    let (decal_img, _) = decal_atlas();
    let sprite_img = sprite_atlas();
    let mut atlas_paths = Vec::with_capacity(3);
    for (name, img) in [
        ("textures/decor_atlas.png", decor_img),
        ("textures/decal_atlas.png", decal_img),
        ("textures/sprite_atlas.png", sprite_img),
    ] {
        fs::write(assets_dir.join(name), img.encode_png()?).map_err(|e| format!("failed writing '{name}': {e}"))?;
        files_written += 1;
        textures_count += 1;
        atlas_paths.push(name.to_string());
    }

    // 4. Synthesize all 49 Starter Content 16-bit PCM `.wav` spatial audio, physics foley & ambience clips
    let audio_specs = builtin_audio_specs();
    let ext_audio_specs = extended_audio_specs();
    let mega_audio = mega_audio_specs();
    let total_audio_wavs = audio_specs.len() + ext_audio_specs.len() + mega_audio.len();
    let mut audio_entries = Vec::with_capacity(total_audio_wavs);
    for spec in &audio_specs {
        let rel = format!("audio/{}.wav", spec.slug);
        let wav = encode_mono_wav_22khz(spec.duration_secs, spec.sample_fn);
        fs::write(assets_dir.join(&rel), wav).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;
        audio_entries.push(AudioManifestEntry {
            id: spec.slug.into(),
            category: spec.category.into(),
            path: rel,
            duration_secs: spec.duration_secs,
            description: spec.description.into(),
        });
    }
    for spec in ext_audio_specs.iter().chain(mega_audio.iter()) {
        let rel = format!("audio/{}.wav", spec.slug);
        let wav = encode_mono_wav_22khz(spec.duration_secs, spec.sample_fn);
        fs::write(assets_dir.join(&rel), wav).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;
        audio_entries.push(AudioManifestEntry {
            id: spec.slug.into(),
            category: spec.category.into(),
            path: rel,
            duration_secs: spec.duration_secs,
            description: spec.description.into(),
        });
    }

    // 4b. Synthesize all 16 multi-bar stereo `.wav` soundtrack music tracks + `audio/audio_center.toml`
    let music_specs = manifold_audio::builtin_music_track_specs();
    let mut music_entries = Vec::with_capacity(music_specs.len());
    for spec in &music_specs {
        let rel = format!("music/{}.wav", spec.slug);
        let wav = manifold_audio::encode_stereo_music_wav_22khz(spec.duration_secs, spec.sample_fn);
        fs::write(assets_dir.join(&rel), wav).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;
        music_entries.push(AudioManifestEntry {
            id: spec.slug.into(),
            category: "music".into(),
            path: rel,
            duration_secs: spec.duration_secs,
            description: spec.description.into(),
        });
    }

    let audio_catalog = merge_audio_center(prev_audio);
    crate::catalog_io::write_audio_center(assets_dir, &audio_catalog)?;
    files_written += 1;

    // 5. Export all 20 declarative Sky & Atmosphere Environment Presets (`assets/environments/*.toml`)
    let env_presets = builtin_environment_presets();
    let mut env_entries = Vec::with_capacity(env_presets.len());
    for env in &env_presets {
        let rel = format!("environments/{}.toml", env.id);
        let toml_s = toml::to_string_pretty(env).map_err(|e| format!("environment TOML serialize error: {e}"))?;
        fs::write(assets_dir.join(&rel), toml_s).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;
        env_entries.push(EnvironmentManifestEntry {
            id: env.id.clone(),
            path: rel,
            description: env.description.clone(),
        });
    }

    // 5b. Export all 20 reusable declarative NPC Blueprint Templates (`assets/npcs/*.toml`)
    let mut npc_templates = builtin_npc_templates();
    npc_templates.extend(mega_npc_templates());
    let mut npc_entries = Vec::with_capacity(npc_templates.len());
    for npc in &npc_templates {
        let rel = format!("npcs/{}.toml", npc.id);
        let toml_s = toml::to_string_pretty(npc).map_err(|e| format!("NPC template TOML serialize error: {e}"))?;
        fs::write(assets_dir.join(&rel), toml_s).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;
        npc_entries.push(NpcTemplateManifestEntry {
            id: npc.id.clone(),
            role: npc.role,
            mesh_asset: npc.mesh_asset.clone(),
            path: rel,
            description: format!("{} — {} ({})", npc.display_name, npc.title, npc.faction),
        });
    }

    // 6. Export all 10 multi-genre playable `.toml` Level Blueprints (`assets/levels/*.toml`)
    let blueprints = starter_level_catalog();
    let mut level_entries = Vec::with_capacity(blueprints.len());
    for (id, desc, bp) in &blueprints {
        let rel = format!("levels/{id}.toml");
        let toml_s = bp.to_toml_string()?;
        fs::write(assets_dir.join(&rel), toml_s).map_err(|e| format!("failed writing '{rel}': {e}"))?;
        files_written += 1;
        level_entries.push(LevelManifestEntry {
            id: (*id).into(),
            path: rel,
            geometry_mode: bp.geometry_mode,
            description: (*desc).into(),
        });
    }

    // 6b. Write `levels/level_playlist.toml` for `LevelManager` campaign & Audio Center soundtrack pairing
    crate::catalog_io::write_playlist(assets_dir, &merge_playlist(prev_playlist))?;
    files_written += 1;

    // 6c. Write `config/controls.toml` (remappable keyboard/mouse/gamepad bindings) & `playtests/smoke_test.toml`
    fs::write(assets_dir.join("config/controls.toml"), default_controls_toml())
        .map_err(|e| format!("failed writing config/controls.toml: {e}"))?;
    files_written += 1;

    fs::write(assets_dir.join("playtests/smoke_test.toml"), default_smoke_playtest_toml())
        .map_err(|e| format!("failed writing playtests/smoke_test.toml: {e}"))?;
    files_written += 1;

    fs::write(assets_dir.join("playtests/npc_quest_playtest.toml"), default_npc_quest_playtest_toml())
        .map_err(|e| format!("failed writing playtests/npc_quest_playtest.toml: {e}"))?;
    files_written += 1;

    fs::write(assets_dir.join("playtests/physics_proving_playtest.toml"), default_physics_proving_playtest_toml())
        .map_err(|e| format!("failed writing playtests/physics_proving_playtest.toml: {e}"))?;
    files_written += 1;

    // 7. Write master `assets/assets.toml` manifest (indexing all Starter Content files)
    files_written += 1;
    let mut manifest = AssetManifest {
        engine_version: env!("CARGO_PKG_VERSION").into(),
        total_files: files_written,
        audio_center_manifest: crate::catalog_io::AUDIO_CENTER_REL.into(),
        level_playlist_manifest: crate::catalog_io::PLAYLIST_REL.into(),
        meshes: mesh_entries,
        materials: mat_entries,
        atlases: atlas_paths,
        audio: audio_entries,
        music: music_entries,
        environments: env_entries,
        npcs: npc_entries,
        levels: level_entries,
    };
    if let Some(prev) = prev_manifest {
        merge_forged_manifest_entries(&mut manifest, prev);
    }
    crate::catalog_io::write_manifest(assets_dir, manifest)?;

    Ok(BakedAssetSummary {
        files_written,
        meshes: reg.meshes().len(),
        materials: reg.materials.len(),
        textures: textures_count,
        audio_wavs: total_audio_wavs,
        music_tracks: music_specs.len(),
        environments: env_presets.len(),
        npc_templates: npc_templates.len(),
        blueprints: blueprints.len(),
    })
}

/// Append to `out` the entries of `prev` whose key is not already present (Forge-made assets).
fn keep_extra<T: Clone, K: PartialEq>(out: &mut Vec<T>, prev: Vec<T>, key: impl Fn(&T) -> K) {
    for e in prev {
        if !out.iter().any(|o| key(o) == key(&e)) {
            out.push(e);
        }
    }
}

/// Keep every entry of a previous `assets.toml` that the bake does not itself write
/// (meshes, materials, audio, music, skies, NPCs and levels made with the Asset Forge).
fn merge_forged_manifest_entries(m: &mut AssetManifest, prev: AssetManifest) {
    keep_extra(&mut m.meshes, prev.meshes, |e| e.id.clone());
    keep_extra(&mut m.materials, prev.materials, |e| e.slug.clone());
    keep_extra(&mut m.atlases, prev.atlases, |e| e.clone());
    keep_extra(&mut m.audio, prev.audio, |e| e.id.clone());
    keep_extra(&mut m.music, prev.music, |e| e.id.clone());
    keep_extra(&mut m.environments, prev.environments, |e| e.id.clone());
    keep_extra(&mut m.npcs, prev.npcs, |e| e.id.clone());
    keep_extra(&mut m.levels, prev.levels, |e| e.id.clone());
}

/// Built-in Audio Center catalog plus every clip a previous catalog registered beyond it; the
/// previous bus volumes are kept.
fn merge_audio_center(prev: Option<manifold_audio::AudioCenterCatalog>) -> manifold_audio::AudioCenterCatalog {
    let mut cat = manifold_audio::AudioCenterCatalog::default();
    if let Some(p) = prev {
        cat.master_volume = p.master_volume;
        cat.music_volume = p.music_volume;
        cat.ambience_volume = p.ambience_volume;
        cat.sfx_volume = p.sfx_volume;
        cat.ui_volume = p.ui_volume;
        keep_extra(&mut cat.entries, p.entries, |e| e.id.clone());
    }
    cat
}

/// Built-in campaign plus every level a previous playlist added; the previous campaign title,
/// start level (when it still exists) and auto-advance setting are kept.
fn merge_playlist(prev: Option<crate::catalog_io::PlaylistFile>) -> crate::catalog_io::PlaylistFile {
    let mut p = crate::catalog_io::PlaylistFile::builtin();
    if let Some(old) = prev {
        p.campaign_title = old.campaign_title;
        p.auto_advance_on_exit = old.auto_advance_on_exit;
        keep_extra(&mut p.levels, old.levels, |e| e.id.clone());
        if p.levels.iter().any(|l| l.id == old.start_level) {
            p.start_level = old.start_level;
        }
    }
    p
}

fn default_controls_toml() -> &'static str {
    r#"mouse_sensitivity = 0.0024
gamepad_look_speed = 2.35
gamepad_deadzone = 0.16
invert_y = false

[bindings]
move_forward = ["KeyW", "ArrowUp"]
move_backward = ["KeyS", "ArrowDown"]
move_left = ["KeyA", "ArrowLeft"]
move_right = ["KeyD", "ArrowRight"]
jump = ["Space", "GamepadSouth"]
sprint = ["ShiftLeft", "ShiftRight", "GamepadLeftThumb"]
crouch = ["ControlLeft", "ControlRight", "KeyC", "GamepadEast"]
primary_fire = ["MouseLeft", "GamepadRightTrigger"]
reload = ["KeyR", "GamepadRightBumper"]
aim = []
secondary_throw = ["MouseRight", "KeyG", "GamepadLeftTrigger"]
interact = ["KeyE", "GamepadWest"]
flashlight = ["KeyF", "GamepadNorth"]
drop_marker = ["KeyQ", "GamepadDPadDown"]
toggle_view = ["KeyV", "GamepadRightThumb"]
pause = ["Escape", "GamepadStart"]
quick_save = ["F5"]
quick_load = ["F9"]
next_level = ["F6", "PageDown"]
prev_level = ["F7", "PageUp"]
hot_reload = ["F8"]
mute_music = ["KeyM"]
"#
}

fn default_smoke_playtest_toml() -> &'static str {
    r#"name = "Helios Reactor Physics & Keycard Rule Smoke Playtest"
blueprint = "assets/levels/scifi_reactor_station.toml"
dt = 0.01666667

[[steps]]
label = "jump_and_fire_plasma"
frames = 1
jump = true
fire = true
toggle_flashlight = true

[[steps]]
label = "airborne_arc_and_land"
frames = 35
move_forward = 0.35

[[steps]]
label = "approach_and_collect_keycard"
frames = 2
teleport_to_actor = "clearance_card"
interact = true

[[steps]]
label = "verify_reactor_and_medbay_state"
frames = 10
throw_prop = true

[expect]
min_peak_jump_z = 0.25
items = ["clearance_card"]
doors_open = ["medbay_bulkhead"]
events = ["PlayerJumped", "PlayerFired", "DoorOpened:medbay_bulkhead"]
player_alive = true
"#
}

fn default_npc_quest_playtest_toml() -> &'static str {
    r#"name = "Nexus Citadel NPC Dialogue, Quest & Portal Companion Playtest"
blueprint = "assets/levels/nexus_citadel_hub.toml"
dt = 0.01666667

[[steps]]
label = "talk_to_dr_vance"
frames = 2
teleport_to_npc = "npc_dr_vance"
interact = true

[[steps]]
label = "accept_citadel_quest"
frames = 2
select_dialogue_choice = 0

[[steps]]
label = "dismiss_dialogue_and_step_companion"
frames = 8
interact = true

[[steps]]
label = "retrieve_archive_data_core"
frames = 3
teleport_to_actor = "archive_data_core"
interact = true

[[steps]]
label = "return_to_dr_vance"
frames = 2
teleport_to_npc = "npc_dr_vance"
interact = true

[[steps]]
label = "complete_quest_and_open_bazaar"
frames = 2
select_dialogue_choice = 1

[[steps]]
label = "let_companion_and_guard_simulate"
frames = 20
move_forward = 0.25

[expect]
min_npcs = 6
talked_npcs = ["npc_dr_vance"]
completed_quests = ["citadel_data_core"]
items = ["archive_data_core", "citadel_passkey"]
doors_open = ["bazaar_gate"]
player_alive = true
"#
}

pub(crate) fn default_level_playlist_toml() -> &'static str {
    r#"campaign_title = "Manifold Multi-Genre Showcase Campaign"
start_level = "euclidean_facility"
auto_advance_on_exit = true

[[levels]]
id = "euclidean_facility"
title = "Aether Euclidean Research Facility"
path = "levels/euclidean_facility.toml"
geometry_mode = "euclidean"
music_track = "track_aether_ambient_synth"
ambience_track = "ambient_wind_courtyard"
next_level = "scifi_reactor_station"
description = "Strict 3D Euclidean open-sky research courtyard & laboratory hall"

[[levels]]
id = "scifi_reactor_station"
title = "Helios Sci-Fi Orbital Reactor Station"
path = "levels/scifi_reactor_station.toml"
geometry_mode = "euclidean"
music_track = "track_helios_cyber_pulse"
ambience_track = "ambient_reactor_drone"
next_level = "medieval_arcane_sanctum"
description = "Euclidean sci-fi orbital fusion reactor chamber, sentry turrets, and stasis cryo-medbay"

[[levels]]
id = "medieval_arcane_sanctum"
title = "Eldritch Non-Euclidean Arcane Sanctum"
path = "levels/medieval_arcane_sanctum.toml"
geometry_mode = "hybrid"
music_track = "track_arcane_cathedral_choir"
ambience_track = "ambient_dungeon_rumble"
next_level = "classical_marble_museum"
description = "Hybrid non-Euclidean sandstone temple, glowing rune vault, and impossible TARDIS reliquary"

[[levels]]
id = "classical_marble_museum"
title = "Pantheon Classical Marble Museum"
path = "levels/classical_marble_museum.toml"
geometry_mode = "euclidean"
music_track = "track_marble_classical_arp"
ambience_track = "ambient_wind_courtyard"
next_level = "industrial_warehouse_yard"
description = "Euclidean Carrara & Nero Marquina marble rotunda with golden-hour open-sky sculpture garden"

[[levels]]
id = "industrial_warehouse_yard"
title = "Foundry Industrial Warehouse & Freight Yard"
path = "levels/industrial_warehouse_yard.toml"
geometry_mode = "euclidean"
music_track = "track_industrial_foundry_beat"
ambience_track = "ambient_wind_courtyard"
next_level = "non_euclidean_backrooms"
description = "Euclidean brick warehouse loading bay and open-sky asphalt freight yard"

[[levels]]
id = "non_euclidean_backrooms"
title = "Liminal Non-Euclidean Threshold"
path = "levels/non_euclidean_backrooms.toml"
geometry_mode = "non_euclidean"
music_track = "track_liminal_tape_drone"
ambience_track = "ambient_fluorescent_hum"
next_level = "nexus_citadel_hub"
description = "Non-Euclidean liminal Backrooms with Möbius mirror loop & TARDIS pocket chamber"

[[levels]]
id = "nexus_citadel_hub"
title = "Nexus Citadel — Non-Euclidean Civic Hub & Cyber Bazaar"
path = "levels/nexus_citadel_hub.toml"
geometry_mode = "hybrid"
music_track = "track_citadel_hub_plaza"
ambience_track = "ambient_cyber_city_rain"
next_level = "arctic_anomaly_observatory"
description = "Hybrid open-sky civic concourse, 6 interactive NPCs with branching quests, Cyber Bazaar, and chirality-reversing Folded Archive"

[[levels]]
id = "arctic_anomaly_observatory"
title = "Borealis Arctic Anomaly Observatory"
path = "levels/arctic_anomaly_observatory.toml"
geometry_mode = "hybrid"
music_track = "track_frozen_observatory"
ambience_track = "ambient_arctic_wind"
next_level = "physics_proving_grounds"
description = "Polar open-sky glacier camp and crystalline aurora research dome with thermal anomaly quests"

[[levels]]
id = "physics_proving_grounds"
title = "Kinetic Physics Proving Grounds"
path = "levels/physics_proving_grounds.toml"
geometry_mode = "hybrid"
music_track = "track_proving_grounds_pulse"
ambience_track = "gravity_field_hum"
next_level = "zen_garden_sanctuary"
description = "Interactive 3D physics laboratory featuring Jump Pads, 0.25G Lunar Dome, Archimedes Buoyancy Pool, Ice Möbius Lane, ropes, springs, and 3D stacked crates"

[[levels]]
id = "zen_garden_sanctuary"
title = "Sakura Zen Garden Sanctuary"
path = "levels/zen_garden_sanctuary.toml"
geometry_mode = "hybrid"
music_track = "track_zen_bamboo_flute"
ambience_track = "ambient_zen_waterfall"
next_level = "euclidean_facility"
description = "Tranquil dawn cherry-blossom courtyard, Jade Tea Pavilion, and folded Non-Euclidean Koi Pond Cloister"
"#
}

/// All 20 built-in sky, sun, fog, and post-processing lighting presets (this list plus the extended and mega presets).
pub fn builtin_environment_presets() -> Vec<EnvironmentPreset> {
    let mut presets = vec![
        EnvironmentPreset {
            id: "clear_daylight".into(),
            display_name: "Clear Noon Daylight".into(),
            description: "Crisp high-altitude blue sky with bright warm noon directional sun".into(),
            post_profile: PostProfile::CleanModern,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.10, 0.26, 0.62],
                horizon_color: [0.58, 0.74, 0.92],
                sun_dir: [0.4472136, 0.35777086, 0.8198916],
                sun_color: [1.0, 0.97, 0.90],
                sun_intensity: 2.7,
                ..SkySettings::default()
            },
            fog_color: [0.06, 0.08, 0.11],
            fog_density: 0.018,
            light_color: [1.0, 0.98, 0.94],
        },
        EnvironmentPreset {
            id: "golden_hour_sunset".into(),
            display_name: "Golden Hour Sunset".into(),
            description: "Low-angle warm amber sun casting long ray-traced architectural shadows".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.16, 0.24, 0.52],
                horizon_color: [0.95, 0.58, 0.34],
                sun_dir: [0.7808688, 0.4685213, 0.4128947],
                sun_color: [1.0, 0.78, 0.52],
                sun_intensity: 3.1,
                ..SkySettings::default()
            },
            fog_color: [0.11, 0.07, 0.05],
            fog_density: 0.025,
            light_color: [1.0, 0.92, 0.80],
        },
        EnvironmentPreset {
            id: "overcast_courtyard".into(),
            display_name: "Overcast Industrial Daylight".into(),
            description: "Soft diffused cool slate sky ideal for industrial yards and rainy streets".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.30, 0.35, 0.42],
                horizon_color: [0.60, 0.64, 0.68],
                sun_dir: [0.3162278, 0.4743416, 0.8215838],
                sun_color: [0.92, 0.94, 0.96],
                sun_intensity: 1.75,
                ..SkySettings::default()
            },
            fog_color: [0.08, 0.09, 0.10],
            fog_density: 0.038,
            light_color: [0.94, 0.96, 1.0],
        },
        EnvironmentPreset {
            id: "moonlit_night".into(),
            display_name: "Moonlit Midnight Courtyard".into(),
            description: "Deep indigo night sky with cool silver lunar directional light".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.015, 0.025, 0.065],
                horizon_color: [0.05, 0.09, 0.17],
                sun_dir: [-0.4850712, 0.3638034, 0.7950455],
                sun_color: [0.62, 0.76, 1.0],
                sun_intensity: 0.85,
                ..SkySettings::default()
            },
            fog_color: [0.02, 0.03, 0.06],
            fog_density: 0.045,
            light_color: [0.88, 0.92, 1.0],
        },
        EnvironmentPreset {
            id: "mars_red_dusk".into(),
            display_name: "Exoplanet Red Dust Atmosphere".into(),
            description: "Butterscotch-rust alien atmosphere with bright low solar disk".into(),
            post_profile: PostProfile::HighContrastSciFi,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.36, 0.16, 0.10],
                horizon_color: [0.82, 0.46, 0.26],
                sun_dir: [0.6401844, -0.3841106, 0.665258],
                sun_color: [1.0, 0.86, 0.72],
                sun_intensity: 2.35,
                ..SkySettings::default()
            },
            fog_color: [0.14, 0.07, 0.04],
            fog_density: 0.052,
            light_color: [0.90, 0.96, 1.0],
        },
        EnvironmentPreset {
            id: "cyberpunk_neon_fog".into(),
            display_name: "Cyberpunk Neon Smog".into(),
            description: "High-contrast magenta-cyan twilight haze for sci-fi facilities".into(),
            post_profile: PostProfile::HighContrastSciFi,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.04, 0.03, 0.12],
                horizon_color: [0.24, 0.08, 0.28],
                sun_dir: [0.25, 0.65, 0.7167635],
                sun_color: [0.45, 0.85, 1.0],
                sun_intensity: 1.15,
                ..SkySettings::default()
            },
            fog_color: [0.03, 0.06, 0.11],
            fog_density: 0.055,
            light_color: [0.78, 0.95, 1.0],
        },
        EnvironmentPreset {
            id: "liminal_fluorescent".into(),
            display_name: "Liminal Mono-Yellow Fluorescent".into(),
            description: "Enclosed windowless Backrooms hum with VHS camcorder color grading".into(),
            post_profile: PostProfile::RetroCamcorder,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_color: [0.05, 0.045, 0.028],
            fog_density: 0.065,
            light_color: [1.0, 0.94, 0.78],
        },
        EnvironmentPreset {
            id: "abyssal_dungeon".into(),
            display_name: "Abyssal Torchlit Sanctum".into(),
            description: "Subterranean amber torch & ember atmosphere with heavy distance falloff".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_color: [0.06, 0.032, 0.020],
            fog_density: 0.060,
            light_color: [1.0, 0.82, 0.58],
        },
    ];
    presets.extend(extended_environment_presets());
    presets.extend(mega_environment_presets());
    presets
}

/// Complete catalog of all 10 built-in Starter Content multi-genre playable level blueprints.
pub fn starter_level_catalog() -> Vec<(&'static str, &'static str, LevelBlueprint)> {
    vec![
        (
            "euclidean_facility",
            "Strict 3D Euclidean open-sky research courtyard & laboratory hall",
            starter_euclidean_blueprint(),
        ),
        (
            "non_euclidean_backrooms",
            "Non-Euclidean liminal Backrooms with Möbius mirror loop & TARDIS pocket chamber",
            starter_non_euclidean_blueprint(),
        ),
        (
            "scifi_reactor_station",
            "Euclidean sci-fi orbital fusion reactor chamber, sentry turrets, and stasis cryo-medbay",
            starter_scifi_reactor_blueprint(),
        ),
        (
            "medieval_arcane_sanctum",
            "Hybrid non-Euclidean sandstone temple, glowing rune vault, and impossible TARDIS reliquary",
            starter_medieval_sanctum_blueprint(),
        ),
        (
            "classical_marble_museum",
            "Euclidean Carrara & Nero Marquina marble rotunda with golden-hour open-sky sculpture garden",
            starter_marble_museum_blueprint(),
        ),
        (
            "industrial_warehouse_yard",
            "Euclidean brick warehouse loading bay and open-sky asphalt freight yard",
            starter_industrial_warehouse_blueprint(),
        ),
        (
            "nexus_citadel_hub",
            "Hybrid open-sky civic hub with 6 interactive NPCs, branching quests, Cyber Bazaar, and chirality-reversing Folded Archive",
            starter_nexus_citadel_blueprint(),
        ),
        (
            "arctic_anomaly_observatory",
            "Polar glacier camp & crystalline Borealis Dome with arctic field scientists and thermal anomaly quests",
            starter_arctic_observatory_blueprint(),
        ),
        (
            "physics_proving_grounds",
            "Interactive 3D physics lab: Jump Pads, 0.25G Lunar Dome, Archimedes Buoyancy Pool, Ice Möbius Lane, breakable ropes, springs & stacked crates",
            starter_physics_proving_grounds_blueprint(),
        ),
        (
            "zen_garden_sanctuary",
            "Dawn sakura courtyard, Jade Tea Pavilion & folded Non-Euclidean Koi Pond Cloister showcasing botanical & gemstone PBR materials",
            starter_zen_garden_blueprint(),
        ),
    ]
}

/// 1. Built-in declarative Euclidean starter blueprint (`GeometryMode::Euclidean`).
pub fn starter_euclidean_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Aether Euclidean Research Facility".into(),
        geometry_mode: GeometryMode::Euclidean,
        seed: 101,
        unit_meters: 2.0,
        post_profile: PostProfile::CleanModern,
        sky: SkySettings {
            enabled: true,
            // The shipped level file's sun (the default was 2.6 when it was baked).
            sun_intensity: 2.6,
            ..SkySettings::default()
        },
        fog_color: [0.06, 0.08, 0.11],
        fog_density: 0.02,
        light_color: [1.0, 0.98, 0.94],
        spawn: RoomPoseBlueprint {
            room: "west_lobby".into(),
            x: 0.5,
            y: 2.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "west_lobby".into(),
                width: 3,
                depth: 5,
                floor_z: 0.0,
                ceil_z: CEIL,
                floor_mat: "white_tile".into(),
                wall_mat: "plaster".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 0,
                pillars: vec![],
                props: vec![RoomPropDef {
                    x: 1,
                    y: 0,
                    kind: "desk".into(),
                    rotation_quarter_turns: 0,
                }],
                decals: vec![],
            },
            RoomBlueprint {
                id: "sky_courtyard".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.0,
                floor_mat: "cobblestone".into(),
                wall_mat: "concrete".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 1,
                pillars: vec![[1, 1], [4, 1], [1, 4], [4, 4]],
                props: vec![],
                decals: vec![
                    RoomDecalDef {
                        x: 2,
                        y: 2,
                        kind: "puddle".into(),
                        seed: 1,
                    },
                    RoomDecalDef {
                        x: 1,
                        y: 3,
                        kind: "moss_patch".into(),
                        seed: 2,
                    },
                ],
            },
            RoomBlueprint {
                id: "east_lab".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.65,
                floor_mat: "white_tile".into(),
                wall_mat: "brushed_steel".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 2,
                pillars: vec![[2, 2], [3, 3]],
                props: vec![
                    RoomPropDef {
                        x: 2,
                        y: 0,
                        kind: "terminal".into(),
                        rotation_quarter_turns: 1,
                    },
                    RoomPropDef {
                        x: 4,
                        y: 4,
                        kind: "server_rack".into(),
                        rotation_quarter_turns: 2,
                    },
                ],
                decals: vec![RoomDecalDef {
                    x: 1,
                    y: 2,
                    kind: "hazard_box".into(),
                    seed: 0,
                }],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "west_lobby".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "sky_courtyard".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Arch,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            ConnectionBlueprint {
                from_room: "sky_courtyard".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "east_lab".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "east_lab".into(),
            side: CardinalSide::East,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint {
                room: "west_lobby".into(),
                side: CardinalSide::North,
                offset: 1,
                decor: "room_plaque".into(),
                seed: 0,
            },
            WallSignBlueprint {
                room: "east_lab".into(),
                side: CardinalSide::South,
                offset: 1,
                decor: "security_poster".into(),
                seed: 1,
            },
        ],
        showcases: vec![
            ShowcaseBlueprint {
                name: "courtyard_arch".into(),
                pose: RoomPoseBlueprint {
                    room: "west_lobby".into(),
                    x: 2.2,
                    y: 2.5,
                    yaw_deg: 0.0,
                },
            },
            ShowcaseBlueprint {
                name: "east_lab_artifact".into(),
                pose: RoomPoseBlueprint {
                    room: "east_lab".into(),
                    x: 0.6,
                    y: 2.5,
                    yaw_deg: 0.0,
                },
            },
        ],
        actors: vec![
            BlueprintActorDef {
                id: "lobby_mannequin".into(),
                archetype: "static_prop".into(),
                room: "west_lobby".into(),
                x: 1.5,
                y: 3.8,
                z_offset: 0.0,
                yaw_deg: -90.0,
                scale: 1.0,
                mesh_asset: Some("mannequin_pawn".into()),
                audio_asset: None,
                tag: Some("scale_reference".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "lobby_plant".into(),
                archetype: "static_prop".into(),
                room: "west_lobby".into(),
                x: 2.4,
                y: 0.7,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("potted_plant".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "courtyard_drone".into(),
                archetype: "animated_prop".into(),
                room: "sky_courtyard".into(),
                x: 2.5,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 180.0,
                scale: 1.0,
                mesh_asset: Some("survey_drone".into()),
                audio_asset: Some("terminal_chime".into()),
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "courtyard_pine".into(),
                archetype: "static_prop".into(),
                room: "sky_courtyard".into(),
                x: 0.8,
                y: 4.1,
                z_offset: 0.0,
                yaw_deg: 25.0,
                scale: 1.0,
                mesh_asset: Some("pine_tree".into()),
                audio_asset: Some("ambient_wind_courtyard".into()),
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "courtyard_lamp".into(),
                archetype: "static_prop".into(),
                room: "sky_courtyard".into(),
                x: 4.1,
                y: 0.9,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("street_lamp".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "lab_obelisk".into(),
                archetype: "animated_prop".into(),
                room: "east_lab".into(),
                x: 3.5,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("obelisk_core".into()),
                audio_asset: None,
                tag: Some("objective_beacon".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "lab_holo".into(),
                archetype: "animated_prop".into(),
                room: "east_lab".into(),
                x: 2.2,
                y: 3.9,
                z_offset: 0.0,
                yaw_deg: -90.0,
                scale: 1.0,
                mesh_asset: Some("holo_terminal".into()),
                audio_asset: Some("terminal_chime".into()),
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_aether_scientist".into(),
                name: "Dr. Elena Vance".into(),
                title: "Aether Research Director".into(),
                faction: "Aether Science".into(),
                role: NpcRole::QuestGiver,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "west_lobby".into(),
                x: 1.8,
                y: 1.5,
                yaw_deg: 135.0,
                scale: 1.0,
                mesh_asset: "npc_scientist".into(),
                health: 120.0,
                move_speed: 1.15,
                interact_radius: 2.1,
                sight_range: 6.5,
                waypoints: vec![],
                greeting: "Welcome to Aether Facility! Check the courtyard survey drone on your way to the East Lab.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Our open-sky Euclidean courtyard validates sun shadows and GI before entering the East Lab. Want me to log the calibration briefing?".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Accept Briefing: Calibrate Courtyard Optics".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::StartQuest {
                                    quest_id: "aether_optics_check".into(),
                                    title: "Aether Optics Calibration".into(),
                                    objective: "Interact with the Survey Drone in Sky Courtyard and reach East Lab".into(),
                                },
                                RuleAction::PlaySfx { slug: "npc_quest_accepted".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "I'm ready to explore.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: Some("aether_optics_check".into()),
                quest_title: Some("Aether Optics Calibration".into()),
                quest_objective: Some("Interact with the Survey Drone in Sky Courtyard and reach East Lab".into()),
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [56, 204, 248],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef {
                id: "courtyard_lamp_glow".into(),
                room: "sky_courtyard".into(),
                x: 4.1,
                y: 0.9,
                z: 1.15,
                color: [1.0, 0.85, 0.55],
                intensity: 2.4,
                radius: 4.5,
                flicker: 0.04,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "obelisk_gold_light".into(),
                room: "east_lab".into(),
                x: 3.5,
                y: 2.5,
                z: 0.72,
                color: [1.0, 0.78, 0.25],
                intensity: 3.2,
                radius: 5.0,
                flicker: 0.08,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "holo_cyan_light".into(),
                room: "east_lab".into(),
                x: 2.2,
                y: 3.9,
                z: 0.78,
                color: [0.16, 0.85, 1.0],
                intensity: 2.2,
                radius: 3.8,
                flicker: 0.02,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
        ],
        triggers: vec![BlueprintTriggerDef {
            id: "courtyard_entry".into(),
            room: "sky_courtyard".into(),
            x: 1.2,
            y: 2.5,
            radius: 1.1,
            once: true,
            event_tag: "courtyard_entered".into(),
        }],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![
            EventRuleDef {
                id: "welcome_courtyard".into(),
                once: true,
                when: RuleCondition::OnTriggerEntered {
                    trigger_id: "courtyard_entry".into(),
                },
                require_item: None,
                actions: vec![
                    RuleAction::ShowMessage {
                        text: "OPEN-SKY COURTYARD — SPACE TO JUMP, LMB TO FIRE PLASMA".into(),
                        duration: 3.8,
                    },
                    RuleAction::SetObjective {
                        text: "CALIBRATE SURVEY DRONE [E] AND REACH EAST LAB EXIT".into(),
                    },
                ],
            },
            EventRuleDef {
                id: "drone_briefing".into(),
                once: true,
                when: RuleCondition::OnActorInteracted {
                    actor_id: "courtyard_drone".into(),
                },
                require_item: None,
                actions: vec![
                    RuleAction::ShowDialogue {
                        speaker: "SURVEY DRONE 01".into(),
                        text: "Optics calibrated. Proceed east to the Obelisk Core and exit bulkhead.".into(),
                    },
                    RuleAction::PlaySfx {
                        slug: "terminal_chime".into(),
                    },
                ],
            },
        ],
    }
}

/// 2. Built-in declarative Non-Euclidean Backrooms starter blueprint (`GeometryMode::NonEuclidean`).
pub fn starter_non_euclidean_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Liminal Non-Euclidean Threshold".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        seed: 404,
        unit_meters: 2.0,
        post_profile: PostProfile::RetroCamcorder,
        sky: SkySettings {
            enabled: false,
            // The shipped level file's sun (the default was 2.6 when it was baked).
            sun_intensity: 2.6,
            ..SkySettings::default()
        },
        fog_color: [0.05, 0.045, 0.028],
        fog_density: 0.065,
        light_color: [1.0, 0.94, 0.78],
        spawn: RoomPoseBlueprint {
            room: "yellow_foyer".into(),
            x: 1.5,
            y: 1.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "yellow_foyer".into(),
                width: 3,
                depth: 3,
                floor_z: 0.0,
                ceil_z: CEIL,
                floor_mat: "carpet".into(),
                wall_mat: "wallpaper".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 0,
                pillars: vec![[1, 1]],
                props: vec![],
                decals: vec![RoomDecalDef {
                    x: 2,
                    y: 1,
                    kind: "floor_arrow".into(),
                    seed: 0,
                }],
            },
            RoomBlueprint {
                id: "mobius_hall".into(),
                width: 5,
                depth: 1,
                floor_z: 0.0,
                ceil_z: CEIL,
                floor_mat: "carpet".into(),
                wall_mat: "wallpaper".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![],
                props: vec![],
                decals: vec![],
            },
            RoomBlueprint {
                id: "pocket_sanctum".into(),
                width: 5,
                depth: 3,
                floor_z: 0.0,
                ceil_z: 1.65,
                floor_mat: "wood_planks".into(),
                wall_mat: "brick".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 2,
                pillars: vec![[2, 1], [3, 2]],
                props: vec![],
                decals: vec![RoomDecalDef {
                    x: 2,
                    y: 1,
                    kind: "puddle".into(),
                    seed: 2,
                }],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "yellow_foyer".into(),
                from_side: CardinalSide::East,
                from_offset: 1,
                to_room: "mobius_hall".into(),
                to_side: CardinalSide::West,
                to_offset: 0,
                length: 1,
                kind: EdgeKind::Open,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            // Möbius Hall East wraps back into Foyer North WITH `flip = true` (mirror reversal!)
            ConnectionBlueprint {
                from_room: "mobius_hall".into(),
                from_side: CardinalSide::East,
                from_offset: 0,
                to_room: "yellow_foyer".into(),
                to_side: CardinalSide::North,
                to_offset: 1,
                length: 1,
                kind: EdgeKind::Open,
                flip: true,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            ConnectionBlueprint {
                from_room: "yellow_foyer".into(),
                from_side: CardinalSide::South,
                from_offset: 1,
                to_room: "pocket_sanctum".into(),
                to_side: CardinalSide::North,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Door,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "pocket_sanctum".into(),
            side: CardinalSide::South,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint {
                room: "yellow_foyer".into(),
                side: CardinalSide::West,
                offset: 1,
                decor: "arrow_right".into(),
                seed: 0,
            },
            WallSignBlueprint {
                room: "pocket_sanctum".into(),
                side: CardinalSide::West,
                offset: 1,
                decor: "fire_alarm".into(),
                seed: 1,
            },
        ],
        showcases: vec![ShowcaseBlueprint {
            name: "mobius_portal".into(),
            pose: RoomPoseBlueprint {
                room: "yellow_foyer".into(),
                x: 1.5,
                y: 1.5,
                yaw_deg: 0.0,
            },
        }],
        actors: vec![
            BlueprintActorDef {
                id: "foyer_caution_sign".into(),
                archetype: "static_prop".into(),
                room: "yellow_foyer".into(),
                x: 2.3,
                y: 2.3,
                z_offset: 0.0,
                yaw_deg: -135.0,
                scale: 1.0,
                mesh_asset: Some("wet_floor_sign".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "dropped_camcorder".into(),
                archetype: "static_prop".into(),
                room: "yellow_foyer".into(),
                x: 0.6,
                y: 0.6,
                z_offset: 0.0,
                yaw_deg: 35.0,
                scale: 1.0,
                mesh_asset: Some("vhs_camcorder".into()),
                audio_asset: Some("vhs_tape_glitch".into()),
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "sanctum_crt".into(),
                archetype: "static_prop".into(),
                room: "pocket_sanctum".into(),
                x: 0.8,
                y: 2.3,
                z_offset: 0.0,
                yaw_deg: -45.0,
                scale: 1.0,
                mesh_asset: Some("crt_television".into()),
                audio_asset: Some("vhs_tape_glitch".into()),
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "sanctum_sentinel".into(),
                archetype: "stalker_ai".into(),
                room: "pocket_sanctum".into(),
                x: 4.2,
                y: 1.5,
                z_offset: 0.0,
                yaw_deg: 180.0,
                scale: 1.0,
                mesh_asset: Some("sentinel_construct".into()),
                audio_asset: Some("sentinel_alert_horn".into()),
                tag: Some("hostile".into()),
                physics: ActorPhysicsDef {
                    mass: 75.0,
                    restitution: 0.15,
                    health: 120.0,
                    destructible: true,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_backrooms_scout".into(),
                name: "Scout R. Mercer".into(),
                title: "Hazmat Anomaly Mapper".into(),
                faction: "Async Research".into(),
                role: NpcRole::Scholar,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "yellow_foyer".into(),
                x: 0.7,
                y: 2.3,
                yaw_deg: -45.0,
                scale: 1.0,
                mesh_asset: "npc_hazmat_scout".into(),
                health: 110.0,
                move_speed: 1.25,
                interact_radius: 2.0,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Watch your compass—the East corridor loops back mirrored through the North wall!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "You're inside a Möbius portal fold. Walk East to flip your chirality, or head South into the Pocket Sanctum to reach the exit.".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Mark Pocket Sanctum Exit on HUD".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::SetObjective { text: "EXPLORE MÖBIUS LOOP OR EXIT VIA SOUTH POCKET SANCTUM".into() },
                                RuleAction::PlaySfx { slug: "npc_greet_chime".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Thanks, stay safe.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_scholar".into()),
                portrait_color: [236, 206, 62],
                tuning: Default::default(),
            },
        ],
        lights: vec![BlueprintLightDef {
            id: "crt_phosphor_glow".into(),
            room: "pocket_sanctum".into(),
            x: 0.9,
            y: 2.3,
            z: 0.35,
            color: [0.42, 0.72, 0.95],
            intensity: 2.0,
            radius: 3.5,
            flicker: 0.25,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            ..BlueprintLightDef::default()
        }],
        triggers: vec![BlueprintTriggerDef {
            id: "mobius_entry".into(),
            room: "mobius_hall".into(),
            x: 2.5,
            y: 0.5,
            radius: 0.85,
            once: true,
            event_tag: "mobius_warning".into(),
        }],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![EventRuleDef {
            id: "mobius_notice".into(),
            once: true,
            when: RuleCondition::OnTriggerEntered {
                trigger_id: "mobius_entry".into(),
            },
            require_item: None,
            actions: vec![RuleAction::ShowMessage {
                text: "ANOMALY DETECTED: NON-EUCLIDEAN MIRROR LOOP AHEAD".into(),
                duration: 3.2,
            }],
        }],
    }
}

/// 3. Sci-Fi Orbital Fusion Reactor Station (`GeometryMode::Euclidean`).
pub fn starter_scifi_reactor_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Helios Sci-Fi Orbital Reactor Station".into(),
        geometry_mode: GeometryMode::Euclidean,
        seed: 2084,
        unit_meters: 2.0,
        post_profile: PostProfile::HighContrastSciFi,
        sky: SkySettings {
            enabled: false,
            // The shipped level file's sun (the default was 2.6 when it was baked).
            sun_intensity: 2.6,
            ..SkySettings::default()
        },
        fog_color: [0.02, 0.05, 0.09],
        fog_density: 0.032,
        light_color: [0.84, 0.96, 1.0],
        spawn: RoomPoseBlueprint {
            room: "docking_airlock".into(),
            x: 0.6,
            y: 2.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "docking_airlock".into(),
                width: 3,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.55,
                floor_mat: "diamond_plate".into(),
                wall_mat: "scifi_hull".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 0,
                pillars: vec![],
                props: vec![RoomPropDef {
                    x: 1,
                    y: 0,
                    kind: "locker_bank".into(),
                    rotation_quarter_turns: 0,
                }],
                decals: vec![RoomDecalDef {
                    x: 2,
                    y: 2,
                    kind: "hazard_box".into(),
                    seed: 0,
                }],
            },
            RoomBlueprint {
                id: "reactor_chamber".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.90,
                floor_mat: "carbon_fiber".into(),
                wall_mat: "scifi_hull".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![[1, 1], [4, 1], [1, 4], [4, 4]],
                props: vec![],
                decals: vec![RoomDecalDef {
                    x: 2,
                    y: 2,
                    kind: "hazard_box".into(),
                    seed: 2,
                }],
            },
            RoomBlueprint {
                id: "cryo_medbay".into(),
                width: 5,
                depth: 3,
                floor_z: 0.0,
                ceil_z: 1.55,
                floor_mat: "white_tile".into(),
                wall_mat: "glass_panel".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 2,
                pillars: vec![],
                props: vec![],
                decals: vec![],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "docking_airlock".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "reactor_chamber".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            ConnectionBlueprint {
                from_room: "reactor_chamber".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "cryo_medbay".into(),
                to_side: CardinalSide::West,
                to_offset: 1,
                length: 1,
                kind: EdgeKind::Door,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "cryo_medbay".into(),
            side: CardinalSide::East,
            offset: 1,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint {
                room: "docking_airlock".into(),
                side: CardinalSide::North,
                offset: 1,
                decor: "control_panel".into(),
                seed: 0,
            },
            WallSignBlueprint {
                room: "reactor_chamber".into(),
                side: CardinalSide::North,
                offset: 2,
                decor: "biohazard_sign".into(),
                seed: 1,
            },
        ],
        showcases: vec![ShowcaseBlueprint {
            name: "reactor_core_view".into(),
            pose: RoomPoseBlueprint {
                room: "reactor_chamber".into(),
                x: 0.6,
                y: 2.5,
                yaw_deg: 0.0,
            },
        }],
        actors: vec![
            BlueprintActorDef {
                id: "airlock_bot".into(),
                archetype: "animated_prop".into(),
                room: "docking_airlock".into(),
                x: 1.6,
                y: 3.8,
                z_offset: 0.0,
                yaw_deg: -90.0,
                scale: 1.0,
                mesh_asset: Some("security_bot".into()),
                audio_asset: Some("terminal_chime".into()),
                tag: Some("patrol".into()),
                physics: ActorPhysicsDef {
                    mass: 45.0,
                    restitution: 0.25,
                    health: 80.0,
                    destructible: true,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "clearance_card".into(),
                archetype: "animated_prop".into(),
                room: "docking_airlock".into(),
                x: 2.2,
                y: 1.2,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("keycard_badge".into()),
                audio_asset: Some("keycard_pickup".into()),
                tag: Some("pickup".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "fusion_reactor".into(),
                archetype: "animated_prop".into(),
                room: "reactor_chamber".into(),
                x: 2.5,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("energy_reactor".into()),
                audio_asset: Some("ambient_reactor_drone".into()),
                tag: Some("reactor_core".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "sentry_south".into(),
                archetype: "animated_prop".into(),
                room: "reactor_chamber".into(),
                x: 2.4,
                y: 0.8,
                z_offset: 0.0,
                yaw_deg: 135.0,
                scale: 1.0,
                mesh_asset: Some("defense_turret".into()),
                audio_asset: Some("laser_turret_pulse".into()),
                tag: Some("turret".into()),
                physics: ActorPhysicsDef {
                    mass: 0.0,
                    restitution: 0.1,
                    health: 60.0,
                    destructible: true,
                    explosive_radius: 2.0,
                    explosive_force: 10.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "sentry_north".into(),
                archetype: "animated_prop".into(),
                room: "reactor_chamber".into(),
                x: 2.4,
                y: 4.2,
                z_offset: 0.0,
                yaw_deg: -135.0,
                scale: 1.0,
                mesh_asset: Some("defense_turret".into()),
                audio_asset: Some("laser_turret_pulse".into()),
                tag: Some("turret".into()),
                physics: ActorPhysicsDef {
                    mass: 0.0,
                    restitution: 0.1,
                    health: 60.0,
                    destructible: true,
                    explosive_radius: 2.0,
                    explosive_force: 10.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "spare_battery".into(),
                archetype: "static_prop".into(),
                room: "reactor_chamber".into(),
                x: 4.1,
                y: 1.2,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("power_battery".into()),
                audio_asset: Some("powerup_collect".into()),
                tag: Some("pickup".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "cryo_alpha".into(),
                archetype: "static_prop".into(),
                room: "cryo_medbay".into(),
                x: 1.6,
                y: 0.6,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("cryo_pod".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "cryo_beta".into(),
                archetype: "static_prop".into(),
                room: "cryo_medbay".into(),
                x: 3.4,
                y: 0.6,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("cryo_pod".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "medbay_holo".into(),
                archetype: "animated_prop".into(),
                room: "cryo_medbay".into(),
                x: 2.5,
                y: 2.4,
                z_offset: 0.0,
                yaw_deg: -90.0,
                scale: 1.0,
                mesh_asset: Some("holo_terminal".into()),
                audio_asset: Some("terminal_chime".into()),
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "medbay_kit".into(),
                archetype: "static_prop".into(),
                room: "cryo_medbay".into(),
                x: 0.8,
                y: 2.3,
                z_offset: 0.0,
                yaw_deg: 20.0,
                scale: 1.0,
                mesh_asset: Some("medkit_case".into()),
                audio_asset: Some("powerup_collect".into()),
                tag: Some("pickup".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_reactor_chief".into(),
                name: "Chief Kael Mercer".into(),
                title: "Fusion Reactor Engineer".into(),
                faction: "Helios Operations".into(),
                role: NpcRole::Scholar,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "docking_airlock".into(),
                x: 1.8,
                y: 1.4,
                yaw_deg: 120.0,
                scale: 1.0,
                mesh_asset: "npc_engineer".into(),
                health: 130.0,
                move_speed: 1.2,
                interact_radius: 2.1,
                sight_range: 6.5,
                waypoints: vec![],
                greeting: "Grab the Clearance Keycard by the north airlock locker to open the Cryo-Medbay bulkhead!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "The fusion core's running hot and the Cryo-Medbay bulkhead is locked down. Grab the Clearance Card nearby, or want me to top off your suit battery?".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Recharge Suit Health (+35 HP)".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::HealPlayer { amount: 35.0 },
                                RuleAction::PlaySfx { slug: "shield_recharge".into() },
                                RuleAction::ShowMessage { text: "CHIEF MERCER RECHARGED SUIT (+35 HP)".into(), duration: 2.6 },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Understood, moving to Reactor Chamber.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [248, 152, 48],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef {
                id: "fusion_core_cyan".into(),
                room: "reactor_chamber".into(),
                x: 2.5,
                y: 2.5,
                z: 0.72,
                color: [0.14, 0.88, 1.0],
                intensity: 4.0,
                radius: 6.0,
                flicker: 0.06,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "sentry_south_red".into(),
                room: "reactor_chamber".into(),
                x: 2.4,
                y: 0.8,
                z: 0.58,
                color: [1.0, 0.22, 0.12],
                intensity: 1.8,
                radius: 3.0,
                flicker: 0.12,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "cryo_medbay_teal".into(),
                room: "cryo_medbay".into(),
                x: 2.5,
                y: 1.5,
                z: 0.85,
                color: [0.22, 0.90, 0.82],
                intensity: 2.4,
                radius: 4.5,
                flicker: 0.02,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
        ],
        triggers: vec![BlueprintTriggerDef {
            id: "reactor_entry".into(),
            room: "reactor_chamber".into(),
            x: 1.0,
            y: 2.5,
            radius: 0.95,
            once: true,
            event_tag: "entered_reactor".into(),
        }],
        doors: vec![BlueprintDoorDef {
            id: "medbay_bulkhead".into(),
            room: "reactor_chamber".into(),
            side: CardinalSide::East,
            offset: 2,
            locked: true,
            open: false,
            required_item: Some("clearance_card".into()),
            open_kind: EdgeKind::Door,
            closed_kind: EdgeKind::Wall,
        }],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![
            EventRuleDef {
                id: "pickup_keycard_unlocks_medbay".into(),
                once: true,
                when: RuleCondition::OnActorInteracted {
                    actor_id: "clearance_card".into(),
                },
                require_item: None,
                actions: vec![
                    RuleAction::GiveItem {
                        item: "clearance_card".into(),
                    },
                    RuleAction::UnlockDoor {
                        door_id: "medbay_bulkhead".into(),
                    },
                    RuleAction::OpenDoor {
                        door_id: "medbay_bulkhead".into(),
                    },
                    RuleAction::PlaySfx {
                        slug: "door_hydraulic_open".into(),
                    },
                    RuleAction::ShowMessage {
                        text: "CLEARANCE CARD ACQUIRED — CRYO-MEDBAY BULKHEAD OPENED".into(),
                        duration: 4.0,
                    },
                    RuleAction::SetObjective {
                        text: "PASS THROUGH REACTOR CHAMBER TO CRYO-MEDBAY EXIT".into(),
                    },
                ],
            },
            EventRuleDef {
                id: "medkit_heal".into(),
                once: true,
                when: RuleCondition::OnActorInteracted {
                    actor_id: "medbay_kit".into(),
                },
                require_item: None,
                actions: vec![
                    RuleAction::HealPlayer { amount: 50.0 },
                    RuleAction::PlaySfx {
                        slug: "powerup_collect".into(),
                    },
                    RuleAction::ShowMessage {
                        text: "MEDKIT APPLIED (+50 HEALTH)".into(),
                        duration: 2.8,
                    },
                ],
            },
        ],
    }
}

/// 4. Medieval & Fantasy Non-Euclidean Arcane Sanctum (`GeometryMode::Hybrid`).
pub fn starter_medieval_sanctum_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Eldritch Non-Euclidean Arcane Sanctum".into(),
        geometry_mode: GeometryMode::Hybrid,
        seed: 777,
        unit_meters: 2.0,
        post_profile: PostProfile::CinematicFilmic,
        sky: SkySettings {
            enabled: false,
            // The shipped level file's sun (the default was 2.6 when it was baked).
            sun_intensity: 2.6,
            ..SkySettings::default()
        },
        fog_color: [0.06, 0.032, 0.020],
        fog_density: 0.048,
        light_color: [1.0, 0.84, 0.60],
        spawn: RoomPoseBlueprint {
            room: "sandstone_nave".into(),
            x: 0.6,
            y: 2.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "sandstone_nave".into(),
                width: 3,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.70,
                floor_mat: "cobblestone".into(),
                wall_mat: "sandstone".into(),
                ceil_mat: "wood_planks".into(),
                open_sky: false,
                light_every: 2,
                zone: 0,
                pillars: vec![],
                props: vec![],
                decals: vec![
                    RoomDecalDef {
                        x: 1,
                        y: 2,
                        kind: "rune_circle".into(),
                        seed: 0,
                    },
                    RoomDecalDef {
                        x: 2,
                        y: 1,
                        kind: "moss_patch".into(),
                        seed: 1,
                    },
                ],
            },
            RoomBlueprint {
                id: "ember_vault".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.85,
                floor_mat: "granite".into(),
                wall_mat: "brick".into(),
                ceil_mat: "dark_walnut".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![[1, 1], [4, 1], [1, 4], [4, 4]],
                props: vec![],
                decals: vec![
                    RoomDecalDef {
                        x: 2,
                        y: 2,
                        kind: "rune_circle".into(),
                        seed: 3,
                    },
                    RoomDecalDef {
                        x: 3,
                        y: 2,
                        kind: "scorch_mark".into(),
                        seed: 1,
                    },
                ],
            },
            RoomBlueprint {
                id: "tardis_reliquary".into(),
                width: 5,
                depth: 3,
                floor_z: 0.0,
                ceil_z: 1.75,
                floor_mat: "checker_tile".into(),
                wall_mat: "marble_black".into(),
                ceil_mat: "gold_leaf".into(),
                open_sky: false,
                light_every: 2,
                zone: 2,
                pillars: vec![[2, 1], [3, 2]],
                props: vec![],
                decals: vec![RoomDecalDef {
                    x: 2,
                    y: 1,
                    kind: "rune_circle".into(),
                    seed: 5,
                }],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "sandstone_nave".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "ember_vault".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Arch,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            // Impossible orientation-reversing TARDIS pocket vault doorway on North wall!
            ConnectionBlueprint {
                from_room: "sandstone_nave".into(),
                from_side: CardinalSide::North,
                from_offset: 1,
                to_room: "tardis_reliquary".into(),
                to_side: CardinalSide::South,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Arch,
                flip: true,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "tardis_reliquary".into(),
            side: CardinalSide::North,
            offset: 2,
            exit_sign: false,
            visuals: None,
        }],
        signs: vec![],
        showcases: vec![ShowcaseBlueprint {
            name: "arcane_altar_view".into(),
            pose: RoomPoseBlueprint {
                room: "ember_vault".into(),
                x: 0.6,
                y: 2.5,
                yaw_deg: 0.0,
            },
        }],
        actors: vec![
            BlueprintActorDef {
                id: "nave_crystals".into(),
                archetype: "static_prop".into(),
                room: "sandstone_nave".into(),
                x: 2.3,
                y: 0.7,
                z_offset: 0.0,
                yaw_deg: 40.0,
                scale: 1.0,
                mesh_asset: Some("crystal_cluster".into()),
                audio_asset: Some("ambient_dungeon_rumble".into()),
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "nave_torch".into(),
                archetype: "animated_prop".into(),
                room: "sandstone_nave".into(),
                x: 0.35,
                y: 3.9,
                z_offset: 0.75,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("wall_torch".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "vault_altar".into(),
                archetype: "static_prop".into(),
                room: "ember_vault".into(),
                x: 2.5,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("ancient_altar".into()),
                audio_asset: None,
                tag: Some("altar".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "excalibur_stone".into(),
                archetype: "static_prop".into(),
                room: "ember_vault".into(),
                x: 3.9,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 180.0,
                scale: 1.0,
                mesh_asset: Some("sword_in_stone".into()),
                audio_asset: Some("powerup_collect".into()),
                tag: Some("relic".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "chest_south".into(),
                archetype: "static_prop".into(),
                room: "ember_vault".into(),
                x: 2.5,
                y: 0.65,
                z_offset: 0.0,
                yaw_deg: 90.0,
                scale: 1.0,
                mesh_asset: Some("treasure_chest".into()),
                audio_asset: None,
                tag: Some("loot".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "chest_north".into(),
                archetype: "static_prop".into(),
                room: "ember_vault".into(),
                x: 2.5,
                y: 4.35,
                z_offset: 0.0,
                yaw_deg: -90.0,
                scale: 1.0,
                mesh_asset: Some("treasure_chest".into()),
                audio_asset: None,
                tag: Some("loot".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "reliquary_obelisk".into(),
                archetype: "animated_prop".into(),
                room: "tardis_reliquary".into(),
                x: 2.5,
                y: 1.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("obelisk_core".into()),
                audio_asset: Some("mirror_chirality_flip".into()),
                tag: Some("objective_beacon".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_sanctum_knight".into(),
                name: "Sir Rowan Vale".into(),
                title: "Sanctum Guardian Knight".into(),
                faction: "Dawn Order".into(),
                role: NpcRole::Guard,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::GuardPost,
                room: "sandstone_nave".into(),
                x: 1.8,
                y: 3.4,
                yaw_deg: -135.0,
                scale: 1.0,
                mesh_asset: "npc_knight".into(),
                health: 180.0,
                move_speed: 1.15,
                interact_radius: 2.1,
                sight_range: 7.0,
                waypoints: vec![],
                greeting: "Halt, traveler! Seek the blade in the Ember Vault before entering the impossible North Archway.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Beyond the North Archway lies the TARDIS Reliquary—larger inside than its stone doorway permits. Claim the Arcane Blade in the Ember Vault to the east first.".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Accept Quest: Claim the Arcane Blade".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::StartQuest {
                                    quest_id: "sanctum_blade".into(),
                                    title: "Claim the Arcane Blade".into(),
                                    objective: "Retrieve the Sword in the Stone inside the Ember Vault".into(),
                                },
                                RuleAction::PlaySfx { slug: "npc_quest_accepted".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Farewell, Sir Rowan.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: Some("sanctum_blade".into()),
                quest_title: Some("Claim the Arcane Blade".into()),
                quest_objective: Some("Retrieve the Sword in the Stone inside the Ember Vault".into()),
                voice_sfx: Some("npc_voice_synth_scholar".into()),
                portrait_color: [232, 186, 84],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef {
                id: "nave_torch_fire".into(),
                room: "sandstone_nave".into(),
                x: 0.45,
                y: 3.9,
                z: 1.05,
                color: [1.0, 0.50, 0.14],
                intensity: 3.4,
                radius: 5.0,
                flicker: 0.30,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "nave_crystal_violet".into(),
                room: "sandstone_nave".into(),
                x: 2.3,
                y: 0.7,
                z: 0.48,
                color: [0.68, 0.26, 1.0],
                intensity: 2.8,
                radius: 4.2,
                flicker: 0.08,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "altar_amber_glow".into(),
                room: "ember_vault".into(),
                x: 2.5,
                y: 2.5,
                z: 0.90,
                color: [1.0, 0.68, 0.22],
                intensity: 3.6,
                radius: 5.5,
                flicker: 0.16,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "reliquary_gold_pulse".into(),
                room: "tardis_reliquary".into(),
                x: 2.5,
                y: 1.5,
                z: 0.78,
                color: [1.0, 0.80, 0.25],
                intensity: 3.2,
                radius: 5.0,
                flicker: 0.10,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
        ],
        triggers: vec![],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![EventRuleDef {
            id: "claim_excalibur".into(),
            once: true,
            when: RuleCondition::OnActorInteracted {
                actor_id: "excalibur_stone".into(),
            },
            require_item: None,
            actions: vec![
                RuleAction::GiveItem {
                    item: "arcane_blade".into(),
                },
                RuleAction::ShowDialogue {
                    speaker: "ANCIENT SANCTUM".into(),
                    text: "The blade resonates with the impossible North Archway. Enter the TARDIS Reliquary.".into(),
                },
                RuleAction::PlaySfx {
                    slug: "powerup_collect".into(),
                },
            ],
        }],
    }
}

/// 5. Classical Marble Museum & Golden-Hour Sculpture Garden (`GeometryMode::Euclidean`).
pub fn starter_marble_museum_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Pantheon Classical Marble Museum".into(),
        geometry_mode: GeometryMode::Euclidean,
        seed: 512,
        unit_meters: 2.0,
        post_profile: PostProfile::CleanModern,
        sky: SkySettings {
            enabled: true,
            zenith_color: [0.16, 0.26, 0.54],
            horizon_color: [0.94, 0.60, 0.36],
            sun_dir: [0.74, 0.44, 0.508],
            sun_color: [1.0, 0.80, 0.56],
            sun_intensity: 2.9,
            ..SkySettings::default()
        },
        fog_color: [0.09, 0.07, 0.06],
        fog_density: 0.018,
        light_color: [1.0, 0.95, 0.86],
        spawn: RoomPoseBlueprint {
            room: "grand_rotunda".into(),
            x: 0.7,
            y: 2.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "grand_rotunda".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.85,
                floor_mat: "checker_tile".into(),
                wall_mat: "marble_white".into(),
                ceil_mat: "dark_walnut".into(),
                open_sky: false,
                light_every: 2,
                zone: 0,
                pillars: vec![[1, 1], [4, 1], [1, 4], [4, 4]],
                props: vec![],
                decals: vec![],
            },
            RoomBlueprint {
                id: "sculpture_garden".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.10,
                floor_mat: "grass_turf".into(),
                wall_mat: "terracotta".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 1,
                pillars: vec![],
                props: vec![],
                decals: vec![RoomDecalDef {
                    x: 2,
                    y: 1,
                    kind: "puddle".into(),
                    seed: 4,
                }],
            },
            RoomBlueprint {
                id: "noir_gallery".into(),
                width: 3,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.65,
                floor_mat: "parquet_wood".into(),
                wall_mat: "marble_black".into(),
                ceil_mat: "ceil_tile".into(),
                open_sky: false,
                light_every: 2,
                zone: 2,
                pillars: vec![],
                props: vec![RoomPropDef {
                    x: 1,
                    y: 4,
                    kind: "bench".into(),
                    rotation_quarter_turns: 0,
                }],
                decals: vec![],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "grand_rotunda".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "sculpture_garden".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Arch,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            ConnectionBlueprint {
                from_room: "sculpture_garden".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "noir_gallery".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "noir_gallery".into(),
            side: CardinalSide::East,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![WallSignBlueprint {
            room: "grand_rotunda".into(),
            side: CardinalSide::North,
            offset: 2,
            decor: "room_plaque".into(),
            seed: 2,
        }],
        showcases: vec![
            ShowcaseBlueprint {
                name: "rotunda_hall".into(),
                pose: RoomPoseBlueprint {
                    room: "grand_rotunda".into(),
                    x: 0.7,
                    y: 2.5,
                    yaw_deg: 0.0,
                },
            },
            ShowcaseBlueprint {
                name: "garden_fountain_view".into(),
                pose: RoomPoseBlueprint {
                    room: "sculpture_garden".into(),
                    x: 0.7,
                    y: 2.5,
                    yaw_deg: 0.0,
                },
            },
        ],
        actors: vec![
            BlueprintActorDef {
                id: "rotunda_pedestal_south".into(),
                archetype: "static_prop".into(),
                room: "grand_rotunda".into(),
                x: 2.5,
                y: 1.4,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("spiral_pedestal".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "rotunda_pedestal_north".into(),
                archetype: "static_prop".into(),
                room: "grand_rotunda".into(),
                x: 2.5,
                y: 3.6,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("spiral_pedestal".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "rotunda_statue".into(),
                archetype: "static_prop".into(),
                room: "grand_rotunda".into(),
                x: 3.6,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 180.0,
                scale: 1.05,
                mesh_asset: Some("mannequin_pawn".into()),
                audio_asset: None,
                tag: Some("sculpture".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "garden_fountain".into(),
                archetype: "static_prop".into(),
                room: "sculpture_garden".into(),
                x: 2.5,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("fountain_basin".into()),
                audio_asset: Some("footstep_water_splash".into()),
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "garden_pine_sw".into(),
                archetype: "static_prop".into(),
                room: "sculpture_garden".into(),
                x: 0.9,
                y: 0.9,
                z_offset: 0.0,
                yaw_deg: 15.0,
                scale: 1.0,
                mesh_asset: Some("pine_tree".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "garden_pine_ne".into(),
                archetype: "static_prop".into(),
                room: "sculpture_garden".into(),
                x: 4.1,
                y: 4.1,
                z_offset: 0.0,
                yaw_deg: -35.0,
                scale: 1.0,
                mesh_asset: Some("pine_tree".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "garden_boulder".into(),
                archetype: "static_prop".into(),
                room: "sculpture_garden".into(),
                x: 4.0,
                y: 1.0,
                z_offset: 0.0,
                yaw_deg: 50.0,
                scale: 1.0,
                mesh_asset: Some("boulder_rock".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "noir_obelisk".into(),
                archetype: "animated_prop".into(),
                room: "noir_gallery".into(),
                x: 1.5,
                y: 1.2,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("obelisk_core".into()),
                audio_asset: None,
                tag: Some("exhibit".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_museum_curator".into(),
                name: "AURA-7".into(),
                title: "Pantheon Museum Docent".into(),
                faction: "Pantheon Trust".into(),
                role: NpcRole::Villager,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "grand_rotunda".into(),
                x: 2.2,
                y: 1.6,
                yaw_deg: 145.0,
                scale: 1.0,
                mesh_asset: "npc_android_guide".into(),
                health: 120.0,
                move_speed: 1.25,
                interact_radius: 2.1,
                sight_range: 6.5,
                waypoints: vec![],
                greeting: "Welcome to the Pantheon Marble Museum. Enjoy the golden-hour Sculpture Garden to the east!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "This rotunda pairs Carrara marble with ray-traced golden-hour sunlight spilling from the Sculpture Garden. Continue east to the Noir Gallery to complete the tour.".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Log Curated Gallery Tour".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::SetObjective { text: "TOUR THE SCULPTURE GARDEN & NOIR GALLERY EXIT".into() },
                                RuleAction::PlaySfx { slug: "npc_greet_chime".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Thank you, AURA-7.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [108, 228, 255],
                tuning: Default::default(),
            },
        ],
        lights: vec![BlueprintLightDef {
            id: "noir_gallery_accent".into(),
            room: "noir_gallery".into(),
            x: 1.5,
            y: 1.2,
            z: 0.85,
            color: [1.0, 0.82, 0.34],
            intensity: 3.0,
            radius: 4.5,
            flicker: 0.04,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            ..BlueprintLightDef::default()
        }],
        triggers: vec![],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![],
    }
}

/// 6. Industrial Brick Warehouse & Asphalt Freight Yard (`GeometryMode::Euclidean`).
pub fn starter_industrial_warehouse_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Foundry Industrial Warehouse & Freight Yard".into(),
        geometry_mode: GeometryMode::Euclidean,
        seed: 909,
        unit_meters: 2.0,
        post_profile: PostProfile::CinematicFilmic,
        sky: SkySettings {
            enabled: true,
            zenith_color: [0.28, 0.34, 0.42],
            horizon_color: [0.60, 0.64, 0.68],
            sun_dir: [0.35, 0.45, 0.8215838],
            sun_color: [0.95, 0.94, 0.90],
            sun_intensity: 2.0,
            ..SkySettings::default()
        },
        fog_color: [0.07, 0.08, 0.09],
        fog_density: 0.030,
        light_color: [1.0, 0.95, 0.86],
        spawn: RoomPoseBlueprint {
            room: "loading_bay".into(),
            x: 0.6,
            y: 2.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "loading_bay".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.75,
                floor_mat: "concrete".into(),
                wall_mat: "brick".into(),
                ceil_mat: "rusted_iron".into(),
                open_sky: false,
                light_every: 2,
                zone: 0,
                pillars: vec![[2, 1], [2, 4]],
                props: vec![
                    RoomPropDef {
                        x: 1,
                        y: 0,
                        kind: "workbench".into(),
                        rotation_quarter_turns: 0,
                    },
                    RoomPropDef {
                        x: 3,
                        y: 0,
                        kind: "shelf".into(),
                        rotation_quarter_turns: 0,
                    },
                ],
                decals: vec![
                    RoomDecalDef {
                        x: 2,
                        y: 2,
                        kind: "oil_slick".into(),
                        seed: 1,
                    },
                    RoomDecalDef {
                        x: 3,
                        y: 2,
                        kind: "hazard_box".into(),
                        seed: 2,
                    },
                ],
            },
            RoomBlueprint {
                id: "asphalt_freight_yard".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.05,
                floor_mat: "asphalt".into(),
                wall_mat: "concrete".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 1,
                pillars: vec![],
                props: vec![],
                decals: vec![
                    RoomDecalDef {
                        x: 1,
                        y: 2,
                        kind: "crosswalk_stripe".into(),
                        seed: 0,
                    },
                    RoomDecalDef {
                        x: 2,
                        y: 2,
                        kind: "crosswalk_stripe".into(),
                        seed: 0,
                    },
                    RoomDecalDef {
                        x: 3,
                        y: 3,
                        kind: "manhole_cover".into(),
                        seed: 1,
                    },
                    RoomDecalDef {
                        x: 2,
                        y: 1,
                        kind: "puddle".into(),
                        seed: 3,
                    },
                ],
            },
        ],
        connections: vec![ConnectionBlueprint {
            from_room: "loading_bay".into(),
            from_side: CardinalSide::East,
            from_offset: 2,
            to_room: "asphalt_freight_yard".into(),
            to_side: CardinalSide::West,
            to_offset: 2,
            length: 1,
            kind: EdgeKind::Wide,
            flip: false,
            dz: 0.0,
            one_way: false,
            visuals: None,
        }],
        exits: vec![ExitBlueprint {
            room: "asphalt_freight_yard".into(),
            side: CardinalSide::East,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint {
                room: "loading_bay".into(),
                side: CardinalSide::North,
                offset: 1,
                decor: "hazard_placard".into(),
                seed: 0,
            },
            WallSignBlueprint {
                room: "loading_bay".into(),
                side: CardinalSide::West,
                offset: 2,
                decor: "pipe_conduit".into(),
                seed: 1,
            },
        ],
        showcases: vec![
            ShowcaseBlueprint {
                name: "warehouse_floor".into(),
                pose: RoomPoseBlueprint {
                    room: "loading_bay".into(),
                    x: 0.7,
                    y: 2.5,
                    yaw_deg: 0.0,
                },
            },
            ShowcaseBlueprint {
                name: "freight_yard".into(),
                pose: RoomPoseBlueprint {
                    room: "asphalt_freight_yard".into(),
                    x: 0.6,
                    y: 2.5,
                    yaw_deg: 0.0,
                },
            },
        ],
        actors: vec![
            BlueprintActorDef {
                id: "bay_forklift".into(),
                archetype: "static_prop".into(),
                room: "loading_bay".into(),
                x: 2.6,
                y: 3.7,
                z_offset: 0.0,
                yaw_deg: -25.0,
                scale: 1.0,
                mesh_asset: Some("forklift_cart".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "bay_crate".into(),
                archetype: "static_prop".into(),
                room: "loading_bay".into(),
                x: 3.9,
                y: 1.3,
                z_offset: 0.0,
                yaw_deg: 10.0,
                scale: 1.0,
                mesh_asset: Some("cargo_crate".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "bay_red_barrel".into(),
                archetype: "static_prop".into(),
                room: "loading_bay".into(),
                x: 1.4,
                y: 3.9,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("explosive_barrel".into()),
                audio_asset: Some("explosion_thud".into()),
                tag: Some("hazard".into()),
                physics: ActorPhysicsDef {
                    mass: 14.0,
                    restitution: 0.28,
                    health: 25.0,
                    destructible: true,
                    explosive_radius: 3.2,
                    explosive_force: 18.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "bay_standpipe".into(),
                archetype: "static_prop".into(),
                room: "loading_bay".into(),
                x: 4.3,
                y: 4.3,
                z_offset: 0.0,
                yaw_deg: 180.0,
                scale: 1.0,
                mesh_asset: Some("pipe_valve_assembly".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "yard_pallet".into(),
                archetype: "static_prop".into(),
                room: "asphalt_freight_yard".into(),
                x: 1.6,
                y: 1.0,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("wooden_pallet".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "yard_drum".into(),
                archetype: "static_prop".into(),
                room: "asphalt_freight_yard".into(),
                x: 3.6,
                y: 1.1,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("oil_drum".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "yard_cone_a".into(),
                archetype: "static_prop".into(),
                room: "asphalt_freight_yard".into(),
                x: 1.4,
                y: 3.3,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("traffic_cone".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "yard_cone_b".into(),
                archetype: "static_prop".into(),
                room: "asphalt_freight_yard".into(),
                x: 2.8,
                y: 3.3,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("traffic_cone".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "yard_lamp".into(),
                archetype: "static_prop".into(),
                room: "asphalt_freight_yard".into(),
                x: 4.2,
                y: 4.1,
                z_offset: 0.0,
                yaw_deg: -135.0,
                scale: 1.0,
                mesh_asset: Some("street_lamp".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_yard_foreman".into(),
                name: "Foreman Vance".into(),
                title: "Foundry Logistics Lead".into(),
                faction: "Foundry Works".into(),
                role: NpcRole::QuestGiver,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "loading_bay".into(),
                x: 1.5,
                y: 1.6,
                yaw_deg: 135.0,
                scale: 1.0,
                mesh_asset: "npc_engineer".into(),
                health: 130.0,
                move_speed: 1.2,
                interact_radius: 2.1,
                sight_range: 6.5,
                waypoints: vec![],
                greeting: "Watch your aim around the volatile red barrels—try firing plasma [LMB] or tossing crates [RMB]!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "We're testing rigid-body debris shockwaves in the loading bay. Detonate the volatile red barrel safely, then exit east through the Asphalt Freight Yard.".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Accept Safety Test: Detonate Volatile Barrel".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::StartQuest {
                                    quest_id: "foundry_blast_test".into(),
                                    title: "Foundry Physics Blast Test".into(),
                                    objective: "Detonate the volatile barrel with plasma [LMB] and exit east".into(),
                                },
                                RuleAction::PlaySfx { slug: "npc_quest_accepted".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Got it, thanks.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: Some("foundry_blast_test".into()),
                quest_title: Some("Foundry Physics Blast Test".into()),
                quest_objective: Some("Detonate the volatile barrel with plasma [LMB] and exit east".into()),
                voice_sfx: Some("npc_voice_synth_merchant".into()),
                portrait_color: [248, 162, 58],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef {
                id: "warehouse_sodium_glow".into(),
                room: "loading_bay".into(),
                x: 2.5,
                y: 2.5,
                z: 1.45,
                color: [1.0, 0.72, 0.32],
                intensity: 2.8,
                radius: 5.5,
                flicker: 0.05,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "hazard_beacon_red".into(),
                room: "loading_bay".into(),
                x: 1.4,
                y: 3.9,
                z: 0.90,
                color: [1.0, 0.20, 0.10],
                intensity: 2.4,
                radius: 3.6,
                flicker: 0.35,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
        ],
        triggers: vec![],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![EventRuleDef {
            id: "barrel_detonated_rule".into(),
            once: true,
            when: RuleCondition::OnActorDestroyed {
                actor_id: "bay_red_barrel".into(),
            },
            require_item: None,
            actions: vec![RuleAction::ShowMessage {
                text: "VOLATILE BARREL DETONATED — SHOCKWAVE PROPAGATED!".into(),
                duration: 3.5,
            }],
        }],
    }
}

// ============================================================================
// 21 Procedural DSP 16-bit PCM `.wav` Spatial Audio & Ambience Synthesizers
// ============================================================================

struct AudioClipSpec {
    slug: &'static str,
    category: &'static str,
    description: &'static str,
    duration_secs: f32,
    sample_fn: fn(f32) -> f32,
}

fn builtin_audio_specs() -> [AudioClipSpec; 21] {
    [
        // Ambience (4)
        AudioClipSpec {
            slug: "ambient_fluorescent_hum",
            category: "ambience",
            description: "60Hz/120Hz/240Hz spatial office luminaire ballast hum loop",
            duration_secs: 1.50,
            sample_fn: synth_hum_sample,
        },
        AudioClipSpec {
            slug: "ambient_wind_courtyard",
            category: "ambience",
            description: "Open-sky breezy courtyard wind swell loop",
            duration_secs: 1.80,
            sample_fn: synth_wind_sample,
        },
        AudioClipSpec {
            slug: "ambient_reactor_drone",
            category: "ambience",
            description: "Deep sci-fi magnetic containment fusion core harmonic drone",
            duration_secs: 1.60,
            sample_fn: synth_reactor_drone_sample,
        },
        AudioClipSpec {
            slug: "ambient_dungeon_rumble",
            category: "ambience",
            description: "Subterranean stone cavern low-frequency resonance loop",
            duration_secs: 1.80,
            sample_fn: synth_dungeon_rumble_sample,
        },
        // Footsteps (7)
        AudioClipSpec {
            slug: "footstep_concrete",
            category: "footsteps",
            description: "Crisp architectural concrete & ceramic tile footstep",
            duration_secs: 0.24,
            sample_fn: synth_step_concrete,
        },
        AudioClipSpec {
            slug: "footstep_carpet",
            category: "footsteps",
            description: "Damped soft loop-pile Backrooms carpet footstep",
            duration_secs: 0.22,
            sample_fn: synth_step_carpet,
        },
        AudioClipSpec {
            slug: "footstep_metal",
            category: "footsteps",
            description: "Resonant industrial diamond-plate & catwalk metallic boot clank",
            duration_secs: 0.28,
            sample_fn: synth_step_metal,
        },
        AudioClipSpec {
            slug: "footstep_wood",
            category: "footsteps",
            description: "Hollow hardwood parquet & oak plank footstep",
            duration_secs: 0.25,
            sample_fn: synth_step_wood,
        },
        AudioClipSpec {
            slug: "footstep_gravel",
            category: "footsteps",
            description: "Crunchy exterior gravel & dirt courtyard step",
            duration_secs: 0.26,
            sample_fn: synth_step_gravel,
        },
        AudioClipSpec {
            slug: "footstep_grass",
            category: "footsteps",
            description: "Soft lawn and turf footstep",
            duration_secs: 0.22,
            sample_fn: synth_step_grass,
        },
        AudioClipSpec {
            slug: "footstep_water_splash",
            category: "footsteps",
            description: "Shallow puddle & courtyard fountain water splash",
            duration_secs: 0.34,
            sample_fn: synth_step_water,
        },
        // Interactions & Pickups (4)
        AudioClipSpec {
            slug: "terminal_chime",
            category: "interaction",
            description: "Dual-tone sci-fi holographic console confirmation chime",
            duration_secs: 0.65,
            sample_fn: synth_chime_sample,
        },
        AudioClipSpec {
            slug: "door_hydraulic_open",
            category: "interaction",
            description: "Pneumatic bulkhead security door unlatch & hiss",
            duration_secs: 0.80,
            sample_fn: synth_door_hydraulic,
        },
        AudioClipSpec {
            slug: "keycard_pickup",
            category: "interaction",
            description: "Crisp electronic clearance badge chirp",
            duration_secs: 0.38,
            sample_fn: synth_keycard_pickup,
        },
        AudioClipSpec {
            slug: "powerup_collect",
            category: "interaction",
            description: "Ascending arpeggiated harmonic relic & battery pickup chime",
            duration_secs: 0.72,
            sample_fn: synth_powerup_collect,
        },
        // Non-Euclidean Portals (2)
        AudioClipSpec {
            slug: "portal_transition",
            category: "portal",
            description: "Subtle Riemannian chart crossing spatial warp shimmer",
            duration_secs: 0.85,
            sample_fn: synth_portal_sample,
        },
        AudioClipSpec {
            slug: "mirror_chirality_flip",
            category: "portal",
            description: "Phase-inverted Möbius mirror portal chirality reversal sweep",
            duration_secs: 0.95,
            sample_fn: synth_mirror_flip,
        },
        // Combat, AI & Horror FX (4)
        AudioClipSpec {
            slug: "laser_turret_pulse",
            category: "combat",
            description: "High-energy sentry turret plasma bolt discharge",
            duration_secs: 0.36,
            sample_fn: synth_laser_pulse,
        },
        AudioClipSpec {
            slug: "explosion_thud",
            category: "combat",
            description: "Punchy sub-bass barrel detonation & debris tail",
            duration_secs: 1.10,
            sample_fn: synth_explosion_thud,
        },
        AudioClipSpec {
            slug: "sentinel_alert_horn",
            category: "ai",
            description: "Dissonant metallic stalker sentinel detection horn",
            duration_secs: 0.95,
            sample_fn: synth_sentinel_horn,
        },
        AudioClipSpec {
            slug: "vhs_tape_glitch",
            category: "horror",
            description: "Analog camcorder tracking tear & CRT static burst",
            duration_secs: 0.50,
            sample_fn: synth_vhs_glitch,
        },
    ]
}

fn hash_noise(t: f32, seed: u32) -> f32 {
    let idx = (t * 22_050.0) as u32;
    let mut x = idx.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    ((x & 0xFFFF) as f32 / 32767.5) - 1.0
}

fn synth_hum_sample(t: f32) -> f32 {
    let f60 = (t * 60.0 * TAU).sin() * 0.25;
    let f120 = (t * 120.0 * TAU).sin() * 0.45;
    let f240 = (t * 240.0 * TAU).sin() * 0.15;
    (f60 + f120 + f240) * 0.42
}

fn synth_wind_sample(t: f32) -> f32 {
    let swell = 0.55 + 0.45 * (t * 1.1 * TAU).sin();
    let n0 = hash_noise(t * 0.18, 11);
    let n1 = hash_noise(t * 0.09, 29);
    let whistle = (t * (310.0 + 35.0 * (t * 1.7).sin()) * TAU).sin() * 0.08;
    ((n0 * 0.45 + n1 * 0.55) * 0.28 + whistle) * swell
}

fn synth_reactor_drone_sample(t: f32) -> f32 {
    let pulse = 0.72 + 0.28 * (t * 2.5 * TAU).sin();
    let sub = (t * 48.0 * TAU).sin() * 0.50;
    let fifth = (t * 72.0 * TAU).sin() * 0.30;
    let shimmer = (t * 192.0 * TAU + (t * 5.0).sin() * 1.5).sin() * 0.16;
    (sub + fifth + shimmer) * pulse * 0.48
}

fn synth_dungeon_rumble_sample(t: f32) -> f32 {
    let sub = (t * 36.0 * TAU).sin() * 0.45 + (t * 54.0 * TAU).sin() * 0.25;
    let grit = hash_noise(t * 0.06, 77) * 0.22;
    (sub + grit) * (0.65 + 0.35 * (t * 0.8 * TAU).cos()) * 0.45
}

fn synth_step_concrete(t: f32) -> f32 {
    let env = (-t * 28.0).exp();
    let thud = (t * 145.0 * TAU).sin();
    let click = hash_noise(t, 101) * (-t * 65.0).exp();
    (thud * 0.62 + click * 0.38) * env * 0.65
}

fn synth_step_carpet(t: f32) -> f32 {
    let env = (-t * 24.0).exp();
    let thud = (t * 88.0 * TAU).sin() * 0.78;
    let brush = hash_noise(t * 0.35, 103) * (-t * 35.0).exp() * 0.22;
    (thud + brush) * env * 0.52
}

fn synth_step_metal(t: f32) -> f32 {
    let env = (-t * 19.0).exp();
    let ring1 = (t * 240.0 * TAU).sin() * 0.45;
    let ring2 = (t * 615.0 * TAU).sin() * 0.30;
    let ring3 = (t * 1180.0 * TAU).sin() * (-t * 38.0).exp() * 0.25;
    (ring1 + ring2 + ring3) * env * 0.65
}

fn synth_step_wood(t: f32) -> f32 {
    let env = (-t * 25.0).exp();
    let knock = (t * 128.0 * TAU).sin() * 0.65 + (t * 275.0 * TAU).sin() * 0.35;
    knock * env * 0.62
}

fn synth_step_gravel(t: f32) -> f32 {
    let env = (t / 0.03).min(1.0) * (-t * 16.0).exp();
    let gate = ((t * 190.0).sin() * (t * 430.0).cos()).abs();
    hash_noise(t * 0.75, 131) * gate * env * 0.75
}

/// Soft lawn step: a damped low heel thud with a short, quiet high rustle of blades on top.
fn synth_step_grass(t: f32) -> f32 {
    let env = (t / 0.012).min(1.0) * (-t * 22.0).exp();
    let thud = (t * 82.0 * TAU).sin() * 0.62;
    let rustle = hash_noise(t, 137) * (-t * 70.0).exp() * 0.30;
    (thud + rustle) * env * 0.42
}

fn synth_step_water(t: f32) -> f32 {
    let env = (t / 0.02).min(1.0) * (-t * 11.0).exp();
    let drop = (t * (420.0 + 260.0 * (t * 28.0).sin()) * TAU).sin() * 0.35;
    let splash = hash_noise(t * 0.6, 151) * 0.65;
    (drop + splash) * env * 0.60
}

fn synth_chime_sample(t: f32) -> f32 {
    let env = (-t * 5.5).exp();
    let a = (t * 880.0 * TAU).sin();
    let b = ((t - 0.08).max(0.0) * 1318.5 * TAU).sin();
    (a * 0.5 + b * 0.5) * env * 0.52
}

fn synth_door_hydraulic(t: f32) -> f32 {
    let clunk = (t * 95.0 * TAU).sin() * (-t * 24.0).exp() * 0.6;
    let hiss_env = ((t - 0.06).max(0.0) / 0.08).min(1.0) * (-(t - 0.06).max(0.0) * 4.2).exp();
    let hiss = hash_noise(t * 0.8, 181) * hiss_env * 0.42;
    (clunk + hiss) * 0.70
}

fn synth_keycard_pickup(t: f32) -> f32 {
    let freq = if t < 0.11 { 1046.5 } else { 1568.0 };
    let env = (-t * 6.5).exp();
    (t * freq * TAU).sin() * env * 0.48
}

fn synth_powerup_collect(t: f32) -> f32 {
    let freq = if t < 0.12 {
        523.25
    } else if t < 0.24 {
        659.25
    } else if t < 0.36 {
        783.99
    } else {
        1046.50
    };
    let env = (-t * 3.4).exp();
    ((t * freq * TAU).sin() * 0.7 + (t * freq * 2.0 * TAU).sin() * 0.3) * env * 0.48
}

fn synth_portal_sample(t: f32) -> f32 {
    let env = (t / 0.15).min(1.0) * (-t * 2.8).exp();
    let freq = 220.0 + 180.0 * (t * 7.0).sin();
    (t * freq * TAU).sin() * env * 0.45
}

fn synth_mirror_flip(t: f32) -> f32 {
    let env = (t / 0.12).min(1.0) * (-t * 2.4).exp();
    let up = (t * (180.0 + 420.0 * t) * TAU).sin();
    let down = (t * (680.0 - 420.0 * t) * TAU).cos();
    (up * 0.5 + down * 0.5) * env * 0.46
}

fn synth_laser_pulse(t: f32) -> f32 {
    let env = (-t * 11.5).exp();
    let sweep_phase = (980.0 * t - 1150.0 * t * t).max(40.0);
    let core = (sweep_phase * TAU).sin();
    let grit = hash_noise(t, 211) * (-t * 30.0).exp() * 0.25;
    (core * 0.75 + grit) * env * 0.65
}

fn synth_explosion_thud(t: f32) -> f32 {
    let boom = ((42.0 * t + 12.0 * (-t * 8.0).exp()) * TAU).sin() * (-t * 4.2).exp() * 0.70;
    let crack = hash_noise(t * 0.55, 241) * (-t * 3.4).exp() * 0.45;
    (boom + crack).clamp(-1.0, 1.0) * 0.80
}

fn synth_sentinel_horn(t: f32) -> f32 {
    let env = (t / 0.09).min(1.0) * (-t * 2.1).exp();
    let f1 = (t * (138.0 - 22.0 * t) * TAU).sin();
    let f2 = (t * (146.5 - 24.0 * t) * TAU).sin();
    let brass = (t * 276.0 * TAU).sin() * 0.3;
    ((f1 + f2) * 0.45 + brass) * env * 0.60
}

fn synth_vhs_glitch(t: f32) -> f32 {
    let tear = if (t * 19.0).sin() > 0.15 { 1.0 } else { 0.25 };
    let buzz = (t * 60.0 * TAU).sin() * 0.35;
    let stat = hash_noise(t, 307) * 0.65;
    (buzz + stat) * tear * (-t * 3.2).exp() * 0.58
}

fn encode_mono_wav_22khz(duration_secs: f32, sample_fn: fn(f32) -> f32) -> Vec<u8> {
    let sample_rate = 22_050u32;
    let num_samples = ((duration_secs * sample_rate as f32) as usize).max(1);
    let data_bytes = (num_samples * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..num_samples {
        let t = i as f32 / sample_rate as f32;
        let v = (sample_fn(t).clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Sprite kinds and decals added from data (issue #31).
impl AssetRegistry {
    /// Add a sprite kind at runtime and return its id (`sprite_kind::COUNT` for the first one,
    /// then counting up). `sheet` is 4 frames in a row, one row (used for every facing) or
    /// three (front, side, back), each frame 2:3 (width:height) at any size; see
    /// [`sprite_sheet_from_image`]. Errors: a bad sheet, a name already used (built-in or added),
    /// or all `sprite_kind::MAX_KINDS` ids taken. Upload the atlases again afterwards
    /// (`Renderer::upload_vfx_atlases`; the app does it when [`AssetRegistry::vfx_revision`]
    /// changes).
    pub fn add_sprite_kind(&mut self, name: &str, sheet: &AtlasImage) -> Result<u8, String> {
        if sprite_kind::from_name(name).is_some() || self.custom_sprite_kinds.iter().any(|k| k.name == name) {
            return Err(format!("a sprite kind called '{name}' already exists"));
        }
        let id = sprite_kind::COUNT as usize + self.custom_sprite_kinds.len();
        if id >= sprite_kind::MAX_KINDS {
            return Err(format!("all {} sprite kind ids are in use", sprite_kind::MAX_KINDS));
        }
        let sheet = sprite_sheet_from_image(sheet).map_err(|e| format!("sprite kind '{name}': {e}"))?;
        self.custom_sprite_kinds.push(CustomSpriteKind { name: name.to_string(), sheet });
        self.vfx_revision += 1;
        Ok(id as u8)
    }

    /// Add a decal at runtime and return its id (`decal::COUNT` for the first one, then counting
    /// up). `image` is any square image (resized to 128x128); `look` sets its glow and wetness.
    /// Errors: a non-square image, a name already used (built-in or added), a `look` whose
    /// `emissive` or `wet_tint` is not finite, or all `decal::MAX_KINDS` ids taken. A negative
    /// `emissive` is stored as 0 and `wet_tint` clamped to `0..1` ([`DecalLook::checked`]). Upload the atlases again afterwards, as for
    /// [`AssetRegistry::add_sprite_kind`].
    pub fn add_decal(&mut self, name: &str, image: &AtlasImage, look: DecalLook) -> Result<u8, String> {
        if decal::from_name(name).is_some() || self.custom_decals.iter().any(|d| d.name == name) {
            return Err(format!("a decal called '{name}' already exists"));
        }
        let id = decal::COUNT as usize + self.custom_decals.len();
        if id >= decal::MAX_KINDS {
            return Err(format!("all {} decal ids are in use", decal::MAX_KINDS));
        }
        let look = look.checked().map_err(|e| format!("decal '{name}': {e}"))?;
        let image = decal_tile_from_image(image).map_err(|e| format!("decal '{name}': {e}"))?;
        self.custom_decals.push(CustomDecal { name: name.to_string(), image, look });
        self.vfx_revision += 1;
        Ok(id as u8)
    }

    /// Id of a sprite kind by name: a built-in one (`"vfx_spark"`) or one added from data.
    pub fn sprite_kind_id(&self, name: &str) -> Option<u8> {
        sprite_kind::from_name(name).or_else(|| {
            let k = self.custom_sprite_kinds.iter().position(|k| k.name == name)?;
            Some(sprite_kind::COUNT + k as u8)
        })
    }

    /// Id of a decal by name: a built-in one (any name `decal::from_name` knows) or one added
    /// from data.
    pub fn decal_id(&self, name: &str) -> Option<u8> {
        decal::from_name(name).or_else(|| {
            let k = self.custom_decals.iter().position(|d| d.name == name)?;
            Some(decal::COUNT + k as u8)
        })
    }

    /// Sprite kinds added from data, in id order (ids `sprite_kind::COUNT..`).
    pub fn custom_sprite_kinds(&self) -> &[CustomSpriteKind] {
        &self.custom_sprite_kinds
    }

    /// Decals added from data, in id order (ids `decal::COUNT..`).
    pub fn custom_decals(&self) -> &[CustomDecal] {
        &self.custom_decals
    }

    /// Counter bumped whenever a sprite kind or decal is added, so a renderer can tell when to
    /// rebuild its atlases.
    pub fn vfx_revision(&self) -> u64 {
        self.vfx_revision
    }

    /// The sprite atlas with the built-in and the added kinds.
    pub fn sprite_atlas(&self) -> SpriteAtlas {
        sprite_atlas_with(&self.custom_sprite_kinds)
    }

    /// The decal atlas and table with the built-in and the added decals.
    pub fn decal_atlas(&self) -> DecalAtlas {
        decal_atlas_with(&self.custom_decals)
    }

    /// Load `assets/sprites/*.png` and `assets/decals/*.png` (with an optional `<name>.toml`
    /// beside a decal holding its [`DecalLook`]), each folder in file-name order so the ids are
    /// the same on every run. Unreadable or wrongly sized files are skipped with a warning; a
    /// TOML that does not parse or holds a non-finite number keeps the decal with the default
    /// look, and out-of-range values are clamped, each with a warning.
    fn load_custom_vfx(&mut self, assets_dir: &Path) {
        for path in sorted_pngs(&assets_dir.join("sprites")) {
            let name = file_stem(&path);
            let added = read_png_image(&path).and_then(|img| self.add_sprite_kind(&name, &img));
            if let Err(e) = added {
                self.warn(format!("skipped sprite '{}': {e}", path.display()));
            }
        }
        for path in sorted_pngs(&assets_dir.join("decals")) {
            let name = file_stem(&path);
            let toml_path = path.with_extension("toml");
            let look = match fs::read_to_string(&toml_path) {
                Ok(raw) => match toml::from_str::<DecalLook>(&raw)
                    .map_err(|e| e.to_string())
                    .and_then(|l| Ok((l, l.checked()?)))
                {
                    Ok((l, checked)) => {
                        if checked != l {
                            self.warn(format!(
                                "'{}': emissive raised to 0 or wet_tint clamped to 0..1",
                                toml_path.display()
                            ));
                        }
                        checked
                    }
                    Err(e) => {
                        self.warn(format!("ignored '{}' (default look used): {e}", toml_path.display()));
                        DecalLook::default()
                    }
                },
                Err(_) => DecalLook::default(),
            };
            let added = read_png_image(&path).and_then(|img| self.add_decal(&name, &img, look));
            if let Err(e) = added {
                self.warn(format!("skipped decal '{}': {e}", path.display()));
            }
        }
    }
}

/// `*.png` files directly in `dir`, sorted by path (none when the folder does not exist).
fn sorted_pngs(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file() && p.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("png"))
                })
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    paths
}

fn file_stem(path: &Path) -> String {
    path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string()
}

fn read_png_image(path: &Path) -> Result<AtlasImage, String> {
    let img = image::open(path).map_err(|e| format!("unreadable image: {e}"))?.to_rgba8();
    Ok(AtlasImage { width: img.width(), height: img.height(), rgba: img.into_raw() })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OverrideReuse {
    Own,
    ClearedSlot(usize),
    FreeList(usize),
}

/// Target texture-pool class (`256`, `1024`, or `2048`) for one cell material override from the
/// largest source dimension across its provided maps.
fn override_target_class(albedo: &AtlasImage, normal: Option<&AtlasImage>, orm: Option<&AtlasImage>) -> MeshTexClass {
    let mut max_dim = albedo.width.max(albedo.height);
    if let Some(n) = normal {
        max_dim = max_dim.max(n.width.max(n.height));
    }
    if let Some(o) = orm {
        max_dim = max_dim.max(o.width.max(o.height));
    }
    if max_dim > LARGE_MESH_TEX_SIZE {
        MeshTexClass::Huge
    } else if max_dim > crate::bvh::MESH_TEX_SIZE {
        MeshTexClass::Large
    } else {
        MeshTexClass::Standard
    }
}

/// `img` as a `side x side` RGBA8 override layer: kept as is at that size, else resized with the
/// triangle filter (for files and [`AssetRegistry::set_material_override`] alike).
fn rgba_sized(img: image::RgbaImage, side: u32) -> Vec<u8> {
    let resized = if img.width() == side && img.height() == side {
        img
    } else {
        image::imageops::resize(&img, side, side, image::imageops::FilterType::Triangle)
    };
    resized.into_raw()
}

/// `img` (checked by `check_override_image`) as a `side x side` override layer.
fn override_image_sized(img: &AtlasImage, side: u32) -> Vec<u8> {
    if img.width == side && img.height == side && img.rgba.len() == (side as usize) * (side as usize) * 4 {
        return img.rgba.clone();
    }
    match image::RgbaImage::from_raw(img.width, img.height, img.rgba.clone()) {
        Some(raw) => rgba_sized(raw, side),
        None => vec![255; (side as usize) * (side as usize) * 4], // unreachable after `check_override_image`
    }
}

/// An error for an image with zero size or whose `rgba` length is not `width * height * 4`.
fn check_override_image(name: &str, img: &AtlasImage) -> Result<(), String> {
    if img.width == 0 || img.height == 0 {
        return Err(format!("{name} image is {}x{}: it needs at least one texel", img.width, img.height));
    }
    let want = img.width as u64 * img.height as u64 * 4;
    if img.rgba.len() as u64 != want {
        return Err(format!(
            "{name} image is {}x{} but has {} bytes of RGBA8 ({want} expected)",
            img.width,
            img.height,
            img.rgba.len()
        ));
    }
    Ok(())
}

/// Process-wide source of [`AssetRegistry::custom_pbr_revision`] values, so two registries that
/// differ never report the same revision. Rendering bookkeeping only (never read by simulation).
static NEXT_CUSTOM_PBR_REVISION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_custom_pbr_revision() -> u64 {
    NEXT_CUSTOM_PBR_REVISION.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn flat_normal_sized(side: u32) -> Vec<u8> {
    let n = (side as usize) * (side as usize);
    let mut out = vec![0u8; n * 4];
    for px in out.as_chunks_mut::<4>().0 {
        px[0] = 128;
        px[1] = 128;
        px[2] = 255;
        px[3] = 255;
    }
    out
}

fn default_orm_sized(roughness: f32, metallic: f32, side: u32) -> Vec<u8> {
    let r = (roughness.clamp(0.02, 1.0) * 255.0).round() as u8;
    let m = (metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
    let n = (side as usize) * (side as usize);
    let mut out = vec![0u8; n * 4];
    for px in out.as_chunks_mut::<4>().0 {
        px[0] = 255;
        px[1] = r;
        px[2] = m;
        px[3] = 255;
    }
    out
}

#[cfg(test)]
mod registry_tests {
    use super::*;
    use crate::forge::{
        MaterialRecipe, MeshRecipe, build_material_recipe, build_mesh_recipe, mesh_recipe_from_template,
    };
    use crate::gltf_mesh::{CoordSpace, MESH_TEX_BYTES, MeshNode, PartBuilder};
    use crate::math::QUAT_IDENTITY;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn textured_quad(id: &str, layer: u32) -> MeshAsset {
        let mut pb = PartBuilder::new(0);
        pb.set_texture(layer);
        pb.add_box([0.0; 3], [1.0; 3], [1.0; 4], 0.5, 0.0);
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 1.0)
    }

    #[test]
    fn runtime_add_mesh_and_texture_layers_without_files() {
        let mut reg = AssetRegistry::builtin_starter();
        let rev0 = reg.mesh_textures_revision();
        // A mesh carrying its own texture: its layer is appended and remapped.
        let mut own = textured_quad("runtime_own", 0);
        own.push_texture(vec![9u8; MESH_TEX_BYTES]).unwrap();
        let idx = reg.add_mesh(own, false).unwrap();
        assert_eq!(reg.mesh_index("runtime_own"), Some(idx));
        assert_eq!(reg.mesh_textures.len(), 1);
        assert!(reg.mesh_textures_revision() > rev0);
        let tris = reg.mesh("runtime_own").unwrap().pose_bvh(0.0).tris;
        assert!(tris.iter().all(|t| reg.mesh_textures[t.tex_layer as usize][0] == 9));
        // A mesh naming a global layer added with add_texture_layer.
        let layer = reg.add_texture_layer(vec![5u8; MESH_TEX_BYTES]).unwrap();
        reg.add_mesh(textured_quad("runtime_global", layer), false).unwrap();
        assert!(reg.add_mesh(textured_quad("runtime_bad", 99), false).is_err());
        // Duplicates need `replace`; built-ins can be replaced explicitly.
        assert!(reg.add_mesh(textured_quad("runtime_global", layer), false).is_err());
        assert!(reg.add_mesh(textured_quad("cargo_crate", layer), true).is_ok());
        assert!(reg.add_texture_layer(vec![0u8; 10]).is_err());
    }

    #[test]
    fn texture_layers_are_capped() {
        let mut reg = AssetRegistry::builtin_starter();
        reg.add_texture_layer(vec![0u8; MESH_TEX_BYTES]).unwrap();
        // Fill the array up to the cap with placeholder entries (2,048 real layers would be 512 MiB).
        reg.mesh_textures.resize(MAX_MESH_TEXTURE_LAYERS, Arc::from(Vec::new()));
        assert!(reg.add_texture_layer(vec![0u8; MESH_TEX_BYTES]).is_err());
        let mut m = textured_quad("one_more", 0);
        m.push_texture(vec![0u8; MESH_TEX_BYTES]).unwrap();
        assert!(reg.add_mesh(m, false).is_err());
    }

    #[test]
    fn textured_recipe_loads_with_its_texture_and_override_carries_emission() {
        let d = tmp("manifold_registry_texture_test");
        // A 2x2 PNG used as a part texture (resampled to 256x256).
        let img = crate::atlas::AtlasImage { width: 2, height: 2, rgba: [200, 10, 20, 255].repeat(4) };
        fs::create_dir_all(d.join("textures")).unwrap();
        fs::write(d.join("textures/stripe.png"), img.encode_png().unwrap()).unwrap();
        let mut r: MeshRecipe =
            mesh_recipe_from_template("tex_crate", "pillar", "#ffffff", "gold", None, None).unwrap();
        for p in &mut r.parts {
            p.texture = Some("textures/stripe.png".into());
        }
        let (_, _, asset) = build_mesh_recipe(&d, &r).unwrap();
        assert_eq!(asset.textures.len(), 1);
        let mat = MaterialRecipe {
            slug: "glow_hex".into(),
            display_name: String::new(),
            category: "custom".into(),
            pattern: "hex".into(),
            base_color: "#101010".into(),
            secondary_color: "#00ffff".into(),
            roughness: 0.4,
            metallic: 0.1,
            normal_strength: 1.0,
            emissive: Some("#ff8000".into()),
            tile_scale: 6.0,
            seed: 3,
            override_slot: Some("concrete".into()),
            replace_builtin: false,
        };
        build_material_recipe(&d, &mat).unwrap();
        // Maps for a name that is no material slot are reported, not silently used.
        fs::copy(d.join("textures/glow_hex_albedo.png"), d.join("textures/custom/bogus_albedo.png")).unwrap();

        let reg = AssetRegistry::load_from_dir(&d);
        let m = reg.mesh("tex_crate").expect("recipe mesh loaded");
        assert_eq!(m.textures.len(), 1);
        let t = &m.pose_bvh(0.0).tris[0];
        let layer = &reg.mesh_textures[t.tex_layer as usize];
        assert_eq!(&layer[..3], &[200, 10, 20]);
        assert_ne!(reg.custom_pbr_slots[0], u32::MAX);
        let e = reg.custom_pbr_emissive[0];
        assert!(e[3] == 1.0 && e[0] > 0.9 && e[2] < 0.01, "{e:?}");
        assert_eq!(reg.custom_pbr_emissive[1][3], 0.0);
        assert!(reg.warnings.iter().any(|w| w.contains("bogus")));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn grass_step_is_soft() {
        let specs = builtin_audio_specs();
        let spec = |slug: &str| specs.iter().find(|s| s.slug == slug).unwrap_or_else(|| panic!("no spec '{slug}'"));
        let peak = |s: &AudioClipSpec| -> f32 {
            let n = (s.duration_secs * 22_050.0) as usize;
            (0..n).map(|i| (s.sample_fn)(i as f32 / 22_050.0).abs()).fold(0.0, f32::max)
        };
        let grass = spec("footstep_grass");
        let gravel = spec("footstep_gravel");
        assert_eq!(grass.category, "footsteps");
        assert!(grass.duration_secs < 1.0, "grass step lasts {} s", grass.duration_secs);
        let (pg, pv) = (peak(grass), peak(gravel));
        assert!(pg > 0.01, "grass step is silent (peak {pg})");
        assert!(pg < pv, "grass peak {pg} is not below gravel's {pv}");
    }

    #[test]
    fn hidden_placements_do_not_enter_mesh_pool() {
        let mut reg = AssetRegistry::builtin_starter();
        let mesh = textured_quad("hidden_static", crate::bvh::NO_MESH_TEX);
        reg.add_mesh(mesh, false).unwrap();

        let mut wb = manifold_core::WorldBuilder::new();
        let room = wb.euclidean_room(
            2,
            2,
            0.0,
            CEIL,
            manifold_core::consts::mat::CONCRETE,
            manifold_core::consts::mat::BRICK,
            manifold_core::consts::mat::CEIL_TILE,
            false,
            0,
        );
        let world = wb.finish(manifold_core::world::LevelMeta::default());
        let hidden = MeshPlacement {
            mesh_id: "hidden_static",
            pose: Pose::new(room.at(0, 0), 0.5, 0.5, 0.0),
            ray_mask: crate::bvh::RayMask { primary: false, shadow: false, secondary: false },
            ..MeshPlacement::default()
        };
        let frame = reg.build_gpu_frame_with_clips(&world, &[hidden], &[]);
        assert!(frame.instances.is_empty());
        assert!(reg.mesh_pool().tris().is_empty());
        assert_eq!(reg.frame_build_stats().pool_appends, 0);
    }

    #[test]
    fn custom_pbr_layers_count_toward_standard_texture_cap_and_huge_cutouts_rejected() {
        let mut reg = AssetRegistry::builtin_starter();
        reg.custom_pbr_layers.resize(MAX_MESH_TEXTURE_LAYERS, Vec::new());
        assert!(reg.add_texture_layer(vec![0u8; MESH_TEX_BYTES]).is_err());
        let mut m = textured_quad("overflow_with_overrides", 0);
        m.push_texture(vec![0u8; MESH_TEX_BYTES]).unwrap();
        assert!(reg.add_mesh(m, false).is_err());

        let mut reg2 = AssetRegistry::builtin_starter();
        let huge_word = reg2.add_huge_texture_layer(vec![255u8; HUGE_MESH_TEX_BYTES]).unwrap();
        assert_eq!(mesh_tex_class(huge_word), Some(MeshTexClass::Huge));
        let mut pb = PartBuilder::new(0);
        pb.set_texture(huge_word);
        pb.set_alpha_cutoff(0.5);
        pb.add_box([0.0; 3], [1.0; 3], [1.0; 4], 0.5, 0.0);
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3])];
        let cutout_huge =
            MeshAsset::finish("huge_cutout_shared", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 1.0);
        assert!(reg2.add_mesh(cutout_huge, false).is_err());
    }
}
