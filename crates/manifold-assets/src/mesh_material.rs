//! The mesh material record (one per glTF material of a resident mesh; filled by R11b).

use crate::bvh::NO_MESH_TEX;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuMeshMaterial {
    /// `x` base colour, `y` normal, `z` ORM, `w` emissive: `tex_layer` words (class bits + index),
    /// `NO_MESH_TEX` = none.
    pub layers: [u32; 4],
    /// `rgb` emissive factor x `KHR_materials_emissive_strength` (linear); `a` = normal scale.
    pub emissive: [f32; 4],
    /// `x` roughness factor, `y` metallic factor, `z` occlusion strength, `w` IOR.
    pub params: [f32; 4],
    /// Material feature flags and packed parameters (see `MESH_MAT_*` constants).
    pub flags: [u32; 4],
}

pub const MESH_MATERIAL_COUNT: usize = 1024;
pub const NO_MESH_MATERIAL: u32 = 0;

pub const MESH_MAT_AUTHORED: u32 = 1 << 0;
pub const MESH_MAT_THIN: u32 = 1 << 1;
pub const MESH_MAT_DOUBLE_SIDED: u32 = 1 << 2;
pub const MESH_MAT_TRANSMISSIVE: u32 = 1 << 3;
pub const MESH_MAT_GRAIN_OFF: u32 = 1 << 4;
pub const MESH_MAT_GRAIN_ON: u32 = 1 << 5;
pub const MESH_MAT_NORMAL_GREEN_DOWN: u32 = 1 << 6;
pub const MESH_MAT_SAMPLED_EMITTER: u32 = 1 << 7;
/// 3-bit subsurface class shift in `flags[0]` (bits 8-10).
pub const MESH_MAT_SUBSURFACE_SHIFT: u32 = 8;
pub const MESH_MAT_TRANSLUCENT_FOLIAGE: u32 = 1 << 11;

/// Unorm8 transmission factor shift in `flags[1]` (bits 0-7).
pub const MESH_MAT_TRANSMISSION_SHIFT: u32 = 0;
/// Unorm8 translucency factor shift in `flags[1]` (bits 8-15).
pub const MESH_MAT_TRANSLUCENCY_SHIFT: u32 = 8;
/// Unorm8 alpha cutoff shift in `flags[1]` (bits 16-23).
pub const MESH_MAT_ALPHA_CUTOFF_SHIFT: u32 = 16;

const _: () = assert!(std::mem::size_of::<GpuMeshMaterial>() == 64);

/// One glTF material of an imported mesh, as the importer resolved it. [`crate::PartSurface::material`]
/// names it (1-based; `0` = none).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshMaterial {
    /// glTF material name, or `material<i>` (`i` = glTF material index) when unnamed.
    pub name: String,
    /// Local layer word, as [`crate::gltf_mesh::StaticTri::tex_layer`] (an index into
    /// [`crate::MeshAsset::textures`], or with [`crate::MESH_TEX_LARGE_BIT`] into
    /// [`crate::MeshAsset::large_textures`]); [`NO_MESH_TEX`] = no map.
    pub base_layer: u32,
    pub normal_layer: u32,
    /// `r` occlusion, `g` roughness, `b` metallic, `a` 255 (linear data).
    pub orm_layer: u32,
    /// sRGB colour, `a` 255.
    pub emissive_layer: u32,
    /// Linear `emissiveFactor` x `KHR_materials_emissive_strength` (HDR, not clamped).
    pub emissive: [f32; 3],
    /// `normalTexture.scale` (`1.0` when absent).
    pub normal_scale: f32,
    /// `roughnessFactor` as authored (not quantised).
    pub roughness: f32,
    /// `metallicFactor` as authored (not quantised).
    pub metallic: f32,
    /// `occlusionTexture.strength` (`1.0` when absent).
    pub occlusion_strength: f32,
    /// As [`crate::gltf_mesh::StaticTri::alpha_cutoff`]: `0` opaque, `MASK` its cutoff, `BLEND` `0.5`.
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

impl Default for MeshMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_layer: NO_MESH_TEX,
            normal_layer: NO_MESH_TEX,
            orm_layer: NO_MESH_TEX,
            emissive_layer: NO_MESH_TEX,
            emissive: [0.0; 3],
            normal_scale: 1.0,
            roughness: 1.0,
            metallic: 1.0,
            occlusion_strength: 1.0,
            alpha_cutoff: 0.0,
            double_sided: false,
        }
    }
}

impl MeshMaterial {
    /// `true` when this material carries a normal, ORM, or emissive map.
    pub fn has_maps(&self) -> bool {
        self.normal_layer != NO_MESH_TEX || self.orm_layer != NO_MESH_TEX || self.emissive_layer != NO_MESH_TEX
    }
}
