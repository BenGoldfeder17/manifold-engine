//! The mesh material record (one per glTF material of a resident mesh; filled by R11b).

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
