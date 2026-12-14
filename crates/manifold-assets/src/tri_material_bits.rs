//! Per-triangle material bits of `GpuMeshTri.material` above the metallic and cut-out bytes.

use crate::bvh::{TRI_FLAG_TRANSMISSIVE, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT};
use crate::gltf_mesh::MeshAsset;

/// Bits 16-31 of `GpuMeshTri.material` for triangle `_tri` of part `part` of `asset` (bits 16-27
/// mesh material id, 28 transmissive, 29 hashed alpha, 30-31 reserved). Never sets bits 0-15
/// (`pack_tri_material`'s).
#[inline]
pub fn pack_material_bits(asset: &MeshAsset, part: usize, _tri: usize) -> u32 {
    let (id, transmissive) = asset.part_material(part);
    (u32::from(id).min(TRI_MATERIAL_MASK) << TRI_MATERIAL_SHIFT) | if transmissive { TRI_FLAG_TRANSMISSIVE } else { 0 }
}
