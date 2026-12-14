//! Per-triangle material bits of `GpuMeshTri.material` above the metallic and cut-out bytes.

use crate::gltf_mesh::MeshAsset;

/// Bits 16-31 of `GpuMeshTri.material` for triangle `tri` of part `part` of `asset` (bits 16-27
/// mesh material id, 28 transmissive, 29 hashed alpha, 30-31 reserved; see the bit table in the
/// architecture docs). Never sets bits 0-15 (`pack_tri_material`'s). Returns 0 today: no mesh has
/// a material table yet.
#[inline]
pub fn pack_material_bits(_asset: &MeshAsset, _part: usize, _tri: usize) -> u32 {
    0
}
