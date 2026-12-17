//! Per-triangle material bits of `GpuMeshTri.material` above the metallic and cut-out bytes.

use crate::bvh::{TRI_FLAG_DOUBLE_SIDED, TRI_FLAG_TRANSMISSIVE, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT};
use crate::gltf_mesh::MeshAsset;
use crate::line::TRI_FLAG_LINE;

/// Bits 16-31 of `GpuMeshTri.material` for triangle `_tri` of part `part` of `asset` (bits 16-27
/// mesh material id, 28 transmissive, 29 line ([`crate::PartSurface::line`]), 30 double-sided; bit 31, vertex colours, is
/// set by the triangle packer). Never sets bits 0-15 (`pack_tri_material`'s).
///
/// The double-sided bit comes from the part ([`crate::PartSurface::double_sided`]) or from the
/// part's own material ([`crate::MeshMaterial::double_sided`], read from [`MeshAsset::materials`]
/// directly, so it is set even before the mesh has global material ids).
#[inline]
pub fn pack_material_bits(asset: &MeshAsset, part: usize, _tri: usize) -> u32 {
    let (id, transmissive) = asset.part_material(part);
    let double_sided = asset.parts.get(part).is_some_and(|p| {
        p.surface.double_sided
            || (p.surface.material != 0
                && asset.materials.get(usize::from(p.surface.material) - 1).is_some_and(|m| m.double_sided))
    });
    let line = asset.parts.get(part).is_some_and(|p| p.surface.line);
    (u32::from(id).min(TRI_MATERIAL_MASK) << TRI_MATERIAL_SHIFT)
        | if transmissive { TRI_FLAG_TRANSMISSIVE } else { 0 }
        | if double_sided || line { TRI_FLAG_DOUBLE_SIDED } else { 0 }
        | if line { TRI_FLAG_LINE } else { 0 }
}
