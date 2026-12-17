//! Per-triangle material bits of `GpuMeshTri.material` above the metallic and cut-out bytes.

use crate::bvh::{
    TRI_FLAG_DOUBLE_SIDED, TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW, TRI_FLAG_TRANSMISSIVE, TRI_MATERIAL_MASK,
    TRI_MATERIAL_SHIFT,
};
use crate::gltf_mesh::MeshAsset;
use crate::line::TRI_FLAG_LINE;

/// Bits 16-31 of `GpuMeshTri.material` for triangle `_tri` of part `part` of `asset` (bits 16-25
/// mesh material id, 26 no shadow rays, 27 no secondary rays, 28 transmissive, 29 line
/// ([`crate::PartSurface::line`]), 30 double-sided; bit 31, vertex colours, is set by the triangle
/// packer). Never sets bits 0-15 (`pack_tri_material`'s).
///
/// Bits 26 and 27 come from [`crate::MeshMaterial::casts_shadow`] and
/// [`crate::MeshMaterial::visible_to_secondary`]. The double-sided bit comes from the part
/// ([`crate::PartSurface::double_sided`]) or from the part's own material
/// ([`crate::MeshMaterial::double_sided`]). Both are read from [`MeshAsset::materials`] directly,
/// so they are set even before the mesh has global material ids.
#[inline]
pub fn pack_material_bits(asset: &MeshAsset, part: usize, _tri: usize) -> u32 {
    let (id, transmissive) = asset.part_material(part);
    let double_sided = asset
        .parts
        .get(part)
        .is_some_and(|p| p.surface.double_sided || part_own_material(asset, part).is_some_and(|m| m.double_sided));
    let line = asset.parts.get(part).is_some_and(|p| p.surface.line);
    (u32::from(id).min(TRI_MATERIAL_MASK) << TRI_MATERIAL_SHIFT)
        | if transmissive { TRI_FLAG_TRANSMISSIVE } else { 0 }
        | part_ray_bits(asset, part)
        | if double_sided || line { TRI_FLAG_DOUBLE_SIDED } else { 0 }
        | if line { TRI_FLAG_LINE } else { 0 }
}

/// Part `part`'s own material ([`MeshAsset::materials`]); `None` for a part without one.
#[inline]
fn part_own_material(asset: &MeshAsset, part: usize) -> Option<&crate::MeshMaterial> {
    let local = asset.parts.get(part)?.surface.material;
    (local != 0).then(|| asset.materials.get(usize::from(local) - 1)).flatten()
}

/// [`TRI_FLAG_NO_SHADOW`] / [`TRI_FLAG_NO_SECONDARY`] for part `part`'s material; `0` for a part
/// without a material. Unlike the material id, these do not need a material table entry.
#[inline]
fn part_ray_bits(asset: &MeshAsset, part: usize) -> u32 {
    let Some(m) = part_own_material(asset, part) else {
        return 0;
    };
    (if m.casts_shadow { 0 } else { TRI_FLAG_NO_SHADOW })
        | (if m.visible_to_secondary { 0 } else { TRI_FLAG_NO_SECONDARY })
}
