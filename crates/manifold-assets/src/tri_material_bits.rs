//! Per-triangle material bits of `GpuMeshTri.material` above the metallic and cut-out bytes.

use crate::bvh::{
    TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW, TRI_FLAG_TRANSMISSIVE, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT,
};
use crate::gltf_mesh::MeshAsset;

/// Bits 16-31 of `GpuMeshTri.material` for triangle `_tri` of part `part` of `asset` (bits 16-27
/// mesh material id, 28 transmissive, 29 hashed alpha, 30 no shadow rays, 31 no secondary rays; the
/// last two from [`crate::MeshMaterial::casts_shadow`] and
/// [`crate::MeshMaterial::visible_to_secondary`]). Never sets bits 0-15 (`pack_tri_material`'s).
#[inline]
pub fn pack_material_bits(asset: &MeshAsset, part: usize, _tri: usize) -> u32 {
    let (id, transmissive) = asset.part_material(part);
    (u32::from(id).min(TRI_MATERIAL_MASK) << TRI_MATERIAL_SHIFT)
        | if transmissive { TRI_FLAG_TRANSMISSIVE } else { 0 }
        | part_ray_bits(asset, part)
}

/// [`TRI_FLAG_NO_SHADOW`] / [`TRI_FLAG_NO_SECONDARY`] for part `part`'s material; `0` for a part
/// without a material. Unlike the material id, these do not need a material table entry.
#[inline]
fn part_ray_bits(asset: &MeshAsset, part: usize) -> u32 {
    let Some(local) = asset.parts.get(part).map(|p| p.surface.material) else {
        return 0;
    };
    let Some(m) = (local != 0).then(|| asset.materials.get((local - 1) as usize)).flatten() else {
        return 0;
    };
    (if m.casts_shadow { 0 } else { TRI_FLAG_NO_SHADOW })
        | (if m.visible_to_secondary { 0 } else { TRI_FLAG_NO_SECONDARY })
}
