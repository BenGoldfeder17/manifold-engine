//! Opacity micro-maps: the alpha cut-out of a triangle summarised as 16 sub-triangles x 2 bits,
//! stored in `GpuMeshTri.uv2.z` as `f32` bits (0 = no micro-map: every ray runs the full cut-out
//! test).

use crate::bvh::GpuMeshTri;
use crate::gltf_mesh::MeshAsset;

/// Writes the opacity micro-map of every triangle of `tris` into its `uv2[2]`. `tris` is the
/// normalised rest-pose triangle list of `asset`, a mesh without a playable animation. Called by
/// `MeshAsset::compute_rest_bvh` each time the rest BVH is (re)built, before it is built (the BVH
/// copies the words with the triangles): at `finish_full_with_options` (before the importer
/// attaches large layers and materials) and again by `AssetRegistry::add_mesh` for a mesh with its
/// own layers; texture layers are absolute after `add_mesh`. Leaves `tris` unchanged today: no
/// word is computed yet.
pub fn pack_opacity_micromap(_tris: &mut [GpuMeshTri], _asset: &MeshAsset) {}
