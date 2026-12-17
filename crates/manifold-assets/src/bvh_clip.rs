//! Direction-ordered BVHs whose boxes are clipped to where alpha-cut triangles can stop a ray.
//!
//! A leaf card's box covers the whole card, its transparent margins included, so a ray through a
//! tree crown enters the box of every card it passes near and tests the card's triangles only to
//! find the hit cut out. Each static mesh triangle already carries an opacity micro-map
//! ([`crate::opacity_micromap`]): which of its 16 sub-triangles are transparent at cut-out levels
//! `0..=OMM_MAX_LEVEL`, where every walk cuts them out without fetching a texel. Here every
//! triangle stands in the BVH build for the box of its other sub-triangles ([`clipped_tri_box`]),
//! so a ray that crosses only transparent parts of a card misses its leaf box and skips it.
//!
//! That is exact for walks at cut-out levels up to `OMM_MAX_LEVEL`: a ray stops on a triangle
//! only in a sub-triangle that is not transparent, which lies inside the clipped box. The coarser
//! mips that physical shading uses for distant instances (`INST_CUTOUT_LEVEL_SHIFT` bits) are
//! not transparent anywhere on a typical leaf card, so those walks need the full boxes. A clipped
//! BVH therefore holds [`CLIPPED_BVH_COPIES`] copies of one tree over one triangle array: eight
//! direction-ordered copies ([`crate::bvh_ordered`]) with clipped boxes, then eight with the full
//! triangle boxes. Instances carry [`INST_FLAG_ORDERED_BVH`] and [`INST_FLAG_CLIPPED_BVH`]; a walk
//! enters the clipped copy for its ray's octant, or the full copy when the instance's cut-out
//! level is above `OMM_MAX_LEVEL` ([`crate::bvh_ordered::ordered_bvh_entry`], `mesh_bvh_entry`
//! in `march.wgsl`). A full copy is always correct, so a walk that tests alpha at a finer level
//! than the instance's own (the probe walk tests level 0) may take it too.

use crate::bvh::{
    BVH_SENTINEL, BuiltBvh, GpuBvhNode, GpuMeshTri, INST_FLAG_CLIPPED_BVH, INST_FLAG_ORDERED_BVH, build_bvh_over_boxes,
    refit_bvh,
};
use crate::bvh_ordered::{BVH_ORDER_VARIANTS, order_bvh_by_octant};
use crate::opacity_micromap::OMM_TRANSPARENT;

/// Node-array copies of a clipped BVH: [`BVH_ORDER_VARIANTS`] with clipped boxes, then as many
/// with full boxes.
pub const CLIPPED_BVH_COPIES: u32 = 2 * BVH_ORDER_VARIANTS;

/// Barycentric corners `(u, v)` of sub-triangle `k` in quarter units, numbered as
/// `opacity_micromap::omm_sub_triangle` numbers them (rows of 7, 5, 3 and 1).
const SUB_TRI_CORNERS: [[(u8, u8); 3]; 16] = {
    let mut table = [[(0u8, 0u8); 3]; 16];
    let mut iv = 0u8;
    while iv < 4 {
        let mut iu = 0u8;
        while iu < 4 - iv {
            let k = (iv as usize) * (8 - iv as usize) + 2 * (iu as usize);
            table[k] = [(iu, iv), (iu + 1, iv), (iu, iv + 1)];
            if iu + iv < 3 {
                table[k + 1] = [(iu + 1, iv), (iu, iv + 1), (iu + 1, iv + 1)];
            }
            iu += 1;
        }
        iv += 1;
    }
    table
};

/// Box of the part of `tri` a ray can stop on at cut-out levels `0..=OMM_MAX_LEVEL`: the union of
/// the sub-triangles its micro-map does not mark transparent, grown by a margin for rounding
/// (never past the triangle's own box, [`GpuMeshTri::aabb`]). The triangle's own box when no
/// sub-triangle is transparent (opaque triangles, triangles without a micro-map); a point box at
/// its centroid when every sub-triangle is, as no ray stops on it at those levels.
pub fn clipped_tri_box(tri: &GpuMeshTri) -> ([f32; 3], [f32; 3]) {
    let full = tri.aabb();
    let word = tri.uv2[2].to_bits();
    let transparent = |k: usize| (word >> (2 * k)) & 3 == OMM_TRANSPARENT;
    // A triangle with vertex colours holds them in the micro-map's word; it has no micro-map.
    if ((tri.material >> 8) & 0xFF) == 0 || tri.has_vertex_colors() || !(0..16).any(transparent) {
        return full;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for (k, corners) in SUB_TRI_CORNERS.iter().enumerate() {
        if transparent(k) {
            continue;
        }
        for &(qu, qv) in corners {
            let (u, v) = (f32::from(qu) * 0.25, f32::from(qv) * 0.25);
            for a in 0..3 {
                let p = tri.v0[a] + tri.e1[a] * u + tri.e2[a] * v;
                lo[a] = lo[a].min(p);
                hi[a] = hi[a].max(p);
            }
        }
    }
    if lo[0] > hi[0] {
        let c = tri.centroid();
        return (c, c);
    }
    // A hit's barycentrics and its point on the ray differ by rounding: grow the box by a small
    // share of the triangle's size on top of the build's own padding.
    let extent = (0..3).map(|a| full.1[a] - full.0[a]).fold(0.0f32, f32::max);
    let pad = 2.0e-5 + extent * (1.0 / 4096.0);
    ([0, 1, 2].map(|a| (lo[a] - pad).max(full.0[a])), [0, 1, 2].map(|a| (hi[a] + pad).min(full.1[a])))
}

/// `bvh` (a static mesh's rest BVH, whose triangles carry micro-maps) rebuilt with the surface
/// area heuristic over [`clipped_tri_box`] and emitted as [`CLIPPED_BVH_COPIES`] copies: eight
/// direction-ordered copies with clipped boxes, then the same eight with every box refit to the
/// full triangle boxes. `tris` are reordered for the new tree (`order` still names each one's
/// index in mesh order) and the bounds are the full ones. `None` when no triangle box is clipped,
/// or when the tree cannot be ordered ([`order_bvh_by_octant`]: a single leaf, or more than
/// [`crate::bvh_ordered::ORDERED_BVH_MAX_NODES`] nodes).
pub fn clip_and_order_bvh(bvh: &BuiltBvh) -> Option<BuiltBvh> {
    let boxes: Vec<([f32; 3], [f32; 3])> = bvh.tris.iter().map(clipped_tri_box).collect();
    if bvh.tris.iter().zip(&boxes).all(|(t, b)| t.aabb() == *b) {
        return None;
    }
    let cents = boxes.iter().map(|(lo, hi)| [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]))).collect();
    let near = build_bvh_over_boxes(&bvh.tris, &boxes, cents);
    let mut far = near.clone();
    if !refit_bvh(&mut far, &bvh.tris) {
        return None;
    }
    let near8 = order_bvh_by_octant(&near)?;
    let far8 = order_bvh_by_octant(&far)?;
    let base = near8.nodes.len() as u32;
    let mut nodes = near8.nodes;
    nodes.extend(far8.nodes.iter().map(|n| GpuBvhNode {
        miss_skip: if n.miss_skip == BVH_SENTINEL { BVH_SENTINEL } else { n.miss_skip + base },
        ..*n
    }));
    let order = near.order.iter().map(|&k| bvh.order.get(k as usize).copied().unwrap_or(k)).collect();
    Some(BuiltBvh { nodes, tris: far.tris, aabb_min: far.aabb_min, aabb_max: far.aabb_max, order })
}

/// Node-array copies of an instance's BVH from its flags (`GpuMeshInst::meta[2]`): 1, 8
/// ([`INST_FLAG_ORDERED_BVH`]) or [`CLIPPED_BVH_COPIES`] (with [`INST_FLAG_CLIPPED_BVH`]).
#[inline]
pub fn bvh_copies(flags: u32) -> u32 {
    if flags & INST_FLAG_ORDERED_BVH == 0 {
        1
    } else if flags & INST_FLAG_CLIPPED_BVH == 0 {
        BVH_ORDER_VARIANTS
    } else {
        CLIPPED_BVH_COPIES
    }
}

/// Most BVH nodes the static-mesh pool may hold before meshes stop getting extra copies: as many
/// bytes as `pool_budget_tris` triangles (`AssetRegistry::set_mesh_pool_budget`), so ordered and
/// clipped copies never make the nodes outgrow the triangles they index.
pub fn pool_node_budget(pool_budget_tris: usize) -> usize {
    let per_tri = std::mem::size_of::<GpuMeshTri>() / std::mem::size_of::<GpuBvhNode>();
    pool_budget_tris.saturating_mul(per_tri)
}

/// The node layout a static mesh whose rest BVH is `bvh` enters the pool with, when it should be
/// direction-ordered, and the instance flags that describe it: the clipped copies
/// ([`clip_and_order_bvh`]) if any of its boxes is clipped, else eight ordered copies, each only
/// when its nodes fit in `node_room`; `(None, 0)` (the rest BVH as it is) otherwise.
pub fn pooled_bvh_layout(bvh: &BuiltBvh, node_room: usize) -> (Option<BuiltBvh>, u32) {
    let fits = |b: &BuiltBvh| b.nodes.len() <= node_room;
    if bvh.nodes.len().saturating_mul(CLIPPED_BVH_COPIES as usize) <= node_room
        && let Some(clipped) = clip_and_order_bvh(bvh).filter(fits)
    {
        return (Some(clipped), INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH);
    }
    match order_bvh_by_octant(bvh).filter(fits) {
        Some(ordered) => (Some(ordered), INST_FLAG_ORDERED_BVH),
        None => (None, 0),
    }
}
