//! Direction-ordered mesh BVHs: the same tree emitted once per ray-direction octant, so the
//! stackless skip-pointer walk visits the nearer child of every node first.
//!
//! A threaded BVH has one fixed visiting order. A ray travelling against that order reaches the
//! far side of the mesh first, accepts a hit there, and only then finds the nearer one: until
//! then no box behind the true hit can be pruned. For a tree crown of alpha cards, where a ray
//! crosses many overlapping card boxes, that roughly doubles the boxes and triangles tested for
//! rays from the "wrong" side.
//!
//! [`order_bvh_by_octant`] stores [`BVH_ORDER_VARIANTS`] copies of the node array, one per sign
//! combination of the ray direction in mesh space; in copy `v` every inner node is followed by the
//! child that lies first along a direction of octant `v`. All copies share the triangle array, and
//! each keeps the threaded layout (first child at `i + 1`, second child at
//! `nodes[i + 1].miss_skip`), so appending, pooling, compaction and refitting treat the result as
//! one node array. A walk enters at `root + octant * (node_count / 8)`
//! ([`ordered_bvh_entry`], `mesh_bvh_entry` in `march.wgsl`) and is otherwise unchanged.

use crate::bvh::{BVH_SENTINEL, BuiltBvh, GpuBvhNode, GpuMeshInst, INST_FLAG_CLIPPED_BVH, INST_FLAG_ORDERED_BVH};

/// Node-array copies of a direction-ordered BVH.
pub const BVH_ORDER_VARIANTS: u32 = 8;
/// Largest tree (nodes per copy) that is ordered: beyond it the eight copies (32 bytes a node)
/// would take more than 8 MiB of node storage for one mesh (16 MiB for the sixteen copies of a
/// clipped BVH, [`crate::bvh_clip`]).
pub const ORDERED_BVH_MAX_NODES: usize = 32_768;

/// Octant of a ray direction: bit `a` is set when `d[a] < 0`.
#[inline]
pub fn ray_octant(d: [f32; 3]) -> u32 {
    u32::from(d[0] < 0.0) | (u32::from(d[1] < 0.0) << 1) | (u32::from(d[2] < 0.0) << 2)
}

/// Node at which a walk of `inst`'s BVH starts for a ray with mesh-space direction `local_d`:
/// the root of the copy for the ray's octant when the instance is flagged
/// [`INST_FLAG_ORDERED_BVH`], else `inst.bvh_root`. With [`INST_FLAG_CLIPPED_BVH`] the copy has
/// clipped boxes, or full boxes when the instance's cut-out level (`meta[2]` bits 8-11) is above
/// `OMM_MAX_LEVEL` ([`crate::bvh_clip`]). CPU twin of `mesh_bvh_entry` in `march.wgsl`.
#[inline]
pub fn ordered_bvh_entry(inst: &GpuMeshInst, local_d: [f32; 3]) -> u32 {
    let flags = inst.meta[2];
    if flags & INST_FLAG_ORDERED_BVH == 0 {
        return inst.bvh_root;
    }
    let copies = crate::bvh_clip::bvh_copies(flags);
    let full_boxes = flags & INST_FLAG_CLIPPED_BVH != 0
        && crate::bvh::inst_cutout_level(flags) > crate::opacity_micromap::OMM_MAX_LEVEL;
    let copy = ray_octant(local_d) + if full_boxes { BVH_ORDER_VARIANTS } else { 0 };
    inst.bvh_root + copy * (inst.meta[1] / copies)
}

/// `bvh` with its node array replaced by [`BVH_ORDER_VARIANTS`] direction-ordered copies
/// (`nodes.len()` becomes 8 times as large; `tris`, `order` and the bounds are unchanged).
/// `None` for an empty tree, one with more than [`ORDERED_BVH_MAX_NODES`] nodes, a single leaf
/// (nothing to order), or a node array that is not a valid threaded tree.
pub fn order_bvh_by_octant(bvh: &BuiltBvh) -> Option<BuiltBvh> {
    let n = bvh.nodes.len();
    if !(3..=ORDERED_BVH_MAX_NODES).contains(&n) {
        return None;
    }
    let is_leaf = |i: usize| bvh.nodes[i].leaf_info >> 24 > 0;
    // Second child of inner node `i` (the first is `i + 1`).
    let second = |i: usize| bvh.nodes[i + 1].miss_skip as usize;
    // Subtree sizes: children come after their parent, so a reverse sweep sees them first.
    let mut size = vec![1u32; n];
    for i in (0..n).rev() {
        if !is_leaf(i) {
            let (l, r) = (i + 1, bvh.nodes.get(i + 1).map_or(usize::MAX, |c| c.miss_skip as usize));
            if l >= n || r >= n || r <= l {
                return None;
            }
            size[i] = 1 + size[l] + size[r];
        }
    }
    if size[0] as usize != n {
        return None;
    }
    // For each inner node: the axis its children are spread along, and whether the first child
    // is the lower one on it.
    let split: Vec<(u8, bool)> = (0..n)
        .map(|i| {
            if is_leaf(i) {
                return (0, true);
            }
            let centre = |c: usize| [0, 1, 2].map(|a| bvh.nodes[c].aabb_min[a] + bvh.nodes[c].aabb_max[a]);
            let (cl, cr) = (centre(i + 1), centre(second(i)));
            let d = [cr[0] - cl[0], cr[1] - cl[1], cr[2] - cl[2]];
            let axis = if d[0].abs() >= d[1].abs() && d[0].abs() >= d[2].abs() {
                0
            } else if d[1].abs() >= d[2].abs() {
                1
            } else {
                2
            };
            (axis as u8, d[axis] >= 0.0)
        })
        .collect();

    let mut nodes = Vec::with_capacity(n * BVH_ORDER_VARIANTS as usize);
    let mut stack: Vec<(usize, u32)> = Vec::new();
    for octant in 0..BVH_ORDER_VARIANTS {
        let base = nodes.len() as u32;
        stack.clear();
        stack.push((0, BVH_SENTINEL));
        while let Some((src, miss_skip)) = stack.pop() {
            let my_idx = nodes.len() as u32;
            let node = bvh.nodes[src];
            nodes.push(GpuBvhNode { miss_skip, ..node });
            if is_leaf(src) {
                continue;
            }
            let (first, other) = (src + 1, second(src));
            let (axis, first_is_lower) = split[src];
            // Along a direction that is negative on the split axis the higher child comes first.
            let negative = octant & (1 << axis) != 0;
            let (near, far) = if first_is_lower != negative { (first, other) } else { (other, first) };
            let far_out = my_idx + 1 + size[near];
            stack.push((far, miss_skip));
            stack.push((near, far_out));
        }
        debug_assert_eq!(nodes.len() as u32 - base, n as u32);
    }
    Some(BuiltBvh {
        nodes,
        tris: bvh.tris.clone(),
        aabb_min: bvh.aabb_min,
        aabb_max: bvh.aabb_max,
        order: bvh.order.clone(),
    })
}
