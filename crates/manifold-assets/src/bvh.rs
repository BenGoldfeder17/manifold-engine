//! Stackless threaded skip-pointer SAH BVH for GPU ray tracing of 3D meshes across portals.

use crate::math::{cross3, dot3, normalize3, oct_decode_snorm16, sub3, unpack_rgba8, unpack_rough_emit};
use bytemuck::{Pod, Zeroable};
use manifold_core::topo::{pass_sight, unfold_all};
use manifold_core::world::{CellId, Pose, World};

pub const MESH_TEX_SIZE: u32 = 256;
pub const NO_MESH_TEX: u32 = 0xFFFF_FFFF;
pub const BVH_SENTINEL: u32 = 0xFFFF_FFFF;

pub const INST_FLAG_MIRRORED: u32 = 1 << 0;
pub const INST_FLAG_HIGHLIGHTED: u32 = 1 << 1;
pub const INST_FLAG_PORTAL_DUP: u32 = 1 << 2;

const AABB_PAD: f32 = 1.0e-5;
const RAY_T_MIN: f32 = 1.0e-5;

/// 32-byte stackless pre-order BVH node (`miss_skip` rope eliminates GPU thread-local traversal stacks).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub leaf_info: u32,
    pub aabb_max: [f32; 3],
    pub miss_skip: u32,
}

/// 64-byte posed local-space triangle for ray tracing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeshTri {
    pub v0: [f32; 3],
    pub tex_layer: u32,
    pub e1: [f32; 3],
    pub rgba: u32,
    pub e2: [f32; 3],
    pub rough_emit: u32,
    pub uvs: [u32; 4],
}

impl GpuMeshTri {
    #[inline]
    pub fn aabb(&self) -> ([f32; 3], [f32; 3]) {
        let v1 = [
            self.v0[0] + self.e1[0],
            self.v0[1] + self.e1[1],
            self.v0[2] + self.e1[2],
        ];
        let v2 = [
            self.v0[0] + self.e2[0],
            self.v0[1] + self.e2[1],
            self.v0[2] + self.e2[2],
        ];
        (
            [
                self.v0[0].min(v1[0]).min(v2[0]) - AABB_PAD,
                self.v0[1].min(v1[1]).min(v2[1]) - AABB_PAD,
                self.v0[2].min(v1[2]).min(v2[2]) - AABB_PAD,
            ],
            [
                self.v0[0].max(v1[0]).max(v2[0]) + AABB_PAD,
                self.v0[1].max(v1[1]).max(v2[1]) + AABB_PAD,
                self.v0[2].max(v1[2]).max(v2[2]) + AABB_PAD,
            ],
        )
    }

    #[inline]
    pub fn centroid(&self) -> [f32; 3] {
        [
            self.v0[0] + (self.e1[0] + self.e2[0]) * (1.0 / 3.0),
            self.v0[1] + (self.e1[1] + self.e2[1]) * (1.0 / 3.0),
            self.v0[2] + (self.e1[2] + self.e2[2]) * (1.0 / 3.0),
        ]
    }
}

/// 96-byte cell-local 3D mesh instance referencing a posed BVH in [`MeshGpuFrame`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMeshInst {
    pub cell_aabb_min: [f32; 3],
    pub cell: u32,
    pub cell_aabb_max: [f32; 3],
    pub bvh_root: u32,
    pub c2l_row0: [f32; 4],
    pub c2l_row1: [f32; 4],
    pub c2l_row2: [f32; 4],
    pub meta: [u32; 4],
}

/// Per-frame GPU upload bundle containing all active BVH nodes, triangles, and cell-local instances.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshGpuFrame {
    pub nodes: Vec<GpuBvhNode>,
    pub tris: Vec<GpuMeshTri>,
    pub instances: Vec<GpuMeshInst>,
}

impl MeshGpuFrame {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct BuiltBvh {
    pub nodes: Vec<GpuBvhNode>,
    pub tris: Vec<GpuMeshTri>,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

struct BuildNode {
    lo: [f32; 3],
    hi: [f32; 3],
    first: u32,
    count: u32,
    left: u32,
    right: u32,
}

#[inline]
fn union_aabb(a_lo: [f32; 3], a_hi: [f32; 3], b_lo: [f32; 3], b_hi: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [a_lo[0].min(b_lo[0]), a_lo[1].min(b_lo[1]), a_lo[2].min(b_lo[2])],
        [a_hi[0].max(b_hi[0]), a_hi[1].max(b_hi[1]), a_hi[2].max(b_hi[2])],
    )
}

/// Build a stackless pre-order SAH/median binary BVH with `miss_skip` ropes.
pub fn build_bvh(tris: &[GpuMeshTri]) -> BuiltBvh {
    if tris.is_empty() {
        return BuiltBvh {
            nodes: Vec::new(),
            tris: Vec::new(),
            aabb_min: [0.0; 3],
            aabb_max: [0.0; 3],
        };
    }
    let mut indices: Vec<u32> = (0..tris.len() as u32).collect();
    let mut arena: Vec<BuildNode> = Vec::with_capacity(tris.len() * 2);
    let root = build_recursive(tris, &mut indices, 0, tris.len() as u32, &mut arena);
    let root_lo = arena[root as usize].lo;
    let root_hi = arena[root as usize].hi;

    let mut ordered_tris = Vec::with_capacity(tris.len());
    let mut gpu_nodes = Vec::with_capacity(arena.len());
    flatten_preorder(&arena, root, BVH_SENTINEL, tris, &indices, &mut ordered_tris, &mut gpu_nodes);

    BuiltBvh {
        nodes: gpu_nodes,
        tris: ordered_tris,
        aabb_min: root_lo,
        aabb_max: root_hi,
    }
}

fn build_recursive(
    tris: &[GpuMeshTri],
    indices: &mut [u32],
    start: u32,
    count: u32,
    arena: &mut Vec<BuildNode>,
) -> u32 {
    let slice = &mut indices[start as usize..(start + count) as usize];
    let (mut lo, mut hi) = tris[slice[0] as usize].aabb();
    let (mut c_lo, mut c_hi) = {
        let c = tris[slice[0] as usize].centroid();
        (c, c)
    };
    for &idx in &slice[1..] {
        let (tlo, thi) = tris[idx as usize].aabb();
        (lo, hi) = union_aabb(lo, hi, tlo, thi);
        let c = tris[idx as usize].centroid();
        for a in 0..3 {
            c_lo[a] = c_lo[a].min(c[a]);
            c_hi[a] = c_hi[a].max(c[a]);
        }
    }

    let node_idx = arena.len() as u32;
    arena.push(BuildNode {
        lo,
        hi,
        first: start,
        count,
        left: 0,
        right: 0,
    });

    if count <= 2 {
        return node_idx;
    }

    let ext = [c_hi[0] - c_lo[0], c_hi[1] - c_lo[1], c_hi[2] - c_lo[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    slice.sort_by(|&a, &b| {
        tris[a as usize].centroid()[axis].total_cmp(&tris[b as usize].centroid()[axis])
    });

    let mid = count / 2;
    let left = build_recursive(tris, indices, start, mid, arena);
    let right = build_recursive(tris, indices, start + mid, count - mid, arena);
    arena[node_idx as usize].count = 0;
    arena[node_idx as usize].left = left;
    arena[node_idx as usize].right = right;
    node_idx
}

fn flatten_preorder(
    arena: &[BuildNode],
    idx: u32,
    miss_skip: u32,
    src_tris: &[GpuMeshTri],
    indices: &[u32],
    out_tris: &mut Vec<GpuMeshTri>,
    out_nodes: &mut Vec<GpuBvhNode>,
) {
    let n = &arena[idx as usize];
    let my_gpu_idx = out_nodes.len() as u32;
    out_nodes.push(GpuBvhNode::zeroed());

    if n.count > 0 {
        let first_tri = out_tris.len() as u32;
        for i in 0..n.count {
            out_tris.push(src_tris[indices[(n.first + i) as usize] as usize]);
        }
        out_nodes[my_gpu_idx as usize] = GpuBvhNode {
            aabb_min: n.lo,
            leaf_info: ((n.count & 0xFF) << 24) | (first_tri & 0x00FF_FFFF),
            aabb_max: n.hi,
            miss_skip,
        };
    } else {
        let right_placeholder_skip = subtree_node_count(arena, n.left) + my_gpu_idx + 1;
        flatten_preorder(
            arena,
            n.left,
            right_placeholder_skip,
            src_tris,
            indices,
            out_tris,
            out_nodes,
        );
        flatten_preorder(
            arena,
            n.right,
            miss_skip,
            src_tris,
            indices,
            out_tris,
            out_nodes,
        );
        out_nodes[my_gpu_idx as usize] = GpuBvhNode {
            aabb_min: n.lo,
            leaf_info: 0,
            aabb_max: n.hi,
            miss_skip,
        };
    }
}

fn subtree_node_count(arena: &[BuildNode], idx: u32) -> u32 {
    let n = &arena[idx as usize];
    if n.count > 0 {
        1
    } else {
        1 + subtree_node_count(arena, n.left) + subtree_node_count(arena, n.right)
    }
}

/// Append a posed [`BuiltBvh`] into a [`MeshGpuFrame`], returning `(bvh_root_idx, node_count)`.
pub fn append_bvh_to_frame(frame: &mut MeshGpuFrame, bvh: &BuiltBvh) -> (u32, u32) {
    let node_base = frame.nodes.len() as u32;
    let tri_base = frame.tris.len() as u32;
    frame.tris.extend_from_slice(&bvh.tris);
    for n in &bvh.nodes {
        let count = n.leaf_info >> 24;
        let leaf_info = if count > 0 {
            (count << 24) | (((n.leaf_info & 0x00FF_FFFF) + tri_base) & 0x00FF_FFFF)
        } else {
            0
        };
        let miss_skip = if n.miss_skip == BVH_SENTINEL {
            BVH_SENTINEL
        } else {
            n.miss_skip + node_base
        };
        frame.nodes.push(GpuBvhNode {
            aabb_min: n.aabb_min,
            leaf_info,
            aabb_max: n.aabb_max,
            miss_skip,
        });
    }
    (node_base, bvh.nodes.len() as u32)
}

/// Instantiate a posed [`BuiltBvh`] inside `world` at `(pose, z_base, scale)`, automatically
/// duplicating the instance into neighboring cells if its bounding radius overlaps a portal!
#[allow(clippy::too_many_arguments)]
pub fn place_bvh_instance_in_world(
    frame: &mut MeshGpuFrame,
    world: &World,
    bvh_root: u32,
    node_count: u32,
    bvh_aabb_min: [f32; 3],
    bvh_aabb_max: [f32; 3],
    mesh_id: u16,
    pose: Pose,
    z_base: f32,
    scale: f32,
    highlighted: bool,
) {
    if node_count == 0 || (pose.cell as usize) >= world.len() {
        return;
    }
    let scale = scale.max(0.05);
    let floor_z = world.cell(pose.cell).floor.at(pose.x, pose.y) + z_base;

    // Emit primary cell instance + any portal-overlapping neighbor appearances.
    let horiz_r = bvh_aabb_min[0]
        .abs()
        .max(bvh_aabb_max[0].abs())
        .max(bvh_aabb_min[1].abs())
        .max(bvh_aabb_max[1].abs())
        * scale;

    let unfolded = unfold_all(world, pose.cell, 2, 16, pass_sight);
    for (idx, u) in unfolded.iter().enumerate() {
        // Transform `pose` (in `pose.cell` == `root`) into `u.cell`'s frame using `u.to_root.inverse()`.
        let root_to_u = u.to_root.inverse();
        let center_xy = root_to_u.point([pose.x, pose.y]);
        if center_xy[0] + horiz_r < 0.0
            || center_xy[0] - horiz_r > 1.0
            || center_xy[1] + horiz_r < 0.0
            || center_xy[1] - horiz_r > 1.0
        {
            continue;
        }
        let yaw = root_to_u.yaw(pose.yaw);
        let mirrored = pose.mirror ^ root_to_u.mirror;
        let inst_z = floor_z + root_to_u.dz;
        let mut flags = 0u32;
        if mirrored {
            flags |= INST_FLAG_MIRRORED;
        }
        if highlighted {
            flags |= INST_FLAG_HIGHLIGHTED;
        }
        if idx > 0 {
            flags |= INST_FLAG_PORTAL_DUP;
        }

        let inst = make_gpu_mesh_inst(
            u.cell,
            [center_xy[0], center_xy[1], inst_z],
            yaw,
            scale,
            mirrored,
            bvh_root,
            node_count,
            bvh_aabb_min,
            bvh_aabb_max,
            mesh_id,
            flags,
        );
        frame.instances.push(inst);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn make_gpu_mesh_inst(
    cell: CellId,
    pos: [f32; 3],
    yaw: f32,
    scale: f32,
    mirrored: bool,
    bvh_root: u32,
    node_count: u32,
    local_min: [f32; 3],
    local_max: [f32; 3],
    mesh_id: u16,
    flags: u32,
) -> GpuMeshInst {
    let inv_s = 1.0 / scale.max(1.0e-4);
    let (sy, cy) = yaw.sin_cos();
    let side = if mirrored { -1.0 } else { 1.0 };

    // Local-to-cell:
    // fwd = (cy, sy, 0), left = (-sy * side, cy * side, 0), up = (0, 0, 1)
    // p_cell = pos + scale * (x_l * fwd + y_l * left + z_l * up)
    // Cell-to-local (`c2l`):
    // x_l = dot(p_cell - pos, fwd) / scale
    // y_l = dot(p_cell - pos, left) / scale
    // z_l = (p_cell.z - pos.z) / scale
    let r0 = [cy * inv_s, sy * inv_s, 0.0];
    let r1 = [-sy * side * inv_s, cy * side * inv_s, 0.0];
    let r2 = [0.0, 0.0, inv_s];

    let t0 = -(r0[0] * pos[0] + r0[1] * pos[1] + r0[2] * pos[2]);
    let t1 = -(r1[0] * pos[0] + r1[1] * pos[1] + r1[2] * pos[2]);
    let t2 = -(r2[0] * pos[0] + r2[1] * pos[1] + r2[2] * pos[2]);

    // Compute world/cell-space AABB enclosing all 8 corners of `local_min..local_max`.
    let mut c_min = [f32::INFINITY; 3];
    let mut c_max = [f32::NEG_INFINITY; 3];
    for ix in 0..2 {
        let lx = if ix == 0 { local_min[0] } else { local_max[0] };
        for iy in 0..2 {
            let ly = if iy == 0 { local_min[1] } else { local_max[1] };
            for iz in 0..2 {
                let lz = if iz == 0 { local_min[2] } else { local_max[2] };
                let cx = pos[0] + scale * (lx * cy - ly * sy * side);
                let cy_p = pos[1] + scale * (lx * sy + ly * cy * side);
                let cz = pos[2] + scale * lz;
                c_min[0] = c_min[0].min(cx);
                c_min[1] = c_min[1].min(cy_p);
                c_min[2] = c_min[2].min(cz);
                c_max[0] = c_max[0].max(cx);
                c_max[1] = c_max[1].max(cy_p);
                c_max[2] = c_max[2].max(cz);
            }
        }
    }

    GpuMeshInst {
        cell_aabb_min: [c_min[0] - AABB_PAD, c_min[1] - AABB_PAD, c_min[2] - AABB_PAD],
        cell,
        cell_aabb_max: [c_max[0] + AABB_PAD, c_max[1] + AABB_PAD, c_max[2] + AABB_PAD],
        bvh_root,
        c2l_row0: [r0[0], r0[1], r0[2], t0],
        c2l_row1: [r1[0], r1[1], r1[2], t1],
        c2l_row2: [r2[0], r2[1], r2[2], t2],
        meta: [mesh_id as u32, node_count, flags, 0],
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuMeshHit {
    pub t: f32,
    pub normal: [f32; 3],
    pub albedo: [f32; 3],
    pub rough: f32,
    pub emissive: f32,
    pub inst_idx: u32,
}

/// CPU ray-BVH intersection inside `cell` (mathematical twin of GPU BVH traversal).
pub fn cpu_ray_mesh_in_cell(
    frame: &MeshGpuFrame,
    cell: CellId,
    ray_o: [f32; 3],
    ray_d: [f32; 3],
    t_max: f32,
) -> Option<CpuMeshHit> {
    let mut best_t = t_max;
    let mut best: Option<CpuMeshHit> = None;

    for (inst_i, inst) in frame.instances.iter().enumerate() {
        if inst.cell != cell {
            continue;
        }
        if !ray_aabb_intersects(ray_o, ray_d, inst.cell_aabb_min, inst.cell_aabb_max, best_t) {
            continue;
        }
        let lo = [
            inst.c2l_row0[0] * ray_o[0]
                + inst.c2l_row0[1] * ray_o[1]
                + inst.c2l_row0[2] * ray_o[2]
                + inst.c2l_row0[3],
            inst.c2l_row1[0] * ray_o[0]
                + inst.c2l_row1[1] * ray_o[1]
                + inst.c2l_row1[2] * ray_o[2]
                + inst.c2l_row1[3],
            inst.c2l_row2[0] * ray_o[0]
                + inst.c2l_row2[1] * ray_o[1]
                + inst.c2l_row2[2] * ray_o[2]
                + inst.c2l_row2[3],
        ];
        let ld = [
            inst.c2l_row0[0] * ray_d[0] + inst.c2l_row0[1] * ray_d[1] + inst.c2l_row0[2] * ray_d[2],
            inst.c2l_row1[0] * ray_d[0] + inst.c2l_row1[1] * ray_d[1] + inst.c2l_row1[2] * ray_d[2],
            inst.c2l_row2[0] * ray_d[0] + inst.c2l_row2[1] * ray_d[1] + inst.c2l_row2[2] * ray_d[2],
        ];

        let mut node_idx = inst.bvh_root;
        while node_idx != BVH_SENTINEL && (node_idx as usize) < frame.nodes.len() {
            let node = &frame.nodes[node_idx as usize];
            if !ray_aabb_intersects(lo, ld, node.aabb_min, node.aabb_max, best_t) {
                node_idx = node.miss_skip;
                continue;
            }
            let tri_count = node.leaf_info >> 24;
            if tri_count == 0 {
                node_idx += 1;
                continue;
            }
            let first_tri = node.leaf_info & 0x00FF_FFFF;
            for ti in 0..tri_count {
                let tri = &frame.tris[(first_tri + ti) as usize];
                if let Some(t_hit) = ray_tri_moller_trumbore(lo, ld, tri.v0, tri.e1, tri.e2, best_t)
                {
                    best_t = t_hit;
                    let ln = oct_decode_snorm16(tri.uvs[3]);
                    let wn = normalize3([
                        inst.c2l_row0[0] * ln[0]
                            + inst.c2l_row1[0] * ln[1]
                            + inst.c2l_row2[0] * ln[2],
                        inst.c2l_row0[1] * ln[0]
                            + inst.c2l_row1[1] * ln[1]
                            + inst.c2l_row2[1] * ln[2],
                        inst.c2l_row0[2] * ln[0]
                            + inst.c2l_row1[2] * ln[1]
                            + inst.c2l_row2[2] * ln[2],
                    ]);
                    let face_n = if dot3(wn, ray_d) > 0.0 {
                        [-wn[0], -wn[1], -wn[2]]
                    } else {
                        wn
                    };
                    let rgba = unpack_rgba8(tri.rgba);
                    let (rough, emissive) = unpack_rough_emit(tri.rough_emit);
                    best = Some(CpuMeshHit {
                        t: t_hit,
                        normal: face_n,
                        albedo: [rgba[0], rgba[1], rgba[2]],
                        rough,
                        emissive,
                        inst_idx: inst_i as u32,
                    });
                }
            }
            node_idx = node.miss_skip;
        }
    }
    best
}

fn ray_aabb_intersects(
    o: [f32; 3],
    d: [f32; 3],
    lo: [f32; 3],
    hi: [f32; 3],
    t_max: f32,
) -> bool {
    let mut t0 = RAY_T_MIN;
    let mut t1 = t_max;
    for i in 0..3 {
        if d[i].abs() < 1.0e-9 {
            if o[i] < lo[i] || o[i] > hi[i] {
                return false;
            }
        } else {
            let inv = 1.0 / d[i];
            let mut a = (lo[i] - o[i]) * inv;
            let mut b = (hi[i] - o[i]) * inv;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

fn ray_tri_moller_trumbore(
    o: [f32; 3],
    d: [f32; 3],
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    t_max: f32,
) -> Option<f32> {
    let pvec = cross3(d, e2);
    let det = dot3(e1, pvec);
    if det.abs() < 1.0e-9 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(o, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(d, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t >= RAY_T_MIN && t < t_max {
        Some(t)
    } else {
        None
    }
}
