//! Issue 69: a mesh frame that does not fit the GPU's buffers is trimmed, never left to overflow.
//! `MeshGpuFrame::truncate_to_fit` drops whole instances (the last placements first) and keeps
//! every index of the instances that stay valid.

use bytemuck::Zeroable;
use manifold_assets::bvh::make_gpu_mesh_inst;
use manifold_assets::{GpuMeshTri, MeshGpuFrame, NO_MESH_TEX, append_bvh_to_frame, build_bvh};

/// `n` small triangles in a row along x (each 0.01 wide), so the BVH has many leaves.
fn strip(n: usize) -> Vec<GpuMeshTri> {
    (0..n)
        .map(|i| GpuMeshTri {
            v0: [i as f32 * 0.01, 0.0, 0.0],
            tex_layer: NO_MESH_TEX,
            e1: [0.01, 0.0, 0.0],
            rgba: 0xFFFF_FFFF,
            e2: [0.0, 0.0, 0.01],
            ..GpuMeshTri::zeroed()
        })
        .collect()
}

/// One instance per mesh, each mesh appended with its own BVH, in this order.
fn frame_of(tri_counts: &[usize]) -> MeshGpuFrame {
    let mut frame = MeshGpuFrame::new();
    for (k, &n) in tri_counts.iter().enumerate() {
        let bvh = build_bvh(&strip(n));
        let first_tri = frame.tris.len() as u32;
        let (root, count) = append_bvh_to_frame(&mut frame, &bvh);
        frame.instances.push(make_gpu_mesh_inst(
            0,
            [0.5, 0.5, 0.0],
            0.0,
            1.0,
            false,
            root,
            count,
            first_tri,
            bvh.aabb_min,
            bvh.aabb_max,
            k as u16,
            0,
        ));
    }
    frame
}

/// Every instance's BVH nodes and triangles (from its leaves) lie inside the frame's vectors.
fn assert_indices_valid(frame: &MeshGpuFrame) {
    for inst in &frame.instances {
        let (root, count) = (inst.bvh_root as usize, inst.meta[1] as usize);
        assert!(root + count <= frame.nodes.len(), "mesh {}: nodes {root}..{} of {}", inst.meta[0], root + count, frame.nodes.len());
        for n in &frame.nodes[root..root + count] {
            let leaf = (n.leaf_info >> 24) as usize;
            if leaf > 0 {
                let first = (n.leaf_info & 0x00FF_FFFF) as usize;
                assert!(first + leaf <= frame.tris.len(), "mesh {}: leaf triangles {first}..{} of {}", inst.meta[0], first + leaf, frame.tris.len());
            }
        }
        assert!(inst.meta[3] as usize <= frame.tris.len());
    }
}

#[test]
fn truncate_keeps_whole_instances() {
    // Triangles 0..100, 100..300 and 300..600.
    let full = frame_of(&[100, 200, 300]);
    assert_eq!(full.tris.len(), 600);
    assert_indices_valid(&full);

    // A 300-triangle cap: the first two meshes end at 100 and 300 and stay, the third goes.
    let mut f = full.clone();
    let dropped = f.truncate_to_fit(usize::MAX, 300, usize::MAX);
    assert_eq!(dropped, 1);
    assert_eq!(f.instances, full.instances[..2].to_vec(), "kept instances are unchanged");
    assert_eq!(f.tris.len(), 300);
    assert_eq!(f.tris[..], full.tris[..300]);
    assert_eq!(f.nodes, full.nodes, "the node cap was not reached");
    assert_indices_valid(&f);

    // One triangle less and the second mesh does not fit either.
    let mut f = full.clone();
    assert_eq!(f.truncate_to_fit(usize::MAX, 299, usize::MAX), 2);
    assert_eq!(f.instances, full.instances[..1].to_vec());
    assert_eq!(f.tris.len(), 299);
    assert_indices_valid(&f);

    // A node cap that cuts into the second BVH keeps only the first instance.
    let second = full.instances[1];
    let mut f = full.clone();
    let node_cap = second.bvh_root as usize + second.meta[1] as usize - 1;
    assert_eq!(f.truncate_to_fit(node_cap, usize::MAX, usize::MAX), 2);
    assert_eq!(f.instances, full.instances[..1].to_vec());
    assert_eq!(f.nodes.len(), node_cap);
    assert_eq!(f.tris.len(), 600, "the triangle cap was not reached");
    assert_indices_valid(&f);

    // An instance cap drops the tail of the list.
    let mut f = full.clone();
    assert_eq!(f.truncate_to_fit(usize::MAX, usize::MAX, 1), 2);
    assert_eq!(f.instances, full.instances[..1].to_vec());
    assert_indices_valid(&f);

    // Several instances of one BVH (portal copies, shared meshes) are kept or dropped together.
    let mut shared = full.clone();
    let copy = shared.instances[2];
    shared.instances.push(copy);
    shared.instances.push(shared.instances[0]);
    let mut f = shared.clone();
    assert_eq!(f.truncate_to_fit(usize::MAX, 300, usize::MAX), 2);
    assert_eq!(f.instances, vec![shared.instances[0], shared.instances[1], shared.instances[0]]);
    assert_indices_valid(&f);
}

#[test]
fn nothing_to_do_returns_zero() {
    let full = frame_of(&[100, 200, 300]);
    let mut f = full.clone();
    assert_eq!(f.truncate_to_fit(full.nodes.len(), full.tris.len(), full.instances.len()), 0);
    assert_eq!(f, full);
    assert_eq!(f.truncate_to_fit(usize::MAX, usize::MAX, usize::MAX), 0);
    assert_eq!(f, full);

    let mut empty = MeshGpuFrame::new();
    assert_eq!(empty.truncate_to_fit(0, 0, 0), 0);
    assert!(empty.is_empty());
}
