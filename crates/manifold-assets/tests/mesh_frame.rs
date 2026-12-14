//! Issue 2: every mesh instance records where its triangles start in the frame, so the G-buffer
//! can store triangle indices relative to the instance (frames past 8,192 triangles used to get
//! scrambled textures because the frame-global index was cut to 13 bits).

use manifold_assets::{
    AssetRegistry, CoordSpace, MAX_MESH_TRIS, MeshAsset, MeshNode, PartBuilder, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{LevelMeta, Pose};

fn sphere(id: &str, rings: usize, sectors: usize) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_uv_sphere([0.0, 0.0, 0.5], 0.5, rings, sectors, [0.8, 0.4, 0.2, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.6)
}

#[test]
fn instances_record_their_first_triangle_and_relative_indices_fit() {
    let mut reg = AssetRegistry::builtin_starter();
    // 12 distinct meshes of 768 triangles each (9,216 in all): placements of one mesh share its
    // posed copy (issue 68), so the frame passes 8,192 triangles only with distinct meshes.
    let ids: Vec<String> = (0..12).map(|k| format!("ball_{k}")).collect();
    for id in &ids {
        reg.add_mesh(sphere(id, 16, 24), false).unwrap();
    }
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(6, 4, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());

    let mut placements = Vec::new();
    for k in 0..24u32 {
        placements.push(MeshPlacement {
            mesh_id: &ids[(k % 12) as usize],
            pose: Pose::new(room.at(k % 6, k / 6), 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            anim_time: 0.0,
            highlighted: false,
            ..Default::default()
        });
    }
    let frame = reg.build_gpu_frame(&world, &placements);
    assert!(frame.tri_count() > 8192, "frame has only {} triangles", frame.tri_count());
    assert!(frame.instances.len() >= 24);
    assert!(frame.limit_warnings().is_empty());

    let mut roots = std::collections::BTreeSet::new();
    for inst in &frame.instances {
        roots.insert(inst.bvh_root);
        let mesh = &reg.meshes()[inst.meta[0] as usize];
        let posed = &mesh.rest_bvh.tris;
        let first = inst.meta[3];
        // The instance's triangles start at meta[3] and are exactly its posed mesh's triangles.
        assert_eq!(frame.tri_slice(first, posed.len() as u32), Some(&posed[..]), "instance of {}", mesh.id);
        // Every leaf of its BVH addresses triangles inside that range: relative index < tri count.
        let (root, count) = (inst.bvh_root, inst.meta[1]);
        for node in frame.node_slice(root, count).expect("instance BVH slice") {
            let n = node.leaf_info >> 24;
            if n == 0 {
                continue;
            }
            let global = (node.leaf_info & 0x00FF_FFFF) as usize;
            let rel = global - first as usize;
            assert!(rel + n as usize <= posed.len(), "{}: leaf {rel}+{n} past {}", mesh.id, posed.len());
            assert!(rel < MAX_MESH_TRIS);
        }
    }
    // One posed copy per distinct mesh, shared by its two placements.
    assert_eq!(roots.len(), 12);
}
