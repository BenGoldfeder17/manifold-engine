//! Issue 82 (casts shadow): `MeshPlacement::casts_shadow = false` sets `INST_FLAG_NO_SHADOW` on
//! every instance of the placement, portal copies included, and changes nothing else.

use manifold_assets::{
    AssetRegistry, CoordSpace, INST_FLAG_HIGHLIGHTED, INST_FLAG_NO_SHADOW, INST_FLAG_PORTAL_DUP, MeshAsset,
    MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{CellId, LevelMeta, Pose, World};

/// An open 3 x 3 room and its centre cell.
fn world() -> (World, CellId) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let mid = room.at(1, 1);
    (b.finish(LevelMeta::default()), mid)
}

/// A 0.3-cell box made in the test.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.15, -0.15, 0.0], [0.15, 0.15, 0.3], [0.2, 0.6, 0.3, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let block = MeshAsset::finish_full_with_options(
        "test_shadow_block",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::scale(1.0),
    );
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(block, false).unwrap();
    reg
}

#[test]
fn flag_set_on_every_copy() {
    let (world, mid) = world();
    let reg = registry();
    assert!(MeshPlacement::default().casts_shadow, "casting shadows is the default");
    // Close to the east edge (within the box's footprint radius), so it is copied east too.
    let placement = |casts_shadow, highlighted| MeshPlacement {
        mesh_id: "test_shadow_block",
        pose: Pose::new(mid, 0.95, 0.5, 0.3),
        z_offset: 0.2,
        highlighted,
        casts_shadow,
        ..Default::default()
    };
    let frame = |p: MeshPlacement<'_>| -> MeshGpuFrame { reg.build_gpu_frame(&world, &[p]) };

    for highlighted in [false, true] {
        let on = frame(placement(true, highlighted));
        let off = frame(placement(false, highlighted));
        assert!(off.instances.len() >= 2, "the box is copied across the edge: {} instances", off.instances.len());
        assert!(off.instances.iter().any(|i| i.meta[2] & INST_FLAG_PORTAL_DUP != 0), "one instance is a portal copy");
        assert!(
            off.instances.iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW != 0),
            "every instance of a no-shadow placement is flagged: {:?}",
            off.instances.iter().map(|i| i.meta[2]).collect::<Vec<_>>()
        );
        assert!(
            on.instances.iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW == 0),
            "no instance of a shadow caster is flagged"
        );

        // Otherwise the frames are the same: instances, cells, transforms and the other flags.
        assert_eq!(on.instances.len(), off.instances.len());
        for (a, b) in on.instances.iter().zip(&off.instances) {
            assert_eq!(a.cell, b.cell);
            assert_eq!(a.meta[2], b.meta[2] & !INST_FLAG_NO_SHADOW, "other flags unchanged");
            assert_eq!(a.meta[2] & INST_FLAG_HIGHLIGHTED != 0, highlighted);
            assert_eq!([a.meta[0], a.meta[1], a.meta[3]], [b.meta[0], b.meta[1], b.meta[3]]);
            assert_eq!([a.c2l_row0, a.c2l_row1, a.c2l_row2], [b.c2l_row0, b.c2l_row1, b.c2l_row2]);
        }
        assert_eq!(on.node_count(), off.node_count());
        assert_eq!(on.tri_count(), off.tri_count());
    }

    // Mixed placements of one mesh share its BVH, and each keeps its own flag.
    let mixed = reg.build_gpu_frame(&world, &[placement(true, false), placement(false, false)]);
    let one = frame(placement(true, false));
    let n = one.instances.len();
    assert_eq!(mixed.instances.len(), 2 * n);
    assert_eq!(mixed.tri_count(), one.tri_count(), "one shared BVH");
    assert!(mixed.instances[..n].iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW == 0));
    assert!(mixed.instances[n..].iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW != 0));
}
