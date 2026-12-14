//! Issue 82 (casts shadow): `ExtraMesh::casts_shadow` reaches the mesh frame as
//! `INST_FLAG_NO_SHADOW` on the entry's instances only.

use manifold_assets::{AssetRegistry, CoordSpace, INST_FLAG_NO_SHADOW, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, LevelMeta, Pose};
use manifold_gameplay::{ExtraMesh, GameSession};

/// A 0.2-cell box made in the test.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.3, 0.7, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let block = MeshAsset::finish_full(
        "test_block",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        1.0,
    );
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(block, false).unwrap();
    reg
}

#[test]
fn casts_shadow_reaches_the_frame() {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let (a, c): (CellId, CellId) = (r.at(0, 0), r.at(2, 2));
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut s = GameSession::new(world, registry(), PostProfile::CleanModern);
    assert!(s.actors.is_empty() && s.npcs.is_empty());
    assert!(ExtraMesh::default().casts_shadow, "casting shadows is the default");

    let block =
        |cell| ExtraMesh { mesh_id: "test_block".into(), pose: Pose::new(cell, 0.5, 0.5, 0.0), ..ExtraMesh::default() };
    s.extra_meshes = vec![block(a), ExtraMesh { casts_shadow: false, ..block(c) }];
    let (frame, _) = s.build_visual_entities();
    // Centred 0.2-cell boxes are not copied: one instance each, in list order.
    let flags: Vec<(CellId, bool)> =
        frame.instances.iter().map(|i| (i.cell, i.meta[2] & INST_FLAG_NO_SHADOW != 0)).collect();
    assert_eq!(flags, vec![(a, false), (c, true)]);
}
