//! `GameSession::replace_world` empties `extra_meshes` (their poses name cells of the old world)
//! and forgets which unknown mesh ids were reported, while the meshes themselves stay in the
//! moved registry.

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{ExtraMesh, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

fn room_world(w: u32, d: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, d, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

/// The starter registry plus a 0.2-cell box made here.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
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

fn unknown_reports(s: &GameSession) -> usize {
    s.setup_warnings.iter().filter(|w| w.contains("unknown mesh 'no_such_mesh'")).count()
}

#[test]
fn replace_world_clears_extra_meshes() {
    let mut s = GameSession::new(room_world(4, 4), registry(), PostProfile::CleanModern);
    let far = s.world.len() as u32 - 1;
    s.extra_meshes = vec![
        ExtraMesh { mesh_id: "test_block".into(), pose: Pose::new(far, 0.5, 0.5, 0.0), ..ExtraMesh::default() },
        ExtraMesh { mesh_id: "no_such_mesh".into(), ..ExtraMesh::default() },
    ];
    let _ = s.step(&PlayerInput::default(), DT);
    assert_eq!(unknown_reports(&s), 1, "the unknown id is reported once");
    assert!(!s.build_visual_entities().0.instances.is_empty(), "the block is drawn in the old world");

    // The new world still has the old pose's cell, so a kept entry would draw in the wrong place.
    s.replace_world(room_world(5, 4), PostProfile::CleanModern);
    assert!((far as usize) < s.world.len());
    assert!(s.extra_meshes.is_empty(), "replace_world empties extra_meshes");
    assert!(s.build_visual_entities().0.instances.is_empty(), "nothing of the old list is drawn");
    assert!(s.assets.mesh("test_block").is_some(), "the mesh itself stays in the moved registry");

    // The warning set went with the old session: the same unknown id is reported again.
    s.extra_meshes.push(ExtraMesh { mesh_id: "no_such_mesh".into(), ..ExtraMesh::default() });
    let _ = s.step(&PlayerInput::default(), DT);
    assert_eq!(unknown_reports(&s), 1, "reported once for the new world");
}
