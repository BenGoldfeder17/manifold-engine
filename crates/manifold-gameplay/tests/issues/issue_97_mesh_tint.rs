//! Issue 97: `ExtraMesh`, `Actor` and `NpcEntity` carry a tint and an opacity that reach the
//! frame's mesh instances.

use manifold_assets::inst_tint::pack_inst_tint;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorSpawnDef, CellId, LevelMeta, Pose};
use manifold_gameplay::{Actor, ExtraMesh, GameSession};

fn block(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 1.0)
}

fn session() -> (GameSession, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let cells = (0..4).map(|x| r.at(x, 0)).collect();
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(block("extra_block"), false).unwrap();
    reg.add_mesh(block("actor_block"), false).unwrap();
    (GameSession::new(world, reg, PostProfile::CleanModern), cells)
}

/// The tint words of the instances of mesh `mesh` in the session's frame.
fn words(s: &GameSession, mesh: &str) -> Vec<u32> {
    let idx = s.assets.mesh_index(mesh).unwrap() as u32;
    s.build_visual_entities().0.instances.iter().filter(|i| i.meta[0] == idx).map(|i| i.extra[0]).collect()
}

#[test]
fn defaults_are_neutral() {
    let e = ExtraMesh::default();
    assert_eq!((e.tint, e.opacity), ([1.0; 3], 1.0));
    let a = Actor::from_spawn_def(&ActorSpawnDef::default());
    assert_eq!((a.tint, a.opacity), ([1.0; 3], 1.0));
}

#[test]
fn extra_mesh_tint_and_opacity_reach_the_instances() {
    let (mut s, cells) = session();
    let at =
        |cell| ExtraMesh { mesh_id: "extra_block".into(), pose: Pose::new(cell, 0.5, 0.5, 0.0), ..Default::default() };
    s.extra_meshes = vec![
        at(cells[1]),
        ExtraMesh { tint: [1.0, 0.3, 0.3], ..at(cells[2]) },
        ExtraMesh { tint: [0.3, 1.0, 0.3], opacity: 0.4, ..at(cells[3]) },
    ];
    assert_eq!(
        words(&s, "extra_block"),
        vec![0, pack_inst_tint([1.0, 0.3, 0.3], 1.0), pack_inst_tint([0.3, 1.0, 0.3], 0.4)],
        "three copies of one mesh, each with its own look"
    );
    // A build-mode ghost that is faded all the way out is not drawn at all.
    s.extra_meshes[2].opacity = 0.0;
    assert_eq!(words(&s, "extra_block").len(), 2);
}

#[test]
fn actor_tint_reaches_the_instances() {
    let (mut s, cells) = session();
    let def = ActorSpawnDef {
        id: "wall".into(),
        pose: Pose::new(cells[2], 0.5, 0.5, 0.0),
        mesh_asset: Some("actor_block".into()),
        ..ActorSpawnDef::default()
    };
    s.spawn_actor(Actor::from_spawn_def(&def));
    assert_eq!(words(&s, "actor_block"), vec![0]);
    // A damage flash.
    s.actors[0].tint = [2.0, 0.4, 0.4];
    assert_eq!(words(&s, "actor_block"), vec![pack_inst_tint([2.0, 0.4, 0.4], 1.0)]);
    s.actors[0].opacity = 0.5;
    assert_eq!(words(&s, "actor_block"), vec![pack_inst_tint([2.0, 0.4, 0.4], 0.5)]);
}
