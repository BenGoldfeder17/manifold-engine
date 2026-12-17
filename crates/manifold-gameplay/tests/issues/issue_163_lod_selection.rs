//! Issue 163: the session swaps a mesh for the level of its LOD chain that applies at the
//! distance from the view's camera, for NPCs, actors and `extra_meshes`.

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, INST_FLAG_PORTAL_DUP, MeshAsset, MeshLod,
    MeshNode, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorSpawnDef, CellId, LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef, NpcTuning, Pose,
};
use manifold_gameplay::{Actor, ExtraMesh, GameSession};

fn block(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 1.0)
}

/// An animated box whose clips are `clips` (each slides the box by a different amount).
fn walker(id: &str, clips: &[&str]) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [1.0; 4], 0.5, 0.0);
    let q = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], q, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], q, [1.0; 3]),
    ];
    let clips = clips
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let to = [0.1 * (i + 1) as f32, 0.0, 0.0];
            AnimationClip::named(
                *name,
                1.0,
                vec![AnimChannel::linear(
                    1,
                    vec![0.0, 1.0],
                    ChannelValues::Translation(vec![[0.0; 3], to]),
                )],
            )
        })
        .collect();
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], clips, vec![], 1.0)
}

/// A 60 x 1 corridor with the player at its west end; `cells[i]` is `i` cells east of the player.
fn session() -> (GameSession, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(60, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let cells: Vec<CellId> = (0..60).map(|x| r.at(x, 0)).collect();
    let world = b.finish(LevelMeta { spawn: Pose::new(cells[0], 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut reg = AssetRegistry::empty();
    for id in ["pine", "pine_far", "pine_card"] {
        reg.add_mesh(block(id), false).unwrap();
    }
    reg.add_mesh(walker("zombie", &["idle", "walk"]), false).unwrap();
    reg.add_mesh(walker("zombie_far", &["walk"]), false).unwrap();
    reg.set_mesh_lods("pine", &[MeshLod::new("pine_far", 14.0), MeshLod::new("pine_card", 40.0)]).unwrap();
    reg.set_mesh_lods("zombie", &[MeshLod::new("zombie_far", 10.0)]).unwrap();
    (GameSession::new(world, reg, PostProfile::CleanModern), cells)
}

/// `(cell, mesh id)` of every own-cell instance of the frame, in order.
fn drawn(s: &GameSession) -> Vec<(CellId, String)> {
    let frame = s.build_visual_entities().0;
    frame
        .instances
        .iter()
        .filter(|i| i.meta[2] & INST_FLAG_PORTAL_DUP == 0)
        .map(|i| (i.cell, s.assets.meshes()[i.meta[0] as usize].id.clone()))
        .collect()
}

fn pine(cell: CellId) -> ExtraMesh {
    ExtraMesh { mesh_id: "pine".into(), pose: Pose::new(cell, 0.5, 0.5, 0.0), ..ExtraMesh::default() }
}

#[test]
fn extra_meshes_follow_the_chain_by_distance() {
    let (mut s, cells) = session();
    s.extra_meshes = [3, 13, 14, 39, 40, 59].iter().map(|&i| pine(cells[i])).collect();
    let ids: Vec<String> = drawn(&s).into_iter().map(|(_, id)| id).collect();
    assert_eq!(ids, ["pine", "pine", "pine_far", "pine_far", "pine_card", "pine_card"]);

    // The choice follows the camera.
    s.player.pose = Pose::new(cells[30], 0.5, 0.5, 0.0);
    let ids: Vec<String> = drawn(&s).into_iter().map(|(_, id)| id).collect();
    assert_eq!(ids, ["pine_far", "pine_far", "pine_far", "pine", "pine", "pine_far"]);

    // `lod: false` keeps the mesh named; a level placed by name is not swapped further.
    s.extra_meshes = vec![
        ExtraMesh { lod: false, ..pine(cells[0]) },
        ExtraMesh { mesh_id: "pine_far".into(), ..pine(cells[0]) },
    ];
    assert_eq!(drawn(&s), [(cells[0], "pine".to_string()), (cells[0], "pine_far".to_string())]);

    // Culling and LOD share one distance table.
    s.extra_meshes = vec![
        ExtraMesh { cull_distance: 20.0, ..pine(cells[15]) },
        ExtraMesh { cull_distance: 20.0, ..pine(cells[1]) },
    ];
    assert_eq!(drawn(&s), [(cells[15], "pine_far".to_string())]);
    assert_eq!(s.last_extra_meshes_culled(), 1);
}

#[test]
fn actors_follow_the_chain() {
    let (mut s, cells) = session();
    for (i, id) in [(2usize, "near"), (20, "mid"), (50, "far")] {
        let def = ActorSpawnDef {
            id: id.into(),
            pose: Pose::new(cells[i], 0.5, 0.5, 0.0),
            mesh_asset: Some("pine".into()),
            ..ActorSpawnDef::default()
        };
        s.spawn_actor(Actor::from_spawn_def(&def));
    }
    let ids: Vec<String> = drawn(&s).into_iter().map(|(_, id)| id).collect();
    assert_eq!(ids, ["pine", "pine_far", "pine_card"]);
    assert_eq!(s.actors[1].mesh_asset.as_deref(), Some("pine"), "the actor itself is not changed");
}

#[test]
fn npcs_follow_the_chain() {
    let (mut s, cells) = session();
    for (i, id) in [(3usize, "near"), (45, "far")] {
        s.spawn_npc(&NpcSpawnDef {
            id: id.into(),
            name: id.into(),
            title: String::new(),
            faction: String::new(),
            role: NpcRole::Villager,
            disposition: NpcDisposition::Neutral,
            behavior: NpcBehavior::Idle,
            pose: Pose::new(cells[i], 0.5, 0.5, 0.0),
            scale: 1.0,
            mesh_asset: "pine".into(),
            health: 100.0,
            move_speed: 1.0,
            interact_radius: 1.0,
            sight_range: 4.0,
            waypoints: Vec::new(),
            greeting: String::new(),
            dialogue: Vec::new(),
            quest_id: None,
            quest_title: None,
            quest_objective: None,
            voice_sfx: None,
            portrait_color: [200, 200, 200],
            tuning: NpcTuning::default(),
        });
    }
    let ids: Vec<String> = drawn(&s).into_iter().map(|(_, id)| id).collect();
    assert_eq!(ids, ["pine", "pine_card"]);
}

/// A far level plays the clip of the same name, or its clip 0 when it has none of that name.
#[test]
fn animated_levels_keep_the_clip_by_name() {
    let (mut s, cells) = session();
    let tris = |s: &GameSession| {
        let frame = s.build_visual_entities().0;
        let inst = frame.instances[0];
        (s.assets.meshes()[inst.meta[0] as usize].id.clone(), frame.tri_slice(inst.meta[3], 12).unwrap().to_vec())
    };
    let far = s.assets.mesh("zombie_far").unwrap();
    let far_walk = far.pose_bvh_clip(0, 0.5).tris;

    let entry = |cell, clip: &str| ExtraMesh {
        mesh_id: "zombie".into(),
        pose: Pose::new(cell, 0.5, 0.5, 0.0),
        anim_clip: Some(clip.into()),
        anim_time: 0.5,
        ..ExtraMesh::default()
    };
    // Near: the full mesh, clip "walk" (its clip 1).
    s.extra_meshes = vec![entry(cells[2], "walk")];
    let near_walk = s.assets.mesh("zombie").unwrap().pose_bvh_clip(1, 0.5).tris;
    let (id, got) = tris(&s);
    assert_eq!(id, "zombie");
    assert!(got == near_walk);
    // Far: the far mesh, where "walk" is clip 0.
    s.extra_meshes = vec![entry(cells[30], "walk")];
    let (id, got) = tris(&s);
    assert_eq!(id, "zombie_far");
    assert!(got == far_walk, "clip 'walk' is found by name on the far mesh");
    // The far mesh has no "idle": it plays its clip 0.
    s.extra_meshes = vec![entry(cells[30], "idle")];
    let (id, got) = tris(&s);
    assert_eq!(id, "zombie_far");
    assert!(got == far_walk);
}

/// Without any chain on the meshes drawn, nothing is measured and nothing changes.
#[test]
fn meshes_without_a_chain_are_untouched() {
    let (mut s, cells) = session();
    s.extra_meshes = vec![
        ExtraMesh { mesh_id: "pine_card".into(), ..pine(cells[55]) },
        ExtraMesh { mesh_id: "pine_far".into(), ..pine(cells[1]) },
    ];
    assert_eq!(drawn(&s), [(cells[55], "pine_card".to_string()), (cells[1], "pine_far".to_string())]);
}
