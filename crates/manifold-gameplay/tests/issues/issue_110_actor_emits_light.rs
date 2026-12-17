//! Issue #110: `emits_light = false` on a blueprint actor, an `ActorSpawnDef`, an `Actor` or an
//! `ExtraMesh` reaches the mesh placement, so the glowing mesh is fitted with no area light.

use manifold_assets::{AssetRegistry, CoordSpace, INST_FLAG_SAMPLED_EMITTER, MeshAsset, MeshNode, PartBuilder};
use manifold_core::LevelBlueprint;
use manifold_core::view::PostProfile;
use manifold_core::world::{ActorSpawnDef, Pose};
use manifold_gameplay::{Actor, ExtraMesh, GameSession};

const LEVEL: &str = r#"
name = "glow"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 3
depth = 1
[[actors]]
id = "campfire"
archetype = "static_prop"
room = "a"
x = 1.5
y = 0.5
mesh_asset = "glow_block"
emits_light = false
[[actors]]
id = "lantern"
archetype = "static_prop"
room = "a"
x = 2.5
y = 0.5
mesh_asset = "glow_block"
"#;

/// The starter registry plus a 0.2-cell box whose every face glows.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [1.0, 0.6, 0.2, 1.0], 0.6, 1.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let block = MeshAsset::finish_full(
        "glow_block",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.2,
    );
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(block, false).unwrap();
    reg
}

#[test]
fn blueprint_key_reaches_the_frame() {
    let bp = LevelBlueprint::from_toml_str(LEVEL).expect("the blueprint parses");
    assert!(!bp.actors[0].emits_light && bp.actors[1].emits_light);
    // Written back only when it is off.
    let saved = toml::to_string(&bp).unwrap();
    assert_eq!(saved.matches("emits_light").count(), 1, "{saved}");

    let world = bp.compile().expect("the blueprint compiles");
    assert!(!world.meta.actors[0].emits_light && world.meta.actors[1].emits_light);
    let lantern_cell = world.meta.actors[1].pose.cell;

    let s = GameSession::new(world, registry(), PostProfile::CleanModern);
    assert!(!s.actors[0].emits_light && s.actors[1].emits_light);
    let (frame, _) = s.build_visual_entities();
    assert_eq!(frame.emissive_lights.len(), 1, "only the lantern lights the scene");
    assert_eq!(frame.emissive_lights[0].cell, lantern_cell);
    // Both still carry the flag that keeps their glow out of bounce light.
    let flagged = frame.instances.iter().filter(|i| i.meta[2] & INST_FLAG_SAMPLED_EMITTER != 0).count();
    assert_eq!(flagged, frame.instances.len());
}

#[test]
fn runtime_actors_and_extra_meshes_take_the_switch() {
    let world = LevelBlueprint::from_toml_str(LEVEL).unwrap().compile().unwrap();
    let mut s = GameSession::new(world, registry(), PostProfile::CleanModern);
    s.actors.clear();
    assert!(ActorSpawnDef::default().emits_light, "actors light the scene by default");
    assert!(ExtraMesh::default().emits_light);

    let def = ActorSpawnDef {
        mesh_asset: Some("glow_block".into()),
        ..ActorSpawnDef::new("torch", "static_prop", Pose::new(0, 0.5, 0.5, 0.0))
    };
    s.spawn_actor(Actor { emits_light: false, ..Actor::from_spawn_def(&def) });
    assert!(s.build_visual_entities().0.emissive_lights.is_empty());
    s.actors[0].emits_light = true;
    assert_eq!(s.build_visual_entities().0.emissive_lights.len(), 1);

    s.actors.clear();
    let extra = ExtraMesh { mesh_id: "glow_block".into(), pose: Pose::new(1, 0.5, 0.5, 0.0), ..ExtraMesh::default() };
    s.extra_meshes = vec![
        extra.clone(),
        ExtraMesh { emits_light: false, pose: Pose::new(2, 0.5, 0.5, 0.0), ..extra },
    ];
    let (frame, _) = s.build_visual_entities();
    assert_eq!(frame.emissive_lights.len(), 1);
    assert_eq!(frame.emissive_lights[0].cell, 1);
}
