//! Actors and NPCs can choose an animation clip of their mesh by name; an unknown name plays
//! clip 0 and is reported once in `setup_warnings`.

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, MeshAsset, MeshNode,
    PartBuilder,
};
use manifold_core::LevelBlueprint;
use manifold_core::view::PostProfile;
use manifold_gameplay::{GameSession, PlayerInput};

const LEVEL: &str = r#"
name = "clips"
geometry_mode = "euclidean"
[spawn]
room = "r"
x = 0.5
y = 0.5
[[rooms]]
id = "r"
width = 3
depth = 3
[[actors]]
id = "dancer"
archetype = "static_prop"
room = "r"
x = 1.5
y = 1.5
mesh_asset = "two_clip"
"#;

/// A box on a child node; clip "lift" holds it 0.5 up, clip "slide" holds it 0.5 along +X.
fn two_clip_mesh() -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.5, 0.0);
    let id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], id, [1.0; 3]),
    ];
    let hold = |name: &str, t: [f32; 3]| {
        AnimationClip::named(
            name,
            1.0,
            vec![AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![t, t]))],
        )
    };
    MeshAsset::finish_full(
        "two_clip",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![hold("lift", [0.0, 0.0, 0.5]), hold("slide", [0.5, 0.0, 0.0])],
        vec![],
        1.0,
    )
}

fn lowest_tri_z_and_x(s: &GameSession) -> (f32, f32) {
    let (frame, _) = s.build_visual_entities();
    let inst = frame.instances.iter().find(|i| i.meta[2] & 4 == 0).expect("primary instance");
    let first = inst.meta[3] as usize;
    let t = &frame.tris[first];
    // Local-space vertex 0: compare clips by their posed geometry.
    (t.v0[2], t.v0[0])
}

#[test]
fn actors_play_the_named_clip_and_unknown_names_fall_back_once() {
    let mut reg = AssetRegistry::builtin_starter();
    let mesh = two_clip_mesh();
    assert_eq!(mesh.clip_index("slide"), Some(1));
    reg.add_mesh(mesh, false).unwrap();
    let world = LevelBlueprint::from_toml_str(LEVEL).and_then(|b| b.compile()).unwrap();
    let mut s = GameSession::new(world, reg, PostProfile::CleanModern);
    let dancer = s.actors.iter().position(|a| a.id == "dancer").unwrap();

    let default = lowest_tri_z_and_x(&s); // clip 0 = "lift"
    s.actors[dancer].anim_clip = Some("lift".into());
    assert_eq!(lowest_tri_z_and_x(&s), default);
    s.actors[dancer].anim_clip = Some("slide".into());
    let slide = lowest_tri_z_and_x(&s);
    assert_ne!(slide, default, "clip 'slide' must pose the mesh differently from clip 0");

    s.actors[dancer].anim_clip = Some("moonwalk".into());
    assert_eq!(lowest_tri_z_and_x(&s), default, "unknown clip plays clip 0");
    for _ in 0..3 {
        let _ = s.step(&PlayerInput::default(), 1.0 / 60.0);
    }
    let warned: Vec<_> = s.setup_warnings.iter().filter(|w| w.contains("moonwalk")).collect();
    assert_eq!(warned.len(), 1, "{:?}", s.setup_warnings);
}
