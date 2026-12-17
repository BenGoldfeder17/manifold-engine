//! Issue 99: a clip's length can be read from the registry in one call.

mod meshfin_support;

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset};
use meshfin_support::{bone_nodes, box_part, lift_clip};

#[test]
fn clip_duration_by_name_and_for_the_default_clip() {
    let mut reg = AssetRegistry::empty();
    let walker = MeshAsset::builder("walker")
        .nodes(bone_nodes())
        .parts(vec![box_part()])
        .animations(vec![lift_clip("idle", 1, 0.1, 2.5), lift_clip("walk", 1, 0.2, 0.8)])
        .build()
        .unwrap();
    reg.add_mesh(walker, false).unwrap();
    let statue = MeshAsset::finish("statue", CoordSpace::ManifoldZUp, bone_nodes(), vec![box_part()], None, 1.0);
    reg.add_mesh(statue, false).unwrap();

    assert_eq!(reg.clip_duration("walker", Some("walk")), Some(0.8));
    assert_eq!(reg.clip_duration("walker", Some("idle")), Some(2.5));
    assert_eq!(reg.clip_duration("walker", None), Some(2.5), "None is clip 0, what plays by default");
    assert_eq!(reg.clip_duration("walker", Some("run")), None, "unknown clip");
    assert_eq!(reg.clip_duration("ghost", None), None, "unknown mesh");
    assert_eq!(reg.clip_duration("statue", None), None, "a mesh without clips");

    // The same numbers through the mesh, as AGENTS.md documents.
    let mesh = reg.mesh("walker").unwrap();
    assert_eq!(mesh.clip_count(), 2);
    assert_eq!(mesh.clip_name(1), Some("walk"));
    assert_eq!(mesh.clip_index("walk").map(|i| mesh.clip_duration(i)), Some(0.8));
}

#[test]
fn starter_meshes_report_their_clip_lengths() {
    let reg = AssetRegistry::builtin_starter();
    let animated = reg.meshes().iter().find(|m| m.is_animated()).expect("the starter pack has animated meshes");
    let d = reg.clip_duration(&animated.id, None).unwrap();
    assert!(d > 0.0 && d.is_finite());
    assert_eq!(reg.clip_duration(&animated.id, animated.clip_name(0)), Some(d));
}
