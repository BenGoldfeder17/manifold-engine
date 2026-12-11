//! A game's `assets/assets.toml` may hold only what the game needs: missing fields take
//! defaults, so a manifest with nothing but mesh heights is applied, and a manifest that does
//! not parse is reported instead of being dropped silently.

use manifold_assets::gltf_export::export_glb;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use std::fs;
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("meshes")).unwrap();
    d
}

fn box_glb(id: &str) -> Vec<u8> {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mesh = MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        1.0,
    );
    export_glb(&mesh)
}

#[test]
fn a_manifest_with_only_mesh_heights_is_applied() {
    let d = scratch("partial-manifest");
    fs::write(d.join("meshes/tall_thing.glb"), box_glb("tall_thing")).unwrap();
    fs::write(d.join("assets.toml"), "[[meshes]]\nid = \"tall_thing\"\ntarget_height = 1.9\n").unwrap();

    let reg = AssetRegistry::load_from_dir(&d);
    let m = reg.mesh("tall_thing").expect("custom mesh loaded");
    assert!((m.target_height - 1.9).abs() < 1e-6, "target height {}", m.target_height);
    // Fields the manifest leaves out keep the usual defaults for a custom mesh.
    assert_eq!(m.category, "custom");
    assert!(m.description.contains("tall_thing"), "{}", m.description);
    assert!(!reg.warnings.iter().any(|w| w.contains("assets.toml")), "{:?}", reg.warnings);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_manifest_that_does_not_parse_is_reported_and_the_default_height_is_used() {
    let d = scratch("broken-manifest");
    fs::write(d.join("meshes/tall_thing.glb"), box_glb("tall_thing")).unwrap();
    // `id` must be a string.
    fs::write(d.join("assets.toml"), "[[meshes]]\nid = 7\ntarget_height = 1.9\n").unwrap();

    let reg = AssetRegistry::load_from_dir(&d);
    assert!(reg.warnings.iter().any(|w| w.contains("assets.toml")), "{:?}", reg.warnings);
    let m = reg.mesh("tall_thing").expect("custom mesh still loaded");
    assert!((m.target_height - 0.85).abs() < 1e-6, "target height {}", m.target_height);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_partial_manifest_gets_its_header_filled_in_when_read() {
    let d = scratch("manifest-header");
    fs::write(d.join("assets.toml"), "[[meshes]]\nid = \"tall_thing\"\ntarget_height = 1.9\n").unwrap();
    let m = manifold_assets::catalog_io::read_manifest(&d).unwrap().expect("manifest present");
    assert_eq!(m.meshes.len(), 1);
    assert!(!m.engine_version.is_empty());
    assert_eq!(m.audio_center_manifest, manifold_assets::catalog_io::AUDIO_CENTER_REL);
    assert_eq!(m.level_playlist_manifest, manifold_assets::catalog_io::PLAYLIST_REL);
    let _ = fs::remove_dir_all(&d);
}
