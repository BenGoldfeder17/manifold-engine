//! `AssetRegistry::empty`: the placeholder left behind when a registry is moved out of a session.

use manifold_assets::{AssetRegistry, LARGE_MESH_TEXTURE_LAYERS};

#[test]
fn empty_registry_holds_nothing() {
    let reg = AssetRegistry::empty();
    assert!(reg.meshes().is_empty(), "no built-in meshes");
    assert!(reg.materials.is_empty(), "no built-in materials");
    assert!(reg.mesh_textures.is_empty() && reg.large_mesh_textures.is_empty());
    assert!(reg.custom_pbr_layers.is_empty());
    assert!(reg.custom_pbr_slots.iter().all(|&s| s == u32::MAX), "every slot procedural");
    assert!(reg.custom_pbr_emissive.iter().all(|e| *e == [0.0; 4]));
    assert!(reg.warnings.is_empty() && reg.root_dir.is_none());
    assert_eq!(reg.mesh_textures_revision(), 0);
    assert_eq!(reg.large_texture_capacity(), LARGE_MESH_TEXTURE_LAYERS);
    assert!(!AssetRegistry::builtin_starter().meshes().is_empty(), "unlike the starter registry");
}
