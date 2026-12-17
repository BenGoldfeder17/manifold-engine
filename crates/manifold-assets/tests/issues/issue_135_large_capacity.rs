//! Issue #135: the `1024` texture array held 64 layers for a whole game, and a full array turned
//! `add_large_texture_layer` / `set_material_override` into a quiet `256` fallback. The default
//! capacity is now 256 layers, and `TextureOverflow::Error` (or the `try_add_*` calls) reports a
//! full class as an error that leaves the registry unchanged.

use manifold_assets::atlas::AtlasImage;
use manifold_assets::{
    AssetRegistry, BASELINE_TEXTURE_LAYERS, GAME_MATERIAL_FIRST, HUGE_MESH_TEX_BYTES, LARGE_MESH_TEX_BYTES,
    LARGE_MESH_TEXTURE_LAYERS, MaterialOverride, MeshTexClass, TextureOverflow, is_huge_layer, is_large_layer,
};

fn large(v: u8) -> Vec<u8> {
    vec![v; LARGE_MESH_TEX_BYTES]
}

fn image(side: u32, v: u8) -> AtlasImage {
    AtlasImage { width: side, height: side, rgba: vec![v; (side * side * 4) as usize] }
}

#[test]
fn the_default_capacity_is_256_layers_and_holds_more_than_64() {
    assert_eq!(LARGE_MESH_TEXTURE_LAYERS, 256);
    assert_eq!(LARGE_MESH_TEXTURE_LAYERS, BASELINE_TEXTURE_LAYERS, "must fit a baseline device's array");
    let mut reg = AssetRegistry::empty();
    assert_eq!(reg.large_texture_capacity(), 256);
    assert_eq!(reg.texture_overflow(), TextureOverflow::Demote);
    // Characters (12) + props (15) + vegetation (18) + ground (24) of the report, and then some.
    for k in 0..70u32 {
        let word = reg.add_large_texture_layer(large(k as u8)).unwrap();
        assert!(is_large_layer(word), "layer {k} was demoted: {:?}", reg.warnings);
    }
    // Ground overrides registered last still get their native 1024 detail.
    reg.set_material_override(GAME_MATERIAL_FIRST, MaterialOverride::new(image(1024, 9))).unwrap();
    assert_eq!(reg.material_override_side(GAME_MATERIAL_FIRST), Some(1024));
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    let usage = reg.texture_pool_usage();
    assert_eq!((usage.large.mesh_layers, usage.large.override_layers, usage.large.capacity), (70, 3, 256));
    assert_eq!(usage.large.free(), 183);
}

#[test]
fn a_full_array_is_an_error_under_the_strict_policy_and_changes_nothing() {
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(2);
    reg.set_texture_overflow(TextureOverflow::Error);
    assert!(is_large_layer(reg.add_large_texture_layer(large(1)).unwrap()));
    assert!(is_large_layer(reg.add_large_texture_layer(large(2)).unwrap()));
    let (small_before, rev_before) = (reg.mesh_textures.len(), reg.mesh_textures_revision());
    let err = reg.add_large_texture_layer(large(3)).unwrap_err();
    assert!(err.contains("1024 array is full (2 layers") && err.contains("set_large_texture_capacity"), "{err}");
    assert_eq!(reg.large_mesh_textures.len(), 2);
    assert_eq!((reg.mesh_textures.len(), reg.mesh_textures_revision()), (small_before, rev_before));
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);

    // An override that needs the full class is refused too, and the slot stays procedural.
    let slot = GAME_MATERIAL_FIRST + 1;
    let rev = reg.custom_pbr_revision();
    let err = reg.set_material_override(slot, MaterialOverride::new(image(1024, 7))).unwrap_err();
    assert!(err.contains("slot 129") && err.contains("set_large_texture_capacity"), "{err}");
    assert_eq!(reg.custom_pbr_slots[slot as usize], u32::MAX);
    assert_eq!(reg.material_override_side(slot), None);
    assert!(reg.custom_pbr_layers.is_empty() && reg.custom_pbr_large_layers.is_empty());
    assert_eq!(reg.custom_pbr_revision(), rev);
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);

    // Raising the cap, as the message says, makes both fit.
    reg.set_large_texture_capacity(8);
    assert!(is_large_layer(reg.add_large_texture_layer(large(3)).unwrap()));
    reg.set_material_override(slot, MaterialOverride::new(image(1024, 7))).unwrap();
    assert_eq!(reg.material_override_side(slot), Some(1024));
}

#[test]
fn the_default_policy_still_demotes_and_the_warning_names_the_setter() {
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(1);
    assert!(is_large_layer(reg.add_large_texture_layer(large(1)).unwrap()));
    let word = reg.add_large_texture_layer(large(2)).unwrap();
    assert!(!is_large_layer(word), "a full array hands back a plain 256 layer");
    assert_eq!(word as usize, reg.mesh_textures.len() - 1, "its own new 256 layer, not another mesh's");
    assert!(
        reg.warnings.iter().any(|w| w.contains("stored at 256x256") && w.contains("set_large_texture_capacity")),
        "{:?}",
        reg.warnings
    );
    reg.set_material_override(GAME_MATERIAL_FIRST, MaterialOverride::new(image(1024, 5))).unwrap();
    assert_eq!(reg.material_override_side(GAME_MATERIAL_FIRST), Some(256));
    assert!(
        reg.warnings.iter().any(|w| w.contains("material override") && w.contains("set_large_texture_capacity")),
        "{:?}",
        reg.warnings
    );
}

#[test]
fn try_add_never_demotes_whatever_the_policy() {
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(1);
    reg.set_huge_texture_capacity(1);
    assert_eq!(reg.texture_overflow(), TextureOverflow::Demote);
    assert!(is_large_layer(reg.try_add_large_texture_layer(large(1)).unwrap()));
    assert!(reg.try_add_large_texture_layer(large(2)).is_err());
    assert!(is_huge_layer(reg.try_add_huge_texture_layer(vec![3; HUGE_MESH_TEX_BYTES]).unwrap()));
    let err = reg.try_add_huge_texture_layer(vec![4; HUGE_MESH_TEX_BYTES]).unwrap_err();
    assert!(err.contains("2048 array is full") && err.contains("set_huge_texture_capacity"), "{err}");
    let usage = reg.texture_pool_usage();
    assert_eq!((usage.standard.used(), usage.large.used(), usage.huge.used()), (0, 1, 1));
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    // Wrong sizes are still the plain size error.
    assert!(reg.try_add_large_texture_layer(vec![0; 16]).unwrap_err().contains("1024x1024 RGBA8"));
}

#[test]
fn a_used_up_byte_budget_is_reported_the_same_way() {
    let mut reg = AssetRegistry::empty();
    reg.set_texture_overflow(TextureOverflow::Error);
    reg.set_texture_budget(MeshTexClass::Large.bytes_with_mips());
    assert!(is_large_layer(reg.add_large_texture_layer(large(1)).unwrap()));
    let err = reg.add_large_texture_layer(large(2)).unwrap_err();
    assert!(err.contains("texture budget of 5 MiB") && err.contains("set_texture_budget"), "{err}");
    let err = reg.set_material_override(3, MaterialOverride::new(image(2048, 1))).unwrap_err();
    assert!(err.contains("set_texture_budget"), "{err}");
    assert_eq!(reg.custom_pbr_slots[3], u32::MAX);
    let usage = reg.texture_pool_usage();
    assert_eq!((usage.bytes, usage.budget), (MeshTexClass::Large.bytes_with_mips(), usage.bytes));
    // The strict policy is cloned with the registry (level loads clone it).
    assert_eq!(reg.clone().texture_overflow(), TextureOverflow::Error);
}
