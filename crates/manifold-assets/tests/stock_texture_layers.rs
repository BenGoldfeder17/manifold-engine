//! The 256 standard for stock content: the Starter Content needs no more texture-array layers
//! than every device has (`BASELINE_TEXTURE_LAYERS`), and every layer is 256x256 RGBA8.

use manifold_assets::{AssetRegistry, BASELINE_TEXTURE_LAYERS, MESH_TEX_BYTES};
use std::path::Path;

fn check(name: &str, reg: &AssetRegistry) {
    assert!(
        reg.mesh_textures.len() <= BASELINE_TEXTURE_LAYERS,
        "{name}: {} mesh texture layers (baseline {BASELINE_TEXTURE_LAYERS})",
        reg.mesh_textures.len()
    );
    assert!(
        reg.custom_pbr_layers.len() <= BASELINE_TEXTURE_LAYERS,
        "{name}: {} custom PBR layers (baseline {BASELINE_TEXTURE_LAYERS})",
        reg.custom_pbr_layers.len()
    );
    for (i, l) in reg
        .mesh_textures
        .iter()
        .map(AsRef::<[u8]>::as_ref)
        .chain(reg.custom_pbr_layers.iter().map(Vec::as_slice))
        .enumerate()
    {
        assert_eq!(l.len(), MESH_TEX_BYTES, "{name}: layer {i} is not 256x256 RGBA8");
    }
    for m in reg.meshes() {
        for t in &m.textures {
            assert_eq!(t.len(), MESH_TEX_BYTES, "{name}: mesh '{}' has a texture that is not 256x256", m.id);
        }
    }
}

#[test]
fn stock_content_fits_the_256_layer_baseline() {
    check("builtin starter", &AssetRegistry::builtin_starter());
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
    if assets.is_dir() {
        check("baked assets/", &AssetRegistry::load_from_dir(&assets));
    }
}
