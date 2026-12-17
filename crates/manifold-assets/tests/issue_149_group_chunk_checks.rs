//! Issue #149 follow-up: the chunks of a split group that share chunk 0's layers and materials
//! go through the same layer checks as `add_mesh`, so a chunk cannot name a shared layer that
//! does not exist.

use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_BYTES, MESH_TEX_SHARED_BIT, MeshAsset, MeshImportOptions, MeshNode,
    MeshTexClass, NO_MESH_TEX, PartBuilder,
};

/// One quad on layer word `word` (`NO_MESH_TEX` = untextured; `shared` names a registry layer).
fn chunk(id: &str, word: u32, shared: bool) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    if shared {
        pb.set_shared_texture(word);
    } else {
        pb.set_texture(word);
    }
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
}

fn registry_with_one_layer() -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    assert_eq!(reg.add_texture_layer(vec![200u8; MESH_TEX_BYTES]).unwrap(), 0);
    reg
}

#[test]
fn a_later_chunk_naming_a_missing_shared_layer_is_refused() {
    let mut reg = registry_with_one_layer();
    let chunks = vec![
        chunk("g__0", NO_MESH_TEX, false),
        chunk("g__1", MeshTexClass::Standard.word(3), true),
    ];
    let err = reg.add_mesh_group("g", chunks, false).unwrap_err();
    assert!(err.contains("shared texture layer 3") && err.contains("g__1"), "{err}");
    assert!(reg.mesh("g__1").is_none());
}

#[test]
fn a_later_chunk_naming_a_missing_layer_the_older_way_is_refused() {
    // No own layers: plain words are registry layers, and layer 3 does not exist.
    let mut reg = registry_with_one_layer();
    let chunks = vec![
        chunk("g__0", NO_MESH_TEX, false),
        chunk("g__1", MeshTexClass::Standard.word(3), false),
    ];
    let err = reg.add_mesh_group("g", chunks, false).unwrap_err();
    assert!(err.contains("texture layer 3") && err.contains("g__1"), "{err}");
}

#[test]
fn a_later_chunk_on_an_existing_shared_layer_is_registered_with_its_absolute_word() {
    let mut reg = registry_with_one_layer();
    let chunks = vec![
        chunk("g__0", NO_MESH_TEX, false),
        chunk("g__1", MeshTexClass::Standard.word(0), true),
    ];
    reg.add_mesh_group("g", chunks, false).unwrap();
    let words: Vec<u32> = reg.mesh("g__1").unwrap().rest_bvh.tris.iter().map(|t| t.tex_layer).collect();
    assert!(!words.is_empty());
    assert!(words.iter().all(|&w| w == MeshTexClass::Standard.word(0) && w & MESH_TEX_SHARED_BIT == 0), "{words:x?}");
}
