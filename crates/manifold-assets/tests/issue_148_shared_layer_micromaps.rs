//! Issue #148: cut-out triangles on shared registry layers get opacity micro-maps, the same words
//! as when the mesh owns the pixels.

use manifold_assets::mesh_texture::{LARGE_MESH_TEX_SIZE, MeshTexClass};
use manifold_assets::opacity_micromap::{OMM_OPAQUE, OMM_TRANSPARENT};
use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshLayerKind, MeshNode, PartBuilder, shared_layer,
};
use std::sync::Arc;

/// Left half opaque, right half transparent, with a soft band in the middle.
fn half_atlas(side: u32, flip: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for _y in 0..side {
        for x in 0..side {
            let t = (x as f32 + 0.5) / side as f32;
            let t = if flip { 1.0 - t } else { t };
            let a = ((0.55 - t) / 0.1).clamp(0.0, 1.0);
            out.extend_from_slice(&[60, 140, 50, (a * 255.0).round() as u8]);
        }
    }
    out
}

/// A 4x4 grid of cut-out quads over the unit UV square on layer word `word`, plus, when `own` is
/// given, a second card on the mesh's own 256 layer 0.
fn card(id: &str, word: u32, own: Option<Vec<u8>>, own_small: Vec<Vec<u8>>, own_large: Vec<Vec<u8>>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_alpha_cutoff(0.5);
    let grid = |pb: &mut PartBuilder, x: f32| {
        for gy in 0..4 {
            for gx in 0..4 {
                let (s0, s1) = (gx as f32 * 0.25, (gx + 1) as f32 * 0.25);
                let (t0, t1) = (gy as f32 * 0.25, (gy + 1) as f32 * 0.25);
                pb.add_quad_uv(
                    [[x, s0, t0], [x, s1, t0], [x, s1, t1], [x, s0, t1]],
                    [[s0, 1.0 - t0], [s1, 1.0 - t0], [s1, 1.0 - t1], [s0, 1.0 - t1]],
                    [-1.0, 0.0, 0.0],
                    [1.0; 4],
                    0.75,
                    0.0,
                );
            }
        }
    };
    pb.set_texture(word);
    grid(&mut pb, 0.0);
    let mut small = own_small;
    if let Some(px) = own {
        pb.set_texture(small.len() as u32);
        grid(&mut pb, 0.5);
        small.push(px);
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "foliage", "card", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], small, 1.0)
        .with_large_textures(own_large)
}

/// Micro-map words of a registered mesh's rest pose, in triangle order.
fn words(reg: &AssetRegistry, id: &str) -> Vec<u32> {
    reg.mesh(id).unwrap().rest_bvh.tris.iter().map(|t| t.uv2[2].to_bits()).collect()
}

fn count_states(words: &[u32]) -> (usize, usize) {
    let mut opaque = 0;
    let mut transparent = 0;
    for w in words {
        for k in 0..16 {
            match (w >> (2 * k)) & 3 {
                OMM_OPAQUE => opaque += 1,
                OMM_TRANSPARENT => transparent += 1,
                _ => {}
            }
        }
    }
    (opaque, transparent)
}

#[test]
fn a_shared_256_layer_gets_the_words_of_an_own_layer() {
    let px = half_atlas(MESH_TEX_SIZE, false);

    let mut own = AssetRegistry::empty();
    own.add_mesh(card("card", 0, None, vec![px.clone()], vec![]), false).unwrap();
    let expected = words(&own, "card");
    let (opaque, transparent) = count_states(&expected);
    assert!(opaque > 50 && transparent > 50, "the atlas must give both states ({opaque}, {transparent})");

    // Named with the shared flag.
    let mut reg = AssetRegistry::empty();
    reg.add_texture_layer(vec![255u8; (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize]).unwrap();
    let layer = reg.add_texture_layer(px.clone()).unwrap();
    reg.add_mesh(card("card", shared_layer(layer), None, vec![], vec![]), false).unwrap();
    assert_eq!(words(&reg, "card"), expected);

    // Named the older way (no own layers: plain words are registry layers).
    reg.add_mesh(card("legacy", layer, None, vec![], vec![]), false).unwrap();
    assert_eq!(words(&reg, "legacy"), expected);

    // A second mesh on the same atlas gets the same words (the layer is classified once).
    reg.add_mesh(card("card2", shared_layer(layer), None, vec![], vec![]), false).unwrap();
    assert_eq!(words(&reg, "card2"), expected);
}

#[test]
fn a_shared_1024_layer_gets_the_words_of_an_own_layer() {
    let px = half_atlas(LARGE_MESH_TEX_SIZE, false);

    let mut own = AssetRegistry::empty();
    own.add_mesh(card("card", MeshTexClass::Large.word(0), None, vec![], vec![px.clone()]), false).unwrap();
    let expected = words(&own, "card");
    let (opaque, transparent) = count_states(&expected);
    assert!(opaque > 50 && transparent > 50, "({opaque}, {transparent})");

    let mut reg = AssetRegistry::empty();
    let layer = reg.add_large_texture_layer(px).unwrap();
    assert_eq!(layer, MeshTexClass::Large.word(0));
    reg.add_mesh(card("card", shared_layer(layer), None, vec![], vec![]), false).unwrap();
    assert_eq!(words(&reg, "card"), expected);
}

#[test]
fn a_mesh_with_an_own_atlas_and_a_shared_one_gets_words_for_both() {
    let shared_px = half_atlas(MESH_TEX_SIZE, false);
    let own_px = half_atlas(MESH_TEX_SIZE, true);

    // Reference: one mesh owning both atlases (shared pixels first, so triangle order matches).
    let mut reference = AssetRegistry::empty();
    reference.add_mesh(card("tree", 0, Some(own_px.clone()), vec![shared_px.clone()], vec![]), false).unwrap();
    let expected = words(&reference, "tree");

    let mut reg = AssetRegistry::empty();
    let layer = reg.add_texture_layer(shared_px).unwrap();
    // Before registration the own atlas is local layer 0, the same number as the shared layer:
    // the unregistered mesh must not classify the shared triangles against its own pixels.
    let tree = card("tree", shared_layer(layer), Some(own_px), vec![], vec![]);
    let mut refreshed = tree.clone();
    refreshed.refresh_micromaps();
    for (t, w) in refreshed.rest_bvh.tris.iter().zip(&expected) {
        let got = t.uv2[2].to_bits();
        assert!(got == 0 || got == *w, "an unregistered mesh classified a shared triangle from the wrong pixels");
    }

    reg.add_mesh(tree, false).unwrap();
    let got = words(&reg, "tree");
    assert_eq!(got, expected);
    assert!(got.iter().all(|w| *w != 0), "every triangle of both cards has known sub-triangles");
}

#[test]
fn refresh_mesh_micromaps_follows_replaced_pixels() {
    let mut reg = AssetRegistry::empty();
    let layer = reg.add_texture_layer(half_atlas(MESH_TEX_SIZE, false)).unwrap();
    reg.add_mesh(card("card", shared_layer(layer), None, vec![], vec![]), false).unwrap();
    let before = words(&reg, "card");

    // The game swaps the atlas for its mirror image.
    let flipped = half_atlas(MESH_TEX_SIZE, true);
    reg.mesh_textures[layer as usize] = Arc::from(flipped.clone());
    assert_eq!(words(&reg, "card"), before, "words are not recomputed behind the game's back");
    assert!(reg.refresh_mesh_micromaps("card"));
    let after = words(&reg, "card");
    assert_ne!(after, before);

    let mut own = AssetRegistry::empty();
    own.add_mesh(card("card", 0, None, vec![flipped], vec![]), false).unwrap();
    assert_eq!(after, words(&own, "card"));
    assert!(!reg.refresh_mesh_micromaps("no_such_mesh"));
}

#[test]
fn shared_layers_that_are_not_colour_get_no_words() {
    // The renderer filters normal and data layers differently, so their alpha is not classified.
    let mut reg = AssetRegistry::empty();
    let layer = reg.add_texture_layer_of_kind(half_atlas(MESH_TEX_SIZE, false), MeshLayerKind::Data).unwrap();
    reg.add_mesh(card("card", shared_layer(layer), None, vec![], vec![]), false).unwrap();
    assert!(words(&reg, "card").iter().all(|w| *w == 0));
}

#[test]
fn many_meshes_on_one_shared_atlas_register_quickly() {
    // 60 meshes on one 1024 atlas, with a mesh owning a cut-out atlas of its own between each two:
    // the shared atlas's alpha pyramids are built once and stay cached while the own atlases pass
    // through. The cache holds the pixels it was built from, so the atlas's `Arc` has two owners
    // (the registry and the cache) exactly while its pyramids are kept.
    let mut reg = AssetRegistry::empty();
    let layer = reg.add_large_texture_layer(half_atlas(LARGE_MESH_TEX_SIZE, false)).unwrap();
    assert_eq!(layer, MeshTexClass::Large.word(0));
    let cached = |reg: &AssetRegistry| Arc::strong_count(&reg.large_mesh_textures[0]) == 2;
    assert!(!cached(&reg), "nothing was classified yet");
    let t0 = std::time::Instant::now();
    reg.add_mesh(card("m0", shared_layer(layer), None, vec![], vec![]), false).unwrap();
    let first = t0.elapsed();
    assert!(cached(&reg));
    let t1 = std::time::Instant::now();
    for i in 1..60 {
        let own = half_atlas(MESH_TEX_SIZE, i % 2 == 0);
        reg.add_mesh(card(&format!("own{i}"), 0, None, vec![own], vec![]), false).unwrap();
        assert!(cached(&reg), "the shared atlas was dropped for an own atlas after {i} meshes");
        reg.add_mesh(card(&format!("m{i}"), shared_layer(layer), None, vec![], vec![]), false).unwrap();
        assert!(cached(&reg));
    }
    // Wall-clock time is printed only: it is not reliable on a loaded machine.
    println!("issue 148: first mesh {first:.2?}, each later pair {:.2?}", t1.elapsed() / 59);
    assert_eq!(words(&reg, "m59"), words(&reg, "m0"));
}
