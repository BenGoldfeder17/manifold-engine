//! Issue #149: a mesh names shared registry layers with `shared_layer(word)` next to layers of its
//! own, in every size class; the flag never reaches the GPU words.

use manifold_assets::mesh_texture::{HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_BYTES};
use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_BYTES, MESH_TEX_LARGE_BIT, MESH_TEX_SHARED_BIT, MeshAsset, MeshImportOptions,
    MeshLayerKind, MeshMaterial, MeshNode, MeshTexClass, NO_MESH_TEX, PartBuilder, is_shared_layer, mesh_tex_class,
    shared_layer, shared_layer_index,
};

const QUAD_A: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
const QUAD_B: [[f32; 3]; 4] = [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]];

/// Two quads: the first on `own_word` (a layer of the mesh), the second on shared `shared_word`.
/// The quads are told apart in the packed triangles by their colour (red / green).
fn mixed_mesh(id: &str, own_word: u32, shared_word: u32, material: Option<MeshMaterial>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(own_word);
    pb.add_quad(QUAD_A, [0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 1.0], 0.5, 0.0);
    pb.set_shared_texture(shared_word);
    pb.add_quad(QUAD_B, [0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 1.0], 0.5, 0.0);
    let mut part = pb.finish();
    part.surface.material = u16::from(material.is_some());
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let small = if mesh_tex_class(own_word) == Some(MeshTexClass::Standard) && own_word != NO_MESH_TEX {
        vec![vec![40u8; MESH_TEX_BYTES]]
    } else {
        vec![]
    };
    let large = if mesh_tex_class(own_word) == Some(MeshTexClass::Large) {
        vec![vec![41u8; LARGE_MESH_TEX_BYTES]]
    } else {
        vec![]
    };
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        small,
        MeshImportOptions::target_height(1.0),
    )
    .with_large_textures(large)
    .with_materials(material.into_iter().collect())
}

/// Packed layer words of the red (own) and the green (shared) triangles of a registered mesh.
fn packed_words(reg: &AssetRegistry, id: &str) -> (Vec<u32>, Vec<u32>) {
    let mesh = reg.mesh(id).unwrap();
    let mut own = Vec::new();
    let mut shared = Vec::new();
    for t in &mesh.rest_bvh.tris {
        let (r, g) = (t.rgba & 0xFF, (t.rgba >> 8) & 0xFF);
        if r > g { own.push(t.tex_layer) } else { shared.push(t.tex_layer) }
    }
    assert_eq!((own.len(), shared.len()), (2, 2));
    (own, shared)
}

#[test]
fn the_flag_helpers_round_trip() {
    for word in [0, 7, MeshTexClass::Large.word(3), MeshTexClass::Huge.word(5)] {
        let s = shared_layer(word);
        assert!(is_shared_layer(s) && !is_shared_layer(word));
        assert_eq!(s & MESH_TEX_SHARED_BIT, MESH_TEX_SHARED_BIT);
        assert_eq!(mesh_tex_class(s), mesh_tex_class(word), "the flag keeps the class");
        assert_eq!(shared_layer_index(s), word & 0x1FFF_FFFF);
        assert_eq!(shared_layer(s), s);
    }
    assert_eq!(shared_layer(NO_MESH_TEX), NO_MESH_TEX);
    assert!(!is_shared_layer(NO_MESH_TEX));
}

#[test]
fn a_mesh_mixes_own_and_shared_256_layers() {
    let mut reg = AssetRegistry::empty();
    reg.add_texture_layer(vec![1u8; MESH_TEX_BYTES]).unwrap();
    let bark = reg.add_texture_layer(vec![2u8; MESH_TEX_BYTES]).unwrap();
    let bark_n = reg.add_texture_layer_of_kind(vec![128u8; MESH_TEX_BYTES], MeshLayerKind::Normal).unwrap();
    assert_eq!((bark, bark_n), (1, 2));

    let mat = MeshMaterial {
        name: "tree".into(),
        base_layer: 0,
        normal_layer: shared_layer(bark_n),
        ..MeshMaterial::default()
    };
    reg.add_mesh(mixed_mesh("tree", 0, bark, Some(mat)), false).unwrap();

    let stored = reg.mesh("tree").unwrap();
    assert_eq!(stored.tex_base, 3, "the mesh's own layer follows the three shared ones");
    assert_eq!(reg.mesh_textures.len(), 4);
    let (own, shared) = packed_words(&reg, "tree");
    assert_eq!(own, vec![3, 3], "own layer 0 gets the mesh's base");
    assert_eq!(shared, vec![bark, bark], "the shared layer keeps its registry index");

    let id = stored.material_ids[0] as usize;
    assert_ne!(id, 0);
    assert_eq!(reg.mesh_materials[id].layers, [3, bark_n, NO_MESH_TEX, NO_MESH_TEX]);
    // The own layer keeps its own kind; the shared normal layer keeps the kind it was added with.
    assert_eq!(reg.mesh_layer_kind(false, 3), MeshLayerKind::Colour);
    assert_eq!(reg.mesh_layer_kind(false, bark_n as usize), MeshLayerKind::Normal);
    // The mesh keeps its local words (flag included) for a later re-registration.
    assert!(stored.parts[0].tris.iter().any(|t| is_shared_layer(t.tex_layer)));
}

#[test]
fn a_mesh_mixes_own_and_shared_1024_layers() {
    let mut reg = AssetRegistry::empty();
    let bark = reg.add_large_texture_layer(vec![2u8; LARGE_MESH_TEX_BYTES]).unwrap();
    let other = reg.add_large_texture_layer(vec![3u8; LARGE_MESH_TEX_BYTES]).unwrap();
    assert_eq!(other, MeshTexClass::Large.word(1));

    reg.add_mesh(mixed_mesh("tree", MESH_TEX_LARGE_BIT, bark, None), false).unwrap();
    assert_eq!(reg.mesh("tree").unwrap().large_tex_base, 2);
    let (own, shared) = packed_words(&reg, "tree");
    assert_eq!(own, vec![MeshTexClass::Large.word(2); 2]);
    assert_eq!(shared, vec![MeshTexClass::Large.word(0); 2]);

    // A second tree owns another leaf atlas and shares the same bark.
    reg.add_mesh(mixed_mesh("tree2", MESH_TEX_LARGE_BIT, bark, None), false).unwrap();
    let (own, shared) = packed_words(&reg, "tree2");
    assert_eq!(own, vec![MeshTexClass::Large.word(3); 2]);
    assert_eq!(shared, vec![MeshTexClass::Large.word(0); 2]);
    assert_eq!(reg.large_mesh_textures.len(), 4);
}

#[test]
fn shared_and_own_layers_of_different_classes_mix_too() {
    let mut reg = AssetRegistry::empty();
    let small = reg.add_texture_layer(vec![5u8; MESH_TEX_BYTES]).unwrap();
    // The mesh owns a 1024 layer and shares a 256 one; without the flag word 0 would also work
    // here (the older rule), and with it the meaning does not depend on what the mesh owns.
    reg.add_mesh(mixed_mesh("a", MESH_TEX_LARGE_BIT, small, None), false).unwrap();
    let (own, shared) = packed_words(&reg, "a");
    assert_eq!(own, vec![MeshTexClass::Large.word(0); 2]);
    assert_eq!(shared, vec![0, 0]);
}

#[test]
fn no_packed_word_carries_the_flag() {
    let mut reg = AssetRegistry::empty();
    let s = reg.add_texture_layer(vec![5u8; MESH_TEX_BYTES]).unwrap();
    let l = reg.add_large_texture_layer(vec![6u8; LARGE_MESH_TEX_BYTES]).unwrap();
    let mat = MeshMaterial {
        name: "m".into(),
        base_layer: shared_layer(s),
        normal_layer: shared_layer(l),
        orm_layer: shared_layer(l),
        emissive_layer: shared_layer(s),
        ..MeshMaterial::default()
    };
    reg.add_mesh(mixed_mesh("a", 0, l, Some(mat)), false).unwrap();
    let mesh = reg.mesh("a").unwrap();
    for t in &mesh.rest_bvh.tris {
        assert_eq!(t.tex_layer & MESH_TEX_SHARED_BIT, 0, "triangle word {:#x}", t.tex_layer);
    }
    for t in mesh.posed_triangles(0, 0.0) {
        assert_eq!(t.tex_layer & MESH_TEX_SHARED_BIT, 0);
    }
    for m in &reg.mesh_materials {
        for w in m.layers {
            assert!(w == NO_MESH_TEX || w & MESH_TEX_SHARED_BIT == 0, "material word {w:#x}");
        }
    }
    let id = mesh.material_ids[0] as usize;
    assert_eq!(reg.mesh_materials[id].layers, [s, l, l, s]);
}

#[test]
fn a_shared_layer_that_does_not_exist_is_an_error() {
    let mut reg = AssetRegistry::empty();
    reg.add_texture_layer(vec![5u8; MESH_TEX_BYTES]).unwrap();
    let err = reg.add_mesh(mixed_mesh("a", 0, 1, None), false).unwrap_err();
    assert!(err.contains("shared texture layer 1") && err.contains("only 1"), "{err}");

    let err = reg.add_mesh(mixed_mesh("a", 0, MeshTexClass::Large.word(0), None), false).unwrap_err();
    assert!(err.contains("shared large texture layer 0"), "{err}");

    let mat = MeshMaterial { name: "bad".into(), orm_layer: shared_layer(9), ..MeshMaterial::default() };
    let err = reg.add_mesh(mixed_mesh("a", 0, 0, Some(mat)), false).unwrap_err();
    assert!(err.contains("material 'bad'") && err.contains("layer 9"), "{err}");
    assert!(reg.mesh("a").is_none());
    assert_eq!(reg.mesh_textures.len(), 1, "a refused mesh adds no layers");
}

#[test]
fn a_shared_huge_layer_on_a_cut_out_triangle_is_refused() {
    let mut reg = AssetRegistry::empty();
    let huge = reg.add_huge_texture_layer(vec![7u8; (HUGE_MESH_TEX_SIZE * HUGE_MESH_TEX_SIZE * 4) as usize]).unwrap();
    assert_eq!(mesh_tex_class(huge), Some(MeshTexClass::Huge));

    let build = |cutoff: f32| {
        let mut pb = PartBuilder::new(0);
        pb.set_texture(0);
        pb.add_quad(QUAD_A, [0.0, -1.0, 0.0], [1.0; 4], 0.5, 0.0);
        pb.set_alpha_cutoff(cutoff);
        pb.set_shared_texture(huge);
        pb.add_quad(QUAD_B, [0.0, -1.0, 0.0], [1.0; 4], 0.5, 0.0);
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
        MeshAsset::finish_full(
            "h",
            "test",
            "test",
            CoordSpace::ManifoldZUp,
            nodes,
            vec![pb.finish()],
            vec![],
            vec![vec![1u8; MESH_TEX_BYTES]],
            1.0,
        )
    };
    let err = reg.add_mesh(build(0.5), false).unwrap_err();
    assert!(err.contains("alpha-cutout"), "{err}");
    reg.add_mesh(build(0.0), false).unwrap();
    assert!(reg.mesh("h").unwrap().rest_bvh.tris.iter().any(|t| t.tex_layer == MeshTexClass::Huge.word(0)));
}

#[test]
fn demoting_an_own_layer_leaves_shared_words_alone() {
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(1);
    let bark = reg.add_large_texture_layer(vec![2u8; LARGE_MESH_TEX_BYTES]).unwrap();
    assert_eq!(bark, MeshTexClass::Large.word(0));

    // The array is full: the mesh's own 1024 layer is stored at 256, the shared word still names
    // large layer 0.
    reg.add_mesh(mixed_mesh("tree", MESH_TEX_LARGE_BIT, bark, None), false).unwrap();
    assert_eq!(reg.large_mesh_textures.len(), 1);
    assert_eq!(reg.mesh_textures.len(), 1);
    let (own, shared) = packed_words(&reg, "tree");
    assert_eq!(own, vec![0, 0]);
    assert_eq!(shared, vec![MeshTexClass::Large.word(0); 2]);
    assert!(reg.warnings.iter().any(|w| w.contains("stored at 256x256")));
}

#[test]
fn texture_kinds_ignore_shared_words() {
    let mat = MeshMaterial {
        name: "m".into(),
        base_layer: 0,
        normal_layer: shared_layer(0),
        orm_layer: shared_layer(0),
        ..MeshMaterial::default()
    };
    let mesh = mixed_mesh("a", 0, 0, Some(mat));
    assert_eq!(mesh.texture_kinds().0, vec![MeshLayerKind::Colour], "own layer 0 is not shared layer 0");
}

#[test]
fn unflagged_words_keep_the_older_meaning() {
    // A mesh without own layers: plain words are registry layers (plus its base, 0).
    let mut reg = AssetRegistry::empty();
    reg.add_texture_layer(vec![1u8; MESH_TEX_BYTES]).unwrap();
    reg.add_texture_layer(vec![2u8; MESH_TEX_BYTES]).unwrap();
    let mut pb = PartBuilder::new(0);
    pb.set_texture(1);
    pb.add_quad(QUAD_A, [0.0, -1.0, 0.0], [1.0; 4], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mesh = MeshAsset::finish_full(
        "p",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        1.0,
    );
    reg.add_mesh(mesh, false).unwrap();
    assert!(reg.mesh("p").unwrap().rest_bvh.tris.iter().all(|t| t.tex_layer == 1));
}

#[test]
fn the_mesh_builder_takes_shared_words_next_to_own_layers() {
    // `MeshBuilder::build` checks plain words against the mesh's own layers; shared words name
    // registry layers, so it leaves them to `add_mesh`.
    let mut reg = AssetRegistry::empty();
    let bark = reg.add_texture_layer(vec![2u8; MESH_TEX_BYTES]).unwrap();
    let bark_n = reg.add_texture_layer_of_kind(vec![128u8; MESH_TEX_BYTES], MeshLayerKind::Normal).unwrap();

    let mut b = MeshAsset::builder("tree").options(MeshImportOptions::target_height(1.0));
    let leaves = b.add_texture(vec![40u8; MESH_TEX_BYTES]).unwrap();
    let material = b.add_material(MeshMaterial {
        name: "tree".into(),
        base_layer: leaves,
        normal_layer: shared_layer(bark_n),
        ..MeshMaterial::default()
    });
    let node = b.add_node(MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
    let mut pb = PartBuilder::new(node);
    pb.set_texture(leaves);
    pb.add_quad(QUAD_A, [0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 1.0], 0.5, 0.0);
    pb.set_shared_texture(bark);
    pb.add_quad(QUAD_B, [0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 1.0], 0.5, 0.0);
    let mut part = pb.finish();
    part.surface.material = material;
    b.add_part(part);
    let mesh = b.build().expect("shared words are not the mesh's own layers");

    reg.add_mesh(mesh, false).unwrap();
    let (own, shared) = packed_words(&reg, "tree");
    assert_eq!(own, vec![2, 2], "own layer 0 follows the two shared ones");
    assert_eq!(shared, vec![bark, bark]);
    let id = reg.mesh("tree").unwrap().material_ids[0] as usize;
    assert_eq!(reg.mesh_materials[id].layers, [2, bark_n, NO_MESH_TEX, NO_MESH_TEX]);

    // A plain word past the mesh's own layers is still refused by the builder.
    let mut b = MeshAsset::builder("bad");
    b.add_texture(vec![40u8; MESH_TEX_BYTES]).unwrap();
    let node = b.add_node(MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
    let mut pb = PartBuilder::new(node);
    pb.set_texture(1);
    pb.add_quad(QUAD_A, [0.0, -1.0, 0.0], [1.0; 4], 0.5, 0.0);
    b.add_part(pb.finish());
    let err = b.build().unwrap_err();
    assert!(err.contains("names 256x256 layer 1"), "{err}");
}
