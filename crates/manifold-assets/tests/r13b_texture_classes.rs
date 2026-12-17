//! 2048x2048 mesh texture class, class-word helpers, role/cut-out importer selection, texture
//! budget & capacity demotion, round-trip export, and backwards-compatible word packing (R13b).

use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, DEFAULT_TEXTURE_BUDGET, HUGE_MESH_TEX_BYTES, HUGE_MESH_TEX_SIZE,
    HUGE_MESH_TEXTURE_LAYERS, LARGE_MESH_TEX_BYTES, LARGE_MESH_TEX_SIZE, MAX_CLASS_ARRAY_BYTES,
    MAX_MESH_TEXTURE_LAYERS, MESH_TEX_BYTES, MESH_TEX_HUGE_BITS, MESH_TEX_INDEX_MASK, MESH_TEX_LARGE_BIT,
    MESH_TEX_SIZE, MeshAsset, MeshImportOptions, MeshLayerKind, MeshMaterial, MeshNode, MeshTexClass, NO_MESH_TEX,
    PartBuilder, TextureSize, builtin_mesh_catalog, export_glb, is_huge_layer, is_large_layer,
    load_gltf_bytes_with_options, mesh_tex_class, mesh_tex_index,
};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;

fn pack_glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(doc).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    out
}

fn solid_png(side: u32, px: [u8; 4]) -> Vec<u8> {
    let mut buf = Vec::with_capacity((side * side * 4) as usize);
    let row: Vec<u8> = (0..side).flat_map(|_| px).collect();
    for _ in 0..side {
        buf.extend_from_slice(&row);
    }
    AtlasImage { width: side, height: side, rgba: buf }.encode_png().unwrap()
}

/// One triangle with four embedded PNG maps (base, normal, ORM, emissive) and optional `MASK`.
fn four_map_glb(base: &[u8], norm: &[u8], orm: &[u8], emis: &[u8], cut_out: bool) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<Value> = Vec::new();
    let push = |bin: &mut Vec<u8>, views: &mut Vec<Value>, data: &[u8]| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        let idx = views.len();
        views.push(json!({ "buffer": 0, "byteOffset": off, "byteLength": data.len() }));
        idx
    };
    let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let pos_v = push(&mut bin, &mut views, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    let nrm_v = push(&mut bin, &mut views, &floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    let uv_v = push(&mut bin, &mut views, &floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    let base_v = push(&mut bin, &mut views, base);
    let norm_v = push(&mut bin, &mut views, norm);
    let orm_v = push(&mut bin, &mut views, orm);
    let emis_v = push(&mut bin, &mut views, emis);

    let mut mat = json!({
        "name": "four_maps",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": 0 },
            "metallicRoughnessTexture": { "index": 2 },
            "roughnessFactor": 0.7,
            "metallicFactor": 0.4
        },
        "normalTexture": { "index": 1 },
        "occlusionTexture": { "index": 2 },
        "emissiveTexture": { "index": 3 },
        "emissiveFactor": [0.5, 0.5, 0.5]
    });
    if cut_out {
        mat["alphaMode"] = json!("MASK");
        mat["alphaCutoff"] = json!(0.5);
    }

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "root", "mesh": 0 }],
        "meshes": [{
            "name": "tri",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                "material": 0
            }]
        }],
        "materials": [mat],
        "textures": [
            { "source": 0 },
            { "source": 1 },
            { "source": 2 },
            { "source": 3 }
        ],
        "images": [
            { "bufferView": base_v, "mimeType": "image/png" },
            { "bufferView": norm_v, "mimeType": "image/png" },
            { "bufferView": orm_v, "mimeType": "image/png" },
            { "bufferView": emis_v, "mimeType": "image/png" }
        ],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": views,
        "accessors": [
            { "bufferView": pos_v, "componentType": 5126, "count": 3, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": nrm_v, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": uv_v, "componentType": 5126, "count": 3, "type": "VEC2" }
        ]
    });
    pack_glb(&doc, &bin)
}

fn quad_with_huge_four(id: &str, mat_name: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MeshTexClass::Huge.word(0));
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mat = MeshMaterial {
        name: mat_name.into(),
        base_layer: MeshTexClass::Huge.word(0),
        normal_layer: MeshTexClass::Huge.word(1),
        orm_layer: MeshTexClass::Huge.word(2),
        emissive_layer: MeshTexClass::Huge.word(3),
        emissive: [1.0, 0.5, 0.2],
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::S2048),
    )
    .with_huge_textures(vec![
        vec![200u8; HUGE_MESH_TEX_BYTES],
        vec![128u8; HUGE_MESH_TEX_BYTES],
        vec![180u8; HUGE_MESH_TEX_BYTES],
        vec![90u8; HUGE_MESH_TEX_BYTES],
    ])
    .with_materials(vec![mat])
}

#[test]
fn class_words_round_trip() {
    for (class, bits, side) in [
        (MeshTexClass::Standard, 0u32, MESH_TEX_SIZE),
        (MeshTexClass::Large, MESH_TEX_LARGE_BIT, LARGE_MESH_TEX_SIZE),
        (MeshTexClass::Huge, MESH_TEX_HUGE_BITS, HUGE_MESH_TEX_SIZE),
    ] {
        assert_eq!(class.bits(), bits);
        assert_eq!(class.side(), side);
        for idx in [0u32, 1, 42, 1023, MESH_TEX_INDEX_MASK - 1] {
            let w = class.word(idx);
            assert_eq!(mesh_tex_class(w), Some(class));
            assert_eq!(mesh_tex_index(w), idx);
            assert_ne!(w, NO_MESH_TEX);
            assert_eq!(is_large_layer(w), class == MeshTexClass::Large);
            assert_eq!(is_huge_layer(w), class == MeshTexClass::Huge);
        }
        // Index >= MESH_TEX_INDEX_MASK clamps to MESH_TEX_INDEX_MASK - 1 so class 11 never hits NO_MESH_TEX.
        let clamped = class.word(u32::MAX);
        assert_eq!(mesh_tex_class(clamped), Some(class));
        assert_eq!(mesh_tex_index(clamped), MESH_TEX_INDEX_MASK - 1);
        assert_ne!(clamped, NO_MESH_TEX);
    }

    assert_eq!(mesh_tex_class(NO_MESH_TEX), None);
    assert!(!is_large_layer(NO_MESH_TEX));
    assert!(!is_huge_layer(NO_MESH_TEX));

    // Reserved 01 pattern -> None.
    assert_eq!(mesh_tex_class(0x4000_0000), None);
    assert_eq!(mesh_tex_class(0x4000_0005), None);
    assert!(!is_large_layer(0x4000_0000));
    assert!(!is_huge_layer(0x4000_0000));

    // Class 11 is NOT large.
    assert!(!is_large_layer(MeshTexClass::Huge.word(0)));
    assert!(is_huge_layer(MeshTexClass::Huge.word(0)));
}

#[test]
fn importer_picks_classes_by_size_role_and_cut_out() {
    let png_3000 = solid_png(3000, [180, 120, 60, 255]);
    let png_1500 = solid_png(1500, [128, 128, 255, 255]);
    let png_600 = solid_png(600, [255, 160, 80, 255]);
    let png_200 = solid_png(200, [220, 100, 40, 255]);

    let glb_opaque = four_map_glb(&png_3000, &png_1500, &png_600, &png_200, false);
    let side_of = |w: u32| mesh_tex_class(w).unwrap().side();

    // S2048: 3000 base -> 2048, 1500 normal -> 2048, 600 ORM -> 1024, 200 emissive -> 256.
    let m2048 = load_gltf_bytes_with_options(
        "m2048",
        &glb_opaque,
        &MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::S2048),
    )
    .unwrap();
    let mat = &m2048.materials[0];
    assert_eq!(
        (side_of(mat.base_layer), side_of(mat.normal_layer), side_of(mat.orm_layer), side_of(mat.emissive_layer)),
        (2048, 2048, 1024, 256)
    );
    assert_eq!((m2048.textures.len(), m2048.large_textures.len(), m2048.huge_textures.len()), (1, 1, 2));

    // Auto on the same 3000/1500/600/200 glTF: 2048, 2048, 1024, 256.
    let mauto = load_gltf_bytes_with_options(
        "mauto",
        &glb_opaque,
        &MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::Auto),
    )
    .unwrap();
    let mat = &mauto.materials[0];
    assert_eq!(
        (side_of(mat.base_layer), side_of(mat.normal_layer), side_of(mat.orm_layer), side_of(mat.emissive_layer)),
        (2048, 2048, 1024, 256)
    );

    // Auto vs S2048 when ORM and emissive are ALSO 1500px: S2048 puts them at 2048, Auto caps them at 1024.
    let glb_all_big = four_map_glb(&png_1500, &png_1500, &png_1500, &png_1500, false);
    let m_s2048_big = load_gltf_bytes_with_options(
        "s2048_big",
        &glb_all_big,
        &MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::S2048),
    )
    .unwrap();
    let mat = &m_s2048_big.materials[0];
    assert_eq!(
        (side_of(mat.base_layer), side_of(mat.normal_layer), side_of(mat.orm_layer), side_of(mat.emissive_layer)),
        (2048, 2048, 2048, 2048)
    );
    let m_auto_big = load_gltf_bytes_with_options(
        "auto_big",
        &glb_all_big,
        &MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::Auto),
    )
    .unwrap();
    let mat = &m_auto_big.materials[0];
    assert_eq!(
        (side_of(mat.base_layer), side_of(mat.normal_layer), side_of(mat.orm_layer), side_of(mat.emissive_layer)),
        (2048, 2048, 1024, 1024)
    );

    // S1024: all > 256 at 1024, 200 at 256.
    let m1024 = load_gltf_bytes_with_options(
        "m1024",
        &glb_opaque,
        &MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::S1024),
    )
    .unwrap();
    let mat = &m1024.materials[0];
    assert_eq!(
        (side_of(mat.base_layer), side_of(mat.normal_layer), side_of(mat.orm_layer), side_of(mat.emissive_layer)),
        (1024, 1024, 1024, 256)
    );
    assert!(m1024.huge_textures.is_empty());

    // Cut-out (`alphaMode MASK`) base image stays <= 1024 in every mode (1024 in S2048/Auto/S1024, 256 in S256).
    let glb_mask = four_map_glb(&png_3000, &png_1500, &png_600, &png_200, true);
    for (sz, want_base) in [
        (TextureSize::S2048, 1024),
        (TextureSize::Auto, 1024),
        (TextureSize::S1024, 1024),
        (TextureSize::S256, 256),
    ] {
        let m = load_gltf_bytes_with_options(
            "mask",
            &glb_mask,
            &MeshImportOptions::target_height(1.0).with_texture_size(sz),
        )
        .unwrap();
        assert_eq!(side_of(m.materials[0].base_layer), want_base, "mode {sz:?}");
        assert_eq!(side_of(m.parts[0].tris[0].tex_layer), want_base, "tri base mode {sz:?}");
    }
}

#[test]
fn the_budget_demotes_with_a_warning_naming_the_map() {
    // Sub-case A: room for 3 huge + 1 large (< 4 huge) -> 3 stay 2048, 4th (emissive) becomes 1024.
    let mut reg = AssetRegistry::empty();
    assert_eq!(reg.texture_budget(), DEFAULT_TEXTURE_BUDGET);
    let budget_3h_1l = 3 * MeshTexClass::Huge.bytes_with_mips() + MeshTexClass::Large.bytes_with_mips();
    assert!(budget_3h_1l < 4 * MeshTexClass::Huge.bytes_with_mips());
    reg.set_texture_budget(budget_3h_1l);
    reg.add_mesh(quad_with_huge_four("brass_prop", "hero_brass"), false).unwrap();

    assert_eq!(reg.huge_mesh_textures.len(), 3);
    assert_eq!(reg.large_mesh_textures.len(), 1);
    assert!(reg.mesh_textures.is_empty());
    assert_eq!(reg.texture_bytes(), budget_3h_1l);
    assert_eq!(reg.huge_mesh_texture_kinds, vec![MeshLayerKind::Colour, MeshLayerKind::Normal, MeshLayerKind::Data]);
    assert_eq!(reg.large_mesh_texture_kinds, vec![MeshLayerKind::Colour]);

    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
    let w = &reg.warnings[0];
    assert!(
        w.contains("brass_prop")
            && w.contains("hero_brass")
            && w.contains("2048x2048")
            && w.contains("1024x1024")
            && w.contains("budget"),
        "unexpected warning: {w}"
    );
    let stored = reg.mesh("brass_prop").unwrap();
    assert_eq!(stored.materials[0].emissive_layer, MeshTexClass::Large.word(0));
    assert_eq!(stored.materials[0].base_layer, MeshTexClass::Huge.word(0));
    assert_eq!(reg.mesh_materials[stored.material_ids[0] as usize].layers[3], MeshTexClass::Large.word(0));

    // Sub-case B: exact 3 * Huge budget -> 3 stay 2048, 4th demotes 2048 -> 1024 -> 256 so huge+large stay <= budget.
    let mut reg_strict = AssetRegistry::empty();
    reg_strict.set_texture_budget(3 * MeshTexClass::Huge.bytes_with_mips());
    reg_strict.add_mesh(quad_with_huge_four("strict_prop", "strict_mat"), false).unwrap();
    assert_eq!(reg_strict.huge_mesh_textures.len(), 3);
    assert!(reg_strict.large_mesh_textures.is_empty());
    assert_eq!(reg_strict.mesh_textures.len(), 1);
    assert!(
        reg_strict
            .warnings
            .iter()
            .any(|w| w.contains("strict_mat") && w.contains("2048x2048") && w.contains("1024x1024")),
        "{:?}",
        reg_strict.warnings
    );
    assert!(
        reg_strict
            .warnings
            .iter()
            .any(|w| w.contains("strict_mat") && w.contains("1024x1024") && w.contains("256x256")),
        "{:?}",
        reg_strict.warnings
    );

    // Sub-case C: demoting an ORM (Data) layer preserves MeshLayerKind::Data in the target class.
    let mut reg_orm = AssetRegistry::empty();
    reg_orm.set_texture_budget(2 * MeshTexClass::Huge.bytes_with_mips() + 2 * MeshTexClass::Large.bytes_with_mips());
    reg_orm.add_mesh(quad_with_huge_four("orm_prop", "orm_mat"), false).unwrap();
    assert_eq!(reg_orm.huge_mesh_textures.len(), 2);
    assert_eq!(reg_orm.large_mesh_textures.len(), 2);
    assert_eq!(reg_orm.large_mesh_texture_kinds, vec![MeshLayerKind::Data, MeshLayerKind::Colour]);
}

#[test]
fn capacities_cap_each_class() {
    let mut reg = AssetRegistry::empty();
    assert_eq!(reg.huge_texture_capacity(), HUGE_MESH_TEXTURE_LAYERS);

    // Capacities clamp to MAX_CLASS_ARRAY_BYTES / class.bytes_with_mips().
    reg.set_huge_texture_capacity(usize::MAX);
    assert_eq!(reg.huge_texture_capacity(), (MAX_CLASS_ARRAY_BYTES / MeshTexClass::Huge.bytes_with_mips()) as usize);
    reg.set_large_texture_capacity(usize::MAX);
    assert_eq!(reg.large_texture_capacity(), (MAX_CLASS_ARRAY_BYTES / MeshTexClass::Large.bytes_with_mips()) as usize);

    // huge cap = 1: second 2048 layer goes to 1024.
    reg.set_huge_texture_capacity(1);
    reg.set_large_texture_capacity(4);
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MeshTexClass::Huge.word(0));
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    pb.set_texture(MeshTexClass::Huge.word(1));
    pb.add_quad(
        [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 1.0], [2.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mesh1 = MeshAsset::finish_full_with_options(
        "two_huge",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes.clone(),
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
    .with_huge_textures(vec![vec![10u8; HUGE_MESH_TEX_BYTES], vec![20u8; HUGE_MESH_TEX_BYTES]]);
    reg.add_mesh(mesh1, false).unwrap();
    assert_eq!((reg.huge_mesh_textures.len(), reg.large_mesh_textures.len(), reg.mesh_textures.len()), (1, 1, 0));

    // large cap = 0: another huge layer cascades 2048 -> 1024 -> 256.
    reg.set_large_texture_capacity(0);
    let mut pb2 = PartBuilder::new(0);
    pb2.set_texture(MeshTexClass::Huge.word(0));
    pb2.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let mesh2 = MeshAsset::finish_full_with_options(
        "cascade_256",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes.clone(),
        vec![pb2.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
    .with_huge_textures(vec![vec![30u8; HUGE_MESH_TEX_BYTES]]);
    reg.add_mesh(mesh2, false).unwrap();
    assert_eq!((reg.huge_mesh_textures.len(), reg.large_mesh_textures.len(), reg.mesh_textures.len()), (1, 1, 1));
    assert_eq!(
        mesh_tex_class(reg.mesh("cascade_256").unwrap().rest_bvh.tris[0].tex_layer),
        Some(MeshTexClass::Standard)
    );

    // Standard 256 layers still error at MAX_MESH_TEXTURE_LAYERS.
    reg.mesh_textures.resize(MAX_MESH_TEXTURE_LAYERS, Arc::from(Vec::new()));
    let mut pb3 = PartBuilder::new(0);
    pb3.set_texture(0);
    pb3.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let overflow = MeshAsset::finish_full_with_options(
        "overflow_256",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb3.finish()],
        vec![],
        vec![vec![0u8; MESH_TEX_BYTES]],
        MeshImportOptions::target_height(1.0),
    );
    assert!(reg.add_mesh(overflow, false).is_err());
}

#[test]
fn cut_out_layers_never_stay_huge() {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MeshTexClass::Huge.word(0));
    pb.set_alpha_cutoff(0.5);
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mesh = MeshAsset::finish_full_with_options(
        "leaf_card",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
    .with_huge_textures(vec![vec![255u8; HUGE_MESH_TEX_BYTES]]);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    assert!(reg.huge_mesh_textures.is_empty(), "cut-out huge layer must be demoted");
    assert_eq!(reg.large_mesh_textures.len(), 1);
    assert!(
        reg.warnings.iter().any(|w| w.contains("leaf_card") && w.contains("cut-out")),
        "expected cut-out warning, got {:?}",
        reg.warnings
    );
    for tri in &reg.mesh("leaf_card").unwrap().rest_bvh.tris {
        assert_eq!(mesh_tex_class(tri.tex_layer), Some(MeshTexClass::Large));
    }
}

#[test]
fn huge_layers_round_trip_through_export() {
    let png_2048 = solid_png(HUGE_MESH_TEX_SIZE, [190, 130, 70, 255]);
    let png_1024 = solid_png(LARGE_MESH_TEX_SIZE, [128, 128, 255, 255]);
    let png_256 = solid_png(MESH_TEX_SIZE, [255, 180, 40, 255]);
    let png_256_em = solid_png(MESH_TEX_SIZE, [100, 150, 200, 255]);
    let glb = four_map_glb(&png_2048, &png_1024, &png_256, &png_256_em, false);

    let opts = MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::S2048);
    let first = load_gltf_bytes_with_options("rt_huge", &glb, &opts).unwrap();
    assert_eq!((first.textures.len(), first.large_textures.len(), first.huge_textures.len()), (2, 1, 1));
    assert_eq!(mesh_tex_class(first.materials[0].base_layer), Some(MeshTexClass::Huge));
    assert_eq!(mesh_tex_class(first.materials[0].normal_layer), Some(MeshTexClass::Large));
    assert_eq!(mesh_tex_class(first.materials[0].orm_layer), Some(MeshTexClass::Standard));

    let exported = export_glb(&first);
    let second = load_gltf_bytes_with_options("rt_huge", &exported, &opts).unwrap();
    assert_eq!(second.textures, first.textures);
    assert_eq!(second.large_textures, first.large_textures);
    assert_eq!(second.huge_textures, first.huge_textures);
    assert_eq!(second.materials[0].base_layer, first.materials[0].base_layer);
    assert_eq!(second.materials[0].normal_layer, first.materials[0].normal_layer);
    assert_eq!(second.materials[0].orm_layer, first.materials[0].orm_layer);
    assert_eq!(second.materials[0].emissive_layer, first.materials[0].emissive_layer);
    assert_eq!(second.posed_triangles(0, 0.0), first.posed_triangles(0, 0.0));
}

#[test]
fn todays_words_pack_identically() {
    let old_pack = |w: u32, tex_base: u32, large_tex_base: u32| -> u32 {
        if w == NO_MESH_TEX {
            NO_MESH_TEX
        } else if w & MESH_TEX_LARGE_BIT != 0 {
            let local = w & !MESH_TEX_LARGE_BIT;
            local.saturating_add(large_tex_base).min(!MESH_TEX_LARGE_BIT - 1) | MESH_TEX_LARGE_BIT
        } else {
            w.saturating_add(tex_base)
        }
    };

    // Every built-in mesh in the 200-model catalog.
    for m in builtin_mesh_catalog() {
        let mut expected = Vec::new();
        for p in &m.parts {
            for t in &p.tris {
                expected.push(old_pack(t.tex_layer, m.tex_base, m.large_tex_base));
            }
        }
        let got: Vec<u32> = m.posed_triangles(0, 0.0).iter().map(|t| t.tex_layer).collect();
        assert_eq!(got, expected, "built-in mesh '{}' tex_layer mismatch", m.id);
    }

    // A mesh with both 256 and 1024 layers registered at non-zero bases.
    let mut reg = AssetRegistry::empty();
    for _ in 0..3 {
        reg.add_texture_layer(vec![0u8; MESH_TEX_BYTES]).unwrap();
    }
    for _ in 0..2 {
        reg.add_large_texture_layer(vec![0u8; LARGE_MESH_TEX_BYTES]).unwrap();
    }
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    pb.set_texture(MESH_TEX_LARGE_BIT);
    pb.add_quad(
        [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 1.0], [2.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let m = MeshAsset::finish_full_with_options(
        "mixed_bases",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![vec![1u8; MESH_TEX_BYTES]],
        MeshImportOptions::target_height(1.0),
    )
    .with_large_textures(vec![vec![2u8; LARGE_MESH_TEX_BYTES]]);
    reg.add_mesh(m, false).unwrap();
    let stored = reg.mesh("mixed_bases").unwrap();
    let expected: Vec<u32> = stored
        .parts
        .iter()
        .flat_map(|p| p.tris.iter())
        .map(|t| old_pack(t.tex_layer, stored.tex_base, stored.large_tex_base))
        .collect();
    let got: Vec<u32> = stored.posed_triangles(0, 0.0).iter().map(|t| t.tex_layer).collect();
    assert_eq!(got, expected);
}

#[test]
#[ignore]
fn bench_add_mesh_four_2048_layers() {
    let template = quad_with_huge_four("bench_2048", "bench_mat");
    let mut admit_ms = Vec::with_capacity(10);
    let mut demote_ms = Vec::with_capacity(10);
    for _ in 0..10 {
        let mut reg = AssetRegistry::empty();
        let m = template.clone();
        let t0 = Instant::now();
        reg.add_mesh(m, false).unwrap();
        admit_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(reg.huge_mesh_textures.len(), 4);

        let mut reg_dem = AssetRegistry::empty();
        reg_dem.set_huge_texture_capacity(0);
        let m2 = template.clone();
        let t1 = Instant::now();
        reg_dem.add_mesh(m2, false).unwrap();
        demote_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(reg_dem.large_mesh_textures.len(), 4);
    }
    admit_ms.sort_by(f64::total_cmp);
    demote_ms.sort_by(f64::total_cmp);
    println!(
        "add_mesh four 2048 layers (64 MiB CPU / 85.3 MiB w/ mips, median of 10): admitted={:.4} ms, demoted-to-1024={:.2} ms",
        admit_ms[5], demote_ms[5]
    );
}
