//! R11b: registry-wide GPU mesh material table, per-triangle material bits, manifest per-material
//! keys, overflow handling, and re-import key preservation.

use std::fs;

use manifold_assets::math::pack_tri_material;
use manifold_assets::{
    AssetRegistry, CoordSpace, GpuMeshMaterial, GrainMode, LARGE_MESH_TEX_BYTES, MESH_MAT_ALPHA_CUTOFF_SHIFT,
    MESH_MAT_AUTHORED, MESH_MAT_DOUBLE_SIDED, MESH_MAT_GRAIN_OFF, MESH_MAT_NORMAL_GREEN_DOWN,
    MESH_MAT_SUBSURFACE_SHIFT, MESH_MAT_THIN, MESH_MAT_TRANSMISSION_SHIFT, MESH_MAT_TRANSMISSIVE, MESH_MATERIAL_COUNT,
    MESH_TEX_BYTES, MESH_TEX_LARGE_BIT, MeshAsset, MeshImportOptions, MeshMaterial, MeshMaterialKeys, MeshNode,
    MeshNormalConvention, NO_MESH_TEX, PartBuilder, SubsurfaceClass, TRI_FLAG_TRANSMISSIVE, TRI_MATERIAL_MASK,
    TRI_MATERIAL_SHIFT, builtin_mesh_catalog, catalog_io, import_mesh_file_with_options,
};
use serde_json::{Value, json};

fn glb(json: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(json).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::new();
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

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn two_named_materials_glb() -> Vec<u8> {
    let pos = floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let nrm = floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let mut bin = Vec::new();
    bin.extend_from_slice(&pos);
    bin.extend_from_slice(&nrm);
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "root", "mesh": 0 }],
        "meshes": [{
            "name": "two_mats",
            "primitives": [
                { "attributes": { "POSITION": 0, "NORMAL": 1 }, "material": 0 },
                { "attributes": { "POSITION": 0, "NORMAL": 1 }, "material": 1 }
            ]
        }],
        "materials": [
            { "name": "Body", "pbrMetallicRoughness": { "roughnessFactor": 0.6, "metallicFactor": 0.1 } },
            { "name": "Glass", "pbrMetallicRoughness": { "roughnessFactor": 0.05, "metallicFactor": 0.0 } }
        ],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 36 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" }
        ]
    });
    glb(&doc, &bin)
}

#[test]
fn materials_that_need_an_entry_get_one_and_triangles_name_it() {
    let mut reg = AssetRegistry::empty();
    let mut pb1 = PartBuilder::new(0);
    pb1.set_metallic(0.4);
    pb1.add_box([-0.5, -0.5, 0.0], [0.0, 0.5, 1.0], [0.8, 0.8, 0.8, 1.0], 0.5, 0.0);
    let mut part1 = pb1.finish();
    part1.surface.material = 1; // normal-mapped -> gets id 1

    let mut pb2 = PartBuilder::new(0);
    pb2.set_metallic(0.2);
    pb2.add_box([0.0, -0.5, 0.0], [0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0], 0.7, 0.0);
    let mut part2 = pb2.finish();
    part2.surface.material = 2; // plain -> id 0

    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let normal_layer = vec![128u8; MESH_TEX_BYTES];
    let mats = vec![
        MeshMaterial {
            name: "mapped".into(),
            normal_layer: 0,
            roughness: 0.5,
            metallic: 0.4,
            ..MeshMaterial::default()
        },
        MeshMaterial { name: "plain".into(), roughness: 0.7, metallic: 0.2, ..MeshMaterial::default() },
    ];
    let mesh = MeshAsset::finish_full_with_options(
        "two_part",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part1, part2],
        vec![],
        vec![normal_layer],
        MeshImportOptions::target_height(1.0),
    )
    .with_materials(mats);

    reg.add_mesh(mesh, false).unwrap();
    assert_eq!(reg.mesh_materials.len(), 2);
    assert_eq!(reg.mesh_materials_revision(), 1);
    let stored = reg.mesh("two_part").unwrap();
    assert_eq!(stored.material_ids, vec![1, 0]);

    let posed = stored.posed_triangles(0, 0.0);
    assert_eq!(posed.len(), stored.rest_bvh.tris.len());
    let p1_tris = stored.parts[0].tris.len();
    for (i, t) in posed.iter().enumerate() {
        let id = (t.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
        let low16 = t.material & 0xFFFF;
        if i < p1_tris {
            assert_eq!(id, 1);
            assert_eq!(low16, pack_tri_material(0.4, 0.0));
        } else {
            assert_eq!(id, 0);
            assert_eq!(low16, pack_tri_material(0.2, 0.0));
        }
    }
    // Rest BVH triangles (reordered by SAH) carry the same set of material words.
    let mut rest_mats: Vec<u32> = stored.rest_bvh.tris.iter().map(|t| t.material).collect();
    let mut posed_mats: Vec<u32> = posed.iter().map(|t| t.material).collect();
    rest_mats.sort_unstable();
    posed_mats.sort_unstable();
    assert_eq!(rest_mats, posed_mats);
}

#[test]
fn gpu_record_fields() {
    assert_eq!(std::mem::size_of::<GpuMeshMaterial>(), 64);

    let mut reg = AssetRegistry::empty();
    // Pre-populate 2 small layers and 1 large layer so tex_base = 2, large_tex_base = 1.
    reg.add_texture_layer(vec![1u8; MESH_TEX_BYTES]).unwrap();
    reg.add_texture_layer(vec![2u8; MESH_TEX_BYTES]).unwrap();
    reg.add_large_texture_layer(vec![3u8; LARGE_MESH_TEX_BYTES]).unwrap();

    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.35, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];

    let mat = MeshMaterial {
        name: "everything".into(),
        base_layer: 0,
        normal_layer: MESH_TEX_LARGE_BIT, // large layer 0 -> global large 1
        orm_layer: 1,
        emissive_layer: 2,
        emissive: [4.0, 2.0, 0.5],
        normal_scale: 1.75,
        roughness: 0.35,
        metallic: 0.8,
        occlusion_strength: 0.65,
        alpha_cutoff: 0.5,
        double_sided: true,
        authored: true,
        grain: GrainMode::Off,
        transmission: 0.5,
        subsurface: SubsurfaceClass::Wax,
        normal_convention: MeshNormalConvention::DirectX,
        sampled_emitter: false,
        ..MeshMaterial::default()
    };
    let mesh = MeshAsset::finish_full_with_options(
        "full_rec",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![
            vec![10u8; MESH_TEX_BYTES],
            vec![20u8; MESH_TEX_BYTES],
            vec![30u8; MESH_TEX_BYTES],
        ],
        MeshImportOptions::target_height(1.0).with_texture_size(1024),
    )
    .with_large_textures(vec![vec![40u8; LARGE_MESH_TEX_BYTES]])
    .with_materials(vec![mat]);

    reg.add_mesh(mesh, false).unwrap();
    let gpu = reg.mesh_materials[1];
    assert_eq!(gpu.layers, [2, MESH_TEX_LARGE_BIT | 1, 3, 4]);
    assert_eq!(gpu.emissive, [4.0, 2.0, 0.5, 1.75]);
    assert_eq!(gpu.params, [0.35, 0.8, 0.65, 1.5]);
    let expected_f0 = MESH_MAT_AUTHORED
        | MESH_MAT_THIN
        | MESH_MAT_TRANSMISSIVE
        | MESH_MAT_DOUBLE_SIDED
        | MESH_MAT_GRAIN_OFF
        | MESH_MAT_NORMAL_GREEN_DOWN
        | ((SubsurfaceClass::Wax as u32) << MESH_MAT_SUBSURFACE_SHIFT);
    assert_eq!(gpu.flags[0], expected_f0);
    let expected_f1 = (128u32 << MESH_MAT_TRANSMISSION_SHIFT) | (128u32 << MESH_MAT_ALPHA_CUTOFF_SHIFT);
    assert_eq!(gpu.flags[1], expected_f1);
    assert_eq!(gpu.flags[2], 0);
    assert_eq!(gpu.flags[3], 0);
}

#[test]
fn manifest_keys_apply_by_name() {
    let dir = std::env::temp_dir().join(format!("manifold_r11b_manifest_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("meshes")).unwrap();
    fs::write(dir.join("meshes/two_mats.glb"), two_named_materials_glb()).unwrap();
    fs::write(
        dir.join("assets.toml"),
        r#"
[[meshes]]
id = "two_mats"
path = "meshes/two_mats.glb"

[[meshes.materials]]
name = "*"
grain = "off"

[[meshes.materials]]
name = "Glass"
transmission = 0.5
mystery_key = 42

[[meshes.materials]]
name = "Nope"
authored = true
"#,
    )
    .unwrap();

    let reg = AssetRegistry::load_from_dir(&dir);
    let m = reg.mesh("two_mats").expect("mesh loaded");
    assert_eq!(m.materials.len(), 2);
    assert_eq!(m.materials[0].name, "Body");
    assert_eq!(m.materials[0].grain, GrainMode::Off);
    assert_eq!(m.materials[0].transmission, 0.0);

    assert_eq!(m.materials[1].name, "Glass");
    assert_eq!(m.materials[1].grain, GrainMode::Off);
    assert_eq!(m.materials[1].transmission, 0.5);

    let body_id = m.material_ids[0];
    let glass_id = m.material_ids[1];
    assert_ne!(body_id, 0);
    assert_ne!(glass_id, 0);
    let g_body = reg.mesh_materials[body_id as usize];
    assert_ne!(g_body.flags[0] & MESH_MAT_GRAIN_OFF, 0);
    assert_eq!(g_body.flags[0] & MESH_MAT_TRANSMISSIVE, 0);

    let g_glass = reg.mesh_materials[glass_id as usize];
    assert_ne!(g_glass.flags[0] & MESH_MAT_GRAIN_OFF, 0);
    assert_ne!(g_glass.flags[0] & MESH_MAT_THIN, 0);
    assert_ne!(g_glass.flags[0] & MESH_MAT_TRANSMISSIVE, 0);
    assert_eq!((g_glass.flags[1] >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFF, 128);

    // Part 1 (Glass) triangles carry bit 28 (TRI_FLAG_TRANSMISSIVE) and glass_id in bits 16-25.
    let posed = m.posed_triangles(0, 0.0);
    assert_eq!(posed[0].material & TRI_FLAG_TRANSMISSIVE, 0);
    assert_eq!((posed[0].material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK, u32::from(body_id));
    assert_ne!(posed[1].material & TRI_FLAG_TRANSMISSIVE, 0);
    assert_eq!((posed[1].material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK, u32::from(glass_id));

    assert!(
        reg.warnings.iter().any(|w| w.contains("Nope")),
        "expected missing-material warning, got {:?}",
        reg.warnings
    );
    assert!(
        reg.warnings.iter().any(|w| w.contains("mystery_key")),
        "expected unknown-key warning, got {:?}",
        reg.warnings
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_table_overflows_to_none_with_a_warning() {
    let mut reg = AssetRegistry::empty();
    // Identical materials share one entry (issue #153), so each mesh gets its own emission.
    let make_emissive = |id: &str, mat_name: &str, glow: f32| {
        let mut pb = PartBuilder::new(0);
        pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 0.4], [1.0; 4], 0.5, 1.0);
        let mut part = pb.finish();
        part.surface.material = 1;
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
        MeshAsset::finish_full_with_options(
            id,
            "test",
            "test",
            CoordSpace::ManifoldZUp,
            nodes,
            vec![part],
            vec![],
            vec![],
            MeshImportOptions::target_height(1.0),
        )
        .with_materials(vec![MeshMaterial {
            name: mat_name.into(),
            emissive: [glow, 0.5, 0.2],
            metallic: 1.0,
            ..MeshMaterial::default()
        }])
    };

    for i in 0..(MESH_MATERIAL_COUNT - 1) {
        reg.add_mesh(make_emissive(&format!("em_{i}"), "glow", 1.0 + i as f32), false).unwrap();
    }
    assert_eq!(reg.mesh_materials.len(), MESH_MATERIAL_COUNT);
    let rev_before = reg.mesh_materials_revision();
    let warns_before = reg.warnings.len();

    reg.add_mesh(make_emissive("overflow_mesh", "overflow_mat", 0.5), false).unwrap();
    assert_eq!(reg.mesh_materials.len(), MESH_MATERIAL_COUNT);
    assert_eq!(reg.mesh_materials_revision(), rev_before, "failed entry must not bump revision");
    assert_eq!(reg.mesh("overflow_mesh").unwrap().material_ids, vec![0]);
    assert_eq!(reg.warnings.len(), warns_before + 1);
    let w = reg.warnings.last().unwrap();
    assert!(w.contains("overflow_mesh") && w.contains("overflow_mat"), "unexpected warning: {w}");
}

#[test]
fn reimport_keeps_material_keys() {
    let dir = std::env::temp_dir().join(format!("manifold_r11b_reimport_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let src = dir.join("source.glb");
    fs::write(&src, two_named_materials_glb()).unwrap();
    let assets_dir = dir.join("assets");
    fs::create_dir_all(&assets_dir).unwrap();

    import_mesh_file_with_options(&src, &assets_dir, "reimp", &MeshImportOptions::target_height(1.0), false).unwrap();

    let mut manifest = catalog_io::read_manifest(&assets_dir).unwrap().unwrap();
    let entry = manifest.meshes.iter_mut().find(|e| e.id == "reimp").unwrap();
    entry.materials.push(MeshMaterialKeys {
        name: "Glass".into(),
        authored: Some(true),
        grain: Some(GrainMode::Off),
        transmission: Some(0.75),
        subsurface: None,
        normal_convention: Some(MeshNormalConvention::DirectX),
        sampled_emitter: None,
        emits_light: None,
        ..Default::default()
    });
    catalog_io::write_manifest(&assets_dir, manifest).unwrap();

    // Re-import with force = true -> material keys survive.
    import_mesh_file_with_options(&src, &assets_dir, "reimp", &MeshImportOptions::target_height(1.0), true).unwrap();
    let after = catalog_io::read_manifest(&assets_dir).unwrap().unwrap();
    let kept = &after.meshes.iter().find(|e| e.id == "reimp").unwrap().materials;
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].name, "Glass");
    assert_eq!(kept[0].authored, Some(true));
    assert_eq!(kept[0].grain, Some(GrainMode::Off));
    assert_eq!(kept[0].transmission, Some(0.75));
    assert_eq!(kept[0].normal_convention, Some(MeshNormalConvention::DirectX));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn map_less_content_gets_no_entries() {
    let reg = AssetRegistry::builtin_starter();
    assert_eq!(reg.mesh_materials.len(), 1);
    for m in builtin_mesh_catalog() {
        for (part, tri) in m.parts.iter().flat_map(|p| p.tris.iter().map(move |t| (p, t))) {
            let _ = part;
            let expected = pack_tri_material(tri.metallic, tri.alpha_cutoff);
            assert_eq!(expected & !0xFFFF, 0);
        }
        for (rt, st) in m.rest_bvh.tris.iter().zip(m.rest_bvh.order.iter().map(|&idx| {
            let mut rem = idx as usize;
            for p in &m.parts {
                if rem < p.tris.len() {
                    return p.tris[rem];
                }
                rem -= p.tris.len();
            }
            unreachable!()
        })) {
            assert_eq!(
                rt.material,
                pack_tri_material(st.metallic, st.alpha_cutoff),
                "built-in '{}' triangle material word changed",
                m.id
            );
        }
    }

    // Export five non-emissive built-in meshes into a scratch dir and load via load_from_dir.
    let dir = std::env::temp_dir().join(format!("manifold_r11b_mapless_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("meshes")).unwrap();
    let non_emissive: Vec<_> = builtin_mesh_catalog()
        .into_iter()
        .filter(|m| m.parts.iter().all(|p| p.tris.iter().all(|t| (t.rough_emit >> 16) == 0)))
        .take(5)
        .collect();
    assert_eq!(non_emissive.len(), 5);
    for m in &non_emissive {
        fs::write(dir.join(format!("meshes/{}.glb", m.id)), m.export_glb_bytes()).unwrap();
    }
    let loaded = AssetRegistry::load_from_dir(&dir);
    assert_eq!(loaded.mesh_materials.len(), 1, "non-emissive map-less GLBs must not allocate table entries");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn no_mesh_tex_is_preserved_by_absolute_layer() {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mut m = MeshAsset::finish_full_with_options(
        "abs",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    );
    m.tex_base = 5;
    m.large_tex_base = 3;
    assert_eq!(m.absolute_layer(NO_MESH_TEX), NO_MESH_TEX);
    assert_eq!(m.absolute_layer(2), 7);
    assert_eq!(m.absolute_layer(MESH_TEX_LARGE_BIT | 1), MESH_TEX_LARGE_BIT | 4);
}
