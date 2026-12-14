//! R12a: ImportReport surfaces, registry warnings on load, kept source files with external URIs,
//! outside-folder URI refusal, and manifest preservation on re-import.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use manifold_assets::{
    AssetRegistry, GrainMode, MeshImportOptions, MeshMaterialKeys, builtin_mesh_catalog, catalog_io,
    import_mesh_file_with_options, import_mesh_file_with_report, load_gltf_bytes_with_report,
};
use serde_json::json;

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_r12a_{}_{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn solid_png(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
    let mut buf = Vec::new();
    let rgba: Vec<u8> = (0..(w * h)).flat_map(|_| px).collect();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&rgba).unwrap();
    }
    buf
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Write a `.gltf` (JSON) + external `geom.bin` + external `textures/base.png` + `textures/norm.png`
/// into `dir`: base on TEXCOORD_0, normal on TEXCOORD_1 (dropped!), and an unread extension in
/// `extensionsUsed`.
fn write_external_gltf(dir: &Path, name: &str, base_uri: &str, norm_uri: &str) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let mut bin = Vec::new();
    bin.extend_from_slice(&floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    bin.extend_from_slice(&floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    bin.extend_from_slice(&floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    fs::write(dir.join("geom.bin"), &bin).unwrap();

    let doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_materials_clearcoat"],
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "root", "mesh": 0 }],
        "meshes": [{
            "name": "tri",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 2 },
                "material": 0
            }]
        }],
        "materials": [{
            "name": "test_mat",
            "pbrMetallicRoughness": { "baseColorTexture": { "index": 0, "texCoord": 0 } },
            "normalTexture": { "index": 1, "texCoord": 1 }
        }],
        "textures": [{ "source": 0 }, { "source": 1 }],
        "images": [
            { "uri": base_uri },
            { "uri": norm_uri }
        ],
        "buffers": [{ "uri": "geom.bin", "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 72, "byteLength": 24 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" }
        ]
    });
    let gltf_path = dir.join(name);
    fs::write(&gltf_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
    gltf_path
}

#[test]
fn registry_warnings_carry_the_report() {
    let dir = scratch("reg_warnings");
    let meshes_dir = dir.join("meshes");
    fs::create_dir_all(meshes_dir.join("tex")).unwrap();
    fs::write(meshes_dir.join("tex/base.png"), solid_png(32, 32, [200, 150, 100, 255])).unwrap();
    fs::write(meshes_dir.join("tex/norm.png"), solid_png(32, 32, [128, 128, 255, 255])).unwrap();
    write_external_gltf(&meshes_dir, "report_mesh.gltf", "tex/base.png", "tex/norm.png");

    let reg = AssetRegistry::load_from_dir(&dir);
    assert!(reg.mesh("report_mesh").is_some());
    assert!(
        reg.warnings.iter().any(|w| w.contains("report_mesh") && w.contains("dropped:") && w.contains("TEXCOORD_1")),
        "missing TEXCOORD_1 warning in {:?}",
        reg.warnings
    );
    assert!(
        reg.warnings
            .iter()
            .any(|w| w.contains("report_mesh") && w.contains("dropped:") && w.contains("KHR_materials_clearcoat")),
        "missing extension warning in {:?}",
        reg.warnings
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stock_content_loads_without_report_warnings() {
    let dir = scratch("stock_clean");
    fs::create_dir_all(dir.join("meshes")).unwrap();
    for m in builtin_mesh_catalog().into_iter().take(5) {
        fs::write(dir.join(format!("meshes/{}.glb", m.id)), m.export_glb_bytes()).unwrap();
    }
    let reg = AssetRegistry::load_from_dir(&dir);
    assert!(
        !reg.warnings.iter().any(|w| w.contains("dropped:") || w.contains("reduced:")),
        "unexpected report warnings on stock exports: {:?}",
        reg.warnings
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn import_keeps_the_source_and_its_external_files() {
    let root = scratch("keep_source");
    let src_dir = root.join("src_model");
    fs::create_dir_all(src_dir.join("tex")).unwrap();
    let base_bytes = solid_png(32, 32, [180, 120, 90, 255]);
    let norm_bytes = solid_png(32, 32, [128, 128, 255, 255]);
    fs::write(src_dir.join("tex/base.png"), &base_bytes).unwrap();
    fs::write(src_dir.join("tex/norm.png"), &norm_bytes).unwrap();
    let gltf_path = write_external_gltf(&src_dir, "hero_prop.gltf", "tex/base.png", "tex/norm.png");
    let orig_gltf = fs::read(&gltf_path).unwrap();
    let orig_bin = fs::read(src_dir.join("geom.bin")).unwrap();

    // keep_source = true
    let assets_keep = root.join("assets_keep");
    fs::create_dir_all(&assets_keep).unwrap();
    let t0 = Instant::now();
    let res = import_mesh_file_with_report(
        &gltf_path,
        &assets_keep,
        "hero",
        &MeshImportOptions::target_height(1.0),
        false,
        true,
    )
    .unwrap();
    let with_source_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(res.source.as_deref(), Some(assets_keep.join("source/hero/hero_prop.gltf").as_path()));
    assert_eq!(fs::read(assets_keep.join("source/hero/hero_prop.gltf")).unwrap(), orig_gltf);
    assert_eq!(fs::read(assets_keep.join("source/hero/geom.bin")).unwrap(), orig_bin);
    assert_eq!(fs::read(assets_keep.join("source/hero/tex/base.png")).unwrap(), base_bytes);
    assert_eq!(fs::read(assets_keep.join("source/hero/tex/norm.png")).unwrap(), norm_bytes);

    let m = catalog_io::read_manifest(&assets_keep).unwrap().unwrap();
    let entry = m.meshes.iter().find(|e| e.id == "hero").unwrap();
    assert_eq!(entry.source.as_deref(), Some("source/hero/hero_prop.gltf"));

    // keep_source = false
    let assets_no = root.join("assets_no");
    fs::create_dir_all(&assets_no).unwrap();
    let t1 = Instant::now();
    let res_no = import_mesh_file_with_report(
        &gltf_path,
        &assets_no,
        "hero",
        &MeshImportOptions::target_height(1.0),
        false,
        false,
    )
    .unwrap();
    let without_source_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(res_no.source.is_none());
    assert!(!assets_no.join("source").exists());
    let m_no = catalog_io::read_manifest(&assets_no).unwrap().unwrap();
    assert!(m_no.meshes.iter().find(|e| e.id == "hero").unwrap().source.is_none());

    println!("R12a timing: keep_source=true {:.2} ms, keep_source=false {:.2} ms", with_source_ms, without_source_ms);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_uri_that_climbs_out_is_not_copied() {
    let root = scratch("climb_out");
    let src_dir = root.join("sub/model");
    fs::create_dir_all(&src_dir).unwrap();
    // Place `outside.png` one directory above `src_dir`.
    fs::write(root.join("sub/outside.png"), solid_png(32, 32, [200, 50, 50, 255])).unwrap();
    fs::write(src_dir.join("norm.png"), solid_png(32, 32, [128, 128, 255, 255])).unwrap();
    let gltf_path = write_external_gltf(&src_dir, "climb.gltf", "../outside.png", "norm.png");

    let assets_dir = root.join("assets");
    fs::create_dir_all(&assets_dir).unwrap();
    let res = import_mesh_file_with_report(
        &gltf_path,
        &assets_dir,
        "climb",
        &MeshImportOptions::target_height(1.0),
        false,
        true,
    )
    .unwrap();
    assert!(
        res.report.dropped.iter().any(|l| l.contains("outside the model's folder") && l.contains("../outside.png")),
        "expected outside-folder drop, got {:?}",
        res.report.dropped
    );
    assert!(!assets_dir.join("source/outside.png").exists());
    assert!(assets_dir.join("source/climb/norm.png").is_file());

    // Second import without force must fail before writing anything.
    let sentinel = assets_dir.join("source/climb/sentinel.txt");
    fs::write(&sentinel, b"untouched").unwrap();
    let err = import_mesh_file_with_report(
        &gltf_path,
        &assets_dir,
        "climb",
        &MeshImportOptions::target_height(1.0),
        false,
        true,
    )
    .unwrap_err();
    assert!(err.contains("already exists"), "{err}");
    assert!(sentinel.is_file(), "failed import without --force must not remove existing source dir");

    // With force = true, it replaces the folder cleanly.
    import_mesh_file_with_report(&gltf_path, &assets_dir, "climb", &MeshImportOptions::target_height(1.0), true, true)
        .unwrap();
    assert!(!sentinel.exists(), "force import should replace the source dir");
    assert!(assets_dir.join("source/climb/climb.gltf").is_file());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn reimport_keeps_source_and_material_keys() {
    let root = scratch("reimport_keeps");
    let src_dir = root.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(src_dir.join("base.png"), solid_png(32, 32, [150, 150, 150, 255])).unwrap();
    fs::write(src_dir.join("norm.png"), solid_png(32, 32, [128, 128, 255, 255])).unwrap();
    let gltf_path = write_external_gltf(&src_dir, "keepme.gltf", "base.png", "norm.png");

    let assets_dir = root.join("assets");
    fs::create_dir_all(&assets_dir).unwrap();
    import_mesh_file_with_report(
        &gltf_path,
        &assets_dir,
        "keepme",
        &MeshImportOptions::target_height(1.0),
        false,
        true,
    )
    .unwrap();

    // Add material keys to the manifest entry.
    let mut manifest = catalog_io::read_manifest(&assets_dir).unwrap().unwrap();
    let entry = manifest.meshes.iter_mut().find(|e| e.id == "keepme").unwrap();
    entry.materials.push(MeshMaterialKeys {
        name: "test_mat".into(),
        authored: Some(true),
        grain: Some(GrainMode::Off),
        ..Default::default()
    });
    catalog_io::write_manifest(&assets_dir, manifest).unwrap();

    // Library re-import (keep_source = false) keeps both `source` and `materials`.
    import_mesh_file_with_options(&gltf_path, &assets_dir, "keepme", &MeshImportOptions::target_height(1.0), true)
        .unwrap();
    let after = catalog_io::read_manifest(&assets_dir).unwrap().unwrap();
    let e = after.meshes.iter().find(|e| e.id == "keepme").unwrap();
    assert_eq!(e.source.as_deref(), Some("source/keepme/keepme.gltf"));
    assert_eq!(e.materials.len(), 1);
    assert_eq!(e.materials[0].name, "test_mat");
    assert_eq!(e.materials[0].authored, Some(true));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn skin_notes_are_copied_into_import_report() {
    // Minimal GLB with JOINTS_0/WEIGHTS_0 on a node without a skin -> MeshSkin::notes copied into report.dropped.
    let mut bin = Vec::new();
    bin.extend_from_slice(&floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    let joints: Vec<u8> = [0u16; 12].iter().flat_map(|x| x.to_le_bytes()).collect();
    let weights = floats(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    bin.extend_from_slice(&joints);
    bin.extend_from_slice(&weights);
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "root", "mesh": 0 }],
        "meshes": [{
            "name": "unskinned_joints",
            "primitives": [{ "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 } }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 24 },
            { "buffer": 0, "byteOffset": 60, "byteLength": 48 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
              "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" }
        ]
    });
    let mut j = serde_json::to_vec(&doc).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + bin.len();
    let mut glb = Vec::new();
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(j.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&j);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    let (asset, report) =
        load_gltf_bytes_with_report("skin_note", &glb, &MeshImportOptions::target_height(1.0)).unwrap();
    let notes = &asset.skin.as_ref().unwrap().notes;
    assert_eq!(notes.len(), 1);
    assert!(report.dropped.contains(&notes[0]), "skin note missing from report.dropped: {:?}", report.dropped);
}
