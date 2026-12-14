//! R12a: CLI `asset import` report printing, kept source files, `--no-source`, and honest image
//! format list tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::json;

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_r12a_{}_{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn solid_png(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
    let rgba: Vec<u8> = (0..(w * h)).flat_map(|_| px).collect();
    manifold_assets::AtlasImage { width: w, height: h, rgba }.encode_png().unwrap()
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn write_test_gltf(dir: &Path) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let mut bin = Vec::new();
    bin.extend_from_slice(&floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    bin.extend_from_slice(&floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    bin.extend_from_slice(&floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    fs::write(dir.join("geom.bin"), &bin).unwrap();
    fs::write(dir.join("base.png"), solid_png(32, 32, [200, 150, 100, 255])).unwrap();
    fs::write(dir.join("norm.png"), solid_png(32, 32, [128, 128, 255, 255])).unwrap();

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
            "name": "cli_mat",
            "pbrMetallicRoughness": { "baseColorTexture": { "index": 0, "texCoord": 0 } },
            "normalTexture": { "index": 1, "texCoord": 1 }
        }],
        "textures": [{ "source": 0 }, { "source": 1 }],
        "images": [{ "uri": "base.png" }, { "uri": "norm.png" }],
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
    let gltf_path = dir.join("sample.gltf");
    fs::write(&gltf_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
    gltf_path
}

fn run_cli(cwd: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(args)
        .current_dir(cwd)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run manifold binary");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

#[test]
fn asset_import_prints_the_report_and_keeps_the_source() {
    let root = scratch("import_cli");
    let src_dir = root.join("src");
    let gltf_path = write_test_gltf(&src_dir);
    let gltf_s = gltf_path.to_str().unwrap();

    // Default (keeps source): prints dropped lines and Source :
    let assets_keep = root.join("assets_keep");
    fs::create_dir_all(&assets_keep).unwrap();
    let (ok, out) = run_cli(&root, &["asset", "import", gltf_s, "--dir", assets_keep.to_str().unwrap()]);
    assert!(ok, "asset import failed:\n{out}");
    assert!(out.contains("dropped:"), "expected dropped report line:\n{out}");
    assert!(out.contains("Source  :"), "expected Source line:\n{out}");
    assert!(assets_keep.join("source/sample/sample.gltf").is_file());
    assert!(assets_keep.join("source/sample/geom.bin").is_file());

    // --no-source: no source/ folder and no Source line.
    let assets_no = root.join("assets_no");
    fs::create_dir_all(&assets_no).unwrap();
    let (ok2, out2) = run_cli(&root, &["asset", "import", gltf_s, "--no-source", "--dir", assets_no.to_str().unwrap()]);
    assert!(ok2, "asset import --no-source failed:\n{out2}");
    assert!(out2.contains("dropped:"), "expected dropped report line:\n{out2}");
    assert!(!out2.contains("Source  :"), "unexpected Source line with --no-source:\n{out2}");
    assert!(!assets_no.join("source").exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn unsupported_image_formats_are_refused_with_the_supported_list() {
    let root = scratch("bad_img");
    let webp = root.join("x.webp");
    fs::write(&webp, b"").unwrap();
    let (ok, out) = run_cli(&root, &["asset", "import", webp.to_str().unwrap(), "--dir", root.to_str().unwrap()]);
    assert!(!ok, "expected .webp import to fail:\n{out}");
    assert!(out.contains("PNG and JPEG"), "expected PNG and JPEG message:\n{out}");

    let (ok_help, help) = run_cli(&root, &["asset", "--help"]);
    assert!(ok_help, "asset --help failed:\n{help}");
    assert!(!help.contains(".webp"), "asset --help still advertises .webp:\n{help}");
    assert!(help.contains("--no-source"), "asset --help should document --no-source:\n{help}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn texture_size_flag_accepts_2048_and_auto() {
    let root = scratch("tex_size_flag");
    let src_dir = root.join("src");
    let gltf_path = write_test_gltf(&src_dir);
    let gltf_s = gltf_path.to_str().unwrap();

    // --texture-size auto imports cleanly and writes texture_size = "auto" in assets.toml.
    let assets_auto = root.join("assets_auto");
    fs::create_dir_all(&assets_auto).unwrap();
    let (ok_auto, out_auto) = run_cli(
        &root,
        &[
            "asset",
            "import",
            gltf_s,
            "--texture-size",
            "auto",
            "--no-source",
            "--dir",
            assets_auto.to_str().unwrap(),
        ],
    );
    assert!(ok_auto, "--texture-size auto failed:\n{out_auto}");
    let manifest_auto = fs::read_to_string(assets_auto.join("assets.toml")).unwrap();
    assert!(manifest_auto.contains("texture_size = \"auto\""), "manifest:\n{manifest_auto}");

    // --texture-size 2048 imports cleanly and writes texture_size = 2048 in assets.toml.
    let assets_2048 = root.join("assets_2048");
    fs::create_dir_all(&assets_2048).unwrap();
    let (ok_2048, out_2048) = run_cli(
        &root,
        &[
            "asset",
            "import",
            gltf_s,
            "--texture-size",
            "2048",
            "--no-source",
            "--dir",
            assets_2048.to_str().unwrap(),
        ],
    );
    assert!(ok_2048, "--texture-size 2048 failed:\n{out_2048}");
    let manifest_2048 = fs::read_to_string(assets_2048.join("assets.toml")).unwrap();
    assert!(manifest_2048.contains("texture_size = 2048"), "manifest:\n{manifest_2048}");

    // --texture-size 512 fails and lists the valid values.
    let assets_bad = root.join("assets_bad");
    fs::create_dir_all(&assets_bad).unwrap();
    let (ok_bad, out_bad) = run_cli(
        &root,
        &[
            "asset",
            "import",
            gltf_s,
            "--texture-size",
            "512",
            "--dir",
            assets_bad.to_str().unwrap(),
        ],
    );
    assert!(!ok_bad, "expected --texture-size 512 to fail:\n{out_bad}");
    assert!(out_bad.contains("256, 1024, 2048 or auto"), "expected valid values list in error, got:\n{out_bad}");

    let _ = fs::remove_dir_all(&root);
}
