//! The `triplanar` flag of world-UV material overrides (issue #129): side-car key, code
//! overrides and `import-material`, each of which needs `world_uv`.

use manifold_assets::forge::{MaterialImport, import_material_maps};
use manifold_assets::starter::CustomSlotMeta;
use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::consts::mat;
use std::fs;
use std::path::{Path, PathBuf};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_issue129_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn solid_atlas(rgba: [u8; 4]) -> AtlasImage {
    AtlasImage { width: 8, height: 8, rgba: rgba.repeat(64) }
}

fn write_custom_slot(dir: &Path, slug: &str, toml_body: &str) {
    let custom = dir.join("textures/custom");
    fs::create_dir_all(&custom).unwrap();
    fs::write(custom.join(format!("{slug}_albedo.png")), solid_atlas([140, 140, 140, 255]).encode_png().unwrap())
        .unwrap();
    fs::write(custom.join(format!("{slug}.toml")), toml_body).unwrap();
}

#[test]
fn side_car_key() {
    let dir = temp_dir("sidecar");
    write_custom_slot(&dir, "concrete", "world_uv = true\nscale = 4.0\ntriplanar = true\n");
    write_custom_slot(&dir, "granite", "world_uv = true\n");
    write_custom_slot(&dir, "brick", "triplanar = true\n");
    let reg = AssetRegistry::load_from_dir(&dir);

    assert!(reg.custom_pbr_layout[mat::CONCRETE as usize].triplanar);
    assert!(!reg.warnings.iter().any(|w| w.contains("concrete.toml")), "{:?}", reg.warnings);
    assert!(!reg.custom_pbr_layout[mat::GRANITE as usize].triplanar, "off unless asked for");
    // Without world_uv the flag warns and stays off.
    assert!(!reg.custom_pbr_layout[mat::BRICK as usize].triplanar);
    assert!(
        reg.warnings.iter().any(|w| w.contains("brick.toml") && w.contains("triplanar needs world_uv")),
        "{:?}",
        reg.warnings
    );

    // The key is written only when set, and reads back.
    assert!(!toml::to_string_pretty(&CustomSlotMeta::default()).unwrap().contains("triplanar"));
    let meta = CustomSlotMeta { world_uv: true, triplanar: true, ..CustomSlotMeta::default() };
    let text = toml::to_string_pretty(&meta).unwrap();
    assert!(text.contains("triplanar = true"), "{text}");
    assert_eq!(toml::from_str::<CustomSlotMeta>(&text).unwrap(), meta);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn code_override() {
    let mut reg = AssetRegistry::builtin_starter();
    let mut o = MaterialOverride::new(solid_atlas([90, 120, 60, 255]));
    assert!(!o.triplanar, "off by default");
    o.triplanar = true;
    let err = reg.set_material_override(mat::CONCRETE, o.clone()).unwrap_err();
    assert!(err.contains("triplanar needs world_uv"), "{err}");
    assert!(!reg.custom_pbr_layout[mat::CONCRETE as usize].triplanar, "a refused override changed the registry");
    o.world_uv = true;
    o.scale = 4.0;
    reg.set_material_override(mat::CONCRETE, o).unwrap();
    let layout = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert!(layout.triplanar && layout.world_uv);
}

#[test]
fn import_material_writes_the_key() {
    let dir = temp_dir("import");
    let src = dir.join("rock.png");
    fs::write(&src, solid_atlas([120, 110, 100, 255]).encode_png().unwrap()).unwrap();

    let mut req = MaterialImport::new("granite", &src);
    req.triplanar = true;
    let err = import_material_maps(&dir, &req).unwrap_err();
    assert!(err.contains("triplanar needs world_uv"), "{err}");
    assert!(!dir.join("textures/custom/granite.toml").exists(), "a refused import wrote files");

    req.world_uv = true;
    req.scale = 4.0;
    import_material_maps(&dir, &req).unwrap();
    let text = fs::read_to_string(dir.join("textures/custom/granite.toml")).unwrap();
    assert!(text.contains("triplanar = true") && text.contains("world_uv = true"), "{text}");
    let reg = AssetRegistry::load_from_dir(&dir);
    assert!(reg.custom_pbr_layout[mat::GRANITE as usize].triplanar);
    let _ = fs::remove_dir_all(&dir);
}
