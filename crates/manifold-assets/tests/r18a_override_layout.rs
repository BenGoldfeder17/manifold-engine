//! R18a: side-car `normal_convention` and `image_upright` keys, unknown-key warnings,
//! `MaterialOverride` layout propagation, and forge side-car preservation.

use manifold_assets::{
    AssetRegistry, AtlasImage, CustomSlotMeta, MaterialOverride, NormalConvention, SurfaceLayout, import_image_as_pbr,
};
use manifold_core::consts::mat;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("manifold_r18a_{tag}_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn solid_atlas(w: u32, h: u32, rgba: [u8; 4]) -> AtlasImage {
    AtlasImage { width: w, height: h, rgba: rgba.repeat((w * h) as usize) }
}

#[test]
fn side_car_keys_are_read() {
    let dir = fresh_temp_dir("side_car");
    let custom = dir.join("textures").join("custom");
    std::fs::create_dir_all(&custom).unwrap();
    let png = solid_atlas(8, 8, [160, 150, 140, 255]).encode_png().unwrap();
    std::fs::write(custom.join("concrete_albedo.png"), &png).unwrap();

    // 1. Both keys set (`gl`, `true`).
    std::fs::write(custom.join("concrete.toml"), "normal_convention = \"gl\"\nimage_upright = true\n").unwrap();
    let reg = AssetRegistry::load_from_dir(&dir);
    let lay = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert_eq!(lay.normal_convention, NormalConvention::OpenGl);
    assert!(lay.image_upright);
    assert!(reg.warnings.is_empty(), "unexpected warnings: {:?}", reg.warnings);

    // 2. Without the keys -> defaults (`DirectX`, `false`).
    std::fs::write(custom.join("concrete.toml"), "source = \"test\"\n").unwrap();
    let reg = AssetRegistry::load_from_dir(&dir);
    let lay = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert_eq!(lay.normal_convention, NormalConvention::DirectX);
    assert!(!lay.image_upright);
    assert!(reg.warnings.is_empty(), "unexpected warnings: {:?}", reg.warnings);

    // 3. Invalid enum value -> default layout and warning naming the file.
    std::fs::write(custom.join("concrete.toml"), "normal_convention = \"sideways\"\n").unwrap();
    let reg = AssetRegistry::load_from_dir(&dir);
    let lay = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert_eq!(lay.normal_convention, NormalConvention::DirectX);
    assert!(!lay.image_upright);
    assert!(
        reg.warnings.iter().any(|w| w.contains("concrete.toml")),
        "expected warning naming concrete.toml, got: {:?}",
        reg.warnings
    );

    // 4. Unknown key (typo) -> warning naming the key, and valid keys still read.
    std::fs::write(custom.join("concrete.toml"), "normal_convetion = \"gl\"\nimage_upright = true\n").unwrap();
    let reg = AssetRegistry::load_from_dir(&dir);
    let lay = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert_eq!(lay.normal_convention, NormalConvention::DirectX);
    assert!(lay.image_upright, "valid image_upright key must still be read alongside unknown key");
    assert!(
        reg.warnings.iter().any(|w| w.contains("normal_convetion")),
        "expected warning naming unknown key normal_convetion, got: {:?}",
        reg.warnings
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn default_meta_writes_no_new_keys() {
    let text = toml::to_string_pretty(&CustomSlotMeta::default()).expect("serialize default CustomSlotMeta");
    assert!(!text.contains("normal_convention"), "default meta wrote normal_convention:\n{text}");
    assert!(!text.contains("image_upright"), "default meta wrote image_upright:\n{text}");
}

#[test]
fn material_override_carries_layout() {
    let mut reg = AssetRegistry::builtin_starter();
    let rev0 = reg.custom_pbr_revision();

    let mut o = MaterialOverride::new(solid_atlas(8, 8, [180, 120, 90, 255]));
    o.normal_convention = NormalConvention::OpenGl;
    o.image_upright = true;
    reg.set_material_override(200, o).expect("set override 200");
    let rev1 = reg.custom_pbr_revision();
    assert_ne!(rev1, rev0);
    let mut expected = SurfaceLayout::default();
    expected.normal_convention = NormalConvention::OpenGl;
    expected.image_upright = true;
    assert_eq!(reg.custom_pbr_layout[200], expected);

    assert!(reg.clear_material_override(200));
    assert_eq!(reg.custom_pbr_layout[200], SurfaceLayout::default());
    assert_ne!(reg.custom_pbr_revision(), rev1);
}

#[test]
fn forge_keeps_layout_keys() {
    let dir = fresh_temp_dir("forge_keep");
    let custom = dir.join("textures").join("custom");
    std::fs::create_dir_all(&custom).unwrap();
    let src_png = dir.join("photo.png");
    std::fs::write(&src_png, solid_atlas(16, 16, [120, 140, 160, 255]).encode_png().unwrap()).unwrap();
    std::fs::write(custom.join("concrete.toml"), "normal_convention = \"gl\"\nimage_upright = true\nscale = 0.5\n")
        .unwrap();

    let _ = import_image_as_pbr(&src_png, &dir, "photo_mat", Some("concrete"), 0.7, 0.0, 1.5, false)
        .expect("import_image_as_pbr");
    let rewritten = std::fs::read_to_string(custom.join("concrete.toml")).expect("read rewritten toml");
    let parsed: CustomSlotMeta = toml::from_str(&rewritten).expect("parse rewritten toml");
    assert_eq!(parsed.normal_convention, NormalConvention::OpenGl, "rewritten:\n{rewritten}");
    assert!(parsed.image_upright, "rewritten:\n{rewritten}");
    assert_eq!(parsed.scale, 0.5, "rewritten:\n{rewritten}");

    let _ = std::fs::remove_dir_all(&dir);
}
