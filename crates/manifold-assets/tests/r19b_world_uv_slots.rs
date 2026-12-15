//! R19b: world-UV side-car parsing, scale/macro checks, and `MaterialOverride` validation.

use manifold_assets::forge::{MaterialImport, import_material_maps};
use manifold_assets::starter::{
    CustomSlotMeta, MAX_WORLD_UV_SCALE, MIN_OVERRIDE_SCALE, checked_macro_strength, checked_slot_scale,
    scale_seam_warning,
};
use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride, NormalConvention};
use manifold_core::consts::mat;
use std::fs;
use std::path::{Path, PathBuf};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_r19b_{name}_{}", std::process::id()));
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
fn side_car_world_uv() {
    let dir = temp_dir("sidecar");

    // 1. world_uv = true, scale = 4, macro_strength = 0.5 -> kept cleanly, no warnings.
    write_custom_slot(&dir, "concrete", "world_uv = true\nscale = 4.0\nmacro_strength = 0.5\n");
    // 2. scale = 4 without world_uv -> warns and falls back to 1.0 (local rule).
    write_custom_slot(&dir, "brick", "scale = 4.0\n");
    // 3. world_uv with scale = 100 -> warns and falls back to 1.0.
    write_custom_slot(&dir, "plaster", "world_uv = true\nscale = 100.0\n");
    // 4. scale = 3 with world_uv -> kept as 3.0 with a seam warning.
    write_custom_slot(&dir, "granite", "world_uv = true\nscale = 3.0\n");
    // 5. macro_strength = 2 -> warns and falls back to 0.0.
    write_custom_slot(&dir, "wood_planks", "world_uv = true\nscale = 2.0\nmacro_strength = 2.0\n");
    // 6. macro_strength without world_uv -> warns "macro_strength needs world_uv", stored but unused.
    write_custom_slot(&dir, "brushed_steel", "macro_strength = 0.4\n");

    let reg = AssetRegistry::load_from_dir(&dir);

    let l_conc = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert!(l_conc.world_uv);
    assert!((l_conc.macro_strength - 0.5).abs() < 1e-6);
    assert!((reg.custom_pbr_scale[mat::CONCRETE as usize] - 4.0).abs() < 1e-6);
    assert!(
        !reg.warnings.iter().any(|w| w.contains("concrete.toml")),
        "unexpected warning for valid concrete.toml: {:?}",
        reg.warnings
    );

    let l_brick = reg.custom_pbr_layout[mat::BRICK as usize];
    assert!(!l_brick.world_uv);
    assert!((reg.custom_pbr_scale[mat::BRICK as usize] - 1.0).abs() < 1e-6);
    assert!(
        reg.warnings.iter().any(|w| w.contains("brick.toml") && w.contains("outside")),
        "expected out-of-range warning for brick.toml: {:?}",
        reg.warnings
    );

    let l_plaster = reg.custom_pbr_layout[mat::PLASTER as usize];
    assert!(l_plaster.world_uv);
    assert!((reg.custom_pbr_scale[mat::PLASTER as usize] - 1.0).abs() < 1e-6);
    assert!(
        reg.warnings.iter().any(|w| w.contains("plaster.toml") && w.contains("outside")),
        "expected out-of-range warning for plaster.toml: {:?}",
        reg.warnings
    );

    let l_stone = reg.custom_pbr_layout[mat::GRANITE as usize];
    assert!(l_stone.world_uv);
    assert!((reg.custom_pbr_scale[mat::GRANITE as usize] - 3.0).abs() < 1e-6);
    assert!(
        reg.warnings.iter().any(|w| w.contains("granite.toml") && w.contains("256")),
        "expected 256-cell seam warning for granite.toml: {:?}",
        reg.warnings
    );

    let l_wood = reg.custom_pbr_layout[mat::WOOD_PLANKS as usize];
    assert!(l_wood.world_uv);
    assert_eq!(l_wood.macro_strength, 0.0);
    assert!(
        reg.warnings.iter().any(|w| w.contains("wood_planks.toml") && w.contains("macro_strength")),
        "expected macro_strength warning for wood_planks.toml: {:?}",
        reg.warnings
    );

    let l_metal = reg.custom_pbr_layout[mat::BRUSHED_STEEL as usize];
    assert!(!l_metal.world_uv);
    assert!((l_metal.macro_strength - 0.4).abs() < 1e-6);
    assert!(
        reg.warnings.iter().any(|w| w.contains("brushed_steel.toml") && w.contains("macro_strength needs world_uv")),
        "expected 'macro_strength needs world_uv' warning for brushed_steel.toml: {:?}",
        reg.warnings
    );

    // Side-car round-trip omits defaults and keeps world_uv/macro_strength when set.
    let def_toml = toml::to_string_pretty(&CustomSlotMeta::default()).unwrap();
    assert!(!def_toml.contains("world_uv") && !def_toml.contains("macro_strength"));

    // MaterialImport writes world_uv and macro_strength and validates them.
    let src_dir = temp_dir("import_src");
    let alb_src = src_dir.join("a.png");
    fs::write(&alb_src, solid_atlas([160, 150, 140, 255]).encode_png().unwrap()).unwrap();
    let imp_dir = temp_dir("import_dst");
    let mut req = MaterialImport::new("concrete", &alb_src);
    req.world_uv = true;
    req.scale = 4.0;
    req.macro_strength = 0.5;
    req.size = Some(256);
    import_material_maps(&imp_dir, &req).expect("import world_uv material");
    let imp_reg = AssetRegistry::load_from_dir(&imp_dir);
    assert!(imp_reg.custom_pbr_layout[mat::CONCRETE as usize].world_uv);
    assert!((imp_reg.custom_pbr_layout[mat::CONCRETE as usize].macro_strength - 0.5).abs() < 1e-6);
    assert!((imp_reg.custom_pbr_scale[mat::CONCRETE as usize] - 4.0).abs() < 1e-6);

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&src_dir);
    let _ = fs::remove_dir_all(&imp_dir);
}

#[test]
fn override_world_uv_checks() {
    let mut reg = AssetRegistry::builtin_starter();

    let mut ok_ov = MaterialOverride::new(solid_atlas([128, 128, 128, 255]));
    ok_ov.world_uv = true;
    ok_ov.scale = 64.0;
    ok_ov.macro_strength = 0.75;
    ok_ov.normal_convention = NormalConvention::OpenGl;
    reg.set_material_override(mat::CONCRETE, ok_ov).expect("world_uv with scale 64 must succeed");
    assert!(reg.custom_pbr_layout[mat::CONCRETE as usize].world_uv);
    assert!((reg.custom_pbr_layout[mat::CONCRETE as usize].macro_strength - 0.75).abs() < 1e-6);
    assert!((reg.custom_pbr_scale[mat::CONCRETE as usize] - 64.0).abs() < 1e-6);

    let rev_before = reg.custom_pbr_revision();
    let slots_before = reg.custom_pbr_slots;
    let scales_before = reg.custom_pbr_scale;
    let layouts_before = reg.custom_pbr_layout;

    let bad_cases: &[(bool, f32, f32)] = &[
        (true, 65.0, 0.0),
        (true, f32::NAN, 0.0),
        (true, 4.0, -0.1),
        (true, 4.0, 1.1),
        (true, 4.0, f32::NAN),
        (false, 2.0, 0.0),
    ];
    for &(world_uv, scale, macro_strength) in bad_cases {
        let mut bad = MaterialOverride::new(solid_atlas([200, 100, 50, 255]));
        bad.world_uv = world_uv;
        bad.scale = scale;
        bad.macro_strength = macro_strength;
        let err = reg.set_material_override(mat::BRICK, bad);
        assert!(err.is_err(), "expected Err for world_uv={world_uv}, scale={scale}, macro={macro_strength}");
        assert_eq!(reg.custom_pbr_revision(), rev_before);
        assert_eq!(reg.custom_pbr_slots, slots_before);
        assert_eq!(reg.custom_pbr_scale, scales_before);
        assert_eq!(reg.custom_pbr_layout, layouts_before);
    }
}

#[test]
fn checked_slot_scale_cases() {
    // Local (world_uv = false): [MIN_OVERRIDE_SCALE, 1].
    assert_eq!(checked_slot_scale(1.0, false), Ok(1.0));
    assert_eq!(checked_slot_scale(0.5, false), Ok(0.5));
    assert_eq!(checked_slot_scale(MIN_OVERRIDE_SCALE, false), Ok(MIN_OVERRIDE_SCALE));
    assert!(checked_slot_scale(0.0, false).is_err());
    assert!(checked_slot_scale(-1.0, false).is_err());
    assert!(checked_slot_scale(2.0, false).is_err());
    assert!(checked_slot_scale(4.0, false).is_err());
    assert!(checked_slot_scale(f32::NAN, false).is_err());
    assert!(checked_slot_scale(f32::INFINITY, false).is_err());

    // World UV (world_uv = true): [MIN_OVERRIDE_SCALE, 64].
    assert_eq!(checked_slot_scale(1.0, true), Ok(1.0));
    assert_eq!(checked_slot_scale(0.32, true), Ok(0.32));
    assert_eq!(checked_slot_scale(0.5, true), Ok(0.5));
    assert_eq!(checked_slot_scale(3.0, true), Ok(3.0));
    assert_eq!(checked_slot_scale(4.0, true), Ok(4.0));
    assert_eq!(checked_slot_scale(MAX_WORLD_UV_SCALE, true), Ok(64.0));
    assert!(checked_slot_scale(65.0, true).is_err());
    assert!(checked_slot_scale(100.0, true).is_err());
    assert!(checked_slot_scale(0.0, true).is_err());
    assert!(checked_slot_scale(-0.5, true).is_err());
    assert!(checked_slot_scale(f32::NAN, true).is_err());
    assert!(checked_slot_scale(f32::INFINITY, true).is_err());

    // Seam warnings: divisors of 256 (world_uv) and divisors of 1 (local).
    assert!(scale_seam_warning(0.32, true).is_none());
    assert!(scale_seam_warning(0.5, true).is_none());
    assert!(scale_seam_warning(2.0, true).is_none());
    assert!(scale_seam_warning(4.0, true).is_none());
    assert!(scale_seam_warning(64.0, true).is_none());
    assert!(scale_seam_warning(3.0, true).is_some());
    assert!(scale_seam_warning(0.3, true).is_some());
    assert!(scale_seam_warning(1.0, false).is_none());
    assert!(scale_seam_warning(0.5, false).is_none());
    assert!(scale_seam_warning(0.32, false).is_some());

    // Macro strength: finite and in [0, 1].
    assert_eq!(checked_macro_strength(0.0), Ok(0.0));
    assert_eq!(checked_macro_strength(0.5), Ok(0.5));
    assert_eq!(checked_macro_strength(1.0), Ok(1.0));
    assert!(checked_macro_strength(-0.1).is_err());
    assert!(checked_macro_strength(1.1).is_err());
    assert!(checked_macro_strength(2.0).is_err());
    assert!(checked_macro_strength(f32::NAN).is_err());
    assert!(checked_macro_strength(f32::INFINITY).is_err());
}
