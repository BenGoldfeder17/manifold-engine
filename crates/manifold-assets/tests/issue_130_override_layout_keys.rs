//! Issue #130: `anti_tiling`, `scroll` and `macro_hue` on material overrides, from code
//! (`MaterialOverride`) and from the side-car file (`textures/custom/<slug>.toml`): validation,
//! defaults, warnings, and that a re-import keeps hand-written values.

use manifold_assets::forge::{MaterialImport, import_material_maps};
use manifold_assets::{
    AssetRegistry, AtlasImage, CustomSlotMeta, MAX_OVERRIDE_SCROLL, MaterialOverride, SurfaceLayout,
    checked_anti_tiling, checked_macro_hue, checked_scroll,
};
use manifold_core::consts::mat;
use std::fs;
use std::path::PathBuf;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_issue130_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn grey() -> AtlasImage {
    AtlasImage { width: 8, height: 8, rgba: [128, 128, 128, 255].repeat(64) }
}

#[test]
fn the_new_fields_default_to_off_and_reach_the_layout() {
    let o = MaterialOverride::new(grey());
    assert_eq!((o.anti_tiling, o.scroll, o.macro_hue), (0.0, [0.0, 0.0], 0.0));
    let d = SurfaceLayout::default();
    assert_eq!((d.anti_tiling, d.scroll, d.macro_hue), (0.0, [0.0, 0.0], 0.0));

    let mut reg = AssetRegistry::builtin_starter();
    let o = MaterialOverride::new(grey())
        .with_world_uv(4.0)
        .with_anti_tiling(0.8)
        .with_scroll([0.5, -0.25])
        .with_macro_hue(0.6);
    reg.set_material_override(mat::CONCRETE, o).unwrap();
    let lay = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert_eq!((lay.anti_tiling, lay.scroll, lay.macro_hue), (0.8, [0.5, -0.25], 0.6));

    // Scroll needs no world UV; clearing the slot resets everything.
    reg.set_material_override(mat::BRICK, MaterialOverride::new(grey()).with_scroll([0.0, 2.0])).unwrap();
    assert_eq!(reg.custom_pbr_layout[mat::BRICK as usize].scroll, [0.0, 2.0]);
    assert!(reg.clear_material_override(mat::BRICK));
    assert_eq!(reg.custom_pbr_layout[mat::BRICK as usize], SurfaceLayout::default());
}

#[test]
fn out_of_range_values_are_errors_that_change_nothing() {
    assert!(checked_anti_tiling(0.0).is_ok() && checked_anti_tiling(1.0).is_ok());
    assert!(
        checked_anti_tiling(1.01).is_err()
            && checked_anti_tiling(-0.1).is_err()
            && checked_anti_tiling(f32::NAN).is_err()
    );
    assert!(checked_macro_hue(0.5).is_ok());
    assert!(checked_macro_hue(2.0).is_err() && checked_macro_hue(f32::INFINITY).is_err());
    assert_eq!(checked_scroll([MAX_OVERRIDE_SCROLL, -MAX_OVERRIDE_SCROLL]), Ok([8.0, -8.0]));
    assert!(checked_scroll([8.5, 0.0]).is_err() && checked_scroll([0.0, f32::NAN]).is_err());

    let mut reg = AssetRegistry::builtin_starter();
    let rev = reg.custom_pbr_revision();
    for (bad, what) in [
        (MaterialOverride::new(grey()).with_world_uv(2.0).with_anti_tiling(1.5), "anti_tiling"),
        (MaterialOverride::new(grey()).with_world_uv(2.0).with_macro_hue(-0.5), "macro_hue"),
        (MaterialOverride::new(grey()).with_scroll([100.0, 0.0]), "scroll"),
        (MaterialOverride::new(grey()).with_scroll([0.0, f32::NAN]), "scroll"),
    ] {
        let err = reg.set_material_override(mat::CONCRETE, bad).unwrap_err();
        assert!(err.contains(what), "{err}");
    }
    assert_eq!(reg.custom_pbr_slots[mat::CONCRETE as usize], u32::MAX);
    assert_eq!(reg.custom_pbr_revision(), rev);
}

/// Set from code on a cell-local slot, the world-UV-only fields are stored but draw nothing; as
/// for a side-car file, `set_material_override` now says so in `warnings` instead of staying silent.
#[test]
fn world_uv_only_fields_on_a_cell_local_slot_warn() {
    let mut reg = AssetRegistry::builtin_starter();
    let o = MaterialOverride::new(grey())
        .with_macro_strength(0.5)
        .with_anti_tiling(0.5)
        .with_macro_hue(0.5)
        .with_scroll([1.0, 0.0]);
    reg.set_material_override(mat::BRICK, o).unwrap();
    for key in ["macro_strength", "anti_tiling", "macro_hue"] {
        let want = format!("material slot {}: {key} needs world_uv", mat::BRICK);
        assert!(reg.warnings.iter().any(|w| w.contains(&want)), "{want}: {:?}", reg.warnings);
    }
    assert_eq!(reg.warnings.len(), 3, "scroll works on any slot: {:?}", reg.warnings);

    // With world UV, or with the fields off, nothing is said; a refused override adds nothing.
    let mut reg = AssetRegistry::builtin_starter();
    let quiet = MaterialOverride::new(grey()).with_world_uv(2.0).with_anti_tiling(0.5).with_macro_hue(0.5);
    reg.set_material_override(mat::BRICK, quiet).unwrap();
    reg.set_material_override(mat::CONCRETE, MaterialOverride::new(grey()).with_scroll([0.5, 0.0])).unwrap();
    let refused = MaterialOverride::new(grey()).with_scale(2.0).with_anti_tiling(0.5);
    assert!(reg.set_material_override(mat::PLASTER, refused).is_err());
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
}

#[test]
fn side_car_keys_are_read_checked_and_kept_by_a_re_import() {
    let dir = temp_dir("side_car");
    let custom = dir.join("textures").join("custom");
    fs::create_dir_all(&custom).unwrap();
    let png = grey().encode_png().unwrap();
    for slug in ["concrete", "brick", "plaster", "granite"] {
        fs::write(custom.join(format!("{slug}_albedo.png")), &png).unwrap();
    }
    fs::write(
        custom.join("concrete.toml"),
        "world_uv = true\nscale = 4.0\nanti_tiling = 0.75\nscroll = [0.5, -0.25]\nmacro_hue = 0.4\n",
    )
    .unwrap();
    // Needs world_uv: stored, with a warning, like macro_strength.
    fs::write(custom.join("brick.toml"), "anti_tiling = 0.5\nmacro_hue = 0.5\nscroll = [0.0, 1.0]\n").unwrap();
    // Out of range: back to off, with a warning.
    fs::write(
        custom.join("plaster.toml"),
        "world_uv = true\nanti_tiling = 3.0\nmacro_hue = -1.0\nscroll = [99.0, 0.0]\n",
    )
    .unwrap();
    // A misspelt key is still reported, and the valid list names the new keys.
    fs::write(custom.join("granite.toml"), "antitiling = 1.0\n").unwrap();

    let reg = AssetRegistry::load_from_dir(&dir);
    let lay = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert_eq!((lay.anti_tiling, lay.scroll, lay.macro_hue), (0.75, [0.5, -0.25], 0.4));
    assert!(!reg.warnings.iter().any(|w| w.contains("concrete.toml")), "{:?}", reg.warnings);

    let lay = reg.custom_pbr_layout[mat::BRICK as usize];
    assert_eq!(lay.scroll, [0.0, 1.0]);
    for key in ["anti_tiling needs world_uv", "macro_hue needs world_uv"] {
        assert!(reg.warnings.iter().any(|w| w.contains("brick.toml") && w.contains(key)), "{key}: {:?}", reg.warnings);
    }
    assert!(!reg.warnings.iter().any(|w| w.contains("brick.toml") && w.contains("scroll")), "{:?}", reg.warnings);

    let lay = reg.custom_pbr_layout[mat::PLASTER as usize];
    assert_eq!((lay.anti_tiling, lay.scroll, lay.macro_hue), (0.0, [0.0, 0.0], 0.0));
    for key in ["anti_tiling 3", "macro_hue -1", "scroll [99.0, 0.0]"] {
        assert!(
            reg.warnings.iter().any(|w| w.contains("plaster.toml") && w.contains(key)),
            "{key}: {:?}",
            reg.warnings
        );
    }
    assert!(
        reg.warnings
            .iter()
            .any(|w| w.contains("unknown key 'antitiling'") && w.contains("anti_tiling, scroll, macro_hue")),
        "{:?}",
        reg.warnings
    );

    // Defaults are not written; set values survive a serialise / parse round trip.
    let def_toml = toml::to_string_pretty(&CustomSlotMeta::default()).unwrap();
    assert!(!def_toml.contains("anti_tiling") && !def_toml.contains("scroll") && !def_toml.contains("macro_hue"));
    let meta = CustomSlotMeta { anti_tiling: 0.5, scroll: [1.0, 0.0], macro_hue: 0.25, ..CustomSlotMeta::default() };
    let back: CustomSlotMeta = toml::from_str(&toml::to_string_pretty(&meta).unwrap()).unwrap();
    assert_eq!(back, meta);

    // `manifold asset import` rewrites the side-car and keeps the keys set by hand.
    let src = dir.join("a.png");
    fs::write(&src, &png).unwrap();
    let mut req = MaterialImport::new("concrete", &src);
    req.world_uv = true;
    req.scale = 4.0;
    req.size = Some(256);
    req.force = true;
    import_material_maps(&dir, &req).expect("re-import");
    let reg = AssetRegistry::load_from_dir(&dir);
    let lay = reg.custom_pbr_layout[mat::CONCRETE as usize];
    assert_eq!((lay.anti_tiling, lay.scroll, lay.macro_hue), (0.75, [0.5, -0.25], 0.4));

    let _ = fs::remove_dir_all(&dir);
}
