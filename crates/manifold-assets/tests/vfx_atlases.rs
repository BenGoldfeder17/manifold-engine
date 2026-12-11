//! Issue #31: sprite kinds and decals added from data (files or at runtime) extend the atlases
//! after the built-in entries, which stay exactly as they were.

use manifold_assets::{
    AssetRegistry, AtlasImage, DecalLook, SPRITE_KINDS_PER_BLOCK, builtin_decal_look, decal_atlas, decal_atlas_with,
    sprite_atlas, sprite_atlas_with,
};
use manifold_core::consts::decal;
use manifold_core::view::sprite_kind;
use std::path::PathBuf;

fn solid(w: u32, h: u32, c: [u8; 4]) -> AtlasImage {
    let mut img = AtlasImage::new(w, h);
    img.fill_rect(0, 0, w as i32, h as i32, c);
    img
}

fn px(img: &AtlasImage, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [img.rgba[i], img.rgba[i + 1], img.rgba[i + 2], img.rgba[i + 3]]
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold_vfx_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("sprites")).unwrap();
    std::fs::create_dir_all(d.join("decals")).unwrap();
    d
}

#[test]
fn without_custom_entries_the_atlases_are_the_built_in_ones() {
    let s = sprite_atlas_with(&[]);
    assert_eq!(s.image, sprite_atlas());
    assert_eq!((s.image.width, s.image.height), (256, 18 * 3 * 96));
    assert_eq!((s.kinds, s.kinds_per_block), (18, 18));
    let d = decal_atlas_with(&[]);
    let (img, rects) = decal_atlas();
    assert_eq!((d.image, d.rects), (img, rects));
    assert_eq!(d.looks.len(), decal::COUNT as usize);
    // The looks the shaders used to hard-code.
    let wet: Vec<u8> = (0..decal::COUNT).filter(|&i| d.looks[i as usize].wet).collect();
    assert_eq!(wet, [decal::PUDDLE, decal::OIL_SLICK, decal::ICE_PATCH]);
    assert_eq!(builtin_decal_look(decal::PUDDLE).wet_tint, 0.0);
    assert_eq!(builtin_decal_look(decal::OIL_SLICK).wet_tint, 0.55);
    let glowing: Vec<u8> = (0..decal::COUNT).filter(|&i| d.looks[i as usize].emissive > 0.0).collect();
    assert_eq!(
        glowing,
        [
            decal::RUNE_CIRCLE,
            decal::SUMMON_SIGIL,
            decal::ENERGY_SCORCH,
            decal::ACID_POOL,
            decal::JUMP_CHEVRON,
            decal::MAGIC_ARRAY
        ]
    );
    assert!(glowing.iter().all(|&i| d.looks[i as usize].emissive == 2.0));
}

#[test]
fn files_in_sprites_and_decals_are_loaded_in_name_order_and_bad_files_become_warnings() {
    let dir = temp_dir("files");
    let write = |rel: &str, img: &AtlasImage| std::fs::write(dir.join(rel), img.encode_png().unwrap()).unwrap();
    // One row of four 32x48 frames (used for every facing) and a full 3-row sheet.
    write("sprites/b_blob.png", &solid(128, 48, [10, 200, 30, 255]));
    let mut flame = solid(256, 288, [250, 20, 20, 255]);
    flame.fill_rect(0, 96, 256, 96, [20, 20, 250, 255]); // side row blue
    write("sprites/a_flame.png", &flame);
    write("sprites/wide.png", &solid(100, 50, [1, 2, 3, 255]));
    std::fs::write(dir.join("sprites/broken.png"), b"not a png").unwrap();
    write("sprites/vfx_spark.png", &solid(128, 48, [1, 2, 3, 255])); // a built-in name

    write("decals/bullet_hole.png", &solid(64, 64, [5, 5, 5, 255]));
    write("decals/glow_rune.png", &solid(256, 256, [40, 250, 220, 255]));
    std::fs::write(dir.join("decals/glow_rune.toml"), "emissive = 2.5\n").unwrap();
    write("decals/oblong.png", &solid(60, 30, [1, 2, 3, 255]));
    write("decals/acid_wet.png", &solid(32, 32, [90, 250, 60, 200]));
    std::fs::write(dir.join("decals/acid_wet.toml"), "wet = true\nsparkle = 3\n").unwrap();

    let reg = AssetRegistry::load_from_dir(&dir);
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(reg.sprite_kind_id("a_flame"), Some(sprite_kind::COUNT));
    assert_eq!(reg.sprite_kind_id("b_blob"), Some(sprite_kind::COUNT + 1));
    assert_eq!(reg.sprite_kind_id("vfx_spark"), Some(sprite_kind::VFX_SPARK));
    assert_eq!(reg.sprite_kind_id("wide"), None);
    assert_eq!(reg.custom_sprite_kinds().len(), 2);
    assert_eq!(reg.decal_id("acid_wet"), Some(decal::COUNT));
    assert_eq!(reg.decal_id("bullet_hole"), Some(decal::COUNT + 1));
    assert_eq!(reg.decal_id("glow_rune"), Some(decal::COUNT + 2));
    assert_eq!(reg.decal_id("oblong"), None);
    assert_eq!(reg.decal_id("puddle"), Some(decal::PUDDLE));
    for bad in ["wide.png", "broken.png", "vfx_spark.png", "oblong.png", "acid_wet.toml"] {
        assert!(reg.warnings.iter().any(|w| w.contains(bad)), "no warning for {bad}: {:?}", reg.warnings);
    }
    // A TOML that does not parse keeps the decal with the default look.
    assert_eq!(reg.custom_decals()[0].look, DecalLook::default());
    assert_eq!(reg.custom_decals()[2].look.emissive, 2.5);

    let sa = reg.sprite_atlas();
    assert_eq!(sa.kinds, 20);
    // The flame keeps its rows; the blob's single row is used for all three facings.
    let at = |kind: u8, facing: u32, frame: u32| {
        let (x, y) = sa.tile_origin(kind, facing, frame);
        px(&sa.image, x + 32, y + 48)
    };
    assert_eq!(at(sprite_kind::COUNT, 0, 2), [250, 20, 20, 255]);
    assert_eq!(at(sprite_kind::COUNT, 1, 2), [20, 20, 250, 255]);
    for facing in 0..3 {
        assert_eq!(at(sprite_kind::COUNT + 1, facing, 3), [10, 200, 30, 255]);
    }
    // Built-in tiles are untouched.
    let builtin = sprite_atlas();
    assert_eq!(sa.image.rgba[..builtin.rgba.len()], builtin.rgba[..]);

    let da = reg.decal_atlas();
    assert_eq!(da.rects.len(), decal::COUNT as usize + 3);
    let r = da.rects[decal::COUNT as usize + 2].uv;
    let (cx, cy) =
        (((r[0] + r[2]) * 0.5 * da.image.width as f32) as u32, ((r[1] + r[3]) * 0.5 * da.image.height as f32) as u32);
    assert_eq!(px(&da.image, cx, cy), [40, 250, 220, 255]);
}

#[test]
fn decal_looks_that_are_not_finite_are_refused_and_out_of_range_ones_clamped() {
    let dir = temp_dir("looks");
    let write = |name: &str, toml: &str| {
        std::fs::write(dir.join(format!("decals/{name}.png")), solid(16, 16, [9, 9, 9, 255]).encode_png().unwrap())
            .unwrap();
        std::fs::write(dir.join(format!("decals/{name}.toml")), toml).unwrap();
    };
    write("a_nan_glow", "emissive = nan\n");
    write("b_inf_glow", "emissive = inf\n");
    write("c_nan_tint", "wet = true\nwet_tint = -nan\n");
    write("d_big_tint", "wet = true\nwet_tint = 5.0\nemissive = -3.0\n");
    let reg = AssetRegistry::load_from_dir(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    // All four decals are kept; the non-finite ones with the default look and a warning.
    assert_eq!(reg.custom_decals().len(), 4);
    for (k, name) in ["a_nan_glow.toml", "b_inf_glow.toml", "c_nan_tint.toml"].into_iter().enumerate() {
        assert_eq!(reg.custom_decals()[k].look, DecalLook::default(), "{name}");
        assert!(reg.warnings.iter().any(|w| w.contains(name)), "no warning for {name}: {:?}", reg.warnings);
    }
    assert_eq!(reg.custom_decals()[3].look, DecalLook { emissive: 0.0, wet: true, wet_tint: 1.0 });
    assert!(
        reg.warnings.iter().any(|w| w.contains("d_big_tint.toml")),
        "no warning for the clamped look: {:?}",
        reg.warnings
    );
    for look in reg.decal_atlas().looks {
        assert!(look.emissive.is_finite() && look.emissive >= 0.0 && (0.0..=1.0).contains(&look.wet_tint), "{look:?}");
    }

    // The same checks at runtime.
    let mut reg = AssetRegistry::builtin_starter();
    let img = solid(16, 16, [9, 9, 9, 255]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            reg.add_decal("glow", &img, DecalLook { emissive: bad, ..DecalLook::default() }).is_err(),
            "emissive {bad}"
        );
        assert!(
            reg.add_decal("tint", &img, DecalLook { wet_tint: bad, ..DecalLook::default() }).is_err(),
            "wet_tint {bad}"
        );
    }
    assert!(reg.custom_decals().is_empty());
    let id = reg.add_decal("loud", &img, DecalLook { emissive: -1.0, wet: true, wet_tint: 5.0 }).unwrap();
    assert_eq!(reg.decal_atlas().looks[id as usize], DecalLook { emissive: 0.0, wet: true, wet_tint: 1.0 });
}

#[test]
fn runtime_additions_check_names_sizes_and_the_id_limit() {
    let mut reg = AssetRegistry::builtin_starter();
    let rev = reg.vfx_revision();
    let sheet = solid(64, 32, [200, 0, 200, 255]); // four 16x24 frames... wrong: 16x32 is not 2:3
    assert!(reg.add_sprite_kind("bad", &sheet).is_err());
    let sheet = solid(64, 24, [200, 0, 200, 255]);
    assert_eq!(reg.add_sprite_kind("magenta", &sheet), Ok(sprite_kind::COUNT));
    assert!(reg.add_sprite_kind("magenta", &sheet).is_err(), "duplicate name");
    assert!(reg.add_sprite_kind("torch_flame", &sheet).is_err(), "built-in name");
    assert!(reg.vfx_revision() > rev);

    assert!(reg.add_decal("thin", &solid(8, 4, [0, 0, 0, 255]), DecalLook::default()).is_err());
    let blood = DecalLook { emissive: 0.0, wet: true, wet_tint: 0.8 };
    assert_eq!(reg.add_decal("blood", &solid(16, 16, [150, 0, 0, 230]), blood), Ok(decal::COUNT));
    assert!(
        reg.add_decal("scorch", &solid(16, 16, [0, 0, 0, 255]), DecalLook::default()).is_err(),
        "alias of a built-in"
    );
    assert_eq!(reg.decal_atlas().looks[decal::COUNT as usize], blood);

    // Fill every id: more than one atlas column block of sprite kinds.
    for k in reg.custom_sprite_kinds().len()..(sprite_kind::MAX_KINDS - sprite_kind::COUNT as usize) {
        reg.add_sprite_kind(&format!("k{k}"), &solid(64, 24, [k as u8, 7, 9, 255])).unwrap();
    }
    assert!(reg.add_sprite_kind("one_too_many", &sheet).is_err());
    for k in reg.custom_decals().len()..(decal::MAX_KINDS - decal::COUNT as usize) {
        reg.add_decal(&format!("d{k}"), &solid(4, 4, [k as u8, 1, 1, 255]), DecalLook::default()).unwrap();
    }
    assert!(reg.add_decal("one_too_many", &solid(4, 4, [0; 4]), DecalLook::default()).is_err());

    let sa = reg.sprite_atlas();
    assert_eq!(sa.kinds_per_block, SPRITE_KINDS_PER_BLOCK);
    assert!(sa.image.width <= 8192 && sa.image.height <= 8192, "{}x{}", sa.image.width, sa.image.height);
    let last = reg.sprite_kind_id(&format!("k{}", sprite_kind::MAX_KINDS - sprite_kind::COUNT as usize - 1)).unwrap();
    assert_eq!(last, 255);
    let (x, y) = sa.tile_origin(last, 2, 3);
    assert_eq!(
        px(&sa.image, x + 10, y + 10),
        [(sprite_kind::MAX_KINDS - sprite_kind::COUNT as usize - 1) as u8, 7, 9, 255]
    );
    let da = reg.decal_atlas();
    assert_eq!(da.rects.len(), decal::MAX_KINDS);
    assert!(da.image.height <= 8192);
}
