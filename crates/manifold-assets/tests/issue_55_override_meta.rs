//! Material overrides (`assets/textures/custom/`): the side-car file's `scale` is read and
//! checked, the forge keeps it when it rewrites the file, a file without it is written as before,
//! and the mip builder for override layers averages plainly (no alpha weighting, no bleeding).

use manifold_assets::mesh_texture::mip_chain_unweighted;
use manifold_assets::{AssetRegistry, AtlasImage, CustomSlotMeta, import_image_as_pbr};
use std::fs;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-issue55-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("textures/custom")).unwrap();
    d
}

fn write_png(path: &Path, n: u32, c: [u8; 4]) {
    let img = AtlasImage { width: n, height: n, rgba: (0..n * n).flat_map(|_| c).collect() };
    fs::write(path, img.encode_png().unwrap()).unwrap();
}

fn concrete_slot(reg: &AssetRegistry) -> usize {
    reg.materials.iter().find(|m| m.slug == "concrete").expect("built-in material 'concrete'").id as usize
}

/// Loads a folder holding only `textures/custom/concrete_albedo.png` and, when `meta` is given,
/// `concrete.toml` with that text; returns the slot's scale and the warnings naming the file.
fn load_with_meta(name: &str, meta: Option<&str>) -> (f32, Vec<String>) {
    let d = scratch(name);
    write_png(&d.join("textures/custom/concrete_albedo.png"), 4, [120, 90, 60, 255]);
    if let Some(m) = meta {
        fs::write(d.join("textures/custom/concrete.toml"), m).unwrap();
    }
    let reg = AssetRegistry::load_from_dir(&d);
    let slot = concrete_slot(&reg);
    assert_ne!(reg.custom_pbr_slots[slot], u32::MAX, "{name}: the override is loaded");
    let warnings = reg.warnings.iter().filter(|w| w.contains("concrete.toml")).cloned().collect();
    let _ = fs::remove_dir_all(&d);
    (reg.custom_pbr_scale[slot], warnings)
}

#[test]
fn scale_is_read_and_checked() {
    // In range and dividing a cell evenly: used as is, silently.
    let (s, w) = load_with_meta("half", Some("source = \"x\"\nscale = 0.5\n"));
    assert_eq!(s, 0.5);
    assert!(w.is_empty(), "{w:?}");

    // Out of range or not a number: a warning naming the file, and one image per cell.
    // Below the smallest scale the renderer draws (0.001) is out of range too: 1/s of 0.0005 is
    // a whole number, so without the bound it would be used silently and drawn at 0.001.
    let out_of_range = [
        ("two", "2.0"),
        ("negative", "-1.0"),
        ("zero", "0.0"),
        ("nan", "nan"),
        ("inf", "inf"),
    ];
    let tiny = [("tiny", "0.0005"), ("tinier", "1e-6")];
    for (name, raw) in out_of_range.into_iter().chain(tiny) {
        let (s, w) = load_with_meta(name, Some(&format!("scale = {raw}\n")));
        assert_eq!(s, 1.0, "scale = {raw}");
        assert_eq!(w.len(), 1, "scale = {raw}: {w:?}");
        assert!(w[0].contains("scale"), "scale = {raw}: {w:?}");
    }

    // In range but not an integer number of images per cell: used, with a seam warning.
    let (s, w) = load_with_meta("third", Some("scale = 0.3\n"));
    assert_eq!(s, 0.3);
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(w[0].contains("seam"), "{w:?}");
    // 1/3 to within the tolerance divides a cell evenly.
    let (s, w) = load_with_meta("near_third", Some("scale = 0.33333\n"));
    assert_eq!(s, 0.33333);
    assert!(w.is_empty(), "{w:?}");

    // No side-car file, or one without the key: one image per cell.
    assert_eq!(load_with_meta("no_meta", None), (1.0, vec![]));
    assert_eq!(load_with_meta("no_key", Some("source = \"x\"\n")), (1.0, vec![]));

    // A registry without overrides: every slot 1.0.
    assert!(AssetRegistry::builtin_starter().custom_pbr_scale.iter().all(|&s| s == 1.0));
}

#[test]
fn forge_keeps_hand_set_scale() {
    let d = scratch("forge");
    let meta_path = d.join("textures/custom/concrete.toml");
    fs::write(&meta_path, "source = \"old\"\nemissive = [0.5, 0.0, 0.0]\nemissive_strength = 3.0\nscale = 0.5\n")
        .unwrap();
    let src = d.join("photo.png");
    write_png(&src, 8, [128, 128, 128, 255]);
    import_image_as_pbr(&src, &d, "photo55", Some("concrete"), 0.5, 0.0, 1.0, false).expect("import");
    let meta: CustomSlotMeta = toml::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    // The fields the forge sets are rewritten; the hand-set scale stays.
    assert_eq!(meta.source, "photo55");
    assert_eq!(meta.emissive, [0.0; 3]);
    assert_eq!(meta.emissive_strength, 1.0);
    assert_eq!(meta.scale, 0.5);

    // A side-car file that does not parse is replaced by the defaults plus the forge's fields.
    fs::write(&meta_path, "scale = \"wide\"\n").unwrap();
    import_image_as_pbr(&src, &d, "photo55", Some("concrete"), 0.5, 0.0, 1.0, false).expect("import");
    let meta: CustomSlotMeta = toml::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    assert_eq!((meta.source.as_str(), meta.scale), ("photo55", 1.0));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn meta_without_scale_writes_no_scale_key() {
    let default = CustomSlotMeta::default();
    assert_eq!(
        (default.source.as_str(), default.emissive, default.emissive_strength, default.scale),
        ("", [0.0; 3], 1.0, 1.0)
    );
    let text = toml::to_string_pretty(&default).unwrap();
    assert!(!text.contains("scale"), "{text}");
    // The text a file without the key always had: it reads back to the same value.
    assert_eq!(toml::from_str::<CustomSlotMeta>(&text).unwrap(), default);
    let half = CustomSlotMeta { scale: 0.5, ..CustomSlotMeta::default() };
    assert!(toml::to_string_pretty(&half).unwrap().contains("scale = 0.5"));
}

#[test]
fn unweighted_mips() {
    // 4x4 data layer; alpha is 0 on the left half, 255 on the right half.
    let mut l = Vec::new();
    for y in 0..4u32 {
        for x in 0..4u32 {
            let k = y * 4 + x;
            l.extend_from_slice(&[
                (k * 16) as u8,
                (255 - k * 9) as u8,
                ((k * 37) % 251) as u8,
                if x < 2 { 0 } else { 255 },
            ]);
        }
    }
    let levels = mip_chain_unweighted(&l, 4, false);
    assert_eq!(levels.len(), 2);
    assert_eq!((levels[0].len(), levels[1].len()), (2 * 2 * 4, 4));
    let texel = |x: u32, y: u32| &l[((y * 4 + x) * 4) as usize..((y * 4 + x) * 4 + 4) as usize];
    for by in 0..2u32 {
        for bx in 0..2u32 {
            for c in 0..4 {
                let sum: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|&(dx, dy)| texel(2 * bx + dx, 2 * by + dy)[c] as u32)
                    .sum();
                let want = (sum as f32 / 4.0).round() as u8;
                assert_eq!(levels[0][((by * 2 + bx) * 4) as usize + c], want, "block ({bx}, {by}) channel {c}");
            }
        }
    }
    // Every channel of the 1x1 level is the plain average of level 1.
    for c in 0..4 {
        let sum: u32 = (0..4).map(|i| levels[0][i * 4 + c] as u32).sum();
        assert_eq!(levels[1][c], (sum as f32 / 4.0).round() as u8, "channel {c}");
    }

    // Colour: a black / white block averages in linear light (sRGB 188, not 128), and a
    // transparent white texel counts as much as an opaque black one (no alpha weighting).
    let block = [0, 0, 0, 255, 255, 255, 255, 0, 255, 255, 255, 0, 0, 0, 0, 255];
    let m = mip_chain_unweighted(&block, 2, true);
    assert_eq!(m.len(), 1);
    assert!(m[0][..3].iter().all(|&v| v.abs_diff(188) <= 1), "{:?}", m[0]);
    assert_eq!(m[0][3], 128);
    // The data variant of the same block is the byte average.
    assert_eq!(mip_chain_unweighted(&block, 2, false)[0], vec![128, 128, 128, 128]);
}
