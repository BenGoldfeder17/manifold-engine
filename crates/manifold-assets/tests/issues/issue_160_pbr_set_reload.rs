//! Issue #160 follow-up: a saved `PbrSet` reloads with its own normal convention and upright
//! flag, and grey height maps with an alpha channel decode.

use manifold_assets::realism_kit::maps::encode_png_rgba8;
use manifold_assets::{AtlasImage, HeightMap, NormalConvention, PbrSet, decode_png_gray16};
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-issue160b-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn image(w: u32, h: u32, salt: u32) -> AtlasImage {
    let rgba = (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(salt) >> 13) as u8).collect();
    AtlasImage { width: w, height: h, rgba }
}

fn full_set() -> PbrSet {
    let mut set = PbrSet::new(image(8, 4, 1));
    set.normal = Some(image(8, 4, 2));
    set.orm = Some(image(4, 4, 3));
    set.height = Some(HeightMap::from_u16(3, 2, &[0, 100, 20_000, 40_000, 65_535, 7]));
    set
}

#[test]
fn save_then_load_keeps_convention_and_layout() {
    let dir = tmp("conv");
    for (i, (convention, upright)) in [
        (NormalConvention::DirectX, false),
        (NormalConvention::DirectX, true),
        (NormalConvention::OpenGl, false),
        (NormalConvention::OpenGl, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut set = full_set();
        set.normal_convention = convention;
        set.upright = upright;
        let out = dir.join(format!("set{i}"));
        set.save_dir(&out).unwrap();
        assert!(out.join("pbr_set.toml").is_file());
        let back = PbrSet::load_dir(&out).unwrap();
        assert_eq!(back, set, "{convention:?}, upright {upright}");
        let o = back.into_override();
        assert_eq!((o.normal_convention, o.image_upright), (convention, upright));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_folder_without_the_side_file_is_a_kit_surface() {
    let dir = tmp("kit");
    let set = full_set();
    set.save_dir(&dir).unwrap();
    std::fs::remove_file(dir.join("pbr_set.toml")).unwrap();
    let back = PbrSet::load_dir(&dir).unwrap();
    assert_eq!((back.normal_convention, back.upright), (NormalConvention::OpenGl, true));
    assert_eq!(back.albedo, set.albedo);

    // A side file may give one key only; the other keeps the kit's value. Both spellings parse.
    std::fs::write(dir.join("pbr_set.toml"), "normal_convention = \"directx\"\n").unwrap();
    let back = PbrSet::load_dir(&dir).unwrap();
    assert_eq!((back.normal_convention, back.upright), (NormalConvention::DirectX, true));
    std::fs::write(dir.join("pbr_set.toml"), "upright = false\n").unwrap();
    let back = PbrSet::load_dir(&dir).unwrap();
    assert_eq!((back.normal_convention, back.upright), (NormalConvention::OpenGl, false));

    // A side file that does not parse is reported with its path, not ignored.
    for broken in ["normal_convention = \"sideways\"\n", "upright = 3\n", "this is not toml ["] {
        std::fs::write(dir.join("pbr_set.toml"), broken).unwrap();
        let err = PbrSet::load_dir(&dir).unwrap_err();
        assert!(err.contains("pbr_set.toml"), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn saving_a_smaller_set_over_a_larger_one_leaves_no_stale_maps() {
    let dir = tmp("stale");
    full_set().save_dir(&dir).unwrap();
    for name in ["albedo.png", "normal.png", "orm.png", "height.png"] {
        assert!(dir.join(name).is_file(), "{name}");
    }
    std::fs::write(dir.join("notes.txt"), "mine").unwrap();

    let bare = PbrSet::new(image(2, 2, 9));
    bare.save_dir(&dir).unwrap();
    assert_eq!(PbrSet::load_dir(&dir).unwrap(), bare);
    for name in ["normal.png", "orm.png", "height.png"] {
        assert!(!dir.join(name).exists(), "{name} should be gone");
    }
    assert!(dir.join("notes.txt").is_file(), "files the set does not own are left alone");
    let _ = std::fs::remove_dir_all(&dir);
}

fn encode(w: u32, h: u32, color: png::ColorType, depth: png::BitDepth, trns: Option<&[u8]>, data: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(color);
        enc.set_depth(depth);
        if let Some(t) = trns {
            enc.set_trns(t.to_vec());
        }
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(data).unwrap();
    }
    buf
}

#[test]
fn grey_height_maps_with_alpha_decode_and_drop_it() {
    // 8-bit grey + alpha.
    let la8 = [0u8, 255, 255, 0, 128, 7, 3, 200];
    let (w, h, s) =
        decode_png_gray16(&encode(2, 2, png::ColorType::GrayscaleAlpha, png::BitDepth::Eight, None, &la8)).unwrap();
    assert_eq!((w, h), (2, 2));
    assert_eq!(s, [0, 65_535, 128 * 257, 3 * 257]);

    // 16-bit grey + alpha (big-endian samples in the file).
    let la16: Vec<u8> = [0u16, 9, 65_535, 0, 0x1234, 0xFFFF, 0xABCD, 1].iter().flat_map(|v| v.to_be_bytes()).collect();
    let (_, _, s) =
        decode_png_gray16(&encode(2, 2, png::ColorType::GrayscaleAlpha, png::BitDepth::Sixteen, None, &la16)).unwrap();
    assert_eq!(s, [0, 65_535, 0x1234, 0xABCD]);

    // 16-bit grey with a transparent grey level (tRNS).
    let g16: Vec<u8> = [0u16, 65_535, 0x1234, 0xABCD].iter().flat_map(|v| v.to_be_bytes()).collect();
    let trns = 0x1234u16.to_be_bytes();
    let (_, _, s) =
        decode_png_gray16(&encode(2, 2, png::ColorType::Grayscale, png::BitDepth::Sixteen, Some(&trns), &g16)).unwrap();
    assert_eq!(s, [0, 65_535, 0x1234, 0xABCD]);

    // Colour is still refused.
    let err = decode_png_gray16(&encode_png_rgba8(2, 2, &[10u8; 16]).unwrap()).unwrap_err();
    assert!(err.contains("greyscale"), "{err}");
}
