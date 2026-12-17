//! Issue #160: public image decoders and the shared `PbrSet` type.

use manifold_assets::realism_kit::maps::{encode_png_gray16, encode_png_rgba8};
use manifold_assets::realism_kit::surfaces::{SurfaceKind, build_surface};
use manifold_assets::realism_kit::{DirSink, KitGroup, KitOptions, KitProfile, generate_into};
use manifold_assets::{
    AssetRegistry, AtlasImage, GAME_MATERIAL_FIRST, HeightMap, MaterialOverride, NormalConvention, PbrSet,
    bake_pbr_texture_maps, builtin_material_defs, decode_image_rgba8, decode_png_gray16, load_image_rgba8,
};
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-issue160-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn noise_rgba(w: u32, h: u32, salt: u32) -> Vec<u8> {
    (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(salt) >> 13) as u8).collect()
}

fn encode(w: u32, h: u32, color: png::ColorType, depth: png::BitDepth, data: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(color);
        enc.set_depth(depth);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(data).unwrap();
    }
    buf
}

#[test]
fn rgba8_round_trips_at_native_size() {
    for (w, h) in [(1u32, 1u32), (7, 3), (300, 129)] {
        let rgba = noise_rgba(w, h, 1);
        let png = encode_png_rgba8(w, h, &rgba).unwrap();
        let img = decode_image_rgba8(&png).unwrap();
        assert_eq!((img.width, img.height), (w, h));
        assert_eq!(img.rgba, rgba);
        assert_eq!(AtlasImage::decode(&png).unwrap(), img);
        // And back through the engine's own encoder.
        assert_eq!(decode_image_rgba8(&img.encode_png().unwrap()).unwrap(), img);
    }
}

#[test]
fn every_png_layout_becomes_rgba8() {
    use png::{BitDepth, ColorType};
    let (w, h) = (4u32, 2u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 9) as u8).collect();
    let img = decode_image_rgba8(&encode(w, h, ColorType::Rgb, BitDepth::Eight, &rgb)).unwrap();
    for (px, src) in img.rgba.as_chunks::<4>().0.iter().zip(rgb.as_chunks::<3>().0.iter()) {
        assert_eq!(*px, [src[0], src[1], src[2], 255]);
    }

    let grey: Vec<u8> = (0..w * h).map(|i| (i * 31) as u8).collect();
    let img = decode_image_rgba8(&encode(w, h, ColorType::Grayscale, BitDepth::Eight, &grey)).unwrap();
    for (px, &g) in img.rgba.as_chunks::<4>().0.iter().zip(&grey) {
        assert_eq!(*px, [g, g, g, 255]);
    }

    let grey_alpha: Vec<u8> = (0..w * h * 2).map(|i| (i * 17) as u8).collect();
    let img = decode_image_rgba8(&encode(w, h, ColorType::GrayscaleAlpha, BitDepth::Eight, &grey_alpha)).unwrap();
    for (px, src) in img.rgba.as_chunks::<4>().0.iter().zip(grey_alpha.as_chunks::<2>().0.iter()) {
        assert_eq!(*px, [src[0], src[0], src[0], src[1]]);
    }

    // 16-bit RGBA: the high byte survives.
    let mut wide = Vec::new();
    for i in 0..w * h * 4 {
        wide.extend_from_slice(&(((i * 4099) % 65536) as u16).to_be_bytes());
    }
    let img = decode_image_rgba8(&encode(w, h, ColorType::Rgba, BitDepth::Sixteen, &wide)).unwrap();
    assert_eq!((img.width, img.height, img.rgba.len()), (w, h, (w * h * 4) as usize));
    for (i, &b) in img.rgba.iter().enumerate() {
        let v = u16::from_be_bytes([wide[i * 2], wide[i * 2 + 1]]);
        assert!((i32::from(b) - i32::from(v >> 8)).abs() <= 1, "sample {i}: {b} from {v}");
    }

    // 16-bit grey through the RGBA decoder.
    let samples: Vec<u16> = (0..w * h).map(|i| (i * 8000) as u16).collect();
    let img = decode_image_rgba8(&encode_png_gray16(w, h, &samples).unwrap()).unwrap();
    assert_eq!(img.rgba.len(), (w * h * 4) as usize);
    assert!(img.rgba.as_chunks::<4>().0.iter().all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 255));
}

#[test]
fn jpeg_decodes() {
    let (w, h) = (16u32, 8u32);
    let rgb = vec![200u8; (w * h * 3) as usize];
    let mut jpg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new(&mut jpg).encode(&rgb, w, h, image::ExtendedColorType::Rgb8).unwrap();
    let img = decode_image_rgba8(&jpg).unwrap();
    assert_eq!((img.width, img.height), (w, h));
    assert!(
        img.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255 && p[..3].iter().all(|&c| (198..=202).contains(&c)))
    );
}

#[test]
fn gray16_round_trips_and_widens_8_bit() {
    let (w, h) = (9u32, 5u32);
    let mut samples: Vec<u16> = (0..w * h).map(|i| (i * 1481 + 7) as u16).collect();
    samples[0] = 0;
    samples[1] = 65535;
    let (dw, dh, back) = decode_png_gray16(&encode_png_gray16(w, h, &samples).unwrap()).unwrap();
    assert_eq!((dw, dh), (w, h));
    assert_eq!(back, samples);

    let mut grey: Vec<u8> = (0..w * h).map(|i| (i * 5) as u8).collect();
    grey[0] = 255;
    let (_, _, wide) =
        decode_png_gray16(&encode(w, h, png::ColorType::Grayscale, png::BitDepth::Eight, &grey)).unwrap();
    assert_eq!(wide[0], 65535);
    assert!(wide.iter().zip(&grey).all(|(&a, &b)| a == u16::from(b) * 257));

    let colour = encode_png_rgba8(2, 2, &[10u8; 16]).unwrap();
    let err = decode_png_gray16(&colour).unwrap_err();
    assert!(err.contains("greyscale"), "{err}");

    let h = HeightMap::from_u16(w, 5, &samples);
    assert_eq!((h.values[0], h.values[1]), (0.0, 1.0));
    assert_eq!(h.to_u16(), samples);
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let good = encode_png_rgba8(64, 64, &noise_rgba(64, 64, 3)).unwrap();
    let grey = encode_png_gray16(8, 8, &[1234u16; 64]).unwrap();
    assert!(decode_image_rgba8(&[]).unwrap_err().contains("empty"));
    assert!(decode_png_gray16(&[]).is_err());
    assert!(decode_image_rgba8(b"this is not an image at all").is_err());
    assert!(decode_png_gray16(b"this is not an image at all").is_err());
    for cut in [1, 8, 20, 40, good.len() / 2, good.len() - 13] {
        assert!(decode_image_rgba8(&good[..cut]).is_err(), "truncated at {cut}");
    }
    for cut in [8, 30, grey.len() - 13] {
        assert!(decode_png_gray16(&grey[..cut]).is_err(), "grey truncated at {cut}");
    }
    // A corrupted body fails its checksum.
    let mut broken = good.clone();
    let mid = broken.len() / 2;
    for b in &mut broken[mid..mid + 16] {
        *b ^= 0x5A;
    }
    assert!(decode_image_rgba8(&broken).is_err());
    // A header that claims a size past the limit is refused before anything is allocated.
    let mut huge = good.clone();
    huge[16..20].copy_from_slice(&100_000u32.to_be_bytes());
    assert!(decode_image_rgba8(&huge).is_err());

    let missing = std::env::temp_dir().join("manifold-issue160-no-such-file.png");
    let err = load_image_rgba8(&missing).unwrap_err();
    assert!(err.contains("manifold-issue160-no-such-file.png"), "{err}");
    assert!(AtlasImage::load(&missing).is_err());
}

#[test]
fn kit_surface_folder_loads_and_becomes_an_override() {
    let dir = tmp("kit");
    let opts = KitOptions { seed: 3, profile: KitProfile::Quick, groups: vec![KitGroup::Surfaces] };
    let manifest = generate_into(&opts, &mut DirSink::new(&dir).unwrap()).unwrap();
    assert_eq!(manifest.surfaces.len(), SurfaceKind::ALL.len());

    for entry in &manifest.surfaces {
        let by_dir = PbrSet::load_dir(&dir.join("surfaces").join(&entry.name)).unwrap();
        let by_entry = PbrSet::load_kit_surface(&dir, entry).unwrap();
        assert_eq!(by_dir, by_entry, "{}: the folder and the manifest entry describe the same set", entry.name);
        by_dir.check().unwrap();
        assert_eq!((by_dir.albedo.width, by_dir.albedo.height), (entry.size_px, entry.size_px));
        assert_eq!(by_dir.normal_convention, NormalConvention::OpenGl);
        assert!(by_dir.upright);
        let (normal, orm) = (by_dir.normal.as_ref().unwrap(), by_dir.orm.as_ref().unwrap());
        assert_eq!((normal.width, orm.width), (entry.size_px, entry.size_px));
        let height = by_dir.height.as_ref().unwrap();
        assert_eq!((height.width, height.height), (entry.size_px, entry.size_px));
        assert!(height.values.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(height.values.iter().any(|&v| v > 0.5) && height.values.iter().any(|&v| v < 0.5));
    }

    // The loaded files are the maps the generator built.
    let brick = manifest.surfaces.iter().find(|e| e.name == SurfaceKind::Brick.name()).unwrap();
    let loaded = PbrSet::load_kit_surface(&dir, brick).unwrap();
    let mut rng = manifold_assets::realism_kit::group_rng(3, KitGroup::Surfaces);
    let seeds: Vec<u32> = SurfaceKind::ALL.iter().map(|_| rng.next_u32()).collect();
    let built = build_surface(SurfaceKind::Brick, 128, seeds[1]).unwrap();
    let from_built = PbrSet::from(&built);
    assert_eq!(loaded.albedo, from_built.albedo);
    assert_eq!(loaded.normal, from_built.normal);
    assert_eq!(loaded.orm, from_built.orm);
    assert_eq!((from_built.normal_convention, from_built.upright), (NormalConvention::OpenGl, true));
    let (a, b) = (loaded.height.as_ref().unwrap(), from_built.height.as_ref().unwrap());
    assert!(a.values.iter().zip(&b.values).all(|(x, y)| (x - y).abs() <= 1.0 / 65535.0));

    // Into the registry on a game-owned slot.
    let mut ov: MaterialOverride = loaded.clone().into();
    assert_eq!(ov, loaded.clone().into_override());
    assert_eq!(ov.albedo, loaded.albedo);
    assert_eq!(ov.normal, loaded.normal);
    assert_eq!(ov.orm, loaded.orm);
    assert_eq!(ov.normal_convention, NormalConvention::OpenGl);
    assert!(ov.image_upright);
    assert!(!ov.world_uv && ov.scale == 1.0, "layout fields keep MaterialOverride::new's defaults");
    ov.world_uv = true;
    ov.scale = (brick.tile_m / 2.0) as f32;
    let mut assets = AssetRegistry::builtin_starter();
    assets.set_material_override(GAME_MATERIAL_FIRST, ov).unwrap();
    assert_ne!(assets.custom_pbr_slots[GAME_MATERIAL_FIRST as usize], u32::MAX);
    let layout = assets.custom_pbr_layout[GAME_MATERIAL_FIRST as usize];
    assert_eq!(layout.normal_convention, NormalConvention::OpenGl);
    assert!(layout.image_upright && layout.world_uv);

    // A manifest entry that names a missing file is an error that names the surface and the file.
    let mut gone = brick.clone();
    gone.orm = "surfaces/kit_brick/nope.png".to_string();
    let err = PbrSet::load_kit_surface(&dir, &gone).unwrap_err();
    assert!(err.contains("kit_brick") && err.contains("nope.png"), "{err}");
    let mut odd = brick.clone();
    odd.normal_convention = "sideways".to_string();
    assert!(PbrSet::load_kit_surface(&dir, &odd).unwrap_err().contains("sideways"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prefixed_files_load_with_engine_defaults() {
    let dir = tmp("prefixed");
    let albedo = AtlasImage { width: 32, height: 16, rgba: noise_rgba(32, 16, 5) };
    std::fs::write(dir.join("moss_albedo.png"), albedo.encode_png().unwrap()).unwrap();

    let set = PbrSet::load_prefixed(&dir, "moss").unwrap();
    assert_eq!(set.albedo, albedo);
    assert!(set.normal.is_none() && set.orm.is_none() && set.height.is_none());
    assert_eq!((set.normal_convention, set.upright), (NormalConvention::DirectX, false));

    let orm = AtlasImage { width: 8, height: 8, rgba: noise_rgba(8, 8, 6) };
    std::fs::write(dir.join("moss_orm.png"), orm.encode_png().unwrap()).unwrap();
    let set = PbrSet::load_prefixed(&dir, "moss").unwrap();
    assert_eq!(set.orm.as_ref(), Some(&orm));
    assert!(set.normal.is_none());
    set.check().unwrap();

    let err = PbrSet::load_prefixed(&dir, "lichen").unwrap_err();
    assert!(err.contains("lichen_albedo.png"), "{err}");
    let err = PbrSet::load_dir(&dir).unwrap_err();
    assert!(err.contains("albedo.png"), "{err}");

    // An optional map that exists but is broken is an error, not a silently missing map.
    std::fs::write(dir.join("moss_normal.png"), b"not a png").unwrap();
    let err = PbrSet::load_prefixed(&dir, "moss").unwrap_err();
    assert!(err.contains("moss_normal.png"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sets_save_and_reload() {
    let dir = tmp("save");
    let defs = builtin_material_defs();
    let maps = bake_pbr_texture_maps(defs.iter().find(|d| d.slug == "brick").unwrap(), 64);
    let mut set = PbrSet::from(&maps);
    assert_eq!((set.albedo.width, set.albedo.height), (64, 64));
    assert_eq!(set.albedo.rgba, maps.albedo_rgba);
    assert_eq!(set.normal.as_ref().unwrap().rgba, maps.normal_rgba);
    assert_eq!(set.orm.as_ref().unwrap().rgba, maps.orm_rgba);
    assert_eq!((set.normal_convention, set.upright, set.height.is_none()), (NormalConvention::DirectX, false, true));

    let names: Vec<&str> = set.encode_png().unwrap().iter().map(|f| f.0).collect();
    assert_eq!(names, ["albedo.png", "normal.png", "orm.png"]);

    let samples: Vec<u16> = (0..12u32 * 6).map(|i| (i * 900) as u16).collect();
    set.height = Some(HeightMap::from_u16(12, 6, &samples));
    set.save_dir(&dir.join("out")).unwrap();
    let back = PbrSet::load_dir(&dir.join("out")).unwrap();
    assert_eq!(back.albedo, set.albedo);
    assert_eq!(back.normal, set.normal);
    assert_eq!(back.orm, set.orm);
    assert_eq!(back.height, set.height);

    // From encoded bytes.
    let files = set.encode_png().unwrap();
    let enc = PbrSet::from_encoded(&files[0].1, Some(&files[1].1), None).unwrap();
    assert_eq!(enc.albedo, set.albedo);
    assert_eq!(enc.normal, set.normal);
    assert!(enc.orm.is_none());
    assert!(PbrSet::from_encoded(&files[0].1, Some(b"junk"), None).unwrap_err().starts_with("normal:"));
    assert!(PbrSet::from_encoded(b"junk", None, None).unwrap_err().starts_with("albedo:"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn check_rejects_malformed_sets() {
    let ok = AtlasImage::new(4, 4);
    PbrSet::new(ok.clone()).check().unwrap();

    let short = AtlasImage { width: 4, height: 4, rgba: vec![0; 10] };
    assert!(PbrSet::new(short.clone()).check().unwrap_err().contains("albedo"));
    assert!(PbrSet::new(short.clone()).encode_png().is_err());
    assert!(PbrSet::new(AtlasImage { width: 0, height: 4, rgba: Vec::new() }).check().is_err());

    let mut set = PbrSet::new(ok.clone());
    set.orm = Some(short);
    assert!(set.check().unwrap_err().contains("orm"));

    let mut set = PbrSet::new(ok.clone());
    set.height = Some(HeightMap { width: 4, height: 4, values: vec![0.5; 15] });
    assert!(set.check().unwrap_err().contains("height"));
    set.height = Some(HeightMap { width: 2, height: 2, values: vec![0.0, f32::NAN, 0.0, 0.0] });
    assert!(set.check().unwrap_err().contains("non-finite"));
    // Maps may differ in size from the albedo.
    set.height = Some(HeightMap { width: 2, height: 2, values: vec![0.25; 4] });
    set.normal = Some(AtlasImage::new(8, 2));
    set.check().unwrap();
}
