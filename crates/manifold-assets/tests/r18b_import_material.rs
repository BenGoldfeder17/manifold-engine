//! R18b: `import_material_maps` packing, conflicts, slot defaults, emission mask, force flag,
//! input validation, auto sizing, and 2048x2048 wall-time benchmark.

use manifold_assets::forge::{MaterialImport, import_material_maps};
use manifold_assets::{AtlasImage, CustomSlotMeta, NormalConvention, builtin_material_defs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("manifold_r18b_{tag}_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_solid_png(path: &Path, w: u32, h: u32, rgba: [u8; 4]) {
    let img = AtlasImage { width: w, height: h, rgba: rgba.repeat((w * h) as usize) };
    std::fs::write(path, img.encode_png().expect("encode png")).expect("write png");
}

fn read_png_rgba(path: &Path) -> (u32, u32, Vec<u8>) {
    let img = image::open(path).expect("open written png").to_rgba8();
    let (w, h) = img.dimensions();
    (w, h, img.into_raw())
}

#[test]
fn separate_maps_are_packed() {
    let dir = fresh_temp_dir("separate");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let assets = dir.join("assets");

    let alb = src.join("stone_albedo.png");
    let nrm = src.join("stone_normal_gl.png");
    let rough = src.join("stone_rough.png");
    let ao = src.join("stone_ao.png");
    let metal = src.join("stone_metal.png");

    write_solid_png(&alb, 64, 64, [128, 128, 128, 200]);
    write_solid_png(&nrm, 64, 64, [171, 128, 247, 255]);
    write_solid_png(&rough, 64, 64, [51, 9, 9, 255]);
    write_solid_png(&ao, 64, 64, [204, 7, 7, 255]);
    write_solid_png(&metal, 64, 64, [255, 0, 0, 255]);

    let mut req = MaterialImport::new("concrete", &alb);
    req.normal = Some((nrm.clone(), NormalConvention::OpenGl));
    req.ao = Some(ao.clone());
    req.roughness_map = Some(rough.clone());
    req.metallic_map = Some(metal.clone());
    req.size = Some(256);

    let rep = import_material_maps(&assets, &req).expect("import separate maps");
    assert_eq!(rep.slot, "concrete");
    assert_eq!(rep.size, 256);
    assert_eq!(rep.written.len(), 4);
    for p in &rep.written {
        assert!(p.is_file(), "missing written file {}", p.display());
    }
    assert!(rep.notes.len() >= 5, "expected a note per input, got {:?}", rep.notes);

    let custom = assets.join("textures/custom");
    let (aw, ah, a_raw) = read_png_rgba(&custom.join("concrete_albedo.png"));
    assert_eq!((aw, ah), (256, 256));
    assert!(
        (a_raw[0] as i32 - 128).abs() <= 1 && (a_raw[1] as i32 - 128).abs() <= 1 && (a_raw[2] as i32 - 128).abs() <= 1
    );
    assert!((a_raw[3] as i32 - 200).abs() <= 1, "alpha {}", a_raw[3]);

    let (ow, oh, o_raw) = read_png_rgba(&custom.join("concrete_orm.png"));
    assert_eq!((ow, oh), (256, 256));
    assert!((o_raw[0] as i32 - 204).abs() <= 1, "ao {}", o_raw[0]);
    assert!((o_raw[1] as i32 - 51).abs() <= 1, "rough {}", o_raw[1]);
    assert!((o_raw[2] as i32 - 255).abs() <= 1, "metal {}", o_raw[2]);
    assert_eq!(o_raw[3], 0, "emission mask alpha {}", o_raw[3]);

    let (nw, nh, n_raw) = read_png_rgba(&custom.join("concrete_normal.png"));
    assert_eq!((nw, nh), (256, 256));
    let nx = n_raw[0] as f32 / 255.0 * 2.0 - 1.0;
    let ny = n_raw[1] as f32 / 255.0 * 2.0 - 1.0;
    let nz = n_raw[2] as f32 / 255.0 * 2.0 - 1.0;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    assert!((len - 1.0).abs() <= 0.02, "decoded normal not unit length: len={len} ({nx}, {ny}, {nz})");

    let meta_raw = std::fs::read_to_string(custom.join("concrete.toml")).expect("read side-car");
    let meta: CustomSlotMeta = toml::from_str(&meta_raw).expect("parse side-car");
    assert_eq!(meta.normal_convention, NormalConvention::OpenGl);
    assert_eq!(meta.scale, 1.0);
    assert!(meta.source.contains("stone_albedo.png"), "source: {}", meta.source);
    assert!(meta.source.contains("stone_normal_gl.png"), "source: {}", meta.source);
    assert!(meta.source.contains("stone_ao.png"), "source: {}", meta.source);
    assert!(meta.source.contains("stone_rough.png"), "source: {}", meta.source);
    assert!(meta.source.contains("stone_metal.png"), "source: {}", meta.source);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn orm_and_channel_maps_conflict() {
    let dir = fresh_temp_dir("conflict");
    let alb = dir.join("a.png");
    let orm = dir.join("orm.png");
    let ao = dir.join("ao.png");
    write_solid_png(&alb, 16, 16, [128, 128, 128, 255]);
    write_solid_png(&orm, 16, 16, [255, 128, 0, 255]);
    write_solid_png(&ao, 16, 16, [200, 200, 200, 255]);
    let assets = dir.join("assets");

    let mut req = MaterialImport::new("concrete", &alb);
    req.orm = Some(orm);
    req.ao = Some(ao);
    let err = import_material_maps(&assets, &req).unwrap_err();
    assert!(err.contains("orm"), "unexpected error: {err}");
    assert!(!assets.join("textures/custom").exists(), "nothing should be written on conflict");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn defaults_follow_the_slot() {
    let dir = fresh_temp_dir("defaults");
    let alb = dir.join("a.png");
    write_solid_png(&alb, 32, 32, [140, 140, 140, 255]);
    let assets = dir.join("assets");

    let req = MaterialImport::new("concrete", &alb);
    let rep = import_material_maps(&assets, &req).expect("import albedo only");
    assert_eq!(rep.size, 256);

    let concrete = builtin_material_defs().into_iter().find(|m| m.slug == "concrete").unwrap();
    let exp_r = (concrete.roughness * 255.0).round() as u8;
    let exp_m = (concrete.metallic * 255.0).round() as u8;

    let custom = assets.join("textures/custom");
    let (_, _, orm) = read_png_rgba(&custom.join("concrete_orm.png"));
    assert_eq!(&orm[0..4], &[255, exp_r, exp_m, 0]);
    let (_, _, nrm) = read_png_rgba(&custom.join("concrete_normal.png"));
    assert_eq!(&nrm[0..4], &[128, 128, 255, 255]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn emission_mask_and_colour() {
    let dir = fresh_temp_dir("emission");
    let alb = dir.join("a.png");
    let mask = dir.join("mask.png");
    write_solid_png(&alb, 16, 16, [100, 100, 100, 255]);
    let mut mask_rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16usize {
        for x in 0..16usize {
            let o = (y * 16 + x) * 4;
            let v = if x < 8 { 255u8 } else { 0u8 };
            mask_rgba[o..o + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    std::fs::write(&mask, AtlasImage { width: 16, height: 16, rgba: mask_rgba }.encode_png().unwrap()).unwrap();
    let assets = dir.join("assets");

    let mut req = MaterialImport::new("concrete", &alb);
    req.emissive = [1.0, 0.5, 0.0];
    req.emission_mask = Some(mask);
    import_material_maps(&assets, &req).expect("import emissive");

    let custom = assets.join("textures/custom");
    let (w, _, orm) = read_png_rgba(&custom.join("concrete_orm.png"));
    let left_a = orm[((128 * w + 32) * 4 + 3) as usize];
    let right_a = orm[((128 * w + 224) * 4 + 3) as usize];
    assert_eq!(left_a, 255);
    assert_eq!(right_a, 0);

    let meta: CustomSlotMeta = toml::from_str(&std::fs::read_to_string(custom.join("concrete.toml")).unwrap()).unwrap();
    assert_eq!(meta.emissive, [1.0, 0.5, 0.0]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn existing_files_need_force() {
    let dir = fresh_temp_dir("force");
    let alb1 = dir.join("a1.png");
    let alb2 = dir.join("a2.png");
    write_solid_png(&alb1, 16, 16, [60, 70, 80, 255]);
    write_solid_png(&alb2, 16, 16, [200, 210, 220, 255]);
    let assets = dir.join("assets");

    import_material_maps(&assets, &MaterialImport::new("concrete", &alb1)).expect("first import");
    let custom = assets.join("textures/custom");
    let before = std::fs::read(custom.join("concrete_albedo.png")).unwrap();

    let req2 = MaterialImport::new("concrete", &alb2);
    assert!(import_material_maps(&assets, &req2).is_err(), "second import without force must fail");
    let unchanged = std::fs::read(custom.join("concrete_albedo.png")).unwrap();
    assert_eq!(before, unchanged, "failed import must leave first files byte-identical");

    let mut req2_force = MaterialImport::new("concrete", &alb2);
    req2_force.force = true;
    import_material_maps(&assets, &req2_force).expect("force import");
    let (_, _, after_raw) = read_png_rgba(&custom.join("concrete_albedo.png"));
    assert!((after_raw[0] as i32 - 200).abs() <= 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_input() {
    let dir = fresh_temp_dir("bad");
    let alb = dir.join("a.png");
    write_solid_png(&alb, 16, 16, [128, 128, 128, 255]);
    let assets = dir.join("assets");

    // Unknown slot
    assert!(import_material_maps(&assets, &MaterialImport::new("not_a_real_slot_xyz", &alb)).is_err());
    // Missing file
    assert!(import_material_maps(&assets, &MaterialImport::new("concrete", dir.join("missing.png"))).is_err());
    // Bad size
    let mut r = MaterialImport::new("concrete", &alb);
    r.size = Some(300);
    assert!(import_material_maps(&assets, &r).is_err());
    // Out-of-range roughness
    let mut r = MaterialImport::new("concrete", &alb);
    r.roughness = Some(1.5);
    assert!(import_material_maps(&assets, &r).is_err());
    // Out-of-range scale
    let mut r = MaterialImport::new("concrete", &alb);
    r.scale = 2.0;
    assert!(import_material_maps(&assets, &r).is_err());
    // NaN emissive
    let mut r = MaterialImport::new("concrete", &alb);
    r.emissive = [f32::NAN, 0.0, 0.0];
    assert!(import_material_maps(&assets, &r).is_err());

    assert!(!assets.join("textures/custom").exists(), "no files may be written on invalid input");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn auto_size() {
    let dir = fresh_temp_dir("autosize");

    // 600 x 600 -> 512
    let a600 = dir.join("a600.png");
    write_solid_png(&a600, 600, 600, [120, 120, 120, 255]);
    let rep = import_material_maps(&dir.join("out1"), &MaterialImport::new("concrete", &a600)).unwrap();
    assert_eq!(rep.size, 512);
    assert!(rep.notes.iter().any(|n| n.contains("256x256")));

    // 4000 x 3000 -> 2048 with stretched note
    let a4k = dir.join("a4k.png");
    write_solid_png(&a4k, 4000, 3000, [120, 120, 120, 255]);
    let rep = import_material_maps(&dir.join("out2"), &MaterialImport::new("concrete", &a4k)).unwrap();
    assert_eq!(rep.size, 2048);
    assert!(rep.notes.iter().any(|n| n.contains("stretched")), "expected stretched note: {:?}", rep.notes);

    // 100 x 100 -> 256
    let a100 = dir.join("a100.png");
    write_solid_png(&a100, 100, 100, [120, 120, 120, 255]);
    let rep = import_material_maps(&dir.join("out3"), &MaterialImport::new("concrete", &a100)).unwrap();
    assert_eq!(rep.size, 256);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "R18b wall-time benchmark for 2048x2048 four-map set; run in --release with -- --ignored --nocapture"]
fn import_2048_four_maps_timing() {
    let dir = fresh_temp_dir("bench2048");
    let alb = dir.join("alb.png");
    let nrm = dir.join("nrm.png");
    let rgh = dir.join("rgh.png");
    let ao = dir.join("ao.png");
    write_solid_png(&alb, 2048, 2048, [160, 140, 120, 255]);
    write_solid_png(&nrm, 2048, 2048, [145, 118, 250, 255]);
    write_solid_png(&rgh, 2048, 2048, [180, 180, 180, 255]);
    write_solid_png(&ao, 2048, 2048, [230, 230, 230, 255]);

    let mut req = MaterialImport::new("concrete", &alb);
    req.normal = Some((nrm, NormalConvention::OpenGl));
    req.roughness_map = Some(rgh);
    req.ao = Some(ao);
    req.size = Some(2048);

    let t0 = Instant::now();
    let rep = import_material_maps(&dir.join("assets"), &req).expect("2048 import");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("R18b 2048x2048 four-map import: {ms:.1} ms (size={}, files={})", rep.size, rep.written.len());
    let _ = std::fs::remove_dir_all(&dir);
}
