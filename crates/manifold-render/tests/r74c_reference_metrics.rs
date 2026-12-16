//! CPU-only tests for R74c metrics, PFM I/O, sky-capture resampling, and pose translation.

use manifold_assets::math::srgb_to_linear;
use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::rng::Rng;
use manifold_core::world::{LevelMeta, SkySettings};
use manifold_render::reference::{
    CompareInput, ENGINE_DYN_CD_PER_UNIT, ENGINE_LEGACY_EMIT_SCALE, ENGINE_MESH_EMISSIVE_NITS, ENGINE_SPOT_BAND,
    ENGINE_STYL_TO_NITS, EngineUnits, RefConstMaterial, RefCrop, RefEnvironment, RefLight, RefPose, RefSun, box3,
    compare, equirect_from_faces, hf_energy, mare_box3, mask_sun, read_pfm, ref_lights_from_dynamic,
    ref_overrides_from_registry, ref_scene_from_pose, ref_sun_from_settings, ssim_tonemapped, write_pfm,
    write_pfm_grey,
};
use manifold_render::{DynamicLightInput, FrameScene, STYL_TO_NITS};
use std::fs;
use std::path::Path;

fn fresh_temp_path(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_r74c_{}_{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn pfm_round_trip_is_exact() {
    let dir = fresh_temp_path("pfm");
    let (w, h) = (5u32, 3u32);
    let mut rgb = Vec::with_capacity((w * h) as usize);
    let mut grey = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (y * w + x) as f32 * 1.25 + 0.125;
            let g = (x as f32 + 1.0) * 100.5;
            let b = (y as f32 + 0.5) * 0.001_23;
            rgb.push([r, g, b]);
            grey.push(r * 0.5 + 0.25);
        }
    }

    let rgb_path = dir.join("rgb.pfm");
    write_pfm(&rgb_path, w, h, &rgb).expect("write_pfm");
    let (rw, rh, rrgb) = read_pfm(&rgb_path).expect("read_pfm rgb");
    assert_eq!((rw, rh), (w, h));
    for (i, (a, b)) in rgb.iter().zip(&rrgb).enumerate() {
        for ch in 0..3 {
            assert_eq!(a[ch].to_bits(), b[ch].to_bits(), "rgb pixel {i}[{ch}] bit mismatch");
        }
    }

    // Verify bottom-to-top row layout directly in raw bytes: first stored row is y = h - 1.
    let raw = fs::read(&rgb_path).expect("read raw pfm");
    let header_end = raw.iter().enumerate().filter(|&(_, &b)| b == b'\n').nth(2).expect("3 header lines").0 + 1;
    let first_r = f32::from_le_bytes(raw[header_end..header_end + 4].try_into().unwrap());
    let bottom_left = rgb[((h - 1) * w) as usize][0];
    assert_eq!(first_r.to_bits(), bottom_left.to_bits(), "first PFM data row must be bottom row");

    // Grey round-trip expands to [v, v, v] with exact bits.
    let grey_path = dir.join("grey.pfm");
    write_pfm_grey(&grey_path, w, h, &grey).expect("write_pfm_grey");
    let (gw, gh, grgb) = read_pfm(&grey_path).expect("read_pfm grey");
    assert_eq!((gw, gh), (w, h));
    for (i, (&g, got)) in grey.iter().zip(&grgb).enumerate() {
        for (ch, &val) in got.iter().enumerate() {
            assert_eq!(val.to_bits(), g.to_bits(), "grey pixel {i}[{ch}] bit mismatch");
        }
    }

    // Big-endian (+1.0 scale) file reads back cleanly.
    let be_path = dir.join("be.pfm");
    let mut be_bytes = b"Pf\n2 1\n1.0\n".to_vec();
    be_bytes.extend_from_slice(&3.5f32.to_be_bytes());
    be_bytes.extend_from_slice(&7.25f32.to_be_bytes());
    fs::write(&be_path, &be_bytes).expect("write be");
    let (bw, bh, bpix) = read_pfm(&be_path).expect("read be");
    assert_eq!((bw, bh), (2, 1));
    assert_eq!(bpix[0][0], 3.5);
    assert_eq!(bpix[1][0], 7.25);

    // Invalid files return Err.
    let bad_magic = dir.join("bad_magic.pfm");
    fs::write(&bad_magic, b"P6\n1 1\n-1.0\n\x00\x00\x00\x00").unwrap();
    assert!(read_pfm(&bad_magic).is_err());

    let zero_size = dir.join("zero.pfm");
    fs::write(&zero_size, b"PF\n0 4\n-1.0\n").unwrap();
    assert!(read_pfm(&zero_size).is_err());

    let short_data = dir.join("short.pfm");
    fs::write(&short_data, b"PF\n2 2\n-1.0\n\x00\x00\x00\x00").unwrap();
    assert!(read_pfm(&short_data).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mare_identical_zero_and_scaled_equals_scale() {
    let (w, h) = (12u32, 12u32);
    let mut reference = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = 10.0 + (x + y) as f32 * 0.5;
            reference.push([v, v * 0.8, v * 1.2]);
        }
    }
    let valid = vec![true; (w * h) as usize];

    let same = CompareInput {
        width: w,
        height: h,
        test: &reference,
        reference: &reference,
        ref_variance: None,
        valid: &valid,
    };
    assert_eq!(mare_box3(&same), 0.0);

    let scaled: Vec<[f32; 3]> = reference.iter().map(|c| [c[0] * 1.1, c[1] * 1.1, c[2] * 1.1]).collect();
    let cmp_scaled =
        CompareInput { width: w, height: h, test: &scaled, reference: &reference, ref_variance: None, valid: &valid };
    let m = mare_box3(&cmp_scaled);
    assert!((m - 0.1).abs() <= 1.0e-6, "scaled mare={m} (expected 0.1)");

    // Mask out a single pixel (5, 5) and corrupt it heavily: neither (5, 5) nor any of its 8
    // neighbours (whose 3x3 window touches (5, 5)) should count toward MARE.
    let mut valid_masked = valid.clone();
    let mut corrupted = scaled.clone();
    let bad_idx = (5 * w + 5) as usize;
    valid_masked[bad_idx] = false;
    corrupted[bad_idx] = [1.0e9, 1.0e9, 1.0e9];
    let cmp_masked = CompareInput {
        width: w,
        height: h,
        test: &corrupted,
        reference: &reference,
        ref_variance: None,
        valid: &valid_masked,
    };
    let m_masked = mare_box3(&cmp_masked);
    assert!((m_masked - 0.1).abs() <= 1.0e-6, "corrupted masked pixel leaked into mare={m_masked}");

    let rep = compare(&cmp_masked, 1.0, &[], None);
    // 10x10 interior = 100 pixels minus the 3x3 block touching (5,5) = 91 counted pixels.
    assert_eq!(rep.valid_pixels, 91);
    assert_eq!(rep.masked_pixels, 1);
}

#[test]
fn hf_ratio_detects_blur_and_corrects_noise() {
    let (w, h) = (64u32, 64u32);
    let n = (w * h) as usize;
    let valid = vec![true; n];

    // Checkerboard for identical and blur checks.
    let mut checker = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let v = if ((x / 2) + (y / 2)) % 2 == 0 { 20.0 } else { 5.0 };
            checker.push([v; 3]);
        }
    }
    let same =
        CompareInput { width: w, height: h, test: &checker, reference: &checker, ref_variance: None, valid: &valid };
    let (_, _, ratio_same) = hf_energy(&same);
    assert!((ratio_same - 1.0).abs() <= 1.0e-9, "identical hf ratio = {ratio_same}");

    let blurred = box3(&checker, w, h);
    let cmp_blur =
        CompareInput { width: w, height: h, test: &blurred, reference: &checker, ref_variance: None, valid: &valid };
    let (_, _, ratio_blur) = hf_energy(&cmp_blur);
    assert!(ratio_blur < 0.5, "blurred hf ratio = {ratio_blur} (expected < 0.5)");

    // Smooth-plus-edge signal with known Gaussian noise on the reference (Box-Muller via Rng).
    let (nw, nh) = (128u32, 128u32);
    let nn = (nw * nh) as usize;
    let nvalid = vec![true; nn];
    let mut clean = Vec::with_capacity(nn);
    for y in 0..nh {
        for x in 0..nw {
            let v = if ((x / 4) + (y / 4)) % 2 == 0 { 12.0 } else { 8.0 };
            clean.push([v; 3]);
        }
    }
    let sigma = 1.2f32;
    let var = sigma * sigma;
    let mut rng = Rng::new(0x74C0_BEEF_1234);
    let mut noisy = Vec::with_capacity(nn);
    for px in &clean {
        let u1 = rng.f32().max(1.0e-7);
        let u2 = rng.f32();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        let v = px[0] + sigma * z;
        noisy.push([v; 3]);
    }
    let variances = vec![var; nn];

    let cmp_uncorr =
        CompareInput { width: nw, height: nh, test: &clean, reference: &noisy, ref_variance: None, valid: &nvalid };
    let (_, _, ratio_uncorr) = hf_energy(&cmp_uncorr);
    assert!(ratio_uncorr < 0.8, "uncorrected noisy ratio = {ratio_uncorr} (expected < 0.8)");

    let cmp_corr = CompareInput {
        width: nw,
        height: nh,
        test: &clean,
        reference: &noisy,
        ref_variance: Some(&variances),
        valid: &nvalid,
    };
    let (_, _, ratio_corr) = hf_energy(&cmp_corr);
    assert!((ratio_corr - 1.0).abs() <= 0.10, "noise-corrected hf ratio = {ratio_corr} (expected within 10% of 1.0)");
}

#[test]
fn ssim_identical_is_one_and_noise_lowers_it() {
    let (w, h) = (32u32, 32u32);
    let n = (w * h) as usize;
    let valid = vec![true; n];
    let mut img = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let v = 100.0 + 40.0 * (x as f32 / w as f32) + 30.0 * (y as f32 / h as f32);
            img.push([v; 3]);
        }
    }
    let k = 1.0 / 200.0;
    let same = CompareInput { width: w, height: h, test: &img, reference: &img, ref_variance: None, valid: &valid };
    let s_same = ssim_tonemapped(&same, k);
    assert!((s_same - 1.0).abs() <= 1.0e-9, "identical ssim={s_same}");

    let mut rng = Rng::new(0x551A_74C0);
    let noisy: Vec<[f32; 3]> = img
        .iter()
        .map(|c| {
            let d = (rng.f32() - 0.5) * 180.0;
            [(c[0] + d).max(0.0); 3]
        })
        .collect();
    let cmp_noisy =
        CompareInput { width: w, height: h, test: &noisy, reference: &img, ref_variance: None, valid: &valid };
    let s_noisy = ssim_tonemapped(&cmp_noisy, k);
    assert!(s_noisy < 0.95, "noisy ssim={s_noisy} (expected < 0.95)");
}

#[test]
fn contact_error_ignores_a_global_scale() {
    let (w, h) = (16u32, 16u32);
    let n = (w * h) as usize;
    let valid = vec![true; n];
    let mut reference = vec![[100.0f32; 3]; n];
    // "under" region at [2..6, 2..6] has radiance 40; "open" region at [8..12, 8..12] has 100.
    for y in 2..6 {
        for x in 2..6 {
            reference[(y * w + x) as usize] = [40.0; 3];
        }
    }
    let regions = vec![
        ("under".to_string(), RefCrop { x: 2, y: 2, w: 4, h: 4 }),
        ("open".to_string(), RefCrop { x: 8, y: 8, w: 4, h: 4 }),
    ];

    // Global 2x scale -> contact_error = 0.
    let doubled: Vec<[f32; 3]> = reference.iter().map(|c| [c[0] * 2.0; 3]).collect();
    let cmp_double =
        CompareInput { width: w, height: h, test: &doubled, reference: &reference, ref_variance: None, valid: &valid };
    let rep_double = compare(&cmp_double, 0.01, &regions, Some((0, 1)));
    assert!(
        rep_double.contact_error.unwrap().abs() <= 1.0e-9,
        "global scale contact error = {:?}",
        rep_double.contact_error
    );

    // Darker "under" region in test only (30 instead of 40 -> ratio 0.30 vs 0.40 -> error 0.25).
    let mut darker = reference.clone();
    for y in 2..6 {
        for x in 2..6 {
            darker[(y * w + x) as usize] = [30.0; 3];
        }
    }
    let cmp_dark =
        CompareInput { width: w, height: h, test: &darker, reference: &reference, ref_variance: None, valid: &valid };
    let rep_dark = compare(&cmp_dark, 0.01, &regions, Some((0, 1)));
    let ce = rep_dark.contact_error.expect("contact error");
    assert!((ce - 0.25).abs() <= 1.0e-6, "contact_error={ce} (expected 0.25)");
}

#[test]
fn sun_from_settings() {
    let elev = 35.0_f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        sun_dir: [elev.cos(), 0.0, elev.sin()],
        sun_color: [1.0, 0.5, 0.25],
        sun_illuminance_lux: 100_000.0,
        sun_angular_radius: 0.00465,
        ..SkySettings::default()
    };
    let sun = ref_sun_from_settings(&sky).expect("enabled sun");
    let ill = sun.illuminance();
    assert!((ill - 100_000.0).abs() / 100_000.0 <= 1.0e-3, "illuminance={ill}");
    let r_g = sun.radiance[1] / sun.radiance[0];
    let r_b = sun.radiance[2] / sun.radiance[0];
    assert!((r_g - 0.5f32.powf(2.2)).abs() <= 1.0e-5, "g/r={r_g}");
    assert!((r_b - 0.25f32.powf(2.2)).abs() <= 1.0e-5, "b/r={r_b}");

    // Zero sun_dir -> straight up (+Z).
    let zero_dir = SkySettings { sun_dir: [0.0, 0.0, 0.0], ..sky };
    let sun_up = ref_sun_from_settings(&zero_dir).expect("zero dir -> +Z");
    assert_eq!(sun_up.dir_root, [0.0, 0.0, 1.0]);

    // Disabled sky, sun at/below horizon, zero lux -> None.
    assert!(ref_sun_from_settings(&SkySettings { enabled: false, ..sky }).is_none());
    assert!(ref_sun_from_settings(&SkySettings { sun_dir: [1.0, 0.0, 0.0], ..sky }).is_none());
    assert!(ref_sun_from_settings(&SkySettings { sun_dir: [0.5, 0.0, -0.2], ..sky }).is_none());
    assert!(ref_sun_from_settings(&SkySettings { sun_illuminance_lux: 0.0, ..sky }).is_none());
}

#[test]
fn dynamic_lights_translate() {
    let mut b = WorldBuilder::new();
    let _p = b.euclidean_room(2, 2, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let units = EngineUnits::default();

    let col = [1.0f32, 0.5, 0.25];
    let lights = vec![
        // 0: Point (spot_dir zero)
        DynamicLightInput {
            cell: 0,
            pos: [0.5, 0.5, 1.0],
            radius: 3.0,
            color: col,
            intensity: 2.0,
            spot_dir: [0.0, 0.0, 0.0],
            spot_cos: 0.8,
            ..DynamicLightInput::default()
        },
        // 1: Spot (spot_cos 0.8 -> cos_inner 0.92)
        DynamicLightInput {
            cell: 1,
            pos: [0.5, 0.5, 1.5],
            radius: 4.0,
            color: [1.0, 1.0, 1.0],
            intensity: 1.5,
            spot_dir: [0.0, 0.0, -2.0],
            spot_cos: 0.8,
            ..DynamicLightInput::default()
        },
        // 2: Spot direction with spot_cos 0.005 (<= 0.01) -> Point
        DynamicLightInput {
            cell: 2,
            pos: [0.5, 0.5, 1.0],
            radius: 2.0,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            spot_dir: [0.0, 0.0, -1.0],
            spot_cos: 0.005,
            ..DynamicLightInput::default()
        },
        // 3: Spot near 1 (spot_cos 0.9995 -> cos_outer 0.998 < cos_inner 0.999)
        DynamicLightInput {
            cell: 3,
            pos: [0.5, 0.5, 1.0],
            radius: 2.0,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            spot_dir: [1.0, 0.0, 0.0],
            spot_cos: 0.9995,
            ..DynamicLightInput::default()
        },
        // 4..7: four skipped lights (intensity, radius, NaN, out-of-range cell)
        DynamicLightInput {
            cell: 0,
            pos: [0.5, 0.5, 1.0],
            radius: 2.0,
            color: [1.0; 3],
            intensity: 1.0e-5,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            ..DynamicLightInput::default()
        },
        DynamicLightInput {
            cell: 0,
            pos: [0.5, 0.5, 1.0],
            radius: 0.04,
            color: [1.0; 3],
            intensity: 1.0,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            ..DynamicLightInput::default()
        },
        DynamicLightInput {
            cell: 0,
            pos: [f32::NAN, 0.5, 1.0],
            radius: 2.0,
            color: [1.0; 3],
            intensity: 1.0,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            ..DynamicLightInput::default()
        },
        DynamicLightInput {
            cell: 99,
            pos: [0.5, 0.5, 1.0],
            radius: 2.0,
            color: [1.0; 3],
            intensity: 1.0,
            spot_dir: [0.0; 3],
            spot_cos: 0.0,
            ..DynamicLightInput::default()
        },
    ];

    let mut warnings = Vec::new();
    let (out, skipped) = ref_lights_from_dynamic(&world, &lights, &units, &mut warnings);
    assert_eq!(skipped, 4);
    assert_eq!(out.len(), 4);
    assert!(
        warnings.iter().any(|w| w.contains("skipped 4")
            && w.contains("#4")
            && w.contains("#5")
            && w.contains("#6")
            && w.contains("#7")),
        "expected one skip warning naming #4..#7, got {warnings:?}"
    );

    match out[0] {
        RefLight::Point { intensity, .. } => {
            for ch in 0..3 {
                let want = srgb_to_linear(col[ch]) * 2.0 * ENGINE_DYN_CD_PER_UNIT;
                assert!((intensity[ch] - want).abs() / want <= 1.0e-5, "point ch {ch}: {} vs {want}", intensity[ch]);
            }
        }
        other => panic!("expected Point, got {other:?}"),
    }
    match out[1] {
        RefLight::Spot { dir, cos_outer, cos_inner, .. } => {
            assert_eq!(dir, [0.0, 0.0, -1.0]);
            assert!((cos_outer - 0.8).abs() < 1.0e-6);
            assert!((cos_inner - 0.92).abs() < 1.0e-6);
        }
        other => panic!("expected Spot, got {other:?}"),
    }
    assert!(matches!(out[2], RefLight::Point { .. }), "spot_cos 0.005 must become Point");
    match out[3] {
        RefLight::Spot { cos_outer, cos_inner, .. } => {
            assert!((cos_outer - 0.998).abs() < 1.0e-6);
            assert!((cos_inner - 0.999).abs() < 1.0e-6);
            assert!(cos_outer < cos_inner);
        }
        other => panic!("expected Spot, got {other:?}"),
    }

    // Validate through full `ref_scene_from_pose` (ensuring cos_outer < cos_inner passes RefScene::validate).
    let reg = AssetRegistry::empty();
    let pose = RefPose {
        world: &world,
        cells: &[],
        meshes: None,
        registry: &reg,
        camera: manifold_core::view::Camera::default(),
        sky: SkySettings::default(),
        dynamic_lights: &lights,
        light_color: FrameScene::default().light_color,
        time_secs: 0.0,
    };
    let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("validate translated lights");
    assert_eq!(tr.dynamic_lights_skipped, 4);
    assert_eq!(tr.scene.lights.len(), 4);
}

#[test]
fn overrides_translate_from_registry() {
    let mut reg = AssetRegistry::empty();
    let side = 256u32;
    let alb = AtlasImage { width: side, height: side, rgba: vec![200u8; (side * side * 4) as usize] };
    let nrm = AtlasImage { width: side, height: side, rgba: vec![128u8; (side * side * 4) as usize] };
    let orm = AtlasImage { width: side, height: side, rgba: vec![255u8; (side * side * 4) as usize] };

    let mut ov_p = MaterialOverride::new(alb.clone());
    ov_p.normal = Some(nrm.clone());
    ov_p.orm = Some(orm.clone());
    ov_p.scale = 0.5;
    ov_p.emissive = [1.0, 0.5, 0.0];
    ov_p.emissive_strength = 1.0;
    reg.set_material_override(mat::PLASTER, ov_p).expect("set override");

    let mut ov_b = MaterialOverride::new(alb);
    ov_b.normal = Some(nrm);
    ov_b.orm = Some(orm);
    ov_b.scale = 0.25;
    reg.set_material_override(mat::BRICK, ov_b).expect("set non-emissive override");
    // Manually test .a <= 0.5 on BRICK.
    reg.custom_pbr_emissive[mat::BRICK as usize] = [1.0, 1.0, 1.0, 0.5];

    let mut units = EngineUnits::default();
    units.cell_constants[mat::CONCRETE as usize] = Some(RefConstMaterial::lambert(0.4));

    let def_lc = FrameScene::default().light_color;
    let mut warnings = Vec::new();
    let ov_def = ref_overrides_from_registry(&reg, def_lc, &units, &mut warnings);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

    let plaster = ov_def[mat::PLASTER as usize].expect("plaster override");
    assert_eq!(plaster.side, 256);
    assert!((plaster.scale - 0.5).abs() < 1.0e-6);
    assert!(plaster.normal_y_down, "params.y == 0 -> DirectX (normal_y_down = true)");
    assert!(!plaster.upright);
    let em_raw = [1.0f32, 0.5, 0.0];
    for ch in 0..3 {
        let want = em_raw[ch] * def_lc[ch].powf(2.2) * 614.4;
        assert!((plaster.emission[ch] - want).abs() <= 1.0e-3, "def lc ch {ch}: {} vs {want}", plaster.emission[ch]);
    }

    // With light_color = [1, 1, 1]: emission = (1, 0.5, 0) * 614.4.
    let ov_white = ref_overrides_from_registry(&reg, [1.0, 1.0, 1.0], &units, &mut warnings);
    let plaster_w = ov_white[mat::PLASTER as usize].expect("plaster white");
    for ch in 0..3 {
        let want = em_raw[ch] * 614.4;
        assert!(
            (plaster_w.emission[ch] - want).abs() <= 1.0e-3,
            "white lc ch {ch}: {} vs {want}",
            plaster_w.emission[ch]
        );
    }

    // .a <= 0.5 -> zero emission.
    let brick = ov_def[mat::BRICK as usize].expect("brick override");
    assert_eq!(brick.emission, [0.0, 0.0, 0.0]);
    // Other ids remain None.
    assert!(ov_def[mat::CONCRETE as usize].is_none());

    // `cell_constants` fill procedural ids in `ref_scene_from_pose`.
    let mut b = WorldBuilder::new();
    let _p = b.euclidean_room(1, 1, 0.0, 2.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let pose = RefPose::from_world(&world, &[], &reg, manifold_core::view::Camera::default());
    let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate");
    assert_eq!(tr.scene.cell_materials[mat::CONCRETE as usize], Some(RefConstMaterial::lambert(0.4)));
    assert!(tr.scene.cell_materials[mat::CEIL_TILE as usize].is_none());
}

fn parse_wgsl_f32_const(src: &str, name: &str) -> Option<f32> {
    let prefix = format!("const {name}: f32 =");
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(&prefix) {
            let lit = rest.split(';').next()?.trim();
            if let Ok(v) = lit.parse::<f32>() {
                return Some(v);
            }
        }
    }
    None
}

#[test]
fn engine_units_match_shader_constants() {
    // Rust constants match `manifold_render::STYL_TO_NITS` and `EngineUnits::default()`.
    assert_eq!(ENGINE_STYL_TO_NITS, STYL_TO_NITS);
    assert_eq!(ENGINE_MESH_EMISSIVE_NITS, STYL_TO_NITS);
    let def = EngineUnits::default();
    assert!((def.legacy_mesh_emission_nits - ENGINE_LEGACY_EMIT_SCALE * ENGINE_STYL_TO_NITS).abs() <= 1.0e-4);
    assert!((def.legacy_mesh_emission_nits - 829.44).abs() <= 1.0e-3);
    assert_eq!(def.mesh_emission_nits, ENGINE_MESH_EMISSIVE_NITS);
    assert_eq!(def.override_emission_nits, ENGINE_STYL_TO_NITS);
    assert_eq!(def.dynamic_light_candela, ENGINE_DYN_CD_PER_UNIT);
    assert_eq!(def.spot_inner_offset, ENGINE_SPOT_BAND);

    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let checks = [
        ("shade_common.wgsl", "STYL_TO_NITS", ENGINE_STYL_TO_NITS),
        ("light_phys_lights.wgsl", "DYN_CD_PER_UNIT", ENGINE_DYN_CD_PER_UNIT),
    ];
    for (file, name, expected) in checks {
        let path = src_dir.join(file);
        match fs::read_to_string(&path).ok().and_then(|s| parse_wgsl_f32_const(&s, name)) {
            Some(found) => {
                let rel = (found - expected).abs() / expected.abs().max(1.0e-9);
                eprintln!("MATCH: {name} in {file} = {found} (ENGINE = {expected}, rel = {rel:.2e})");
                assert!(rel <= 1.0e-6, "{name} in {file} = {found} != {expected}");
            }
            None => {
                eprintln!("SKIPPED: {name} not in {file}");
            }
        }
    }
}

#[test]
fn equirect_from_faces_maps_directions() {
    let face_size = 16u32;
    let face_colors = [
        [10.0f32, 0.0, 0.0], // +x
        [20.0, 0.0, 0.0],    // -x
        [0.0, 30.0, 0.0],    // +y
        [0.0, 40.0, 0.0],    // -y
        [0.0, 0.0, 50.0],    // +z
        [0.0, 0.0, 60.0],    // -z
    ];
    let faces: [Vec<[f32; 3]>; 6] = std::array::from_fn(|i| vec![face_colors[i]; (face_size * face_size) as usize]);
    let eq = equirect_from_faces(&faces, face_size, (128, 64));

    let axes = [
        [1.0f32, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    for (i, (&axis, &want)) in axes.iter().zip(&face_colors).enumerate() {
        let got = eq.lookup(axis);
        for ch in 0..3 {
            assert!((got[ch] - want[ch]).abs() <= 1.0e-4, "axis {i} ch {ch}: got {} vs want {}", got[ch], want[ch]);
        }
    }

    // Constant cube -> constant equirect within 1e-6.
    let c_val = [3.5f32, 7.25, 11.75];
    let const_faces: [Vec<[f32; 3]>; 6] = std::array::from_fn(|_| vec![c_val; (face_size * face_size) as usize]);
    let const_eq = equirect_from_faces(&const_faces, face_size, (64, 32));
    for (i, px) in const_eq.texels.iter().enumerate() {
        for ch in 0..3 {
            assert!((px[ch] - c_val[ch]).abs() <= 1.0e-6, "const texel {i}[{ch}] = {} vs {}", px[ch], c_val[ch]);
        }
    }

    // `mask_sun` replaces bright disc texels by the surrounding ring mean.
    let mut masked = const_eq;
    let sun_dir = [1.0, 0.0, 0.0];
    let sun = RefSun::from_illuminance(sun_dir, 0.05, 100_000.0, [1.0, 1.0, 1.0]);
    // Spike the centre texel(s) near +x to 1e6.
    let mid_y = (masked.height / 2) as usize;
    let mid_x = (masked.width / 2) as usize;
    masked.texels[mid_y * masked.width as usize + mid_x] = [1.0e6; 3];
    mask_sun(&mut masked, &sun, 0.12);
    let after = masked.lookup(sun_dir);
    for ch in 0..3 {
        assert!((after[ch] - c_val[ch]).abs() <= 1.0e-3, "masked sun ch {ch} = {} vs {}", after[ch], c_val[ch]);
    }
}
