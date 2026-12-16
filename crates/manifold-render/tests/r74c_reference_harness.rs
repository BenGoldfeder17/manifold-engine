//! GPU integration tests for the R74c reference harness: primary-hit G-buffer alignment,
//! sky-dome capture accuracy, and end-to-end report + file emission.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, SkySettings};
use manifold_render::fixtures::{FixtureId, fixture};
use manifold_render::reference::{
    CAPTURE_FACE_SIZE, CompareInput, EngineUnits, GPU_PRIMARY_RANGE, GpuCompareConfig, PixelFilter, RefCamera,
    RefConfig, RefCrop, RefEnvironment, RefPose, build_valid_mask, capture_sky_gpu, compare, luminance,
    ref_scene_from_pose, ref_sun_from_settings, render_gpu_linear, render_reference, write_diff_png, write_pfm,
    write_pfm_grey, write_png_preview,
};
use manifold_render::{RayQuality, test_support};
use std::fs;

#[test]
fn reference_primary_hits_match_gpu_gbuffer() {
    let Some(ctx) = test_support::physical_context_or_skip("reference_primary_hits_match_gpu_gbuffer") else {
        return;
    };

    let size = (128u32, 72u32);
    let crop = RefCrop { x: 16, y: 8, w: 96, h: 56 };
    let units = EngineUnits::default();

    for fid in [FixtureId::Portals, FixtureId::Meshes] {
        let fix = fixture(fid);
        let pose = RefPose::from_fixture(&fix);
        let gpu = render_gpu_linear(
            &ctx,
            &pose,
            &GpuCompareConfig { size, quality: RayQuality::High, frames: 1, ..GpuCompareConfig::default() },
        )
        .expect("render_gpu_linear");

        let translated = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate");
        let cam = RefCamera::new(pose.camera, size.0, size.1);
        let cfg = RefConfig {
            spp: 1,
            max_bounces: 0,
            primary_range: GPU_PRIMARY_RANGE,
            pixel_filter: PixelFilter::Centre,
            threads: 4,
            ..RefConfig::default()
        };
        let ref_img = render_reference(&translated.scene, &cam, crop, &cfg).expect("render_reference");

        let mut agree = 0usize;
        let total = (crop.w * crop.h) as usize;
        for row in 0..crop.h {
            for col in 0..crop.w {
                let aov = &ref_img.aov[(row * crop.w + col) as usize];
                let gb = gpu.gbuffer.at(crop.x + col, crop.y + row);
                let dt = (aov.t - gb.t).abs();
                let tol = 1.0e-3 * aov.t.max(1.0);
                if aov.surf == gb.surf && aov.cell == gb.cell && dt <= tol {
                    agree += 1;
                }
            }
        }
        let frac = agree as f64 / total as f64;
        eprintln!("primary hit agreement on {}: {agree}/{total} ({:.3}%)", fid.name(), frac * 100.0);
        assert!(frac >= 0.995, "{}: agreement {:.4}% < 99.5%", fid.name(), frac * 100.0);
    }
}

#[test]
fn sky_capture_matches_gpu_sky_pixels() {
    let Some(ctx) = test_support::physical_context_or_skip("sky_capture_matches_gpu_sky_pixels") else {
        return;
    };

    let fix = fixture(FixtureId::CourtyardSun);
    let pose = RefPose::from_fixture(&fix);
    let size = (160u32, 90u32);
    let gpu = render_gpu_linear(
        &ctx,
        &pose,
        &GpuCompareConfig { size, quality: RayQuality::High, frames: 2, ..GpuCompareConfig::default() },
    )
    .expect("render_gpu_linear courtyard");
    let eq = capture_sky_gpu(&ctx, &pose.sky, pose.time_secs, CAPTURE_FACE_SIZE).expect("capture_sky_gpu");

    let cam = RefCamera::new(pose.camera, size.0, size.1);
    let sun = ref_sun_from_settings(&pose.sky);
    let cos_2deg = 2.0_f32.to_radians().cos();

    let mut errs = Vec::new();
    for y in 0..size.1 {
        for x in 0..size.0 {
            let gb = gpu.gbuffer.at(x, y);
            if gb.surf != 12 {
                continue;
            }
            let dir = cam.ray_dir(x as f32 + 0.5, y as f32 + 0.5);
            if let Some(s) = sun {
                let mu = dir[0] * s.dir_root[0] + dir[1] * s.dir_root[1] + dir[2] * s.dir_root[2];
                if mu > cos_2deg {
                    continue;
                }
            }
            let g_rad = gpu.radiance[(y * size.0 + x) as usize];
            let c_rad = eq.lookup(dir);
            let gy = luminance(g_rad);
            let cy = luminance(c_rad);
            let rel = (gy - cy).abs() / cy.max(1.0e-5);
            errs.push(rel);
        }
    }
    assert!(errs.len() >= 100, "expected >= 100 sky pixels, got {}", errs.len());
    errs.sort_by(|a, b| a.total_cmp(b));
    let median = errs[errs.len() / 2];
    let p95 = errs[(errs.len() * 95) / 100];
    eprintln!(
        "sky_capture_matches_gpu_sky_pixels ({} sky px): median={:.3}%, p95={:.3}%",
        errs.len(),
        median * 100.0,
        p95 * 100.0
    );
    assert!(median <= 0.03, "median sky rel error {:.4} > 3%", median);
    assert!(p95 <= 0.10, "p95 sky rel error {:.4} > 10%", p95);
}

#[test]
fn harness_runs_end_to_end() {
    let Some(ctx) = test_support::physical_context_or_skip("harness_runs_end_to_end") else {
        return;
    };

    let fix = fixture(FixtureId::RoomLights);
    let pose = RefPose::from_fixture(&fix);
    let size = (160u32, 90u32);
    let crop = RefCrop { x: 48, y: 27, w: 64, h: 36 };

    let mut units = EngineUnits::default();
    // Vouch constant materials (with ceiling emission substituting for the ignored Stage-A
    // luminaires) so room surfaces are valid and non-black for the end-to-end metrics check.
    for slot in &mut units.cell_constants {
        *slot = Some(manifold_render::reference::RefConstMaterial::physical([0.5, 0.5, 0.5], 0.8, 0.0));
    }
    units.cell_constants[mat::CEIL_TILE as usize] = Some(manifold_render::reference::RefConstMaterial {
        base_color: [0.7, 0.7, 0.7],
        roughness: 0.9,
        metallic: 0.0,
        emission: [200.0, 190.0, 175.0],
        model: manifold_render::reference::BsdfModel::Physical,
    });
    let translated = ref_scene_from_pose(&pose, RefEnvironment::Black, &units).expect("translate");
    let cam = RefCamera::new(pose.camera, size.0, size.1);
    let ref_cfg = RefConfig { spp: 8, primary_range: GPU_PRIMARY_RANGE, threads: 4, ..RefConfig::default() };
    let ref_img = render_reference(&translated.scene, &cam, crop, &ref_cfg).expect("render_reference");

    let gpu = render_gpu_linear(
        &ctx,
        &pose,
        &GpuCompareConfig { size, quality: RayQuality::High, frames: 4, ..GpuCompareConfig::default() },
    )
    .expect("render_gpu_linear");

    let mut gpu_crop = Vec::with_capacity((crop.w * crop.h) as usize);
    for row in 0..crop.h {
        let off = ((crop.y + row) * gpu.width + crop.x) as usize;
        gpu_crop.extend_from_slice(&gpu.radiance[off..off + crop.w as usize]);
    }
    let (valid, misaligned) = build_valid_mask(&ref_img, &gpu.radiance, &gpu.saturated, &gpu.gbuffer);
    let cmp_in = CompareInput {
        width: crop.w,
        height: crop.h,
        test: &gpu_crop,
        reference: &ref_img.radiance,
        ref_variance: Some(&ref_img.variance),
        valid: &valid,
    };
    let mut rep = compare(&cmp_in, gpu.pre_exposure, &[], None);
    rep.misaligned_pixels = misaligned;

    assert!(rep.valid_pixels > 0, "expected valid_pixels > 0");
    assert!(rep.mare.is_finite(), "mare must be finite: {}", rep.mare);
    assert!(rep.mare_rgb.iter().all(|v| v.is_finite()), "mare_rgb must be finite: {:?}", rep.mare_rgb);
    assert!(rep.hf_ratio.is_finite(), "hf_ratio must be finite: {}", rep.hf_ratio);
    assert!(rep.ssim.is_finite(), "ssim must be finite: {}", rep.ssim);

    let out_dir = std::env::temp_dir().join(format!("manifold_r74c_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    fs::create_dir_all(&out_dir).expect("create e2e dir");

    write_pfm(&out_dir.join("reference.pfm"), crop.w, crop.h, &ref_img.radiance).expect("ref pfm");
    write_pfm_grey(&out_dir.join("reference_var.pfm"), crop.w, crop.h, &ref_img.variance).expect("var pfm");
    write_png_preview(&out_dir.join("reference.png"), crop.w, crop.h, &ref_img.radiance, gpu.pre_exposure, None)
        .expect("ref png");
    write_pfm(&out_dir.join("gpu.pfm"), crop.w, crop.h, &gpu_crop).expect("gpu pfm");
    write_png_preview(&out_dir.join("gpu.png"), crop.w, crop.h, &gpu_crop, gpu.pre_exposure, None).expect("gpu png");
    write_diff_png(&out_dir.join("diff.png"), crop.w, crop.h, &gpu_crop, &ref_img.radiance, &valid).expect("diff png");

    for name in [
        "reference.pfm",
        "reference_var.pfm",
        "reference.png",
        "gpu.pfm",
        "gpu.png",
        "diff.png",
    ] {
        let p = out_dir.join(name);
        assert!(p.is_file() && fs::metadata(&p).unwrap().len() > 0, "missing output {}", p.display());
    }
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
#[ignore = "R74c verification measurement of GPU sun disc radiance vs RefSun::radiance"]
fn r74c_sun_disc_measurement() {
    let Some(ctx) = test_support::physical_context_or_skip("r74c_sun_disc_measurement") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(1, 1, -1000.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CONCRETE, true, 0);
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta::default());
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let reg = manifold_assets::AssetRegistry::empty();

    let sky = SkySettings {
        enabled: true,
        sun_dir: [0.0, 0.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        sun_angular_radius: 0.00465,
        ..SkySettings::default()
    };
    let sun = ref_sun_from_settings(&sky).expect("sun");
    let cam = Camera {
        cell: 0,
        pos: [0.5, 0.5, 1.0],
        yaw: 0.0,
        pitch: std::f32::consts::FRAC_PI_2,
        fov_y: 1.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = RefPose {
        world: &world,
        cells: &cells,
        meshes: None,
        registry: &reg,
        camera: cam,
        sky,
        dynamic_lights: &[],
        light_color: [1.0; 3],
        time_secs: 0.0,
    };
    let gpu = render_gpu_linear(
        &ctx,
        &pose,
        &GpuCompareConfig {
            size: (64, 64),
            quality: RayQuality::High,
            ev100: 20.0,
            frames: 2,
            ..GpuCompareConfig::default()
        },
    )
    .expect("gpu sun disc");
    let ref_cam = RefCamera::new(cam, 64, 64);
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for y in 0..64 {
        for x in 0..64 {
            let d = ref_cam.ray_dir(x as f32 + 0.5, y as f32 + 0.5);
            if d[2] >= sky.sun_angular_radius.cos() {
                let c = gpu.radiance[(y * 64 + x) as usize];
                sum[0] += f64::from(c[0]);
                sum[1] += f64::from(c[1]);
                sum[2] += f64::from(c[2]);
                n += 1;
            }
        }
    }
    let gpu_mean = [
        (sum[0] / n.max(1) as f64) as f32,
        (sum[1] / n.max(1) as f64) as f32,
        (sum[2] / n.max(1) as f64) as f32,
    ];
    let ratio = luminance(gpu_mean) / luminance(sun.radiance);
    eprintln!(
        "r74c sun disc (fov 1 deg, EV100 20, {n} disc px): gpu_mean={gpu_mean:?} cd/m2, ref_sun={:?} cd/m2, ratio={ratio:.4e}",
        sun.radiance
    );
}
