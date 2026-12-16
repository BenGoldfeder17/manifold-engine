//! Tests for R50b: far-field fogged sky radiance & horizon continuity, cylindrical `Backdrop`
//! compositing into the environment map (primary sky, reflections, SH, zero extra bindings),
//! direction-only motion vectors on `SURF_SKY` and `SURF_MISS`, and physical TSR depth range.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Backdrop, GeometryMode, HeightFog, LevelMeta, Pose, SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::env_map::EnvironmentMap;
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    Denoise, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};
use std::f32::consts::{FRAC_PI_2, PI};

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn upload_baked_world(ctx: &manifold_render::GpuContext, r: &mut Renderer, world: &manifold_core::World) {
    let baked = bake(world, &BakeConfig::default());
    let gpu_cells = pack_cells(world, &baked);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
}

#[test]
fn backdrop_cpu_compositing_is_deterministic_and_accurate() {
    // Validation errors on bad dimensions, length, or elevation bounds.
    assert!(Backdrop::new(0, 8, vec![], -0.1, 0.2).is_err());
    assert!(Backdrop::new(8, 8, vec![0; 10], -0.1, 0.2).is_err());
    assert!(Backdrop::new(8, 8, vec![0; 8 * 8 * 4], 0.2, 0.1).is_err());
    assert!(Backdrop::new(8, 8, vec![0; 8 * 8 * 4], f32::NAN, 0.2).is_err());

    let sky_val = [100.0f32, 200.0, 400.0];
    let base = EnvironmentMap::new(128, 64, vec![sky_val; 128 * 64]).unwrap();

    // 1. Fully transparent backdrop leaves sky bit-for-bit identical.
    let clear = Backdrop::new(64, 16, [255, 0, 0, 0].repeat(64 * 16), -0.2, 0.3).unwrap().with_intensity(5000.0);
    let comp_clear = base.composite_backdrop(&clear);
    for px in comp_clear.texels() {
        assert_eq!(*px, sky_val, "alpha=0 backdrop must leave sky unchanged");
    }

    // 2. Opaque red feature centered at u = 0.5 (+x before yaw) across [-0.15, +0.25] rad.
    let (bw, bh) = (128u32, 32u32);
    let mut rgba = vec![0u8; (bw * bh * 4) as usize];
    for y in 0..bh {
        for x in 0..bw {
            // Paint a 30-degree wide bright red column centered at u = 0.5 (x = bw/2).
            let u = (x as f32 + 0.5) / bw as f32;
            let off = ((y * bw + x) * 4) as usize;
            if (u - 0.5).abs() < 0.08 {
                rgba[off..off + 4].copy_from_slice(&[255, 0, 0, 255]);
            }
        }
    }
    let bd = Backdrop::new(bw, bh, rgba, -0.15, 0.25).unwrap().with_intensity(2000.0);
    let comp_a = base.composite_backdrop(&bd);
    let comp_b = base.composite_backdrop(&bd);
    assert_eq!(comp_a, comp_b, "composite_backdrop must be deterministic");

    // Facing +x at elev = +0.05 (inside band) sees opaque red [2000, 0, 0].
    let d_in = [0.05f32.cos(), 0.0, 0.05f32.sin()];
    let c_in = comp_a.sample_bilinear(d_in);
    assert!((c_in[0] - 2000.0).abs() < 1.0 && c_in[1] < 1.0 && c_in[2] < 1.0, "inside band at +x: {c_in:?}");

    // Above band (+0.5 rad) stays original sky.
    let d_above = [0.5f32.cos(), 0.0, 0.5f32.sin()];
    let c_above = comp_a.sample_bilinear(d_above);
    assert!((c_above[0] - sky_val[0]).abs() < 1.0 && (c_above[2] - sky_val[2]).abs() < 1.0, "above band: {c_above:?}");

    // Rotating yaw by +PI/2 moves the feature counter-clockwise from +x to +y.
    let bd_rot = bd.clone().with_yaw(FRAC_PI_2);
    let comp_rot = base.composite_backdrop(&bd_rot);
    let c_at_y = comp_rot.sample_bilinear([0.0, 0.05f32.cos(), 0.05f32.sin()]);
    let c_at_x = comp_rot.sample_bilinear([0.05f32.cos(), 0.0, 0.05f32.sin()]);
    assert!(c_at_y[0] > 1900.0 && c_at_y[2] < 10.0, "yaw=+pi/2 must place feature at +y: {c_at_y:?}");
    assert!((c_at_x[2] - sky_val[2]).abs() < 1.0, "yaw=+pi/2 must restore sky at +x: {c_at_x:?}");

    // 3. Semi-transparent blend (~50% alpha) averages sky and backdrop cleanly.
    let half = Backdrop::new(32, 16, [255, 255, 255, 128].repeat(32 * 16), -0.2, 0.2).unwrap().with_intensity(1000.0);
    let comp_half = base.composite_backdrop(&half);
    let a = 128.0 / 255.0;
    let c_half = comp_half.sample_bilinear([1.0, 0.0, 0.0]);
    for ch in 0..3 {
        let want = sky_val[ch] * (1.0 - a) + 1000.0 * a;
        assert!((c_half[ch] - want).abs() < 2.0, "half-alpha ch {ch}: got {} want {want}", c_half[ch]);
    }

    // 4. Malformed struct-literal backdrop never panics or emits NaN/Inf.
    let bad = Backdrop {
        width: 4,
        height: 4,
        rgba: vec![255; 10],
        min_elevation: f32::NAN,
        max_elevation: f32::INFINITY,
        yaw: f32::NAN,
        intensity: f32::NEG_INFINITY,
    };
    let comp_bad = base.composite_backdrop(&bad);
    assert!(comp_bad.texels().iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)));
}

#[test]
fn horizon_continuity_between_far_ground_far_field_and_sky() {
    let Some(ctx) = physical_context_or_skip("horizon_continuity_between_far_ground_far_field_and_sky") else {
        return;
    };

    // 200x12 open-sky yard with high ceiling (60 cells) and uniform fog (0.04/cell):
    // looking down +x at pitch 0 with a 16-deg vertical FOV shows:
    //   - far floor at t in [140, 159]
    //   - far-field SURF_MISS band right above the floor edge (t = 160)
    //   - near-horizon SURF_SKY band right above d.z = 0.
    let mut wb = WorldBuilder::new();
    let yard = wb.euclidean_room(200, 12, 0.0, 60.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    let world = wb.finish(LevelMeta {
        name: "r50b_horizon_continuity".into(),
        geometry_mode: GeometryMode::Euclidean,
        fog_density: 0.04,
        spawn: Pose::new(yard.at(0, 6), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });

    let (w, h) = (320u32, 180u32);
    let cfg = RenderConfig {
        output_size: (w, h),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Raw,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));

    let sun_el = 35.0_f32.to_radians();
    let sun_az = 150.0_f32.to_radians(); // behind the camera so sun disc is out of frame
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Gradient,
        sun_dir: [sun_el.cos() * sun_az.cos(), sun_el.cos() * sun_az.sin(), sun_el.sin()],
        height_fog: HeightFog::default(),
        ..SkySettings::default()
    };
    let cam = Camera {
        cell: yard.at(0, 6),
        pos: [0.5, 0.5, 2.2],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 16.0_f32.to_radians(),
        ..Camera::default()
    };

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        fog_density: 0.04,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });

    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let resolved = read_resolved_linear(&ctx, &r);
    let aspect = w as f32 / h as f32;

    let mut floor_sum = 0.0f64;
    let mut floor_cnt = 0usize;
    let mut miss_sum = 0.0f64;
    let mut miss_cnt = 0usize;
    let mut sky_sum = 0.0f64;
    let mut sky_cnt = 0usize;

    // Sample the center horizontal strip (away from the side walls) across the horizon.
    for py in 0..h {
        let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
        for px in (w / 3)..(2 * w / 3) {
            let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let d = cam.ray(nx, ny, aspect);
            let idx = (py * w + px) as usize;
            let s = &g.samples[idx];
            let lum = f64::from(luminance([resolved[idx][0], resolved[idx][1], resolved[idx][2]]));
            assert!(lum.is_finite() && lum >= 0.0, "non-finite resolved pixel at ({px},{py})");

            if s.surf == GBufferSample::SURF_FLOOR && s.t >= 140.0 {
                floor_sum += lum;
                floor_cnt += 1;
            } else if s.surf == GBufferSample::SURF_MISS {
                miss_sum += lum;
                miss_cnt += 1;
            } else if s.surf == 12 {
                let el_deg = d[2].clamp(-1.0, 1.0).asin().to_degrees();
                if (0.0..=0.5).contains(&el_deg) {
                    sky_sum += lum;
                    sky_cnt += 1;
                }
            }
        }
    }

    assert!(floor_cnt >= 50, "expected >= 50 far floor pixels (t >= 140), got {floor_cnt}");
    assert!(miss_cnt >= 50, "expected >= 50 far-field SURF_MISS pixels, got {miss_cnt}");
    assert!(sky_cnt >= 50, "expected >= 50 horizon SURF_SKY pixels, got {sky_cnt}");

    let floor_mean = floor_sum / floor_cnt as f64;
    let miss_mean = miss_sum / miss_cnt as f64;
    let sky_mean = sky_sum / sky_cnt as f64;

    let step_floor_miss = (floor_mean - miss_mean).abs() / sky_mean.max(1.0e-6);
    let step_floor_sky = (floor_mean - sky_mean).abs() / sky_mean.max(1.0e-6);
    let step_miss_sky = (miss_mean - sky_mean).abs() / sky_mean.max(1.0e-6);

    assert!(
        step_floor_miss < 0.05,
        "far floor ({floor_mean:.5}) vs far-field miss ({miss_mean:.5}) step {:.2}% >= 5%",
        step_floor_miss * 100.0
    );
    assert!(
        step_floor_sky < 0.05,
        "far floor ({floor_mean:.5}) vs horizon sky ({sky_mean:.5}) step {:.2}% >= 5%",
        step_floor_sky * 100.0
    );
    assert!(
        step_miss_sky < 0.05,
        "far-field miss ({miss_mean:.5}) vs horizon sky ({sky_mean:.5}) step {:.2}% >= 5%",
        step_miss_sky * 100.0
    );

    // Closed indoor 200-cell roofed corridor: SURF_MISS far-field pixels stay dark (even when sky.enabled is true).
    let mut ib = WorldBuilder::new();
    let hall = ib.euclidean_room(200, 5, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let indoor_world = ib.finish(LevelMeta {
        name: "r50b_indoor_far_field".into(),
        geometry_mode: GeometryMode::Euclidean,
        ..LevelMeta::default()
    });
    let mut r_in = renderer_for(&ctx, cfg);
    r_in.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&indoor_world, &LightBake::flat(indoor_world.len(), 0.0)));
    let in_cam = Camera {
        cell: hall.at(0, 2),
        pos: [0.5, 0.5, 2.2],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: cam.fov_y,
        ..Camera::default()
    };
    let _ = render_frames(&ctx, &mut r_in, 1, |reset| FrameScene {
        world: Some(&indoor_world),
        camera: in_cam,
        sky,
        fog_density: 0.04,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let g_in = r_in.read_gbuffer(&ctx.device, &ctx.queue).expect("indoor gbuffer");
    let res_in = read_resolved_linear(&ctx, &r_in);
    let mut in_miss_cnt = 0usize;
    for (s, px) in g_in.samples.iter().zip(res_in.iter()) {
        if s.surf == GBufferSample::SURF_MISS {
            in_miss_cnt += 1;
            let lum = luminance([px[0], px[1], px[2]]);
            assert!(lum < 1.0e-5, "indoor SURF_MISS pixel must stay dark, got lum={lum}");
        }
    }
    assert!(in_miss_cnt >= 200, "expected >= 200 indoor SURF_MISS pixels, got {in_miss_cnt}");
}

#[test]
fn cylindrical_backdrop_appears_in_sky_reflections_and_sh() {
    let Some(ctx) = physical_context_or_skip("cylindrical_backdrop_appears_in_sky_reflections_and_sh") else {
        return;
    };

    // Open-sky courtyard with a mirror floor so looking straight ahead at pitch 0 shows:
    //   - Upper half: primary sky (both inside and above the backdrop band)
    //   - Lower half: mirror-reflected horizon & sky!
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(12, 12, 0.0, 40.0, mat::MIRROR, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    let world = wb.finish(LevelMeta {
        name: "r50b_backdrop_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        fog_density: 0.0,
        ..LevelMeta::default()
    });

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        output_size: (w, h),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Raw,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_baked_world(&ctx, &mut r, &world);

    let sun_el = 55.0_f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Gradient,
        zenith_color: [0.06, 0.16, 0.55],
        horizon_color: [0.35, 0.55, 0.90],
        sun_dir: [-sun_el.cos(), 0.0, sun_el.sin()],
        ..SkySettings::default()
    };
    let cam = Camera {
        cell: patch.at(5, 6),
        pos: [0.5, 0.5, EYE],
        yaw: 0.0,
        pitch: 0.04,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };

    let render_once = |r: &mut Renderer| {
        let _ = render_frames(&ctx, r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            sky,
            fog_density: 0.0,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let res = read_resolved_linear(&ctx, r);
        let info = r.last_sky_frame().expect("last_sky_frame");
        (g, res, info)
    };

    // Baseline without backdrop.
    let (g_base, res_base, info_base) = render_once(&mut r);
    assert_eq!(r.environment_upload_count(), 1);

    // Paint a vivid opaque red-orange horizon silhouette across [-0.12, +0.20] rad (~-7 to +11.5 deg).
    let (bw, bh) = (256u32, 64u32);
    let mut rgba = vec![0u8; (bw * bh * 4) as usize];
    for y in 0..bh {
        for x in 0..bw {
            let off = ((y * bw + x) * 4) as usize;
            rgba[off..off + 4].copy_from_slice(&[255, 36, 16, 255]);
        }
    }
    let backdrop = Backdrop::new(bw, bh, rgba, -0.12, 0.20).unwrap().with_intensity(30_000.0);
    r.set_backdrop(Some(backdrop));

    let (g_bd, res_bd, info_bd) = render_once(&mut r);
    assert_eq!(r.environment_upload_count(), 2, "setting backdrop must trigger one env-map upload");
    let _ = render_once(&mut r);
    assert_eq!(r.environment_upload_count(), 2, "identical subsequent frame must reuse uploaded env map");

    let aspect = w as f32 / h as f32;
    let measure_band = |g: &manifold_render::GBufferReadback,
                        res: &[[f32; 4]]|
     -> ([f64; 3], [f64; 3], [f64; 3], usize, usize, usize) {
        let mut band_sky = [0.0f64; 3];
        let mut band_sky_n = 0usize;
        let mut high_sky = [0.0f64; 3];
        let mut high_sky_n = 0usize;
        let mut refl_floor = [0.0f64; 3];
        let mut refl_floor_n = 0usize;

        for py in 0..h {
            let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
            for px in 0..w {
                let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let d = cam.ray(nx, ny, aspect);
                let idx = (py * w + px) as usize;
                let s = &g.samples[idx];
                let c = res[idx];
                let el = d[2].clamp(-1.0, 1.0).asin();
                if s.surf == 12 {
                    if (0.02..=0.16).contains(&el) {
                        for ch in 0..3 {
                            band_sky[ch] += f64::from(c[ch]);
                        }
                        band_sky_n += 1;
                    } else if el > 0.25 {
                        for ch in 0..3 {
                            high_sky[ch] += f64::from(c[ch]);
                        }
                        high_sky_n += 1;
                    }
                } else if s.surf == GBufferSample::SURF_FLOOR {
                    // Reflected ray off horizontal floor has elevation -el; select pixels reflecting
                    // into the [0.04, 0.16] rad backdrop band!
                    let refl_el = -el;
                    if (0.04..=0.16).contains(&refl_el) {
                        for ch in 0..3 {
                            refl_floor[ch] += f64::from(c[ch]);
                        }
                        refl_floor_n += 1;
                    }
                }
            }
        }
        let norm = |acc: [f64; 3], n: usize| {
            let inv = 1.0 / n.max(1) as f64;
            [acc[0] * inv, acc[1] * inv, acc[2] * inv]
        };
        (
            norm(band_sky, band_sky_n),
            norm(high_sky, high_sky_n),
            norm(refl_floor, refl_floor_n),
            band_sky_n,
            high_sky_n,
            refl_floor_n,
        )
    };

    let (base_band, base_high, base_refl, n_band, n_high, n_refl) = measure_band(&g_base, &res_base);
    let (bd_band, bd_high, bd_refl, _, _, _) = measure_band(&g_bd, &res_bd);

    assert!(
        n_band >= 100 && n_high >= 100 && n_refl >= 100,
        "insufficient pixels: band={n_band}, high={n_high}, refl={n_refl}"
    );

    // 1. Primary sky inside the backdrop band flips from blue-dominant to strongly red-dominant.
    assert!(base_band[2] > base_band[0], "baseline horizon sky should be blue-dominant: {base_band:?}");
    assert!(bd_band[0] > bd_band[2] * 5.0, "backdrop horizon sky must be strongly red-dominant: {bd_band:?}");

    // 2. Primary sky above max_elevation stays unaffected blue sky.
    for ch in 0..3 {
        let rel = (bd_high[ch] - base_high[ch]).abs() / base_high[ch].max(1.0e-4);
        assert!(rel < 0.02, "sky above max_elevation changed ch {ch}: base={base_high:?} bd={bd_high:?}");
    }

    // 3. Mirror floor reflections of the horizon band pick up the red backdrop!
    assert!(base_refl[2] > base_refl[0], "baseline mirror floor reflection should be blue-dominant: {base_refl:?}");
    assert!(bd_refl[0] > bd_refl[2] * 3.0, "backdrop mirror floor reflection must turn strongly red: {bd_refl:?}");

    // 4. Sky SH band 0 changes markedly (red increases sharply, blue drops).
    assert!(
        info_bd.sh[0][0] > info_base.sh[0][0] * 1.5,
        "sky SH[0].r must reflect red backdrop: base={} bd={}",
        info_base.sh[0][0],
        info_bd.sh[0][0]
    );

    // 5. Clearing the backdrop restores baseline sky and SH.
    r.set_backdrop(None);
    let (g_rest, res_rest, info_rest) = render_once(&mut r);
    assert_eq!(r.environment_upload_count(), 3, "clearing backdrop must re-upload base sky");
    let (rest_band, _, _, _, _, _) = measure_band(&g_rest, &res_rest);
    for ch in 0..3 {
        let rel = (rest_band[ch] - base_band[ch]).abs() / base_band[ch].max(1.0e-4);
        assert!(
            rel < 0.02,
            "cleared backdrop did not restore horizon sky ch {ch}: rest={rest_band:?} base={base_band:?}"
        );
        let sh_rel = (info_rest.sh[0][ch] - info_base.sh[0][ch]).abs() / info_base.sh[0][ch].max(1.0e-3);
        assert!(sh_rel < 1.0e-4, "cleared backdrop did not restore SH[0][{ch}]");
    }

    // 6. Stylised mode ignores Backdrop completely (bit-identical RGBA8).
    let styl_cfg = RenderConfig { shading: ShadingModel::Stylised, ..cfg };
    let mut rs_a = renderer_for(&ctx, styl_cfg);
    upload_baked_world(&ctx, &mut rs_a, &world);
    let img_a = render_frames(&ctx, &mut rs_a, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        reset_history: reset,
        ..FrameScene::default()
    });
    let mut rs_b = renderer_for(&ctx, styl_cfg);
    upload_baked_world(&ctx, &mut rs_b, &world);
    rs_b.set_backdrop(Some(Backdrop::new(16, 8, [255, 0, 0, 255].repeat(16 * 8), -0.3, 0.3).unwrap()));
    let img_b = render_frames(&ctx, &mut rs_b, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(img_a, img_b, "stylised renderer must ignore Backdrop");
}

#[test]
fn direction_only_motion_on_sky_and_far_field_misses() {
    let Some(ctx) = physical_context_or_skip("direction_only_motion_on_sky_and_far_field_misses") else {
        return;
    };

    // 200x15 open-sky yard: camera at y=7 looking down +x sees near floor, far-field
    // SURF_MISS, and rising run-out SURF_SKY simultaneously.
    let mut wb = WorldBuilder::new();
    let yard = wb.euclidean_room(200, 15, 0.0, 60.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = wb.finish(LevelMeta {
        name: "r50b_sky_motion".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));

    let (w, h) = (160u32, 90u32);
    let cfg = RenderConfig {
        output_size: (w, h),
        upscale_mode: UpscaleMode::Bilinear, // unjittered exact motion vectors
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);

    let cam0 = Camera {
        cell: yard.at(0, 7),
        pos: [0.5, 0.35, 2.2],
        yaw: 0.0,
        pitch: -0.02,
        fov_y: 16.0_f32.to_radians(),
        ..Camera::default()
    };
    let cam1 = Camera { pos: [0.5, 0.75, 2.2], ..cam0 }; // pure sideways translation (+0.40 cells)
    let cam2 = Camera { yaw: 0.07, ..cam1 }; // pure yaw rotation (+0.07 rad CCW)

    let draw = |r: &mut Renderer, camera: Camera, reset: bool| {
        let scene = FrameScene {
            world: Some(&world),
            camera,
            sky: world.meta.sky,
            fog_density: 0.0,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    };

    // Frame 0: establish previous camera.
    draw(&mut r, cam0, true);

    // Frame 1: pure sideways translation -> zero motion on SURF_SKY and SURF_MISS, non-zero parallax on near floor.
    draw(&mut r, cam1, false);
    let g1 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer frame 1");
    let res1 = r.read_resolved(&ctx.device, &ctx.queue).expect("resolved frame 1");

    let mut sky_cnt = 0usize;
    let mut miss_cnt = 0usize;
    let mut near_floor_cnt = 0usize;
    let mut near_floor_mv_sum = 0.0f64;

    for (i, s) in g1.samples.iter().enumerate() {
        if s.surf == 12 || s.surf == GBufferSample::SURF_MISS {
            if s.surf == 12 {
                sky_cnt += 1;
            } else {
                miss_cnt += 1;
            }
            assert!(
                s.motion[0].abs() < 1.0e-4 && s.motion[1].abs() < 1.0e-4,
                "pure translation must give zero motion on surf={}, got {:?} (resolved {:?})",
                s.surf,
                s.motion,
                res1.motion[i]
            );
            assert!(
                res1.motion[i][0].abs() < 1.0e-4 && res1.motion[i][1].abs() < 1.0e-4,
                "resolved motion on surf={} non-zero: {:?}",
                s.surf,
                res1.motion[i]
            );
        } else if s.surf == GBufferSample::SURF_FLOOR && s.t < 20.0 {
            near_floor_cnt += 1;
            near_floor_mv_sum += f64::from(s.motion[0].abs());
        }
    }
    assert!(sky_cnt >= 100, "expected >= 100 SURF_SKY pixels, got {sky_cnt}");
    assert!(miss_cnt >= 100, "expected >= 100 SURF_MISS pixels, got {miss_cnt}");
    assert!(near_floor_cnt >= 100, "expected >= 100 near floor pixels, got {near_floor_cnt}");
    let near_floor_mv = near_floor_mv_sum / near_floor_cnt as f64;
    assert!(
        near_floor_mv > 0.01,
        "near floor pixels should still show translation parallax, got mean |mv.x|={near_floor_mv:.5}"
    );

    // Frame 2: pure yaw rotation -> exact rotational motion on SURF_SKY and SURF_MISS.
    draw(&mut r, cam2, false);
    let g2 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer frame 2");
    let aspect = w as f32 / h as f32;
    let (pfwd, pright, pup) = cam1.basis();
    let ptan = (cam1.fov_y * 0.5).tan();

    let mut rot_checked = 0usize;
    let mut rot_mv_sum = 0.0f64;
    for py in 0..h {
        let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
        for px in 0..w {
            let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let s = g2.at(px, py);
            if s.surf != 12 && s.surf != GBufferSample::SURF_MISS {
                continue;
            }
            let d = cam2.ray(nx, ny, aspect);
            let pz = d[0] * pfwd[0] + d[1] * pfwd[1] + d[2] * pfwd[2];
            assert!(pz > 0.1);
            let p_ndc_x = (d[0] * pright[0] + d[1] * pright[1] + d[2] * pright[2]) / (pz * ptan * aspect);
            let p_ndc_y = (d[0] * pup[0] + d[1] * pup[1] + d[2] * pup[2]) / (pz * ptan);
            let prev_u = 0.5 * (p_ndc_x + 1.0);
            let prev_v = 0.5 * (1.0 - p_ndc_y);
            let cur_u = (px as f32 + 0.5) / w as f32;
            let cur_v = (py as f32 + 0.5) / h as f32;
            let exp_mx = prev_u - cur_u;
            let exp_my = prev_v - cur_v;
            assert!(
                (s.motion[0] - exp_mx).abs() < 2.0e-3 && (s.motion[1] - exp_my).abs() < 2.0e-3,
                "rotational motion mismatch at ({px},{py}) surf={}: got {:?}, expected ({exp_mx:.5}, {exp_my:.5})",
                s.surf,
                s.motion
            );
            rot_mv_sum += f64::from(s.motion[0].abs());
            rot_checked += 1;
        }
    }
    assert!(rot_checked >= 200, "expected >= 200 sky/miss pixels on rotation frame, got {rot_checked}");
    assert!(rot_mv_sum / rot_checked as f64 > 0.05, "yaw rotation must produce substantial non-zero sky/miss motion");
}

#[test]
fn physical_tsr_depth_preserves_ordering_past_64_cells() {
    let Some(ctx) = physical_context_or_skip("physical_tsr_depth_preserves_ordering_past_64_cells") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let yard = wb.euclidean_room(150, 12, 0.0, 20.0, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let world = wb.finish(LevelMeta {
        name: "r50b_tsr_depth".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        ..LevelMeta::default()
    });
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));

    let cfg = RenderConfig {
        output_size: (160, 90),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);

    let cam = Camera {
        cell: yard.at(0, 6),
        pos: [0.5, 0.5, 2.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 25.0_f32.to_radians(),
        ..Camera::default()
    };
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky: world.meta.sky,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });

    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let res = r.read_resolved(&ctx.device, &ctx.queue).expect("resolved");

    let mut d_mid = Vec::new();
    let mut d_far = Vec::new();
    let mut sky_seen = 0usize;

    for (s, &depth) in g.samples.iter().zip(res.depth.iter()) {
        if s.surf == 12 || s.surf == GBufferSample::SURF_MISS {
            assert_eq!(depth, 1.0, "sky/miss must write depth 1.0");
            sky_seen += 1;
        } else if s.surf == GBufferSample::SURF_FLOOR && (75.0..=85.0).contains(&s.t) {
            assert!(depth < 1.0, "t={} physical depth must stay strictly < 1.0, got {depth}", s.t);
            d_mid.push(depth);
        } else if (s.surf == GBufferSample::SURF_FLOOR || s.surf == GBufferSample::SURF_WALL)
            && (135.0..=155.0).contains(&s.t)
        {
            assert!(depth < 1.0, "t={} physical depth must stay strictly < 1.0, got {depth}", s.t);
            d_far.push(depth);
        }
    }

    assert!(sky_seen >= 50, "expected >= 50 sky pixels, got {sky_seen}");
    assert!(d_mid.len() >= 20, "expected >= 20 floor pixels at t=75..85, got {}", d_mid.len());
    assert!(d_far.len() >= 20, "expected >= 20 far pixels at t=135..155, got {}", d_far.len());

    let max_mid = d_mid.iter().copied().fold(0.0f32, f32::max);
    let min_far = d_far.iter().copied().fold(1.0f32, f32::min);
    assert!(
        max_mid < min_far && min_far < 1.0,
        "physical TSR depth must stay ordered past 64 cells: max_mid(75..85)={max_mid:.6}, min_far(135..155)={min_far:.6}"
    );
}

#[test]
fn backdrop_works_with_sky_model_map_yaw_and_intensity() {
    let Some(ctx) = physical_context_or_skip("backdrop_works_with_sky_model_map_yaw_and_intensity") else {
        return;
    };

    // Constant dark-blue HDRI map + bright green cylindrical backdrop -> green band appears at
    // backdrop's own azimuth independent of map_yaw, and upper sky still sees the HDRI map.
    let map = EnvironmentMap::new(128, 64, vec![[10.0, 20.0, 100.0]; 128 * 64]).unwrap();
    let prep = std::sync::Arc::new(map.prepare());

    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    let world = wb.finish(LevelMeta {
        name: "r50b_map_plus_backdrop".into(),
        geometry_mode: GeometryMode::Euclidean,
        ..LevelMeta::default()
    });

    let (w, h) = (128u32, 72u32);
    let cfg = RenderConfig {
        output_size: (w, h),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        denoise: Denoise::Raw,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_baked_world(&ctx, &mut r, &world);
    r.set_environment_map(Some(prep));

    let bd = Backdrop::new(64, 16, [20, 255, 20, 255].repeat(64 * 16), -0.1, 0.25).unwrap().with_intensity(20_000.0);
    r.set_backdrop(Some(bd));

    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Map,
        map_yaw: PI * 0.35,
        map_intensity: 50.0,
        ..SkySettings::default()
    };
    let cam = Camera {
        cell: patch.at(4, 4),
        pos: [0.5, 0.5, EYE],
        yaw: 0.0,
        pitch: 0.18,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });

    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let res = read_resolved_linear(&ctx, &r);
    let aspect = w as f32 / h as f32;

    let mut band_g = 0.0f64;
    let mut band_b = 0.0f64;
    let mut band_n = 0usize;
    let mut high_g = 0.0f64;
    let mut high_b = 0.0f64;
    let mut high_n = 0usize;

    for py in 0..h {
        let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
        for px in 0..w {
            let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let idx = (py * w + px) as usize;
            if g.samples[idx].surf != 12 {
                continue;
            }
            let el = cam.ray(nx, ny, aspect)[2].clamp(-1.0, 1.0).asin();
            if (0.05..=0.20).contains(&el) {
                band_g += f64::from(res[idx][1]);
                band_b += f64::from(res[idx][2]);
                band_n += 1;
            } else if el > 0.30 {
                high_g += f64::from(res[idx][1]);
                high_b += f64::from(res[idx][2]);
                high_n += 1;
            }
        }
    }

    assert!(band_n >= 50 && high_n >= 50, "insufficient sky samples: band={band_n}, high={high_n}");
    assert!(band_g > band_b * 5.0, "horizon band must show green backdrop over Map sky (g={band_g}, b={band_b})");
    assert!(high_b > high_g * 3.0, "high sky above backdrop must preserve blue Map sky (g={high_g}, b={high_b})");
}
