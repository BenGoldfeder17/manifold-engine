mod sky_harness;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta};
use manifold_core::{SkyModel, SkySettings, sun_from_time};
use manifold_light::{BakeConfig, bake};
use manifold_render::atmosphere::{Atmosphere, AtmosphereParams, physical_sky_map};
use manifold_render::env::ev100_to_exposure;
use manifold_render::env_map::{load_environment_hdr, texel_solid_angle, uv_to_dir, write_environment_hdr};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    ENV_MAP_HEIGHT, ENV_MAP_WIDTH, FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel,
    UpscaleMode,
};
use sky_harness::{EnvBytes, camera_ray_dir, harness_module, read_level, run};

const LIGHT_PHYS_SKY_WGSL: &str = include_str!("../src/light_phys_sky.wgsl");

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

fn build_open_courtyard() -> manifold_core::World {
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    wb.finish(LevelMeta {
        name: "r22b_open_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        fog_density: 0.0,
        ..LevelMeta::default()
    })
}

fn upload_world_cells(ctx: &manifold_render::GpuContext, r: &mut Renderer, world: &manifold_core::World) {
    let baked = bake(world, &BakeConfig::default());
    let gpu_cells = pack_cells(world, &baked);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
}

#[test]
fn hdr_round_trip_recovers_the_sun() {
    let sun_dir = dir_from_el_az(35.0, 120.0);
    let sky = SkySettings { enabled: true, model: SkyModel::Physical, sun_dir, ..SkySettings::default() };

    let with_disc = physical_sky_map(&sky, 2048, true);
    let without_disc = physical_sky_map(&sky, 2048, false);

    let tmp_path = std::env::temp_dir().join(format!("manifold_r22b_sun_roundtrip_{}.hdr", std::process::id()));
    write_environment_hdr(&tmp_path, &with_disc).expect("write physical sky .hdr");
    let loaded = load_environment_hdr(&tmp_path).expect("reload physical sky .hdr");
    let _ = std::fs::remove_file(&tmp_path);

    let prep = loaded.prepare();
    let extracted = prep.sun.expect("sun disc in physical_sky_map must be extracted after .hdr round trip");

    let atm = Atmosphere::new(AtmosphereParams::from_sky(&sky));
    let expected_sun = atm.sun(sun_dir, sky.sun_illuminance_lux, sky.sun_angular_radius);

    let dot = (extracted.dir[0] * expected_sun.dir[0]
        + extracted.dir[1] * expected_sun.dir[1]
        + extracted.dir[2] * expected_sun.dir[2])
        .clamp(-1.0, 1.0);
    let angle_deg = dot.acos().to_degrees();
    assert!(angle_deg < 0.3, "recovered sun direction off by {angle_deg:.3} deg");

    let got_lux = luminance(extracted.illuminance);
    let lux_rel = (got_lux - expected_sun.illuminance_lux).abs() / expected_sun.illuminance_lux;
    assert!(
        lux_rel < 0.05,
        "recovered sun lux {got_lux:.1} vs expected {:.1} (rel={lux_rel:.4})",
        expected_sun.illuminance_lux
    );

    let mean_prep = prep.base.mean_radiance();
    let mean_nodisc = without_disc.mean_radiance();
    for ch in 0..3 {
        let rel = (mean_prep[ch] - mean_nodisc[ch]).abs() / mean_nodisc[ch];
        assert!(
            rel < 0.03,
            "prepared sky mean ch {ch}: {} vs nodisc {} (rel={rel:.4})",
            mean_prep[ch],
            mean_nodisc[ch]
        );
    }
}

#[test]
fn physical_sky_in_the_frame() {
    let Some(ctx) = physical_context_or_skip("physical_sky_in_the_frame") else { return };
    let world = build_open_courtyard();

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        output_size: (w, h),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);

    // Put the sun behind the camera so sky blocks sample clean sky without the sun disc.
    let sun_dir = dir_from_el_az(35.0, 180.0);
    let sky = SkySettings { enabled: true, model: SkyModel::Physical, sun_dir, ..SkySettings::default() };
    let ev100 = 14.0f32;
    let p = ev100_to_exposure(ev100);
    let cam =
        Camera { cell: 4 * 8 + 4, pos: [0.5, 0.5, EYE], yaw: 0.0, pitch: 50.0_f32.to_radians(), ..Camera::default() };

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(ev100),
        reset_history: reset,
        ..FrameScene::default()
    });

    let atm = Atmosphere::new(AtmosphereParams::from_sky(&sky));
    let lut = atm.sky_view(sun_dir, atm.toa_illuminance(sky.sun_illuminance_lux));
    let resolved = read_resolved_linear(&ctx, &r);

    let blocks = [(24u32, 12u32), (96, 12), (160, 12), (112, 56)];
    for &(bx, by) in &blocks {
        let mut gpu_sum = [0.0f64; 3];
        let mut cpu_sum = [0.0f64; 3];
        for dy in 0..16u32 {
            for dx in 0..16u32 {
                let x = bx + dx;
                let y = by + dy;
                let px = resolved[(y as usize) * (w as usize) + (x as usize)];
                let exp = lut.radiance(camera_ray_dir(&cam, x, y, w, h));
                for ch in 0..3 {
                    gpu_sum[ch] += f64::from(px[ch]);
                    cpu_sum[ch] += f64::from(exp[ch] * p);
                }
            }
        }
        for ch in 0..3 {
            let gpu_mean = gpu_sum[ch] / 256.0;
            let cpu_mean = cpu_sum[ch] / 256.0;
            let rel = (gpu_mean - cpu_mean).abs() / cpu_mean.max(1.0e-4);
            assert!(rel < 0.06, "block ({bx},{by}) ch {ch}: gpu={gpu_mean:.5} cpu={cpu_mean:.5} rel={rel:.4}");
        }
    }
}

#[test]
fn ground_illuminance_at_35_degrees() {
    let Some(ctx) = physical_context_or_skip("ground_illuminance_at_35_degrees") else { return };
    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);

    let elev = 35.0f32;
    let sun_dir = dir_from_el_az(elev, 45.0);
    let sky = SkySettings { enabled: true, model: SkyModel::Physical, sun_dir, ..SkySettings::default() };
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });

    let info = r.last_sky_frame().unwrap();
    assert_eq!(info.model_code, 1);

    // Evaluate GPU sky_irradiance_sh(+z) using harness.
    let entry = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  outputs[idx] = vec4<f32>(sky_irradiance_sh(inputs[idx].xyz), 1.0);
}
"#;
    let module = harness_module(&[LIGHT_PHYS_SKY_WGSL], entry);
    let mut eb = EnvBytes::default();
    eb.set_sky_sh(&info.sh);
    let map_tex = r.environment_map_texture().unwrap();
    let sh_irr = run(&ctx, &module, eb.as_bytes(), map_tex, &[], &[[0.0, 0.0, 1.0, 0.0]])[0];
    let e_gpu_sky = f64::from(luminance([sh_irr[0], sh_irr[1], sh_irr[2]]));
    let sin_el = f64::from(elev.to_radians().sin());
    let e_gpu = e_gpu_sky + f64::from(info.sun_lux) * sin_el;

    // CPU model integral (2048 x 512 upper hemisphere).
    let atm = Atmosphere::new(AtmosphereParams::from_sky(&sky));
    let sun = atm.sun(sun_dir, sky.sun_illuminance_lux, sky.sun_angular_radius);
    let lut = atm.sky_view(sun_dir, atm.toa_illuminance(sky.sun_illuminance_lux));
    let mut e_model_sky = 0.0f64;
    let (rw, rh) = (2048u32, 1024u32);
    for y in 0..(rh / 2) {
        let v = (y as f32 + 0.5) / (rh as f32);
        let d_omega = texel_solid_angle(y, rw, rh);
        for x in 0..rw {
            let u = (x as f32 + 0.5) / (rw as f32);
            let d = uv_to_dir([u, v]);
            if d[2] > 0.0 {
                e_model_sky += f64::from(luminance(lut.radiance(d))) * f64::from(d[2]) * d_omega;
            }
        }
    }
    let e_model = e_model_sky + f64::from(sun.illuminance_lux) * sin_el;
    let total_rel = (e_gpu - e_model).abs() / e_model;
    assert!(total_rel < 0.05, "total ground illuminance gpu={e_gpu:.1} vs model={e_model:.1} (rel={total_rel:.4})");

    // Read back GPU environment map level 0 and integrate its upper hemisphere.
    let lvl0 = read_level(&ctx, map_tex, 0);
    let decode = f64::from(info.ground[3]);
    let mut e_lvl0_sky = 0.0f64;
    for y in 0..(ENV_MAP_HEIGHT / 2) {
        let v = (y as f32 + 0.5) / (ENV_MAP_HEIGHT as f32);
        let d_omega = texel_solid_angle(y, ENV_MAP_WIDTH, ENV_MAP_HEIGHT);
        let row_start = (y as usize) * (ENV_MAP_WIDTH as usize);
        for x in 0..ENV_MAP_WIDTH {
            let u = (x as f32 + 0.5) / (ENV_MAP_WIDTH as f32);
            let d = uv_to_dir([u, v]);
            if d[2] > 0.0 {
                let c = lvl0[row_start + (x as usize)];
                e_lvl0_sky += f64::from(luminance(c)) * decode * f64::from(d[2]) * d_omega;
            }
        }
    }
    let lvl0_rel = (e_lvl0_sky - e_model_sky).abs() / e_model_sky;
    assert!(
        lvl0_rel < 0.03,
        "GPU level-0 sky illuminance {e_lvl0_sky:.1} vs model {e_model_sky:.1} (rel={lvl0_rel:.4})"
    );
}

#[test]
fn low_sun_is_dimmer_and_redder() {
    let Some(ctx) = physical_context_or_skip("low_sun_is_dimmer_and_redder") else { return };
    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };

    let mut lums = Vec::new();
    let mut brs = Vec::new();
    for elev in [60.0f32, 20.0, 5.0] {
        let sky = SkySettings {
            enabled: true,
            model: SkyModel::Physical,
            sun_dir: dir_from_el_az(elev, 0.0),
            ..SkySettings::default()
        };
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
        let info = r.last_sky_frame().unwrap();
        assert_eq!(info.model_code, 1);
        lums.push(luminance(info.sun_radiance));
        brs.push(info.sun_radiance[2] / info.sun_radiance[0].max(1.0e-6));
    }
    assert!(lums[0] > lums[1] && lums[1] > lums[2], "sun radiance lum should drop with elevation: {lums:?}");
    assert!(brs[0] > brs[1] && brs[1] > brs[2], "sun b/r should redden with lower elevation: {brs:?}");

    // Below horizon (-2 deg): sun_lux == 0 and resolved image finite.
    let sky_night = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(-2.0, 0.0),
        ..SkySettings::default()
    };
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky: sky_night,
        post: manual_exposure(8.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let info_night = r.last_sky_frame().unwrap();
    assert_eq!(info_night.sun_lux, 0.0);
    let resolved = read_resolved_linear(&ctx, &r);
    assert!(resolved.iter().all(|px| px.iter().all(|v| v.is_finite())));
}

#[test]
fn rebuilds_only_when_the_sun_moves_enough() {
    let Some(ctx) = physical_context_or_skip("rebuilds_only_when_the_sun_moves_enough") else { return };
    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };

    let mut sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(35.0, 0.0),
        turbidity: 2.0,
        ..SkySettings::default()
    };
    let step = |r: &mut Renderer, s: SkySettings| {
        let _ = render_frames(&ctx, r, 1, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky: s,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
    };

    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 1);

    // Move sun by 0.05 deg (< 0.1 deg threshold) -> no upload.
    sky.sun_dir = dir_from_el_az(35.05, 0.0);
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 1);

    // Move sun by 0.2 deg from built direction (> 0.1 deg) -> 2nd upload.
    sky.sun_dir = dir_from_el_az(35.2, 0.0);
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 2);

    // Change turbidity 2 -> 3 -> 3rd upload.
    sky.turbidity = 3.0;
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 3);

    // Change only sun_angular_radius -> no new upload.
    sky.sun_angular_radius = 0.01;
    step(&mut r, sky);
    assert_eq!(r.environment_upload_count(), 3);
    assert!((r.last_sky_frame().unwrap().sun_radius - 0.01).abs() < 1.0e-6);
}

#[test]
fn day_sweep_is_finite() {
    let Some(ctx) = physical_context_or_skip("day_sweep_is_finite") else { return };
    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    let cam = Camera { cell: 4 * 8 + 4, pos: [0.5, 0.5, EYE], pitch: 25.0_f32.to_radians(), ..Camera::default() };

    let mut band0_by_hour = Vec::new();
    for h in (0..=24).step_by(2) {
        let sky = SkySettings {
            enabled: true,
            model: SkyModel::Physical,
            sun_dir: sun_from_time(45.0, 172.0, h as f32, 0.0),
            ..SkySettings::default()
        };
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky,
            post: manual_exposure(12.0),
            reset_history: reset,
            ..FrameScene::default()
        });
        let resolved = read_resolved_linear(&ctx, &r);
        assert!(resolved.iter().all(|px| px.iter().all(|v| v.is_finite())), "non-finite pixel at hour {h}");
        let info = r.last_sky_frame().unwrap();
        band0_by_hour.push((h, luminance(info.sh[0])));
    }

    // Band 0 rises from 04:00 (idx 2) to 12:00 (idx 6) and falls after (idx 6 to idx 10 = 20:00).
    for i in 2..6 {
        assert!(
            band0_by_hour[i + 1].1 > band0_by_hour[i].1,
            "band 0 should rise from h={} ({}) to h={} ({})",
            band0_by_hour[i].0,
            band0_by_hour[i].1,
            band0_by_hour[i + 1].0,
            band0_by_hour[i + 1].1
        );
    }
    for i in 6..10 {
        assert!(
            band0_by_hour[i + 1].1 < band0_by_hour[i].1,
            "band 0 should fall from h={} ({}) to h={} ({})",
            band0_by_hour[i].0,
            band0_by_hour[i].1,
            band0_by_hour[i + 1].0,
            band0_by_hour[i + 1].1
        );
    }
}

#[test]
#[ignore]
fn physical_sky_timings() {
    let Some(ctx) = physical_context_or_skip("physical_sky_timings") else { return };
    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (256, 144),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    let cam = Camera { cell: 4 * 8 + 4, pos: [0.5, 0.5, EYE], pitch: 20.0_f32.to_radians(), ..Camera::default() };

    let mut run_sweep = |step_deg: f32| -> (f64, u64) {
        let start_uploads = r.environment_upload_count();
        let mut ms = Vec::with_capacity(100);
        for i in 0..100 {
            let sky = SkySettings {
                enabled: true,
                model: SkyModel::Physical,
                sun_dir: dir_from_el_az(30.0 + (i as f32) * step_deg, 0.0),
                ..SkySettings::default()
            };
            let t0 = std::time::Instant::now();
            let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                camera: cam,
                world: Some(&world),
                sky,
                post: manual_exposure(14.0),
                reset_history: reset,
                ..FrameScene::default()
            });
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        (ms[50], r.environment_upload_count() - start_uploads)
    };

    let (static_ms, static_up) = run_sweep(0.01);
    let (rebuild_ms, rebuild_up) = run_sweep(0.2);
    println!(
        "R22b physical_sky_timings (100 frames): 0.01 deg/frame median={static_ms:.2}ms ({static_up} uploads), 0.2 deg/frame median={rebuild_ms:.2}ms ({rebuild_up} uploads)"
    );
}
