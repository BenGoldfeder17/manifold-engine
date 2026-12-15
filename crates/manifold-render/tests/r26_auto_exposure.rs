use manifold_core::view::{AutoExposure, ExposureMode, exposure_meter_tiles};
use manifold_render::fixtures::{self, FixtureId};
use manifold_render::{DebugView, PassId, RayQuality, RenderConfig, ShadingModel, UpscaleMode, test_support};
use std::time::Instant;

fn phys_config() -> RenderConfig {
    RenderConfig {
        shading: ShadingModel::Physical,
        output_size: (256, 144),
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        ..RenderConfig::default()
    }
}

fn mean_rgba_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let sum: f64 = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .map(|(p, q)| {
            ((f64::from(p[0]) - f64::from(q[0])).abs()
                + (f64::from(p[1]) - f64::from(q[1])).abs()
                + (f64::from(p[2]) - f64::from(q[2])).abs())
                / 3.0
        })
        .sum();
    sum / ((a.len() / 4) as f64 * 255.0)
}

#[test]
fn first_auto_frame_is_exposed_whatever_the_seed() {
    let Some(ctx) = test_support::physical_context_or_skip("first_auto_frame_is_exposed_whatever_the_seed") else {
        return;
    };
    let f = fixtures::fixture(FixtureId::RoomLights);
    let cfg = phys_config();

    let mut r0 = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut r0, &f);
    let mut s0 = f.scene(true);
    s0.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r0.render_to_rgba8(&ctx.device, &ctx.queue, &s0);
    let t = r0.read_exposure(&ctx.device, &ctx.queue).expect("auto exposure readout").ev100;

    // Disable legacy bloom (which thresholds pre-exposed HDR before post divides by P) and seed
    // 1 and 5 stops above `t` (16x different pre-exposure) so neither seed drives diffuse
    // irradiance above R5's pre-exposed firefly clamp (64 * 0.18 = 11.52) while keeping pre-exposed
    // radiance well inside f16 normal range.
    let mut ra = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut ra, &f);
    let mut sa1 = f.scene(true);
    sa1.post.bloom_intensity = 0.0;
    sa1.post.exposure_mode = test_support::manual_exposure(t + 1.0).exposure_mode;
    let _ = ra.render_to_rgba8(&ctx.device, &ctx.queue, &sa1);
    let mut sa2 = f.scene(true);
    sa2.post.bloom_intensity = 0.0;
    sa2.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let (rgba_a, _, _) = ra.render_to_rgba8(&ctx.device, &ctx.queue, &sa2);
    let ev_a = ra.read_exposure(&ctx.device, &ctx.queue).expect("ra readout").ev100;

    let mut rb = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut rb, &f);
    let mut sb1 = f.scene(true);
    sb1.post.bloom_intensity = 0.0;
    sb1.post.exposure_mode = test_support::manual_exposure(t + 5.0).exposure_mode;
    let _ = rb.render_to_rgba8(&ctx.device, &ctx.queue, &sb1);
    let mut sb2 = f.scene(true);
    sb2.post.bloom_intensity = 0.0;
    sb2.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let (rgba_b, _, _) = rb.render_to_rgba8(&ctx.device, &ctx.queue, &sb2);
    let ev_b = rb.read_exposure(&ctx.device, &ctx.queue).expect("rb readout").ev100;

    eprintln!("first_auto_frame: t={t:.4} ev_a(t+1)={ev_a:.4} ev_b(t+5)={ev_b:.4}");
    assert!((ev_a - ev_b).abs() <= 0.05, "ev_a={ev_a} ev_b={ev_b}");
    let diff = mean_rgba_abs_diff(&rgba_a, &rgba_b);
    eprintln!("first_auto_frame: mean_rgba_abs_diff={:.5} ({:.3}/255)", diff, diff * 255.0);
    assert!(diff <= 1.5 / 255.0, "mean abs RGBA diff {diff:.6} > 1.5/255");
}

#[test]
fn adapted_exposure_matches_the_twin_on_a_fixture() {
    let Some(ctx) = test_support::physical_context_or_skip("adapted_exposure_matches_the_twin_on_a_fixture") else {
        return;
    };
    let f = fixtures::fixture(FixtureId::CourtyardSun);
    let mut r = test_support::renderer_for(&ctx, phys_config());
    fixtures::upload_fixture(&ctx, &mut r, &f);
    let mut s = f.scene(true);
    s.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);

    let ro = r.read_exposure(&ctx.device, &ctx.queue).expect("readout");
    let resolved = test_support::read_resolved_linear(&ctx, &r);
    assert_eq!(resolved.len(), 256 * 144);
    let lumas: Vec<f32> =
        resolved.iter().map(|px| (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]) / ro.pre_exposure).collect();
    let tiles = exposure_meter_tiles(&lumas, 256, 144);
    let expected = AutoExposure::default().target_ev100(&tiles).unwrap();
    assert!((ro.ev100 - expected).abs() <= 0.03, "gpu ev100={} twin={expected}", ro.ev100);
}

#[test]
fn next_frame_is_pre_exposed_with_the_adapted_value() {
    let Some(ctx) = test_support::physical_context_or_skip("next_frame_is_pre_exposed_with_the_adapted_value") else {
        return;
    };
    let f = fixtures::fixture(FixtureId::RoomLights);
    let mut r = test_support::renderer_for(&ctx, phys_config());
    fixtures::upload_fixture(&ctx, &mut r, &f);

    let mut s0 = f.scene(true);
    s0.post.exposure_mode = test_support::manual_exposure(4.0).exposure_mode;
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s0);

    let mut s1 = f.scene(true);
    s1.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s1);
    let ro1 = r.read_exposure(&ctx.device, &ctx.queue).expect("frame 1 readout");
    let res1 = test_support::read_resolved_linear(&ctx, &r);
    let luma1 = test_support::mean_luminance(&res1);

    let mut s2 = f.scene(false);
    s2.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s2);
    let res2 = test_support::read_resolved_linear(&ctx, &r);
    let luma2 = test_support::mean_luminance(&res2);

    let ratio = luma2 / luma1.max(1.0e-12);
    let expected = ro1.exposure / ro1.pre_exposure;
    let rel = (ratio - expected).abs() / expected.abs().max(1.0e-12);
    assert!(rel <= 0.05, "luma2/luma1={ratio:.5} vs expected {expected:.5} (rel={rel:.4})");
}

#[test]
fn reset_history_snaps_to_the_new_scene() {
    let Some(ctx) = test_support::physical_context_or_skip("reset_history_snaps_to_the_new_scene") else {
        return;
    };
    let room = fixtures::fixture(FixtureId::RoomLights);
    let sun = fixtures::fixture(FixtureId::CourtyardSun);
    let cfg = phys_config();

    let mut fresh_sun = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut fresh_sun, &sun);
    let mut sf = sun.scene(true);
    sf.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = fresh_sun.render_to_rgba8(&ctx.device, &ctx.queue, &sf);
    let sun_ev = fresh_sun.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;

    // With reset_history: snaps to courtyard_sun's EV.
    let mut r_snap = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut r_snap, &room);
    let mut s1 = room.scene(true);
    s1.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r_snap.render_to_rgba8(&ctx.device, &ctx.queue, &s1);
    let room_ev = r_snap.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;

    fixtures::upload_fixture(&ctx, &mut r_snap, &sun);
    let mut s2_snap = sun.scene(true);
    s2_snap.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r_snap.render_to_rgba8(&ctx.device, &ctx.queue, &s2_snap);
    let snapped_ev = r_snap.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;
    assert!((snapped_ev - sun_ev).abs() <= 0.05, "snapped={snapped_ev} fresh_sun={sun_ev}");

    // Without reset_history: adapts slowly from room_lights' EV.
    let mut r_adapt = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut r_adapt, &room);
    let _ = r_adapt.render_to_rgba8(&ctx.device, &ctx.queue, &s1);
    fixtures::upload_fixture(&ctx, &mut r_adapt, &sun);
    let mut s2_adapt = sun.scene(false);
    s2_adapt.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r_adapt.render_to_rgba8(&ctx.device, &ctx.queue, &s2_adapt);
    let adapted_ev = r_adapt.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;
    assert!(
        (adapted_ev - room_ev).abs() <= 0.5,
        "without reset moved too far: room={room_ev} adapted={adapted_ev} sun={sun_ev}"
    );
}

#[test]
fn render_size_change_does_not_snap() {
    let Some(ctx) = test_support::physical_context_or_skip("render_size_change_does_not_snap") else {
        return;
    };
    let sun = fixtures::fixture(FixtureId::CourtyardSun);
    let cfg = phys_config();

    let mut rd = test_support::renderer_for(&ctx, cfg);
    let mut re = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut rd, &sun);
    fixtures::upload_fixture(&ctx, &mut re, &sun);

    let mut s1 = sun.scene(true);
    s1.post.exposure_mode = ExposureMode::Auto(AutoExposure { compensation_ev: 3.0, ..AutoExposure::default() });
    let _ = rd.render_to_rgba8(&ctx.device, &ctx.queue, &s1);
    let _ = re.render_to_rgba8(&ctx.device, &ctx.queue, &s1);
    let ev1_d = rd.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;
    let ev1_e = re.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;

    re.config.output_size = (320, 180);
    let mut s2 = sun.scene(false);
    s2.post.exposure_mode = ExposureMode::Auto(AutoExposure { compensation_ev: 0.0, ..AutoExposure::default() });
    let _ = rd.render_to_rgba8(&ctx.device, &ctx.queue, &s2);
    let _ = re.render_to_rgba8(&ctx.device, &ctx.queue, &s2);
    let ev2_d = rd.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;
    let ev2_e = re.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;

    assert!((ev2_e - ev2_d).abs() <= 0.05, "ev2_e={ev2_e} ev2_d={ev2_d}");
    assert!((ev2_d - ev1_d).abs() <= 0.5, "ev1_d={ev1_d} ev2_d={ev2_d}");
    assert!((ev2_e - ev1_e).abs() <= 0.5, "ev1_e={ev1_e} ev2_e={ev2_e}");
}

#[test]
fn debug_views_freeze_auto_exposure() {
    let Some(ctx) = test_support::physical_context_or_skip("debug_views_freeze_auto_exposure") else {
        return;
    };
    let f = fixtures::fixture(FixtureId::CourtyardSun);
    let mut r = test_support::renderer_for(&ctx, phys_config());
    fixtures::upload_fixture(&ctx, &mut r, &f);

    let mut s1 = f.scene(true);
    s1.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    s1.post.time = 1.0;
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s1);
    let ev1 = r.read_exposure(&ctx.device, &ctx.queue).expect("frame 1 readout").ev100;

    r.config.debug_view = DebugView::Albedo;
    let mut s2 = f.scene(false);
    s2.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    s2.post.time = 1.0 + 1.0 / 60.0;
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s2);
    assert!(r.read_exposure(&ctx.device, &ctx.queue).is_none(), "debug view should report None");

    r.config.debug_view = DebugView::None;
    let mut s3 = f.scene(false);
    s3.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    s3.post.time = 1.0 + 2.0 / 60.0;
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s3);
    let ev3 = r.read_exposure(&ctx.device, &ctx.queue).expect("frame 3 readout").ev100;
    assert!((ev3 - ev1).abs() <= 0.2, "ev1={ev1} ev3={ev3}");
}

#[test]
fn stylised_mode_ignores_auto() {
    let Some(ctx) = test_support::gpu_context_or_skip("stylised_mode_ignores_auto") else {
        return;
    };
    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        output_size: (256, 144),
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        ..RenderConfig::default()
    };
    let mut f_fixed = fixtures::fixture(FixtureId::RoomLights);
    f_fixed.post.exposure_mode = ExposureMode::Fixed;
    let mut f_auto = fixtures::fixture(FixtureId::RoomLights);
    f_auto.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());

    let a = fixtures::render_fixture(&ctx, &f_fixed, cfg, 1);
    let b = fixtures::render_fixture(&ctx, &f_auto, cfg, 1);
    assert_eq!(a.rgba, b.rgba);
}

#[test]
fn manual_frame_after_auto_is_not_overwritten() {
    let Some(ctx) = test_support::physical_context_or_skip("manual_frame_after_auto_is_not_overwritten") else {
        return;
    };
    let f = fixtures::fixture(FixtureId::RoomLights);
    let cfg = phys_config();

    let mut r0 = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut r0, &f);
    let mut s0 = f.scene(true);
    s0.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r0.render_to_rgba8(&ctx.device, &ctx.queue, &s0);
    let t = r0.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;
    let manual_mode = test_support::manual_exposure(t + 2.0).exposure_mode;

    let mut rb = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut rb, &f);
    let mut sb1 = f.scene(true);
    sb1.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = rb.render_to_rgba8(&ctx.device, &ctx.queue, &sb1);
    let mut sb2 = f.scene(true);
    sb2.post.exposure_mode = manual_mode;
    let (rgba_b, _, _) = rb.render_to_rgba8(&ctx.device, &ctx.queue, &sb2);
    assert!(rb.read_exposure(&ctx.device, &ctx.queue).is_none());

    let mut rc = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut rc, &f);
    let mut sc1 = f.scene(true);
    sc1.post.exposure_mode = manual_mode;
    let _ = rc.render_to_rgba8(&ctx.device, &ctx.queue, &sc1);
    let mut sc2 = f.scene(true);
    sc2.post.exposure_mode = manual_mode;
    let (rgba_c, _, _) = rc.render_to_rgba8(&ctx.device, &ctx.queue, &sc2);

    assert_eq!(rgba_b, rgba_c, "manual frame after auto differed from pure manual");
    let mean_rgb: f64 = rgba_b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / (3.0 * 255.0))
        .sum::<f64>()
        / (rgba_b.len() / 4) as f64;
    assert!(mean_rgb >= 10.0 / 255.0, "frame too dark to detect stale publish: mean={mean_rgb:.5}");
}

#[test]
fn views_in_one_submission_keep_their_own_exposure() {
    let Some(ctx) = test_support::physical_context_or_skip("views_in_one_submission_keep_their_own_exposure") else {
        return;
    };
    let room = fixtures::fixture(FixtureId::RoomLights);
    let sun = fixtures::fixture(FixtureId::CourtyardSun);
    let cfg = phys_config();

    let mut r_room_solo = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut r_room_solo, &room);
    let mut sr = room.scene(true);
    sr.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r_room_solo.render_to_rgba8(&ctx.device, &ctx.queue, &sr);
    let ev_room_solo = r_room_solo.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;

    let mut r_sun_solo = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut r_sun_solo, &sun);
    let mut ss = sun.scene(true);
    ss.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    let _ = r_sun_solo.render_to_rgba8(&ctx.device, &ctx.queue, &ss);
    let ev_sun_solo = r_sun_solo.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;

    let mut r_room = test_support::renderer_for(&ctx, cfg);
    let mut r_sun = test_support::renderer_for(&ctx, cfg);
    fixtures::upload_fixture(&ctx, &mut r_room, &room);
    fixtures::upload_fixture(&ctx, &mut r_sun, &sun);

    let mk_target = |label| {
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 256, height: 144, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };
    let (_t1, v1) = mk_target("r26-view-room");
    let (_t2, v2) = mk_target("r26-view-sun");

    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r26-shared-enc") });
    r_room.render_frame(&ctx.device, &ctx.queue, &mut enc, &v1, &sr);
    r_sun.render_frame(&ctx.device, &ctx.queue, &mut enc, &v2, &ss);
    ctx.queue.submit(Some(enc.finish()));

    let ev_room = r_room.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;
    let ev_sun = r_sun.read_exposure(&ctx.device, &ctx.queue).unwrap().ev100;
    assert!((ev_room - ev_room_solo).abs() <= 1.0e-5, "room {ev_room} vs solo {ev_room_solo}");
    assert!((ev_sun - ev_sun_solo).abs() <= 1.0e-5, "sun {ev_sun} vs solo {ev_sun_solo}");
}

#[test]
#[ignore]
fn exposure_pass_time() {
    let Some(ctx) = test_support::physical_context_or_skip("exposure_pass_time") else {
        return;
    };
    if !ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        eprintln!("skipping exposure_pass_time: TIMESTAMP_QUERY unavailable");
        return;
    }
    let t0 = Instant::now();
    let _upscaler = manifold_upscale::Upscaler::new(&ctx.device, &ctx.queue, ctx.info.vendor, ctx.info.backend);
    eprintln!("Upscaler::new: {:.3} ms", t0.elapsed().as_secs_f64() * 1000.0);

    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        output_size: (3840, 2160),
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::TsrRcas,
        ..RenderConfig::default()
    };
    let mut r = test_support::renderer_for(&ctx, cfg);
    let mut f = fixtures::fixture(FixtureId::CourtyardSun);
    f.post.exposure_mode = ExposureMode::Auto(AutoExposure::default());
    fixtures::upload_fixture(&ctx, &mut r, &f);
    r.set_gpu_timing(true);

    let mut exp_ms = Vec::new();
    let mut up_ms = Vec::new();
    for i in 0..64u32 {
        let s = f.scene(i == 0);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
        if let Some(timings) = r.gpu_pass_ms() {
            for (id, ms) in &timings.passes {
                if *id == PassId::Exposure {
                    exp_ms.push(*ms);
                } else if *id == PassId::Upscale {
                    up_ms.push(*ms);
                }
            }
        }
    }
    exp_ms.sort_by(f64::total_cmp);
    up_ms.sort_by(f64::total_cmp);
    let med = |v: &[f64]| v.get(v.len() / 2).copied().unwrap_or(f64::NAN);
    eprintln!(
        "3840x2160 Exposure median={:.4} ms (n={}), Upscale median={:.4} ms (n={})",
        med(&exp_ms),
        exp_ms.len(),
        med(&up_ms),
        up_ms.len()
    );
}
