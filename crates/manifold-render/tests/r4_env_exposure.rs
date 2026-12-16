//! Tests for EnvUniforms, exposure math, L2 sky SH quadrature, f16_safe, pre-exposure scaling,
//! and NaN/Inf scrubbing (R4).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::{Camera, ExposureMode};
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::env::{
    DEFAULT_PHYSICAL_EV100, EV100_UNITY, EnvNotes, EnvUniforms, STYL_TO_NITS, build_env_uniforms,
    build_env_uniforms_with, ev100_to_exposure, f16_safe, gradient_sky_radiance, gradient_sky_sh, project_sh,
    sun_disc_radiance,
};
use manifold_render::fixtures::{FixtureId, LOOK_SIZE, fixture, upload_fixture};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_env_uniforms, read_light_targets,
    read_resolved_linear, renderer_for,
};
use manifold_render::{DebugView, DynamicLightInput, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode};
use std::f32::consts::PI;

fn eval_sh_irradiance(sh: &[[f32; 4]; 9], n: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = n;
    let a0 = PI;
    let a1 = 2.0 * PI / 3.0;
    let a2 = PI * 0.25;
    let w = [
        a0 * 0.282095,
        a1 * 0.488603 * y,
        a1 * 0.488603 * z,
        a1 * 0.488603 * x,
        a2 * 1.092548 * x * y,
        a2 * 1.092548 * y * z,
        a2 * 0.315392 * (3.0 * z * z - 1.0),
        a2 * 1.092548 * x * z,
        a2 * 0.546274 * (x * x - y * y),
    ];
    let mut irr = [0.0f32; 3];
    for k in 0..9 {
        for ch in 0..3 {
            irr[ch] += sh[k][ch] * w[k];
        }
    }
    [irr[0].max(0.0), irr[1].max(0.0), irr[2].max(0.0)]
}

#[test]
fn exposure_math() {
    let e9 = ev100_to_exposure(9.0);
    let want9 = 1.0 / 614.4;
    assert!(((e9 - want9) / want9).abs() < 1.0e-6, "ev100(9)={e9} want={want9}");

    let e_unity = ev100_to_exposure(EV100_UNITY);
    assert!((e_unity - 1.0).abs() < 1.0e-6, "ev100(EV100_UNITY)={e_unity}");

    let rad = sun_disc_radiance(1.0e5, 0.00465);
    let want_rad = 1.0e5_f64 / (std::f64::consts::PI * (0.00465_f64.sin().powi(2)));
    let rel = ((f64::from(rad) - want_rad) / want_rad).abs();
    assert!(rel < 1.0e-3, "sun_disc_radiance={rad} want={want_rad} rel={rel}");

    // STYL_TO_NITS matches 1.2 * 2^DEFAULT_PHYSICAL_EV100 and shade_common.wgsl.
    let expected_nits = 1.2 * DEFAULT_PHYSICAL_EV100.exp2();
    assert!((STYL_TO_NITS - expected_nits).abs() < 1.0e-3);
    let shade_common = include_str!("../src/shade_common.wgsl");
    assert!(
        shade_common.contains("const STYL_TO_NITS: f32 = 614.4;"),
        "shade_common.wgsl missing matching STYL_TO_NITS constant"
    );
}

#[test]
fn env_blocks_follow_the_contract() {
    assert_eq!(std::mem::size_of::<EnvUniforms>(), 512);
    let cfg = RenderConfig::default();

    // Stylised mode: exposure [1, 0, 1, 1], flags.y == 0.
    let scene_styl = FrameScene::default();
    let e_styl = build_env_uniforms(&scene_styl, &cfg, false, Some(0.25));
    assert_eq!(e_styl.exposure, [1.0, 0.0, 1.0, 1.0]);
    assert_eq!(e_styl.flags[1], 0);
    assert_eq!(e_styl.ranges, [60.0, 32.0, 96.0, 0.0]);

    // Physical Manual EV 8: x = 1 / 307.2, y = 8, z = x (no prev), then prev = 2x -> w = 0.5.
    let scene_m8 = FrameScene { post: manual_exposure(8.0), ..FrameScene::default() };
    let e_m8 = build_env_uniforms(&scene_m8, &cfg, true, None);
    let want_x = 1.0 / 307.2;
    assert!(((e_m8.exposure[0] - want_x) / want_x).abs() < 1.0e-6);
    assert_eq!(e_m8.exposure[1], 8.0);
    assert_eq!(e_m8.exposure[2], e_m8.exposure[0]);
    assert!((e_m8.exposure[3] - 1.0).abs() < 1.0e-6);

    let e_m8_prev = build_env_uniforms(&scene_m8, &cfg, true, Some(2.0 * e_m8.exposure[0]));
    assert!((e_m8_prev.exposure[2] - 2.0 * e_m8.exposure[0]).abs() < 1.0e-9);
    assert!((e_m8_prev.exposure[3] - 0.5).abs() < 1.0e-6);

    // Physical Fixed uses EV 9 and sets notes.fixed_in_physical.
    let mut notes = EnvNotes::default();
    let scene_fixed = FrameScene::default();
    let e_fixed = build_env_uniforms_with(&scene_fixed, &cfg, true, None, None, &mut notes);
    assert!(notes.fixed_in_physical);
    assert!(!notes.bad_input);
    assert_eq!(e_fixed.exposure[1], DEFAULT_PHYSICAL_EV100);
    assert!(((e_fixed.exposure[0] - 1.0 / 614.4) / (1.0 / 614.4)).abs() < 1.0e-6);

    // Sky disabled: zero sun_radiance, zero SH, flags.y bit 2 clear.
    let mut scene_no_sky = FrameScene::default();
    scene_no_sky.sky.enabled = false;
    scene_no_sky.post = manual_exposure(9.0);
    let e_no_sky = build_env_uniforms(&scene_no_sky, &cfg, true, None);
    assert_eq!(e_no_sky.sun_radiance, [0.0; 4]);
    assert_eq!(e_no_sky.sky_sh, [[0.0; 4]; 9]);
    assert_eq!(e_no_sky.flags[1] & 4, 0);
    assert_eq!(e_no_sky.flags[1] & 1, 1);

    // NaN fog_density -> 0.035; NaN sun_dir -> finite unit direction; both set bad_input.
    let scene_bad_fog = FrameScene { post: manual_exposure(9.0), fog_density: f32::NAN, ..FrameScene::default() };
    let mut notes_fog = EnvNotes::default();
    let e_bad_fog = build_env_uniforms_with(&scene_bad_fog, &cfg, true, None, None, &mut notes_fog);
    assert!(notes_fog.bad_input);
    assert!((e_bad_fog.fog[3] - 0.035).abs() < 1.0e-6);

    let scene_bad_sun = FrameScene {
        post: manual_exposure(9.0),
        sky: SkySettings { sun_dir: [f32::NAN, 0.0, 1.0], ..SkySettings::default() },
        ..FrameScene::default()
    };
    let mut notes_sun = EnvNotes::default();
    let e_bad_sun = build_env_uniforms_with(&scene_bad_sun, &cfg, true, None, None, &mut notes_sun);
    assert!(notes_sun.bad_input);
    let sd = e_bad_sun.sun_dir_radius;
    assert!(sd.iter().all(|v| v.is_finite()));
    let len = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2]).sqrt();
    assert!((len - 1.0).abs() < 1.0e-5);

    // Precomputed SH is copied into sky_sh when sky is enabled.
    let mut custom_sh = [[0.0f32; 4]; 9];
    for (i, c) in custom_sh.iter_mut().enumerate() {
        *c = [i as f32 + 1.0, i as f32 + 2.0, i as f32 + 3.0, 0.0];
    }
    let mut scene_sky_on = FrameScene::default();
    scene_sky_on.sky.enabled = true;
    scene_sky_on.post = manual_exposure(9.0);
    let mut notes_sh = EnvNotes::default();
    let e_sh = build_env_uniforms_with(&scene_sky_on, &cfg, true, None, Some(&custom_sh), &mut notes_sh);
    assert_eq!(e_sh.sky_sh, custom_sh);
    assert_eq!(e_sh.flags[1] & 4, 4);
}

#[test]
fn gradient_sky_sh_reconstructs_irradiance() {
    // Constant sky L = [1.2, 0.8, 0.5]: higher coefficients vanish (< 1e-4) and E(n) = pi * L within 1%.
    let l_const = [1.2f32, 0.8, 0.5];
    let sh_const = project_sh(|_| l_const);
    for (i, c) in sh_const.iter().enumerate().skip(1) {
        for (ch, &val) in c.iter().enumerate().take(3) {
            assert!(val.abs() < 1.0e-4, "constant sky c[{i}][{ch}] = {val}");
        }
    }
    let axes = [
        [1.0f32, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    for n in axes {
        let irr = eval_sh_irradiance(&sh_const, n);
        for ch in 0..3 {
            let want = PI * l_const[ch];
            assert!(((irr[ch] - want) / want).abs() < 0.01, "const irr n={n:?} ch={ch}: got={} want={want}", irr[ch]);
        }
    }

    // Two skies: default enabled and low sun.
    let sky_default = SkySettings { enabled: true, ..SkySettings::default() };
    let low_dir = {
        let v = [0.8f32, 0.0, 0.6];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let sky_low = SkySettings { enabled: true, sun_dir: low_dir, ..SkySettings::default() };

    for sky in [sky_default, sky_low] {
        let t0 = std::time::Instant::now();
        let sh1 = gradient_sky_sh(&sky);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let sh2 = gradient_sky_sh(&sky);
        eprintln!("gradient_sky_sh: {dt_ms:.3} ms");
        // Identical bits across calls.
        assert_eq!(bytemuck::bytes_of(&sh1), bytemuck::bytes_of(&sh2));

        // Brute-force 256 x 512 cosine-weighted irradiance integral at all 6 axis normals.
        const NT: usize = 256;
        const NP: usize = 512;
        let dtheta = std::f64::consts::PI / NT as f64;
        let dphi = 2.0 * std::f64::consts::PI / NP as f64;
        let mut ref_irr = [[0.0f64; 3]; 6];
        for it in 0..NT {
            let theta = (it as f64 + 0.5) * dtheta;
            let st = theta.sin();
            let ct = theta.cos();
            let dw = st * dtheta * dphi;
            for ip in 0..NP {
                let phi = (ip as f64 + 0.5) * dphi;
                let d = [(st * phi.cos()) as f32, (st * phi.sin()) as f32, ct as f32];
                let rad = gradient_sky_radiance(&sky, d);
                for (ai, n) in axes.iter().enumerate() {
                    let ndl = f64::from((d[0] * n[0] + d[1] * n[1] + d[2] * n[2]).max(0.0));
                    if ndl > 0.0 {
                        let w = ndl * dw;
                        ref_irr[ai][0] += f64::from(rad[0]) * w;
                        ref_irr[ai][1] += f64::from(rad[1]) * w;
                        ref_irr[ai][2] += f64::from(rad[2]) * w;
                    }
                }
            }
        }
        for (ai, n) in axes.iter().enumerate() {
            let got = eval_sh_irradiance(&sh1, *n);
            for ch in 0..3 {
                let want = ref_irr[ai][ch] as f32;
                let rel = (got[ch] - want).abs() / want.max(1.0e-4);
                assert!(
                    rel <= 0.06,
                    "sky SH irradiance mismatch n={n:?} ch={ch}: got={} want={want} rel={rel:.4}",
                    got[ch]
                );
            }
        }
    }
}

#[test]
fn f16_safe_maps_every_bad_value() {
    let a = f16_safe([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    assert_eq!(a, [0.0, 65_000.0, 0.0]);
    let b = f16_safe([1.0e9, -3.0, 1.5]);
    assert_eq!(b, [65_000.0, 0.0, 1.5]);
}

#[test]
fn stylised_env_exposure_is_one() {
    let Some(ctx) = gpu_context_or_skip("stylised_env_exposure_is_one") else { return };
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        debug_view: DebugView::None,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let scene = f.scene(true);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let env = read_env_uniforms(&ctx, &r);
    assert_eq!(env.exposure, [1.0, 0.0, 1.0, 1.0]);
    assert_eq!(env.flags[1], 0);
}

#[test]
fn pre_exposure_scales_physical_targets() {
    let Some(ctx) = physical_context_or_skip("pre_exposure_scales_physical_targets") else { return };
    for id in [FixtureId::RoomLights, FixtureId::CourtyardSun] {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: LOOK_SIZE,
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            denoise: manifold_render::Denoise::Raw,
            ..RenderConfig::default()
        };

        let render_at = |ev100: f32| {
            let mut f = fixture(id);
            f.post = manual_exposure(ev100);
            let mut r = renderer_for(&ctx, cfg);
            upload_fixture(&ctx, &mut r, &f);
            let scene = f.scene(true);
            let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            if id == FixtureId::CourtyardSun
                && (ev100 - EV100_UNITY).abs() < 1.0e-5
                && let Ok(dir) = std::env::var("MANIFOLD_R4_OUT")
            {
                let _ = std::fs::create_dir_all(&dir);
                let png = manifold_assets::AtlasImage { width: w, height: h, rgba }.encode_png().expect("encode png");
                let _ = std::fs::write(std::path::Path::new(&dir).join("courtyard_unity.png"), png);
            }
            let lt = read_light_targets(&ctx, &r);
            let res = read_resolved_linear(&ctx, &r);
            (lt, res)
        };

        // Use physical-unit exposures (EV 9 for indoor RoomLights, EV 14 for sunlit CourtyardSun)
        // so neither `firefly_clamp` (6.67 pre-exposed) nor `f16_safe` clips at EV_a.
        let base_ev = match id {
            FixtureId::CourtyardSun => 14.0,
            _ => DEFAULT_PHYSICAL_EV100,
        };
        let (lt_a, res_a) = render_at(base_ev);
        let (lt_b, res_b) = render_at(base_ev + 1.0);
        let aux_a = lt_a.aux.as_ref().expect("aux_a");
        let aux_b = lt_b.aux.as_ref().expect("aux_b");
        let sun_a = lt_a.sun_term.as_ref().expect("sun_a");
        let sun_b = lt_b.sun_term.as_ref().expect("sun_b");

        let check_halved = |label: &str, va: &[[f32; 4]], vb: &[[f32; 4]], check_alpha: bool| {
            assert_eq!(va.len(), vb.len());
            for i in 0..va.len() {
                for ch in 0..3 {
                    let half = va[i][ch] * 0.5;
                    let tol = 2.0e-3 * half.abs() + 1.0e-6;
                    assert!(
                        (vb[i][ch] - half).abs() <= tol,
                        "{id:?} {label} px {i} ch {ch}: a={} b={} half={half} tol={tol}",
                        va[i][ch],
                        vb[i][ch]
                    );
                }
                if check_alpha {
                    assert_eq!(
                        va[i][3].to_bits(),
                        vb[i][3].to_bits(),
                        "{id:?} {label} px {i} alpha changed: {} vs {}",
                        va[i][3],
                        vb[i][3]
                    );
                }
            }
        };

        check_halved("diff", &lt_a.diff, &lt_b.diff, true);
        check_halved("spec", &lt_a.spec, &lt_b.spec, true);
        check_halved("aux", aux_a, aux_b, true);
        check_halved("sun_term", sun_a, sun_b, true);
        check_halved("resolved", &res_a, &res_b, false);
    }
}

#[test]
fn hot_light_at_low_ev_stays_finite() {
    let Some(ctx) = physical_context_or_skip("hot_light_at_low_ev_stays_finite") else { return };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 1.8, mat::WHITE_TILE, mat::WHITE_TILE, mat::CEIL_TILE, false, 0);
    let sky = SkySettings { enabled: false, ..SkySettings::default() };
    let world = b.finish(LevelMeta {
        name: "r4 hot light".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        spawn: Pose::new(p.at(1, 0), 0.5, 0.2, std::f32::consts::FRAC_PI_2),
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);
    let camera = Camera {
        cell: p.at(1, 0),
        pos: [0.5, 0.2, EYE],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        ..Camera::default()
    };
    // Dynamic light of intensity 1e9, 0.5 cells from the north wall of cell (1, 2).
    let dyn_lights = [DynamicLightInput {
        cell: p.at(1, 2),
        pos: [0.5, 0.5, 0.8],
        color: [1.0, 1.0, 1.0],
        intensity: 1.0e9,
        radius: 0.85,
        spot_dir: [0.0, 0.0, 0.0],
        spot_cos: 0.0,
        ..DynamicLightInput::default()
    }];

    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    let scene = FrameScene {
        world: Some(&world),
        camera,
        sky,
        fog_density: 0.0,
        dynamic_lights: &dyn_lights,
        post: manifold_core::view::PostEffectsState { vignette: 0.0, ..manual_exposure(8.0) },
        reset_history: true,
        ..FrameScene::default()
    };
    let (rgba, w, h) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    assert_eq!((w, h), (256, 144));

    let lt = read_light_targets(&ctx, &r);
    let aux = lt.aux.as_ref().expect("aux");
    let sun = lt.sun_term.as_ref().expect("sun_term");
    let res = read_resolved_linear(&ctx, &r);

    for (name, slice) in [
        ("diff", &lt.diff),
        ("spec", &lt.spec),
        ("albedo_rough", &lt.albedo_rough),
        ("aux", aux),
        ("sun_term", sun),
        ("resolved", &res),
    ] {
        for (i, px) in slice.iter().enumerate() {
            assert!(px.iter().all(|v| v.is_finite()), "{name} px {i} non-finite: {px:?}");
        }
    }

    let max_diff = lt.diff.iter().flat_map(|p| [p[0], p[1], p[2]]).fold(0.0f32, f32::max);
    // f16 step at 65000 is 32.0.
    assert!((max_diff - 65_000.0).abs() <= 64.0, "expected hottest diff near 65000 (f16), got {max_diff}");

    let mut hot_resolved = 0usize;
    for (i, px) in res.iter().enumerate() {
        if px[0] >= 60_000.0 && px[1] >= 60_000.0 && px[2] >= 60_000.0 {
            hot_resolved += 1;
            let o = i * 4;
            assert!(
                rgba[o] >= 250 && rgba[o + 1] >= 250 && rgba[o + 2] >= 250,
                "hot resolved pixel {i} ({px:?}) had low RGBA8 {:?}",
                &rgba[o..o + 4]
            );
        }
    }
    assert!(hot_resolved > 10, "expected > 10 hot resolved pixels (>= 60000), got {hot_resolved}");
}

#[test]
fn nan_fog_never_reaches_the_resolved_target() {
    let Some(ctx) = physical_context_or_skip("nan_fog_never_reaches_the_resolved_target") else { return };
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: LOOK_SIZE,
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };

    let render_fog = |density: f32| {
        let mut f = fixture(FixtureId::CourtyardSun);
        f.fog_density = density;
        f.post = manual_exposure(EV100_UNITY);
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let scene = f.scene(true);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        read_resolved_linear(&ctx, &r)
    };

    let res_nan = render_fog(f32::NAN);
    let res_ref = render_fog(0.035);
    assert_eq!(res_nan.len(), res_ref.len());

    for i in 0..res_nan.len() {
        assert!(res_nan[i].iter().all(|v| v.is_finite()), "resolved px {i} non-finite: {:?}", res_nan[i]);
        for ch in 0..3 {
            let a = res_nan[i][ch];
            let b = res_ref[i][ch];
            let tol = 2.0e-3 * b.abs().max(1.0e-4) + 1.0e-5;
            assert!((a - b).abs() <= tol, "px {i} ch {ch}: nan_fog={a} ref_035={b} tol={tol}");
        }
    }
}

#[test]
fn fixed_mode_warns_and_exposes_dark() {
    // Sanity check that ExposureMode::Fixed in physical mode sets exposure.y == 9.0 on GPU.
    let Some(ctx) = physical_context_or_skip("fixed_mode_warns_and_exposes_dark") else { return };
    let mut f = fixture(FixtureId::CourtyardSun);
    f.post.exposure_mode = ExposureMode::Fixed;
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let scene = f.scene(true);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    let env = read_env_uniforms(&ctx, &r);
    assert_eq!(env.exposure[1], DEFAULT_PHYSICAL_EV100);
    assert!(((env.exposure[0] - 1.0 / 614.4) / (1.0 / 614.4)).abs() < 1.0e-6);
}
