mod sky_harness;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, HeightFog, LevelMeta};
use manifold_core::{SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::env::{ev100_to_exposure, sun_disc_radiance};
use manifold_render::env_map::{EnvironmentMap, GRADIENT_SOURCE_HEIGHT, GRADIENT_SOURCE_WIDTH, gradient_sky_source};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    ENV_STORE_TARGET, EnvMapTexture, EnvPrefilter, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig,
    Renderer, ShadingModel, UpscaleMode,
};
use sky_harness::{EnvBytes, camera_ray_dir, harness_module, run, smooth_test_map};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const LIGHT_PHYS_SKY_WGSL: &str = include_str!("../src/light_phys_sky.wgsl");
const PHYS_FOG_WGSL: &str = include_str!("../src/phys_fog.wgsl");

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn upload_test_map(ctx: &manifold_render::GpuContext, map: &EnvironmentMap) -> (EnvPrefilter, EnvMapTexture, f32) {
    let scale = (ENV_STORE_TARGET / map.max_value().max(1.0e-20)).min(1.0);
    let prefilter = EnvPrefilter::new(&ctx.device);
    let target = EnvMapTexture::new(&ctx.device);
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r23-env-upload") });
    prefilter.encode(&ctx.device, &ctx.queue, &mut enc, map, 0.0, scale, &target);
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    (prefilter, target, 1.0 / scale)
}

fn upload_world_cells(ctx: &manifold_render::GpuContext, r: &mut Renderer, world: &manifold_core::World) {
    let baked = bake(world, &BakeConfig::default());
    let gpu_cells = pack_cells(world, &baked);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
}

fn fog_apply_module() -> String {
    // Each call consumes 2 vec4 inputs:
    //   inputs[2*i + 0] = vec4(lit.rgb, t)
    //   inputs[2*i + 1] = vec4(dir.xyz, cam_z)
    // Wait: we need openness too -> pack openness in `inputs[3*i + 2].x` (3 inputs per query).
    let entry = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let count = arrayLength(&inputs) / 3u;
  if (idx >= count) { return; }
  let a = inputs[idx * 3u];
  let b = inputs[idx * 3u + 1u];
  let c = inputs[idx * 3u + 2u];
  let res = fog_apply(a.xyz, b.xyz, a.w, b.w, c.x);
  outputs[idx] = vec4<f32>(res, 1.0);
}
"#;
    harness_module(&[LIGHT_PHYS_SKY_WGSL, PHYS_FOG_WGSL], entry)
}

type FogQuery = ([f32; 3], [f32; 3], f32, f32, f32);

fn run_fog_apply(
    ctx: &manifold_render::GpuContext,
    eb: &EnvBytes,
    map: &EnvMapTexture,
    queries: &[FogQuery],
) -> Vec<[f32; 3]> {
    let mut inputs = Vec::with_capacity(queries.len() * 3);
    for &(lit, dir, t, cam_z, openness) in queries {
        inputs.push([lit[0], lit[1], lit[2], t]);
        inputs.push([dir[0], dir[1], dir[2], cam_z]);
        inputs.push([openness, 0.0, 0.0, 0.0]);
    }
    let module = fog_apply_module();
    let raw = run(ctx, &module, eb.as_bytes(), map, &[], &inputs);
    raw[..queries.len()].iter().map(|v| [v[0], v[1], v[2]]).collect()
}

#[test]
fn uniform_fog_transmittance() {
    let Some(ctx) = physical_context_or_skip("uniform_fog_transmittance") else { return };
    let src = smooth_test_map(128, 64);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let mut eb = EnvBytes::default();
    eb.set_ground([0.3, 0.3, 0.3, decode]);
    eb.set_fog([1.0, 1.0, 1.0, 0.1]);
    eb.set_fog_height([0.0, 0.0, 0.0, 1.0]);

    let lit = [1.0, 1.0, 1.0];
    let dir = [1.0, 0.0, 0.0];
    let out = run_fog_apply(
        &ctx,
        &eb,
        &map,
        &[
            (lit, dir, 10.0, 0.0, 0.0),
            (lit, dir, 0.0, 0.0, 0.0),
            (lit, dir, -3.0, 0.0, 0.0),
            (lit, dir, f32::NAN, 0.0, 0.0),
        ],
    );

    let exp_m1 = (-1.0f32).exp();
    for ch in 0..3 {
        assert!((out[0][ch] - exp_m1).abs() < 1.0e-4, "t=10 ch {ch}: got {} expected {exp_m1}", out[0][ch]);
        assert_eq!(out[1][ch], lit[ch], "t=0 must leave lit unchanged");
        assert_eq!(out[2][ch], lit[ch], "t=-3 must leave lit unchanged");
        assert_eq!(out[3][ch], lit[ch], "t=NaN must leave lit unchanged");
    }
}

#[test]
fn zero_density_is_the_identity() {
    let Some(ctx) = physical_context_or_skip("zero_density_is_the_identity") else { return };
    let src = smooth_test_map(128, 64);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let lit = [0.3f32, 7.0, 2.0e4];
    for falloff in [0.0f32, 0.5, 2.0] {
        let mut eb = EnvBytes::default();
        eb.set_ground([0.3, 0.3, 0.3, decode]);
        eb.set_fog([1.0, 0.8, 0.6, 0.0]);
        eb.set_fog_height([falloff, 1.0, 0.5, 1.0]);

        let queries = [
            (lit, [1.0, 0.0, 0.0], 1.0, 0.5, 0.0),
            (lit, [1.0, 0.0, 0.0], 1.0e4, 0.5, 1.0),
            (lit, [0.0, 0.0, -1.0], 1.0e4, 0.5, 1.0),
        ];
        let out = run_fog_apply(&ctx, &eb, &map, &queries);
        for (qi, got) in out.iter().enumerate() {
            for ch in 0..3 {
                assert_eq!(got[ch].to_bits(), lit[ch].to_bits(), "falloff={falloff} q={qi} ch={ch} bit mismatch");
            }
        }
    }
}

#[test]
fn fog_colour_is_the_open_sky_inscatter() {
    let Some(ctx) = physical_context_or_skip("fog_colour_is_the_open_sky_inscatter") else { return };
    let src = smooth_test_map(256, 128);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);
    let sh = src.sh9(0.0);

    let entry = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  let d = inputs[idx].xyz;
  let fc = fog_colour(d);
  let fa = fog_apply(vec3<f32>(0.0), d, 1.0e4, 0.0, 1.0);
  outputs[idx * 2u] = vec4<f32>(fc, 1.0);
  outputs[idx * 2u + 1u] = vec4<f32>(fa, 1.0);
}
"#;
    // Note: harness outputs buffer is sized to inputs.len(); instead run two separate dispatches.
    let _ = entry;
    let mod_colour = harness_module(
        &[LIGHT_PHYS_SKY_WGSL, PHYS_FOG_WGSL],
        r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  outputs[idx] = vec4<f32>(fog_colour(inputs[idx].xyz), 1.0);
}
"#,
    );

    let mut dirs = Vec::new();
    dirs.push([0.0f32, 0.0, 1.0]);
    dirs.push([0.0, 0.0, -1.0]);
    for i in 0..30 {
        let az = (i as f32) * TAU / 30.0;
        let el = (-60.0 + (i as f32) * 4.0).to_radians();
        dirs.push([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]);
    }

    let sun_el = 25.0_f32.to_radians();
    let sun_dir = [sun_el.cos(), 0.0, sun_el.sin()];
    let sun_r = 0.00465f32;
    let sun_lux = 50_000.0f32;
    let sun_rad = sun_disc_radiance(sun_lux, sun_r);

    for g in [0.0f32, 0.5] {
        let mut eb = EnvBytes::default();
        eb.set_ground([0.3, 0.3, 0.3, decode]);
        eb.set_sky_sh(&sh);
        eb.set_fog([1.0, 0.8, 0.6, 1.0]);
        eb.set_fog_height([0.0, 0.0, g, 1.0]);
        eb.set_sun_dir_radius([sun_dir[0], sun_dir[1], sun_dir[2], sun_r]);
        eb.set_sun_radiance([sun_rad, sun_rad, sun_rad, sun_lux]);

        let dir_in: Vec<[f32; 4]> = dirs.iter().map(|&d| [d[0], d[1], d[2], 0.0]).collect();
        let fc = run(&ctx, &mod_colour, eb.as_bytes(), &map, &[], &dir_in);
        let queries: Vec<_> = dirs.iter().map(|&d| ([0.0; 3], d, 1.0e4, 0.0, 1.0)).collect();
        let fa = run_fog_apply(&ctx, &eb, &map, &queries);

        for (i, (c, a)) in fc.iter().zip(fa.iter()).enumerate() {
            for ch in 0..3 {
                let rel = (c[ch] - a[ch]).abs() / a[ch].max(1.0e-3);
                assert!(rel < 1.0e-5, "g={g} dir #{i} ch {ch}: fog_colour={} fog_apply={} rel={rel}", c[ch], a[ch]);
            }
        }

        // Zero direction gives 0.
        let z = run(&ctx, &mod_colour, eb.as_bytes(), &map, &[], &[[0.0, 0.0, 0.0, 0.0]])[0];
        assert_eq!(&z[..3], &[0.0, 0.0, 0.0], "zero direction must return 0");
    }
}

#[test]
fn height_fog_matches_numeric_integration() {
    let Some(ctx) = physical_context_or_skip("height_fog_matches_numeric_integration") else { return };
    let src = smooth_test_map(64, 32);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let density = 0.2f64;
    let falloff = 0.5f64;
    let base = 0.0f64;
    let cam_z = 1.0f64;

    let mut eb = EnvBytes::default();
    eb.set_ground([0.3, 0.3, 0.3, decode]);
    eb.set_fog([1.0, 1.0, 1.0, density as f32]);
    eb.set_fog_height([falloff as f32, base as f32, 0.0, 1.0]);

    let dzs = [-0.5f32, -0.05, 0.0, 0.05, 0.5];
    let ts = [1.0f32, 10.0, 100.0];
    let mut queries = Vec::new();
    let mut expected = Vec::new();
    for &dz in &dzs {
        let xy = (1.0 - dz * dz).sqrt();
        for &t in &ts {
            queries.push(([1.0, 1.0, 1.0], [xy, 0.0, dz], t, cam_z as f32, 0.0));
            // CPU f64 numeric integration with 100,000 midpoint steps.
            let steps = 100_000usize;
            let dt = f64::from(t) / (steps as f64);
            let mut tau = 0.0f64;
            for k in 0..steps {
                let s = (k as f64 + 0.5) * dt;
                let z = cam_z + f64::from(dz) * s;
                tau += density * (-falloff * (z - base)).exp() * dt;
            }
            expected.push((-tau).exp() as f32);
        }
    }

    let out = run_fog_apply(&ctx, &eb, &map, &queries);
    for (i, (got, &exp)) in out.iter().zip(expected.iter()).enumerate() {
        let err = (got[0] - exp).abs();
        assert!(err < 1.0e-3, "case {i}: gpu={} numeric={} err={err}", got[0], exp);
    }
}

#[test]
fn mist_stays_below() {
    let Some(ctx) = physical_context_or_skip("mist_stays_below") else { return };
    let src = smooth_test_map(64, 32);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let mut eb = EnvBytes::default();
    eb.set_ground([0.3, 0.3, 0.3, decode]);
    eb.set_fog([1.0, 1.0, 1.0, 0.5]);
    eb.set_fog_height([1.0, 0.0, 0.0, 1.0]);

    let d_up = [(1.0 - 0.25f32).sqrt(), 0.0, 0.5];
    let d_dn = [(1.0 - 0.04f32).sqrt(), 0.0, -0.2];
    let out = run_fog_apply(&ctx, &eb, &map, &[([1.0; 3], d_up, 1.0e6, 4.0, 0.0), ([1.0; 3], d_dn, 50.0, 0.0, 0.0)]);
    let op_up = 1.0 - out[0][0];
    let op_dn = 1.0 - out[1][0];
    assert!(op_up < 0.05, "high upward ray opacity={op_up:.4} should be < 0.05");
    assert!(op_dn > 0.99, "low downward ray opacity={op_dn:.4} should be > 0.99");
}

#[test]
fn far_fog_equals_the_horizon_sky() {
    let Some(ctx) = physical_context_or_skip("far_fog_equals_the_horizon_sky") else { return };
    let src = smooth_test_map(1024, 512);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let mut eb = EnvBytes::default();
    eb.set_ground([0.3, 0.3, 0.3, decode]);
    eb.set_fog([1.0, 1.0, 1.0, 1.0]);
    eb.set_fog_height([0.0, 0.0, 0.0, 1.0]);

    let sky_mod = harness_module(
        &[LIGHT_PHYS_SKY_WGSL],
        r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  let inp = inputs[idx];
  outputs[idx] = vec4<f32>(sky_radiance(inp.xyz, inp.w), 1.0);
}
"#,
    );

    let mut fog_queries = Vec::with_capacity(32);
    let mut sky_l2_in = Vec::with_capacity(32);
    let mut sky_l0_in = Vec::with_capacity(32);
    let el_up = 0.2_f32.to_radians();
    for i in 0..32 {
        let az = (i as f32) * TAU / 32.0;
        let dz = -0.01f32;
        let xy = (1.0 - dz * dz).sqrt();
        let d_below = [xy * az.cos(), xy * az.sin(), dz];
        fog_queries.push(([0.0; 3], d_below, 1.0e4, 0.0, 1.0));
        sky_l2_in.push([d_below[0], d_below[1], 0.0, 0.5]);
        sky_l0_in.push([el_up.cos() * az.cos(), el_up.cos() * az.sin(), el_up.sin(), 0.0]);
    }

    let fog_out = run_fog_apply(&ctx, &eb, &map, &fog_queries);
    let sky_l2 = run(&ctx, &sky_mod, eb.as_bytes(), &map, &[], &sky_l2_in);
    let sky_l0 = run(&ctx, &sky_mod, eb.as_bytes(), &map, &[], &sky_l0_in);

    for i in 0..32 {
        for ch in 0..3 {
            let rel_l2 = (fog_out[i][ch] - sky_l2[i][ch]).abs() / sky_l2[i][ch].max(1.0);
            assert!(rel_l2 < 1.0e-3, "az #{i} ch {ch}: fog={} sky_l2={} rel={rel_l2}", fog_out[i][ch], sky_l2[i][ch]);
            let rel_l0 = (fog_out[i][ch] - sky_l0[i][ch]).abs() / sky_l0[i][ch].max(1.0);
            assert!(rel_l0 < 0.03, "az #{i} ch {ch}: fog={} sky_l0={} rel={rel_l0}", fog_out[i][ch], sky_l0[i][ch]);
        }
    }
}

#[test]
fn openness_and_albedo_scale_in_scatter() {
    let Some(ctx) = physical_context_or_skip("openness_and_albedo_scale_in_scatter") else { return };
    let src = smooth_test_map(256, 128);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let mut eb_white = EnvBytes::default();
    eb_white.set_ground([0.3, 0.3, 0.3, decode]);
    eb_white.set_fog([1.0, 1.0, 1.0, 0.2]);
    eb_white.set_fog_height([0.0, 0.0, 0.0, 1.0]);

    let lit = [100.0, 200.0, 300.0];
    let dir = [1.0, 0.0, 0.0];
    let t = 5.0f32;
    let trans = (-0.2 * t).exp();
    let out = run_fog_apply(
        &ctx,
        &eb_white,
        &map,
        &[(lit, dir, t, 0.0, 0.0), (lit, dir, t, 0.0, 0.5), (lit, dir, t, 0.0, 1.0)],
    );

    for ch in 0..3 {
        let exp0 = lit[ch] * trans;
        assert!((out[0][ch] - exp0).abs() / exp0 < 1.0e-4, "open=0 ch {ch}: {} vs {exp0}", out[0][ch]);
        let ins_half = out[1][ch] - out[0][ch];
        let ins_full = out[2][ch] - out[0][ch];
        assert!(ins_full > 10.0, "expected visible sky in-scatter");
        assert!((ins_half - 0.5 * ins_full).abs() / ins_full < 1.0e-4, "open=0.5 should give half in-scatter");
    }

    // Tinted albedo (1, 0.5, 0) scales channels proportionally.
    let mut eb_tint = eb_white;
    eb_tint.set_fog([1.0, 0.5, 0.0, 0.2]);
    let tinted = run_fog_apply(&ctx, &eb_tint, &map, &[(lit, dir, t, 0.0, 1.0)])[0];
    let ins_full = [out[2][0] - out[0][0], out[2][1] - out[0][1], out[2][2] - out[0][2]];
    let ins_tint = [tinted[0] - out[0][0], tinted[1] - out[0][1], tinted[2] - out[0][2]];
    assert!((ins_tint[0] - ins_full[0]).abs() / ins_full[0] < 1.0e-4);
    assert!((ins_tint[1] - 0.5 * ins_full[1]).abs() / ins_full[1] < 1.0e-4);
    assert!(ins_tint[2].abs() < 1.0e-3, "albedo.b=0 must suppress blue in-scatter, got {}", ins_tint[2]);
}

#[test]
fn max_opacity_caps() {
    let Some(ctx) = physical_context_or_skip("max_opacity_caps") else { return };
    let src = smooth_test_map(128, 64);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let mut eb_full = EnvBytes::default();
    eb_full.set_ground([0.3, 0.3, 0.3, decode]);
    eb_full.set_fog([1.0, 1.0, 1.0, 1.0]);
    eb_full.set_fog_height([0.0, 0.0, 0.0, 1.0]);

    let lit = [50.0, 100.0, 150.0];
    let dir = [1.0, 0.0, 0.0];
    let ins = run_fog_apply(&ctx, &eb_full, &map, &[([0.0; 3], dir, 1.0e4, 0.0, 1.0)])[0];

    let mut eb_cap = eb_full;
    eb_cap.set_fog_height([0.0, 0.0, 0.0, 0.6]);
    let got = run_fog_apply(&ctx, &eb_cap, &map, &[(lit, dir, 1.0e4, 0.0, 1.0)])[0];

    for ch in 0..3 {
        let exp = 0.4 * lit[ch] + 0.6 * ins[ch];
        let rel = (got[ch] - exp).abs() / exp.max(1.0);
        assert!(rel < 1.0e-4, "max_opacity=0.6 ch {ch}: got {} exp {exp} rel={rel}", got[ch]);
    }
}

#[test]
fn sun_glow_only_with_g() {
    let Some(ctx) = physical_context_or_skip("sun_glow_only_with_g") else { return };
    let src = smooth_test_map(256, 128);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let sun_el = 20.0_f32.to_radians();
    let sun_dir = [sun_el.cos(), 0.0, sun_el.sin()];
    let sun_r = 0.00465f32;
    let e_sun = [60_000.0f32, 55_000.0, 45_000.0];
    let sun_lux = luminance(e_sun);
    let disc = sun_disc_radiance(1.0, sun_r);
    let sun_rad = [e_sun[0] * disc, e_sun[1] * disc, e_sun[2] * disc];
    let albedo = [0.9f32, 0.8, 0.7];

    let mut eb0 = EnvBytes::default();
    eb0.set_ground([0.3, 0.3, 0.3, decode]);
    eb0.set_fog([albedo[0], albedo[1], albedo[2], 1.0]);
    eb0.set_fog_height([0.0, 0.0, 0.0, 1.0]);
    eb0.set_sun_dir_radius([sun_dir[0], sun_dir[1], sun_dir[2], sun_r]);
    eb0.set_sun_radiance([sun_rad[0], sun_rad[1], sun_rad[2], sun_lux]);

    let d_toward = sun_dir;
    let d_away = [-sun_dir[0], 0.0, sun_dir[2]];
    let out0 =
        run_fog_apply(&ctx, &eb0, &map, &[([0.0; 3], d_toward, 1.0e4, 0.0, 1.0), ([0.0; 3], d_away, 1.0e4, 0.0, 1.0)]);

    let g = 0.76f32;
    let mut ebg = eb0;
    ebg.set_fog_height([0.0, 0.0, g, 1.0]);
    let outg =
        run_fog_apply(&ctx, &ebg, &map, &[([0.0; 3], d_toward, 1.0e4, 0.0, 1.0), ([0.0; 3], d_away, 1.0e4, 0.0, 1.0)]);

    let hg = |mu: f32| -> f32 {
        let den = (1.0 + g * g - 2.0 * g * mu).max(1.0e-4);
        (1.0 - g * g) / (4.0 * PI * den * den.sqrt())
    };
    let mu_toward = 1.0f32;
    let mu_away = d_away[0] * sun_dir[0] + d_away[2] * sun_dir[2];

    for ch in 0..3 {
        let diff_t = outg[0][ch] - out0[0][ch];
        let exp_t = albedo[ch] * e_sun[ch] * hg(mu_toward);
        let rel_t = (diff_t - exp_t).abs() / exp_t;
        assert!(rel_t < 0.02, "toward sun ch {ch}: diff={diff_t} exp={exp_t} rel={rel_t}");

        let diff_a = outg[1][ch] - out0[1][ch];
        let exp_a = albedo[ch] * e_sun[ch] * hg(mu_away);
        let rel_a = (diff_a - exp_a).abs() / exp_a.max(1.0);
        assert!(rel_a < 0.02, "away from sun ch {ch}: diff={diff_a} exp={exp_a} rel={rel_a}");
        assert!(diff_t > diff_a * 20.0, "forward scatter {diff_t} must dominate back scatter {diff_a}");
    }
}

#[test]
fn degenerate_inputs_are_finite() {
    let Some(ctx) = physical_context_or_skip("degenerate_inputs_are_finite") else { return };
    let src = smooth_test_map(128, 64);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);
    let sh = src.sh9(0.0);

    let mut eb = EnvBytes::default();
    eb.set_ground([0.3, 0.3, 0.3, decode]);
    eb.set_sky_sh(&sh);
    eb.set_fog([1.0, 1.0, 1.0, 0.5]);
    eb.set_fog_height([1.0, 0.0, 0.0, 1.0]);

    let queries = [
        ([10.0, 20.0, 30.0], [0.0, 0.0, -1.0], 100.0, -1.0e4, 1.0), // deep below base going down
        ([10.0, 20.0, 30.0], [0.0, 0.0, 0.0], 10.0, 0.0, 1.0),      // zero dir
        ([10.0, 20.0, 30.0], [f32::NAN, 0.0, 1.0], 10.0, 0.0, 1.0), // NaN dir
        ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 10.0, 0.0, 1.0),        // straight down
    ];
    let out = run_fog_apply(&ctx, &eb, &map, &queries);
    for (i, c) in out.iter().enumerate() {
        for (ch, &v) in c.iter().enumerate() {
            assert!(v.is_finite() && v >= 0.0, "degenerate case {i} ch {ch}: {v}");
        }
    }

    // Straight down with uniform fog, openness 1: equals sky_irradiance_sh(+z) / pi * opacity.
    let mut eb_unif = eb;
    eb_unif.set_fog([1.0, 1.0, 1.0, 0.5]);
    eb_unif.set_fog_height([0.0, 0.0, 0.0, 1.0]);
    let down = run_fog_apply(&ctx, &eb_unif, &map, &[([0.0; 3], [0.0, 0.0, -1.0], 10.0, 0.0, 1.0)])[0];
    let op = 1.0 - (-5.0f32).exp();
    let expected_irr = manifold_render::env_map::sh9_irradiance(&sh, [0.0, 0.0, 1.0]);
    for ch in 0..3 {
        let exp = (expected_irr[ch] / PI) * op;
        let rel = (down[ch] - exp).abs() / exp.max(1.0);
        assert!(rel < 1.0e-3, "straight down ch {ch}: got {} expected {exp} rel={rel}", down[ch]);
    }
}

#[test]
fn fog_openness_reads_the_cell() {
    let Some(ctx) = physical_context_or_skip("fog_openness_reads_the_cell") else { return };
    let src = smooth_test_map(64, 32);
    let (_pf, map, decode) = upload_test_map(&ctx, &src);

    let mut wb = WorldBuilder::new();
    let sky_cell = wb.euclidean_room(1, 1, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0).at(0, 0);
    let roof_cell = wb.euclidean_room(1, 1, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0).at(0, 0);
    let world = wb.finish(LevelMeta::default());
    let gpu_cells = pack_cells(&world, &bake(&world, &BakeConfig::default()));

    let module = harness_module(
        &[LIGHT_PHYS_SKY_WGSL, PHYS_FOG_WGSL],
        r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  let inp = inputs[idx];
  let o = fog_openness(u32(inp.x), u32(inp.y));
  outputs[idx] = vec4<f32>(o, 0.0, 0.0, 0.0);
}
"#,
    );
    let mut eb = EnvBytes::default();
    eb.set_ground([0.3, 0.3, 0.3, decode]);

    let inputs = [
        [sky_cell as f32, roof_cell as f32, 0.0, 0.0],
        [roof_cell as f32, sky_cell as f32, 0.0, 0.0],
        [roof_cell as f32, roof_cell as f32, 0.0, 0.0],
        [999.0, 999.0, 0.0, 0.0],
    ];
    let out = run(&ctx, &module, eb.as_bytes(), &map, &gpu_cells, &inputs);
    assert_eq!(out[0][0], 1.0);
    assert_eq!(out[1][0], 1.0);
    assert_eq!(out[2][0], 0.0);
    assert_eq!(out[3][0], 0.0);
}

#[test]
fn horizon_has_no_seam() {
    let Some(ctx) = physical_context_or_skip("horizon_has_no_seam") else { return };
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(16, 40, 0.0, 30.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    let world = wb.finish(LevelMeta {
        name: "r23_horizon_seam".into(),
        geometry_mode: GeometryMode::Euclidean,
        fog_density: 0.12,
        ..LevelMeta::default()
    });

    let (w, h) = (512u32, 288u32);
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

    let sun_el = 35.0_f32.to_radians();
    let sun_az = (-45.0_f32).to_radians(); // behind camera's right (+x, -y) when camera faces +y
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Gradient,
        sun_dir: [sun_el.cos() * sun_az.cos(), sun_el.cos() * sun_az.sin(), sun_el.sin()],
        ..SkySettings::default()
    };
    let ev100 = 14.0f32;
    let p = ev100_to_exposure(ev100);
    let cam = Camera {
        cell: patch.at(8, 1),
        pos: [0.5, 0.5, EYE],
        yaw: FRAC_PI_2,
        pitch: 0.0,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        fog_density: 0.12,
        post: manual_exposure(ev100),
        reset_history: reset,
        ..FrameScene::default()
    });

    let gbuf = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let resolved = read_resolved_linear(&ctx, &r);
    let grad_src = gradient_sky_source(&sky, GRADIENT_SOURCE_WIDTH, GRADIENT_SOURCE_HEIGHT);

    let mut floor_gpu_lum = 0.0f64;
    let mut floor_cpu_lum = 0.0f64;
    let mut floor_count = 0usize;

    let mut sky_band_lum = 0.0f64;
    let mut sky_band_count = 0usize;

    for y in 0..h {
        for x in 0..w {
            let idx = (y as usize) * (w as usize) + (x as usize);
            let s = &gbuf.samples[idx];
            let px = resolved[idx];
            let d = camera_ray_dir(&cam, x, y, w, h);

            if s.surf == GBufferSample::SURF_FLOOR && s.t >= 30.0 {
                let xy_len = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1.0e-6);
                let horiz = [d[0] / xy_len, d[1] / xy_len, 0.0];
                let exp = grad_src.sample_bilinear(horiz);
                floor_gpu_lum += f64::from(luminance([px[0], px[1], px[2]]));
                floor_cpu_lum += f64::from(luminance(exp) * p);
                floor_count += 1;
            } else if s.surf == 12 {
                // SURF_SKY == 12
                let el_deg = d[2].clamp(-1.0, 1.0).asin().to_degrees();
                if (0.1..=0.6).contains(&el_deg) {
                    sky_band_lum += f64::from(luminance([px[0], px[1], px[2]]));
                    sky_band_count += 1;
                }
            }
        }
    }

    assert!(floor_count > 100, "expected >100 far floor pixels (t >= 30), got {floor_count}");
    assert!(sky_band_count > 100, "expected >100 near-horizon sky pixels, got {sky_band_count}");

    let floor_mean = floor_gpu_lum / (floor_count as f64);
    let cpu_mean = floor_cpu_lum / (floor_count as f64);
    let sky_mean = sky_band_lum / (sky_band_count as f64);

    let rel_cpu = (floor_mean - cpu_mean).abs() / cpu_mean;
    assert!(rel_cpu < 0.06, "far floor {floor_mean:.5} vs CPU horizon {cpu_mean:.5} (rel={rel_cpu:.4})");

    let rel_sky = (floor_mean - sky_mean).abs() / sky_mean;
    assert!(rel_sky < 0.10, "far floor {floor_mean:.5} vs horizon sky band {sky_mean:.5} (rel={rel_sky:.4})");
}

#[test]
fn indoor_fog_only_absorbs() {
    let Some(ctx) = physical_context_or_skip("indoor_fog_only_absorbs") else { return };
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(4, 12, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 2);
    // Separate open-sky cell elsewhere in the world with sky enabled.
    let _sky_cell = wb.euclidean_room(1, 1, 0.0, 10.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    let world = wb.finish(LevelMeta {
        name: "r23_indoor_fog".into(),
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
        ..RenderConfig::default()
    };
    let sky = SkySettings { enabled: true, model: SkyModel::Gradient, ..SkySettings::default() };
    let cam = Camera { cell: room.at(2, 1), pos: [0.5, 0.5, EYE], yaw: FRAC_PI_2, pitch: 0.0, ..Camera::default() };

    let mut r0 = renderer_for(&ctx, cfg);
    r0.set_probe_updates(false);
    upload_world_cells(&ctx, &mut r0, &world);
    let _ = render_frames(&ctx, &mut r0, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        fog_density: 0.0,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let no_fog = read_resolved_linear(&ctx, &r0);
    let gbuf = r0.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    // Use a fresh renderer so frame_index (blue-noise seed) matches frame 0 exactly.
    let mut r1 = renderer_for(&ctx, cfg);
    r1.set_probe_updates(false);
    upload_world_cells(&ctx, &mut r1, &world);
    let _ = render_frames(&ctx, &mut r1, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        fog_density: 0.1,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let with_fog = read_resolved_linear(&ctx, &r1);

    let mut checked = 0usize;
    for i in 0..gbuf.samples.len() {
        let s = &gbuf.samples[i];
        if s.surf == GBufferSample::SURF_WALL && s.t > 9.5 {
            let y0 = luminance([no_fog[i][0], no_fog[i][1], no_fog[i][2]]);
            if y0 > 1.0e-3 {
                let y1 = luminance([with_fog[i][0], with_fog[i][1], with_fog[i][2]]);
                let ratio = y1 / y0;
                let expected = (-0.1 * s.t).exp();
                let rel = (ratio - expected).abs() / expected;
                assert!(rel < 0.05, "wall px {i} (t={:.2}): ratio={ratio:.4} exp={expected:.4} rel={rel:.4}", s.t);
                checked += 1;
            }
        }
    }
    assert!(checked > 50, "expected >50 far wall pixels, checked {checked}");
}

#[test]
fn stylised_fog_is_untouched() {
    let Some(ctx) = physical_context_or_skip("stylised_fog_is_untouched") else { return };
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 12, 0.0, 20.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    let world = wb.finish(LevelMeta {
        name: "r23_stylised_fog".into(),
        geometry_mode: GeometryMode::Euclidean,
        ..LevelMeta::default()
    });

    let cfg = RenderConfig {
        output_size: (128, 72),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Stylised,
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let cam = Camera { cell: patch.at(4, 1), pos: [0.5, 0.5, EYE], yaw: FRAC_PI_2, ..Camera::default() };

    let mut r1 = renderer_for(&ctx, cfg);
    r1.set_probe_updates(false);
    upload_world_cells(&ctx, &mut r1, &world);
    let img1 = render_frames(&ctx, &mut r1, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky: SkySettings { enabled: true, ..SkySettings::default() },
        fog_density: 0.1,
        reset_history: reset,
        ..FrameScene::default()
    });

    let mut r2 = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r2, &world);
    let img2 = render_frames(&ctx, &mut r2, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky: SkySettings {
            enabled: true,
            height_fog: HeightFog {
                falloff: 1.5,
                base_height: 2.0,
                phase_g: 0.7,
                max_opacity: 0.4,
                albedo: [0.2, 0.8, 0.1],
                ..HeightFog::default()
            },
            ..SkySettings::default()
        },
        fog_density: 0.1,
        reset_history: reset,
        ..FrameScene::default()
    });

    assert_eq!(img1, img2, "stylised renderer must ignore HeightFog");
}
