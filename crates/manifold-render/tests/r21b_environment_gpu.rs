mod sky_harness;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta};
use manifold_core::{Rng, SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::env::{ev100_to_exposure, gradient_sky_sh, sun_disc_radiance};
use manifold_render::env_map::{
    ENV_SH_HEIGHT, ENV_SH_WIDTH, EnvironmentMap, GRADIENT_SOURCE_HEIGHT, GRADIENT_SOURCE_WIDTH, gradient_sky_source,
    texel_solid_angle, uv_to_dir,
};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    ENV_ALPHA_PER_TEXEL, ENV_MAP_HEIGHT, ENV_MAP_MIPS, ENV_MAP_WIDTH, ENV_STORE_TARGET, EnvMapTexture, EnvPrefilter,
    FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};
use sky_harness::{EnvBytes, camera_ray_dir, harness_module, read_level, run, smooth_test_map};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

const LIGHT_PHYS_SKY_WGSL: &str = include_str!("../src/light_phys_sky.wgsl");
const ENV_PREFILTER_WGSL: &str = include_str!("../src/env_prefilter.wgsl");

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn rot_z(d: [f32; 3], angle: f32) -> [f32; 3] {
    let (s, c) = angle.sin_cos();
    [d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]]
}

fn random_unit_dir(rng: &mut Rng) -> [f32; 3] {
    let z = rng.f32() * 2.0 - 1.0;
    let phi = rng.f32() * TAU;
    let r = (1.0 - z * z).max(0.0).sqrt();
    [r * phi.cos(), r * phi.sin(), z]
}

fn store_scale_for(map: &EnvironmentMap) -> f32 {
    (ENV_STORE_TARGET / map.max_value().max(1.0e-20)).min(1.0)
}

fn upload_map(
    ctx: &manifold_render::GpuContext,
    source: &EnvironmentMap,
    yaw: f32,
    store_scale: f32,
) -> (EnvPrefilter, EnvMapTexture) {
    let prefilter = EnvPrefilter::new(&ctx.device);
    let target = EnvMapTexture::new(&ctx.device);
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("test-env-upload") });
    prefilter.encode(&ctx.device, &ctx.queue, &mut enc, source, yaw, store_scale, &target);
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    (prefilter, target)
}

fn eval_sky_radiance_gpu(
    ctx: &manifold_render::GpuContext,
    map: &EnvMapTexture,
    decode: f32,
    inputs: &[[f32; 4]],
) -> Vec<[f32; 4]> {
    let entry = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  let inp = inputs[idx];
  let rad = sky_radiance(inp.xyz, inp.w);
  outputs[idx] = vec4<f32>(rad, 1.0);
}
"#;
    let module = harness_module(&[LIGHT_PHYS_SKY_WGSL], entry);
    let mut eb = EnvBytes::default();
    eb.set_ground([0.3, 0.3, 0.3, decode]);
    run(ctx, &module, eb.as_bytes(), map, &[], inputs)
}

fn build_open_courtyard() -> manifold_core::World {
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    wb.finish(LevelMeta {
        name: "r21b_open_courtyard".into(),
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

fn make_camera(cell: u32, pos: [f32; 3], yaw: f32, pitch: f32) -> Camera {
    Camera { cell, pos, yaw, pitch, ..Camera::default() }
}

fn level_mean_radiance(texels: &[[f32; 3]], w: u32, h: u32) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    for y in 0..h {
        let d_omega = texel_solid_angle(y, w, h);
        let row = &texels[(y as usize) * (w as usize)..((y as usize) + 1) * (w as usize)];
        for px in row {
            sum[0] += f64::from(px[0]) * d_omega;
            sum[1] += f64::from(px[1]) * d_omega;
            sum[2] += f64::from(px[2]) * d_omega;
        }
    }
    let inv = 1.0 / (4.0 * std::f64::consts::PI);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn cpu_ggx_convolve_dir(src: &EnvironmentMap, n: [f64; 3], alpha: f64, samples: u32) -> [f64; 3] {
    let up = if n[2].abs() < 0.999 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let tx = up[1] * n[2] - up[2] * n[1];
    let ty = up[2] * n[0] - up[0] * n[2];
    let tz = up[0] * n[1] - up[1] * n[0];
    let t_len = (tx * tx + ty * ty + tz * tz).sqrt();
    let t = [tx / t_len, ty / t_len, tz / t_len];
    let b = [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]];

    let a2 = alpha * alpha;
    let inv_n = 1.0 / f64::from(samples);
    let mut sum = [0.0f64; 3];
    let mut w_sum = 0.0f64;
    for i in 0..samples {
        let xi0 = (f64::from(i) + 0.5) * inv_n;
        let xi1 = f64::from(i.reverse_bits()) * 2.328_306_436_538_696_3e-10;
        let cos_t = ((1.0 - xi1) / (1.0 + (a2 - 1.0) * xi1).max(1.0e-12)).max(0.0).sqrt();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let phi = std::f64::consts::TAU * xi0;
        let hx_l = sin_t * phi.cos();
        let hy_l = sin_t * phi.sin();
        let hz_l = cos_t;
        let hx = t[0] * hx_l + b[0] * hy_l + n[0] * hz_l;
        let hy = t[1] * hx_l + b[1] * hy_l + n[1] * hz_l;
        let hz = t[2] * hx_l + b[2] * hy_l + n[2] * hz_l;
        let h_len = (hx * hx + hy * hy + hz * hz).sqrt();
        let h = [hx / h_len, hy / h_len, hz / h_len];
        let ndh = n[0] * h[0] + n[1] * h[1] + n[2] * h[2];
        let l = [2.0 * ndh * h[0] - n[0], 2.0 * ndh * h[1] - n[1], 2.0 * ndh * h[2] - n[2]];
        let ndl = n[0] * l[0] + n[1] * l[1] + n[2] * l[2];
        if ndl > 0.0 {
            let s = src.sample_bilinear([l[0] as f32, l[1] as f32, l[2] as f32]);
            sum[0] += f64::from(s[0]) * ndl;
            sum[1] += f64::from(s[1]) * ndl;
            sum[2] += f64::from(s[2]) * ndl;
            w_sum += ndl;
        }
    }
    if w_sum > 0.0 { [sum[0] / w_sum, sum[1] / w_sum, sum[2] / w_sum] } else { [0.0; 3] }
}

fn cpu_ggx_level(src: &EnvironmentMap, w: u32, h: u32, alpha_inc: f64, samples: u32) -> EnvironmentMap {
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let d = uv_to_dir([u, v]);
            let c = cpu_ggx_convolve_dir(src, [f64::from(d[0]), f64::from(d[1]), f64::from(d[2])], alpha_inc, samples);
            texels.push([c[0] as f32, c[1] as f32, c[2] as f32]);
        }
    }
    EnvironmentMap::new(w, h, texels).unwrap()
}

fn alpha_inc_for_level(m: u32) -> f64 {
    let a_cur = (f64::from(ENV_ALPHA_PER_TEXEL) * f64::from(1u32 << m)).min(1.0);
    let a_prev = if m == 1 { 0.0 } else { (f64::from(ENV_ALPHA_PER_TEXEL) * f64::from(1u32 << (m - 1))).min(1.0) };
    (a_cur * a_cur - a_prev * a_prev).max(0.0).sqrt()
}

#[test]
fn harness_module_validates() {
    let entry = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  let inp = inputs[idx];
  outputs[idx] = vec4<f32>(sky_radiance(inp.xyz, inp.w) + sky_irradiance_sh(inp.xyz), 1.0);
}
"#;
    let module_src = harness_module(&[LIGHT_PHYS_SKY_WGSL], entry);
    assert!(!LIGHT_PHYS_SKY_WGSL.contains("u."), "light_phys_sky.wgsl must not reference `u.`");

    let parsed = naga::front::wgsl::parse_str(&module_src).expect("harness WGSL must parse");
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
    validator.validate(&parsed).expect("harness WGSL must validate");

    // Also validate standalone env_prefilter.wgsl with Naga.
    let prefilter_parsed = naga::front::wgsl::parse_str(ENV_PREFILTER_WGSL).expect("env_prefilter.wgsl must parse");
    validator.validate(&prefilter_parsed).expect("env_prefilter.wgsl must validate");
}

#[test]
fn level0_matches_the_source() {
    let Some(ctx) = physical_context_or_skip("level0_matches_the_source") else { return };
    let base = smooth_test_map(1024, 512);
    let yaw = 0.7f32;
    let scale = store_scale_for(&base);
    let decode = 1.0 / scale;
    let (_pf, target) = upload_map(&ctx, &base, yaw, scale);

    let mut rng = Rng::new(0x21B0_0001);
    let mut inputs = Vec::with_capacity(256);
    for _ in 0..256 {
        let d = random_unit_dir(&mut rng);
        inputs.push([d[0], d[1], d[2], 0.0]);
    }
    let out = eval_sky_radiance_gpu(&ctx, &target, decode, &inputs);

    for (i, (&inp, &got)) in inputs.iter().zip(out.iter()).enumerate() {
        let map_dir = rot_z([inp[0], inp[1], inp[2]], -yaw);
        let expected = base.sample_bilinear(map_dir);
        for ch in 0..3 {
            let rel = (got[ch] - expected[ch]).abs() / expected[ch].max(1.0e-3);
            assert!(
                rel < 0.015,
                "dir #{i} ch {ch}: gpu={} cpu={} rel={rel} (d={:?})",
                got[ch],
                expected[ch],
                &inp[..3]
            );
        }
    }
}

#[test]
fn yaw_turns_the_map_counter_clockwise() {
    let Some(ctx) = physical_context_or_skip("yaw_turns_the_map_counter_clockwise") else { return };
    let (w, h) = (512u32, 256u32);
    let cos_10 = 10.0_f32.to_radians().cos();
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let u = (x as f32 + 0.5) / (w as f32);
            let d = uv_to_dir([u, v]);
            if d[0] >= cos_10 {
                texels.push([100.0, 1.0, 1.0]);
            } else {
                texels.push([1.0, 1.0, 1.0]);
            }
        }
    }
    let src = EnvironmentMap::new(w, h, texels).unwrap();
    let scale = store_scale_for(&src);
    let (_pf, target) = upload_map(&ctx, &src, PI * 0.5, scale);

    let out = eval_sky_radiance_gpu(&ctx, &target, 1.0 / scale, &[[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
    let at_y = out[0];
    let at_x = out[1];
    assert!(at_y[0] > 10.0 * at_y[1], "at +y expected red, got {at_y:?}");
    assert!(at_x[0] < 2.0 * at_x[1], "at +x expected neutral, got {at_x:?}");
}

#[test]
fn constant_map_stays_constant() {
    let Some(ctx) = physical_context_or_skip("constant_map_stays_constant") else { return };
    let val = [123.5f32, 45.25, 8.75];
    let src = EnvironmentMap::new(64, 32, vec![val; 64 * 32]).unwrap();
    let scale = store_scale_for(&src);
    let (_pf, target) = upload_map(&ctx, &src, 0.0, scale);

    for m in 0..ENV_MAP_MIPS {
        let px = read_level(&ctx, &target, m);
        for (idx, &c) in px.iter().enumerate() {
            for ch in 0..3 {
                let expected = val[ch] * scale;
                let rel = (c[ch] - expected).abs() / expected;
                assert!(rel < 0.002, "mip {m} texel {idx} ch {ch}: got {} exp {expected} rel={rel}", c[ch]);
            }
        }
    }
}

#[test]
fn prefilter_preserves_energy() {
    let Some(ctx) = physical_context_or_skip("prefilter_preserves_energy") else { return };
    let base = smooth_test_map(1024, 512);
    let mut texels = base.texels().to_vec();
    let patch_dir = [0.6f32, 0.0, 0.8];
    let cos_2 = 2.0_f32.to_radians().cos();
    for y in 0..512u32 {
        let v = (y as f32 + 0.5) / 512.0;
        for x in 0..1024u32 {
            let u = (x as f32 + 0.5) / 1024.0;
            let d = uv_to_dir([u, v]);
            if d[0] * patch_dir[0] + d[1] * patch_dir[1] + d[2] * patch_dir[2] >= cos_2 {
                let idx = (y as usize) * 1024 + (x as usize);
                texels[idx] = [texels[idx][0] + 1.0e4, texels[idx][1] + 1.0e4, texels[idx][2] + 1.0e4];
            }
        }
    }
    let src = EnvironmentMap::new(1024, 512, texels).unwrap();
    let scale = store_scale_for(&src);
    let (_pf, target) = upload_map(&ctx, &src, 0.0, scale);

    let lvl0 = read_level(&ctx, &target, 0);
    let mean0 = level_mean_radiance(&lvl0, ENV_MAP_WIDTH, ENV_MAP_HEIGHT);

    for m in 1..ENV_MAP_MIPS {
        let w = (ENV_MAP_WIDTH >> m).max(1);
        let h = (ENV_MAP_HEIGHT >> m).max(1);
        let lvlm = read_level(&ctx, &target, m);
        let meanm = level_mean_radiance(&lvlm, w, h);
        for ch in 0..3 {
            let rel = (meanm[ch] - mean0[ch]).abs() / mean0[ch];
            assert!(rel < 0.02, "mip {m} ch {ch}: mean={} vs mip0={} (rel={rel})", meanm[ch], mean0[ch]);
        }
    }
}

#[test]
fn prefilter_matches_a_cpu_reference() {
    let Some(ctx) = physical_context_or_skip("prefilter_matches_a_cpu_reference") else { return };
    let base = smooth_test_map(1024, 512);
    let scale = store_scale_for(&base);
    let decode = 1.0 / scale;
    let (_pf, target) = upload_map(&ctx, &base, 0.0, scale);

    // Progressive CPU pyramid (f64) matching GPU incremental alphas, with 1,024 samples at the
    // queried levels (1, 3, 6).
    let cpu_l1 = cpu_ggx_level(&base, 256, 128, alpha_inc_for_level(1), 64);
    let cpu_l2 = cpu_ggx_level(&cpu_l1, 256, 128, alpha_inc_for_level(2), 64);
    let cpu_l3 = cpu_ggx_level(&cpu_l2, 256, 128, alpha_inc_for_level(3), 64);
    let cpu_l4 = cpu_ggx_level(&cpu_l3, 128, 64, alpha_inc_for_level(4), 128);
    let cpu_l5 = cpu_ggx_level(&cpu_l4, 64, 32, alpha_inc_for_level(5), 256);

    let mut rng = Rng::new(0x21B0_0002);
    let dirs: Vec<[f32; 3]> = (0..64).map(|_| random_unit_dir(&mut rng)).collect();

    for &(lvl, prev_map) in &[(1u32, &base), (3u32, &cpu_l2), (6u32, &cpu_l5)] {
        let inputs: Vec<[f32; 4]> = dirs.iter().map(|&d| [d[0], d[1], d[2], lvl as f32]).collect();
        let gpu = eval_sky_radiance_gpu(&ctx, &target, decode, &inputs);
        let alpha_inc = alpha_inc_for_level(lvl);

        let mut rel_sum = 0.0f64;
        let mut rel_max = 0.0f64;
        for (&d, &g) in dirs.iter().zip(gpu.iter()) {
            let cpu =
                cpu_ggx_convolve_dir(prev_map, [f64::from(d[0]), f64::from(d[1]), f64::from(d[2])], alpha_inc, 1024);
            for ch in 0..3 {
                let rel = (f64::from(g[ch]) - cpu[ch]).abs() / cpu[ch].max(1.0);
                rel_sum += rel;
                rel_max = rel_max.max(rel);
            }
        }
        let rel_mean = rel_sum / (64.0 * 3.0);
        assert!(rel_mean < 0.04, "level {lvl}: mean rel error {rel_mean:.4} >= 0.04");
        assert!(rel_max < 0.10, "level {lvl}: max rel error {rel_max:.4} >= 0.10");
    }
}

#[test]
fn lobe_widens_with_level() {
    let Some(ctx) = physical_context_or_skip("lobe_widens_with_level") else { return };
    let (w, h) = (1024u32, 512u32);
    let mut texels = vec![[0.0f32; 3]; (w * h) as usize];
    // Single bright band at the equator (two centre rows symmetric around theta = pi/2).
    for y in [h / 2 - 1, h / 2] {
        for x in 0..w {
            texels[(y as usize) * (w as usize) + (x as usize)] = [1000.0, 1000.0, 1000.0];
        }
    }
    let src = EnvironmentMap::new(w, h, texels).unwrap();
    let scale = store_scale_for(&src);
    let (_pf, target) = upload_map(&ctx, &src, 0.0, scale);

    let mut prev_moment = 0.0f64;
    for m in 1..=8u32 {
        let lw = (ENV_MAP_WIDTH >> m).max(1);
        let lh = (ENV_MAP_HEIGHT >> m).max(1);
        let px = read_level(&ctx, &target, m);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for y in 0..lh {
            let theta = ((y as f64 + 0.5) / f64::from(lh)) * std::f64::consts::PI;
            let dtheta = theta - std::f64::consts::FRAC_PI_2;
            let d_omega = texel_solid_angle(y, lw, lh);
            let row = &px[(y as usize) * (lw as usize)..((y as usize) + 1) * (lw as usize)];
            for c in row {
                let wt = f64::from(luminance(*c)) * d_omega;
                num += dtheta * dtheta * wt;
                den += wt;
            }
        }
        let moment = num / den.max(1.0e-20);
        assert!(
            moment > prev_moment,
            "mip {m}: angular second moment {moment:.6} did not strictly increase over mip {} ({prev_moment:.6})",
            m - 1
        );
        prev_moment = moment;
    }
}

#[test]
fn sh_irradiance_matches_the_map() {
    let Some(ctx) = physical_context_or_skip("sh_irradiance_matches_the_map") else { return };
    let base = smooth_test_map(512, 256);
    let prep = Arc::new(base.clone().prepare());
    let yaw = 0.6f32;
    let intensity = 1.75f32;

    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    r.set_environment_map(Some(Arc::clone(&prep)));

    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Map,
        map_yaw: yaw,
        map_intensity: intensity,
        ..SkySettings::default()
    };
    let cam = make_camera(0, [0.5, 0.5, EYE], 0.0, 0.0);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });

    let info = r.last_sky_frame().expect("physical frame must record last_sky_frame");
    let expected_sh = prep.small.sh9(yaw);
    for k in 0..9 {
        for ch in 0..3 {
            let exp = expected_sh[k][ch] * intensity;
            let rel = (info.sh[k][ch] - exp).abs() / exp.abs().max(1.0e-3);
            assert!(rel < 1.0e-5, "SH coeff [{k}][{ch}] mismatch: frame={} expected={exp} rel={rel}", info.sh[k][ch]);
        }
    }

    // Evaluate GPU sky_irradiance_sh(n) at 32 seeded normals against numerical hemisphere integral.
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
    let map_tex = r.environment_map_texture().expect("physical env map allocated");

    let mut rng = Rng::new(0x21B0_0003);
    let normals: Vec<[f32; 4]> = (0..32)
        .map(|_| {
            let n = random_unit_dir(&mut rng);
            [n[0], n[1], n[2], 0.0]
        })
        .collect();
    let gpu_irr = run(&ctx, &module, eb.as_bytes(), map_tex, &[], &normals);

    let (bw, bh) = (base.width(), base.height());
    for (idx, (&n4, &got)) in normals.iter().zip(gpu_irr.iter()).enumerate() {
        let n_map = rot_z([n4[0], n4[1], n4[2]], -yaw);
        let mut ref_irr = [0.0f64; 3];
        for y in 0..bh {
            let v = (y as f32 + 0.5) / (bh as f32);
            let d_omega = texel_solid_angle(y, bw, bh);
            for x in 0..bw {
                let u = (x as f32 + 0.5) / (bw as f32);
                let d = uv_to_dir([u, v]);
                let ndl = (d[0] * n_map[0] + d[1] * n_map[1] + d[2] * n_map[2]).max(0.0);
                if ndl > 0.0 {
                    let c = base.texel(x, y);
                    let wt = f64::from(ndl) * d_omega * f64::from(intensity);
                    ref_irr[0] += f64::from(c[0]) * wt;
                    ref_irr[1] += f64::from(c[1]) * wt;
                    ref_irr[2] += f64::from(c[2]) * wt;
                }
            }
        }
        for ch in 0..3 {
            let rel = (f64::from(got[ch]) - ref_irr[ch]).abs() / ref_irr[ch].max(1.0);
            assert!(rel < 0.05, "normal #{idx} ch {ch}: gpu={} ref={} rel={rel}", got[ch], ref_irr[ch]);
        }
    }
}

#[test]
fn sky_radiance_handles_bad_input() {
    let Some(ctx) = physical_context_or_skip("sky_radiance_handles_bad_input") else { return };
    let base = smooth_test_map(256, 128);
    let scale = store_scale_for(&base);
    let decode = 1.0 / scale;
    let (_pf, target) = upload_map(&ctx, &base, 0.0, scale);

    let d_ref = [0.6f32, 0.0, 0.8];
    let inputs = [
        [0.0, 0.0, 0.0, 0.0],                     // 0: zero dir -> 0
        [f32::NAN, 0.0, 1.0, 0.0],                // 1: NaN dir -> 0
        [d_ref[0], d_ref[1], d_ref[2], 0.0],      // 2: ref level 0
        [d_ref[0], d_ref[1], d_ref[2], -3.0],     // 3: level -3 -> level 0
        [d_ref[0], d_ref[1], d_ref[2], f32::NAN], // 4: level NaN -> level 0
        [d_ref[0], d_ref[1], d_ref[2], 11.0],     // 5: ref level 11
        [d_ref[0], d_ref[1], d_ref[2], 40.0],     // 6: level 40 -> level 11
    ];
    let out = eval_sky_radiance_gpu(&ctx, &target, decode, &inputs);
    assert_eq!(&out[0][..3], &[0.0, 0.0, 0.0], "zero dir must return 0");
    assert_eq!(&out[1][..3], &[0.0, 0.0, 0.0], "NaN dir must return 0");
    for idx in [3, 4] {
        for ch in 0..3 {
            assert!(out[idx][ch].is_finite());
            assert!(
                (out[idx][ch] - out[2][ch]).abs() < 1.0e-3,
                "idx {idx} ch {ch}: {} vs {}",
                out[idx][ch],
                out[2][ch]
            );
        }
    }
    for ch in 0..3 {
        assert!(out[6][ch].is_finite());
        assert!((out[6][ch] - out[5][ch]).abs() < 1.0e-3, "level 40 ch {ch}: {} vs {}", out[6][ch], out[5][ch]);
    }

    // ground.w = 0 gives 0.
    let zero_out = eval_sky_radiance_gpu(&ctx, &target, 0.0, &[[d_ref[0], d_ref[1], d_ref[2], 0.0]]);
    assert_eq!(&zero_out[0][..3], &[0.0, 0.0, 0.0], "ground.w = 0 must return 0");

    // Level helpers: sky_level_for_roughness and sky_level_for_cone.
    let entry = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&inputs)) { return; }
  let inp = inputs[idx];
  outputs[idx] = vec4<f32>(sky_level_for_roughness(inp.x), sky_level_for_cone(inp.y), 0.0, 0.0);
}
"#;
    let module = harness_module(&[LIGHT_PHYS_SKY_WGSL], entry);
    let eb = EnvBytes::default();
    let mut helper_in = Vec::new();
    // 0: rough=0, cone=0
    helper_in.push([0.0, 0.0, 0.0, 0.0]);
    // 1..=7: sqrt(alpha(m)) for m=1..=7 (all < 1.0), cone = ENV_ALPHA_PER_TEXEL * 8 at index 1
    for m in 1..=7u32 {
        let alpha = ENV_ALPHA_PER_TEXEL * ((1u32 << m) as f32);
        let cone = if m == 1 { ENV_ALPHA_PER_TEXEL * 8.0 } else { f32::NAN };
        helper_in.push([alpha.sqrt(), cone, 0.0, 0.0]);
    }
    // 8: rough = sqrt(ENV_ALPHA_PER_TEXEL * 2^8) (hits level 8), cone = 20.0 (> 4*pi, clamps to level 11)
    helper_in.push([(ENV_ALPHA_PER_TEXEL * 256.0).sqrt(), 20.0, 0.0, 0.0]);
    // 9: rough = 1.0 (clamped alpha(8) = 1.0 -> log2(1 / ENV_ALPHA_PER_TEXEL)), cone = 10.0 (< 4*pi)
    helper_in.push([1.0, 10.0, 0.0, 0.0]);

    let helper_out = run(&ctx, &module, eb.as_bytes(), &target, &[], &helper_in);
    assert_eq!(helper_out[0][0], 0.0, "roughness 0 must give level 0");
    assert_eq!(helper_out[0][1], 0.0, "cone 0 must give level 0");
    for (m, out_m) in helper_out.iter().enumerate().take(8).skip(1) {
        assert!((out_m[0] - m as f32).abs() < 1.0e-4, "roughness for m={m}: got {} expected {m}", out_m[0]);
    }
    assert!((helper_out[1][1] - 3.0).abs() < 1.0e-4, "cone(alpha*8) got {}", helper_out[1][1]);
    assert_eq!(helper_out[2][1], 0.0, "cone(NaN) must give 0");
    assert!((helper_out[8][0] - 8.0).abs() < 1.0e-4, "roughness for m=8 got {}", helper_out[8][0]);
    assert!((helper_out[8][1] - 11.0).abs() < 1.0e-4, "cone(20) got {}", helper_out[8][1]);
    let expected_r1 = (1.0f32 / ENV_ALPHA_PER_TEXEL).log2();
    assert!((helper_out[9][0] - expected_r1).abs() < 1.0e-4, "roughness 1.0 got {}", helper_out[9][0]);
    let expected_c10 = (10.0f32 / ENV_ALPHA_PER_TEXEL).log2();
    assert!((helper_out[9][1] - expected_c10).abs() < 1.0e-4, "cone(10) got {}", helper_out[9][1]);
}

#[test]
fn physical_frame_shows_the_map() {
    let Some(ctx) = physical_context_or_skip("physical_frame_shows_the_map") else { return };
    let world = build_open_courtyard();
    let base = smooth_test_map(1024, 512);
    let prep = Arc::new(base.clone().prepare());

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
    r.set_environment_map(Some(prep));

    let cam = make_camera(4 * 8 + 4, [0.5, 0.5, EYE], 0.0, 50.0_f32.to_radians());
    let intensity = 2.0f32;
    let ev100 = 12.0f32;
    let p = ev100_to_exposure(ev100);
    let sky = SkySettings { enabled: true, model: SkyModel::Map, map_intensity: intensity, ..SkySettings::default() };

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(ev100),
        reset_history: reset,
        ..FrameScene::default()
    });

    let resolved = read_resolved_linear(&ctx, &r);
    assert_eq!(resolved.len(), (w * h) as usize);

    // Four 16 x 16 sky blocks across the upper portion of the frame.
    let blocks = [(24u32, 12u32), (96, 12), (160, 12), (112, 56)];
    for &(bx, by) in &blocks {
        let mut gpu_sum = [0.0f64; 3];
        let mut cpu_sum = [0.0f64; 3];
        for dy in 0..16u32 {
            for dx in 0..16u32 {
                let x = bx + dx;
                let y = by + dy;
                let px = resolved[(y as usize) * (w as usize) + (x as usize)];
                let d = camera_ray_dir(&cam, x, y, w, h);
                let exp = base.sample_bilinear(d);
                for ch in 0..3 {
                    gpu_sum[ch] += f64::from(px[ch]);
                    cpu_sum[ch] += f64::from(exp[ch] * intensity * p);
                }
            }
        }
        for ch in 0..3 {
            let gpu_mean = gpu_sum[ch] / 256.0;
            let cpu_mean = cpu_sum[ch] / 256.0;
            let rel = (gpu_mean - cpu_mean).abs() / cpu_mean.max(1.0e-4);
            assert!(rel < 0.05, "block ({bx},{by}) ch {ch}: gpu={gpu_mean:.5} cpu={cpu_mean:.5} rel={rel:.4}");
        }
    }
}

#[test]
fn map_sun_replaces_the_settings_sun() {
    let Some(ctx) = physical_context_or_skip("map_sun_replaces_the_settings_sun") else { return };
    let (w, h) = (1024u32, 512u32);
    let elev = 40.0_f64.to_radians();
    let az = 30.0_f64.to_radians();
    let sun_dir = [elev.cos() * az.cos(), elev.cos() * az.sin(), elev.sin()];
    let sun_rad = 0.27_f64.to_radians();
    let cos_sun = sun_rad.cos();
    let sun_rgb = [2.0e5_f64, 0.95 * 2.0e5_f64, 0.9 * 2.0e5_f64];

    let wf = w as f64;
    let hf = h as f64;
    let mut texels = Vec::with_capacity((w * h) as usize);
    let mut painted_excess = [0.0f64; 3];
    let sun_theta = sun_dir[2].acos();

    for y in 0..h {
        let th_c = ((y as f64 + 0.5) / hf) * std::f64::consts::PI;
        let d_omega = texel_solid_angle(y, w, h);
        let near = (th_c - sun_theta).abs() < 1.2_f64.to_radians();
        for x in 0..w {
            let base = [0.3f32, 0.45, 0.75];
            if near {
                let mut hits = 0u32;
                for sy in 0..8 {
                    let th = ((y as f64 + (sy as f64 + 0.5) / 8.0) / hf) * std::f64::consts::PI;
                    let sin_t = th.sin();
                    let cos_t = th.cos();
                    for sx in 0..8 {
                        let ph = (0.5 - (x as f64 + (sx as f64 + 0.5) / 8.0) / wf) * std::f64::consts::TAU;
                        let dot = sin_t * ph.cos() * sun_dir[0] + sin_t * ph.sin() * sun_dir[1] + cos_t * sun_dir[2];
                        if dot >= cos_sun {
                            hits += 1;
                        }
                    }
                }
                if hits > 0 {
                    let cov = f64::from(hits) / 64.0;
                    let px = [
                        (f64::from(base[0]) * (1.0 - cov) + sun_rgb[0] * cov) as f32,
                        (f64::from(base[1]) * (1.0 - cov) + sun_rgb[1] * cov) as f32,
                        (f64::from(base[2]) * (1.0 - cov) + sun_rgb[2] * cov) as f32,
                    ];
                    painted_excess[0] += (f64::from(px[0]) - f64::from(base[0])) * d_omega;
                    painted_excess[1] += (f64::from(px[1]) - f64::from(base[1])) * d_omega;
                    painted_excess[2] += (f64::from(px[2]) - f64::from(base[2])) * d_omega;
                    texels.push(px);
                    continue;
                }
            }
            texels.push(base);
        }
    }

    let prep_sun = Arc::new(EnvironmentMap::new(w, h, texels).unwrap().prepare());
    let prep_no_sun = Arc::new(smooth_test_map(256, 128).prepare());

    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    r.set_environment_map(Some(prep_sun));

    let yaw = 0.5f32;
    let intensity = 2.5f32;
    let cam = make_camera(0, [0.5, 0.5, EYE], 0.0, 0.0);
    let sky = SkySettings {
        enabled: true,
        model: SkyModel::Map,
        map_yaw: yaw,
        map_intensity: intensity,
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

    let info = r.last_sky_frame().unwrap();
    assert_eq!(info.model_code, 2);
    let expected_az = az + f64::from(yaw);
    let expected_dir = [elev.cos() * expected_az.cos(), elev.cos() * expected_az.sin(), elev.sin()];
    let dot = (f64::from(info.sun_dir[0]) * expected_dir[0]
        + f64::from(info.sun_dir[1]) * expected_dir[1]
        + f64::from(info.sun_dir[2]) * expected_dir[2])
        .clamp(-1.0, 1.0);
    let angle_deg = dot.acos().to_degrees();
    assert!(angle_deg < 0.2, "turned map sun dir off by {angle_deg} deg");

    let expected_lux =
        (0.2126 * painted_excess[0] + 0.7152 * painted_excess[1] + 0.0722 * painted_excess[2]) * f64::from(intensity);
    let lux_rel = (f64::from(info.sun_lux) - expected_lux).abs() / expected_lux;
    assert!(lux_rel < 0.03, "sun_lux={} vs expected={expected_lux} rel={lux_rel}", info.sun_lux);

    let expected_rad_lum = info.sun_lux * sun_disc_radiance(1.0, info.sun_radius);
    let rad_lum = luminance(info.sun_radiance);
    let rad_rel = (rad_lum - expected_rad_lum).abs() / expected_rad_lum;
    assert!(rad_rel < 1.0e-4, "sun_radiance lum={rad_lum} vs expected={expected_rad_lum} rel={rad_rel}");

    // Map without sun gives sun_lux == 0.
    r.set_environment_map(Some(prep_no_sun));
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let info_no_sun = r.last_sky_frame().unwrap();
    assert_eq!(info_no_sun.model_code, 2);
    assert_eq!(info_no_sun.sun_lux, 0.0);

    // SkyModel::Map without a map falls back to Gradient (model_code == 0) and R4's settings sun.
    r.set_environment_map(None);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let info_fallback = r.last_sky_frame().unwrap();
    assert_eq!(info_fallback.model_code, 0);
    assert_eq!(info_fallback.sun_lux, sky.sun_illuminance_lux);
}

#[test]
fn gradient_frame_is_in_physical_units() {
    let Some(ctx) = physical_context_or_skip("gradient_frame_is_in_physical_units") else { return };
    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);

    let sky = SkySettings { enabled: true, model: SkyModel::Gradient, ..SkySettings::default() };
    let cam = make_camera(0, [0.5, 0.5, EYE], 0.0, 0.0);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });

    let info = r.last_sky_frame().unwrap();
    assert_eq!(info.model_code, 0);
    let grad_src = gradient_sky_source(&sky, GRADIENT_SOURCE_WIDTH, GRADIENT_SOURCE_HEIGHT);
    let expected_sh = grad_src.box_resample(ENV_SH_WIDTH, ENV_SH_HEIGHT).sh9(0.0);
    for k in 0..9 {
        for ch in 0..3 {
            let err = (info.sh[k][ch] - expected_sh[k][ch]).abs();
            let tol = 1.0e-5 * expected_sh[0][ch].abs().max(1.0);
            assert!(err <= tol, "SH[{k}][{ch}] got {} exp {} err={err} tol={tol}", info.sh[k][ch], expected_sh[k][ch]);
        }
    }

    let r4_sh = gradient_sky_sh(&sky);
    let y_phys_c0 = luminance(info.sh[0]);
    let y_r4_c0 = luminance([r4_sh[0][0], r4_sh[0][1], r4_sh[0][2]]);
    assert!(y_phys_c0 > 1000.0 * y_r4_c0, "physical c0 lum {y_phys_c0} should exceed 1000x R4 {y_r4_c0}");

    let expected_scale = store_scale_for(&grad_src);
    let expected_decode = 1.0 / expected_scale;
    assert!(
        (info.ground[3] - expected_decode).abs() / expected_decode < 1.0e-6,
        "ground.w={} vs 1/store_scale={expected_decode}",
        info.ground[3]
    );
}

#[test]
fn uploads_only_on_change() {
    let Some(ctx) = physical_context_or_skip("uploads_only_on_change") else { return };
    let world = build_open_courtyard();
    let prep = Arc::new(smooth_test_map(512, 256).prepare());

    let (w, h) = (128u32, 72u32);
    let cfg = RenderConfig {
        output_size: (w, h),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    r.set_environment_map(Some(prep));

    let cam = make_camera(4 * 8 + 4, [0.5, 0.5, EYE], 0.0, 50.0_f32.to_radians());
    let mut sky =
        SkySettings { enabled: true, model: SkyModel::Map, map_yaw: 0.0, map_intensity: 1.0, ..SkySettings::default() };

    // 3 identical frames -> 1 upload.
    let _ = render_frames(&ctx, &mut r, 3, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(r.environment_upload_count(), 1);

    // Change yaw -> 2 uploads.
    sky.map_yaw = 0.5;
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(r.environment_upload_count(), 2);
    let res1 = read_resolved_linear(&ctx, &r);
    let mean1: f64 = res1[0..(w as usize) * 24].iter().map(|p| f64::from(luminance([p[0], p[1], p[2]]))).sum::<f64>()
        / ((w as usize) * 24) as f64;

    // Change map_intensity only -> still 2 uploads, resolved sky doubles within 2 %.
    sky.map_intensity = 2.0;
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(r.environment_upload_count(), 2);
    let res2 = read_resolved_linear(&ctx, &r);
    let mean2: f64 = res2[0..(w as usize) * 24].iter().map(|p| f64::from(luminance([p[0], p[1], p[2]]))).sum::<f64>()
        / ((w as usize) * 24) as f64;
    let ratio = mean2 / mean1;
    assert!((ratio - 2.0).abs() / 2.0 < 0.02, "intensity 1 -> 2 ratio={ratio:.4}");

    // Gradient model with new sun_dir -> 3 uploads.
    sky.model = SkyModel::Gradient;
    sky.sun_dir = [0.0, 0.6, 0.8];
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(r.environment_upload_count(), 3);

    // enabled = false -> still 3 uploads and sky_radiance is 0 in harness.
    sky.enabled = false;
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(r.environment_upload_count(), 3);
    let info = r.last_sky_frame().unwrap();
    assert_eq!(info.ground[3], 0.0);
    let map_tex = r.environment_map_texture().unwrap();
    let rad = eval_sky_radiance_gpu(&ctx, map_tex, info.ground[3], &[[0.0, 0.0, 1.0, 0.0]]);
    assert_eq!(&rad[0][..3], &[0.0, 0.0, 0.0]);
}

#[test]
fn stylised_ignores_sky_model() {
    let Some(ctx) = physical_context_or_skip("stylised_ignores_sky_model") else { return };
    let world = build_open_courtyard();
    let prep = Arc::new(smooth_test_map(256, 128).prepare());

    let cfg = RenderConfig {
        output_size: (128, 72),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Stylised,
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let cam = make_camera(4 * 8 + 4, [0.5, 0.5, EYE], 0.0, 35.0_f32.to_radians());

    let mut r1 = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r1, &world);
    let img1 = render_frames(&ctx, &mut r1, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky: SkySettings { enabled: true, model: SkyModel::Gradient, ..SkySettings::default() },
        reset_history: reset,
        ..FrameScene::default()
    });

    let mut r2 = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r2, &world);
    r2.set_environment_map(Some(prep));
    let img2 = render_frames(&ctx, &mut r2, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky: SkySettings {
            enabled: true,
            model: SkyModel::Map,
            map_yaw: 1.2,
            map_intensity: 5000.0,
            ..SkySettings::default()
        },
        reset_history: reset,
        ..FrameScene::default()
    });

    assert_eq!(img1, img2, "stylised renderer must ignore SkyModel and environment maps");
}

#[test]
fn no_nan_from_extreme_maps() {
    let Some(ctx) = physical_context_or_skip("no_nan_from_extreme_maps") else { return };
    let (w, h) = (128u32, 64u32);
    let mut texels = vec![[1.0f32, 1.0, 1.0]; (w * h) as usize];
    texels[10] = [1.0e30, 1.0e30, 1.0e30];
    texels[20] = [1.0e-30, 1.0e-30, 1.0e-30];
    let src = EnvironmentMap::new(w, h, texels).unwrap();
    let scale = store_scale_for(&src);
    let (_pf, target) = upload_map(&ctx, &src, 0.0, scale);

    for m in 0..ENV_MAP_MIPS {
        let px = read_level(&ctx, &target, m);
        for (idx, c) in px.iter().enumerate() {
            for (ch, &val) in c.iter().enumerate() {
                assert!(val.is_finite() && (0.0..=65_000.0).contains(&val), "mip {m} idx {idx} ch {ch}: {val}");
            }
        }
    }

    // Also render a physical frame with the extreme map and check every resolved pixel is finite.
    let prep = Arc::new(src.prepare());
    let world = build_open_courtyard();
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_world_cells(&ctx, &mut r, &world);
    r.set_environment_map(Some(prep));
    let cam = make_camera(4 * 8 + 4, [0.5, 0.5, EYE], 0.0, 45.0_f32.to_radians());
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky: SkySettings { enabled: true, model: SkyModel::Map, ..SkySettings::default() },
        post: manual_exposure(12.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    let resolved = read_resolved_linear(&ctx, &r);
    for (idx, px) in resolved.iter().enumerate() {
        assert!(px.iter().all(|v| v.is_finite()), "non-finite resolved pixel at {idx}: {px:?}");
    }
}

#[test]
#[ignore]
fn env_upload_cost() {
    let Some(ctx) = physical_context_or_skip("env_upload_cost") else { return };
    let src = smooth_test_map(2048, 1024);
    let scale = store_scale_for(&src);
    let prefilter = EnvPrefilter::new(&ctx.device);
    let target = EnvMapTexture::new(&ctx.device);

    // Warmup.
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    prefilter.encode(&ctx.device, &ctx.queue, &mut enc, &src, 0.0, scale, &target);
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    let mut samples_ms = Vec::with_capacity(10);
    for _ in 0..10 {
        let t0 = std::time::Instant::now();
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        prefilter.encode(&ctx.device, &ctx.queue, &mut enc, &src, 0.0, scale, &target);
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples_ms.sort_by(f64::total_cmp);
    println!("R21b env_upload_cost (2048x1024, median of 10 wall-clock): {:.2} ms", samples_ms[5]);
}
