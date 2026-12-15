//! R55a analytic GPU referee tests for the physical shading model:
//! - One-bounce white furnace at Ultra (`L_e * (1 + a * kd)` within 2%, `L_e * (1 + 0.8)` within 5%).
//! - Inverse square & rectangle form factor of a ceiling panel at two heights.
//! - GPU integration of `light_phys_brdf.wgsl` (standalone with prelude) vs CPU f64 integration & fit.
//! - Roughness 0.1 / 0.5 / 0.9 spheres in the furnace room against the physical model.
//! - No NaN / Inf / scrubbed-black pixels with the sun in view at EV100 8 over mirror & glossy metal.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshNode, NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, rel_error, render_frames, renderer_for,
};
use manifold_render::{
    FrameScene, GBufferSample, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel, UpscaleMode, ev100_to_exposure,
};
use std::f32::consts::{FRAC_PI_2, PI};

/// CPU reference formulas matching `crates/manifold-render/src/light_phys_brdf.wgsl` and
/// `crates/manifold-render/src/light_phys_lights.wgsl`.
#[allow(dead_code)]
mod expected {
    use std::f64::consts::PI as PI64;

    pub const ROUGH_MIN: f32 = 0.045;
    pub const DIELECTRIC_F0: f32 = 0.04;
    pub const PRE_EXPOSED_GREY: f32 = 0.104_166_67;
    pub const REFLECT_MAX_ROUGHNESS: f32 = 0.6;
    pub const GGX_D_DENOM_MIN: f64 = 1.0e-12;
    pub const SMITH_V_DENOM_MIN: f64 = 1.0e-7;
    pub const PANEL_RADIANCE: [f32; 3] = [3.8, 3.648, 3.268];

    pub fn srgb_oetf(lin: f32) -> f32 {
        let x = lin.clamp(0.0, 1.0);
        if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
    }

    pub fn srgb_eotf_ch(c: f32) -> f32 {
        let x = c.max(0.0);
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    }

    pub fn srgb_eotf(c: [f32; 3]) -> [f32; 3] {
        [srgb_eotf_ch(c[0]), srgb_eotf_ch(c[1]), srgb_eotf_ch(c[2])]
    }

    pub fn srgb_to_lin(c: [f32; 3]) -> [f32; 3] {
        [c[0].max(0.0).powf(2.2), c[1].max(0.0).powf(2.2), c[2].max(0.0).powf(2.2)]
    }

    pub fn luminance(c: [f32; 3]) -> f32 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    pub fn fresnel_avg(f0: f32) -> f32 {
        f0 + (1.0 - f0) / 21.0
    }

    pub fn kd(f0: f32, metallic: f32) -> f32 {
        (1.0 - fresnel_avg(f0)) * (1.0 - metallic.clamp(0.0, 1.0))
    }

    pub fn fresnel_schlick_f64(f0: f64, vdh: f64) -> f64 {
        let om = 1.0 - vdh.clamp(0.0, 1.0);
        let om2 = om * om;
        f0 + (1.0 - f0) * (om2 * om2 * om)
    }

    pub fn ggx_d_f64(ndh: f64, a2: f64) -> f64 {
        let ndh2 = ndh * ndh;
        let d = (1.0 - ndh2) + ndh2 * a2;
        a2 / (PI64 * d * d).max(GGX_D_DENOM_MIN)
    }

    pub fn smith_vis_f64(ndv: f64, ndl: f64, a2: f64) -> f64 {
        let gv = ndl * (ndv * ndv * (1.0 - a2) + a2).sqrt();
        let gl = ndv * (ndl * ndl * (1.0 - a2) + a2).sqrt();
        0.5 / (gv + gl).max(SMITH_V_DENOM_MIN)
    }

    /// Analytic height-correlated Smith split-sum fit matching `light_phys_brdf.wgsl::env_brdf_approx`.
    pub fn env_brdf_approx(f0: f32, rough: f32, ndv: f32) -> f32 {
        let r = rough.clamp(ROUGH_MIN, 1.0);
        let nv = ndv.clamp(0.0, 1.0);
        let a = r * r;
        let a2 = a * a;
        let u = a / (a + nv);
        let u2 = u * u;
        let inv_e_minus_1 =
            -2.334_653 * a - 0.381_639_3 * a2 - 0.108_439_5 * a * a2 + 0.189_038_3 * a * nv + 2.944_453 * a2 * nv
                - 0.730_963_9 * a * nv * nv
                - 0.037_294_14 * u
                + 1.534_879 * u2
                - 1.882_206 * u * u2
                + 1.311_699 * u * a
                + 1.888_81 * u2 * a
                + 2.643_497 * u * nv;
        let e_ss = 1.0 / (1.0 + inv_e_minus_1.max(0.0));
        let om = 1.0 - nv;
        let f5 = om * om * om * om * om;
        let g_b = 40.023_04 * a + 4.245_918 * a2 - 21.751_72 * a * nv + 0.141_769_2 * u + 2.963_738 * u2
            - 11.481_37 * u * a
            - 28.477_89 * u * nv
            - 11.085_63 * r * u;
        let b = (f5 / (1.0 + g_b.max(0.0))).clamp(0.0, e_ss);
        let a_term = (e_ss - b).max(0.0);
        f0 * a_term + b
    }

    pub fn spec_energy_comp(f0: f32, rough: f32, ndv: f32) -> f32 {
        let e_ss = env_brdf_approx(1.0, rough, ndv).max(1.0e-3);
        1.0 + f0 * (1.0 / e_ss - 1.0)
    }

    /// Exact closed-form irradiance at a point directly below the centre of a parallel one-sided
    /// Lambertian rectangle of half-extents `(a, b)` at height `h` with radiance `l`.
    pub fn rect_irradiance_centre(l: [f32; 3], a: f32, b: f32, h: f32) -> [f32; 3] {
        let (a, b, h) = (f64::from(a), f64::from(b), f64::from(h));
        let ra = (a * a + h * h).sqrt();
        let rb = (b * b + h * h).sqrt();
        let form = 2.0 * ((a / ra) * (b / ra).atan() + (b / rb) * (a / rb).atan());
        [
            (f64::from(l[0]) * form) as f32,
            (f64::from(l[1]) * form) as f32,
            (f64::from(l[2]) * form) as f32,
        ]
    }

    /// Stratified `n x n` GGX half-vector importance sampling of single-scattering directional albedo
    /// in `f64`, matching the GPU integrator in test 3a.
    pub fn dfg_integrated(f0: f64, rough: f64, mu: f64, n: usize) -> f64 {
        let r = rough.clamp(f64::from(ROUGH_MIN), 1.0);
        let alpha = r * r;
        let a2 = alpha * alpha;
        let vx = (1.0 - mu * mu).max(0.0).sqrt();
        let vz = mu;
        let inv_n = 1.0 / n as f64;
        let mut sum = 0.0f64;
        for iy in 0..n {
            let u2 = (iy as f64 + 0.5) * inv_n;
            let phi = 2.0 * PI64 * u2;
            let cos_p = phi.cos();
            for ix in 0..n {
                let u1 = (ix as f64 + 0.5) * inv_n;
                let cos_t = ((1.0 - u1) / (1.0 + (a2 - 1.0) * u1)).max(0.0).sqrt();
                let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                let hx = sin_t * cos_p;
                let hz = cos_t;
                let vdh = vx * hx + vz * hz;
                if vdh <= 0.0 {
                    continue;
                }
                let lz = 2.0 * vdh * hz - vz;
                if lz <= 0.0 {
                    continue;
                }
                let ndh = hz.clamp(0.0, 1.0);
                let d = ggx_d_f64(ndh, a2);
                let vis = smith_vis_f64(mu, lz, a2);
                let f = fresnel_schlick_f64(f0, vdh);
                let pdf = d * ndh / (4.0 * vdh);
                if pdf > 0.0 {
                    sum += (d * vis * f * lz) / pdf;
                }
            }
        }
        sum / (n * n) as f64
    }
}

const W: u32 = 256;
const H: u32 = 144;
const FURNACE_MAT: u8 = 200;

fn solid_override(
    albedo_byte: u8,
    rough_byte: u8,
    metal_byte: u8,
    emissive: [f32; 3],
    strength: f32,
) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough_byte, metal_byte, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov.emissive = emissive;
    ov.emissive_strength = strength;
    ov
}

fn region_mean_rgb(pixels: &[[f32; 4]], w: u32, x0: u32, y0: u32, rw: u32, rh: u32) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let n = (rw * rh) as f64;
    for y in y0..(y0 + rh) {
        for x in x0..(x0 + rw) {
            let p = pixels[(y * w + x) as usize];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
        }
    }
    [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32]
}

fn build_uv_sphere(id: &str, radius: f32, color: [f32; 4], rough: f32, metallic: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(metallic);
    pb.add_uv_sphere([0.0, 0.0, radius], radius, 16, 24, color, rough, 0.0);
    let root = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        root,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        radius * 2.0,
    )
}

/// Test 1: One-bounce white furnace at Ultra.
#[test]
fn furnace_one_bounce_at_ultra() {
    let Some(ctx) = physical_context_or_skip("furnace_one_bounce_at_ultra") else { return };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 2.0, FURNACE_MAT, FURNACE_MAT, FURNACE_MAT, false, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let camera = Camera { cell: room.at(1, 1), pos: [0.5, 0.5, 1.0], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let ev100 = 9.0;
    let p_exp = ev100_to_exposure(ev100);

    let render_furnace = |alb_byte: u8, quality: RayQuality| -> (Vec<[f32; 4]>, u32, u32) {
        let mut reg = AssetRegistry::empty();
        reg.set_material_override(FURNACE_MAT, solid_override(alb_byte, 255, 0, [1.0, 1.0, 1.0], 0.2)).unwrap();
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let post = manual_exposure(ev100);
        let _ = render_frames(&ctx, &mut r, 2, |reset| FrameScene {
            world: Some(&world),
            camera,
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let (rw, rh) = r.render_size();
        (read_resolved_linear(&ctx, &r), rw, rh)
    };

    let alb_a_byte = (expected::srgb_oetf(0.8) * 255.0).round() as u8;
    let a_a = expected::srgb_eotf_ch((f32::from(alb_a_byte) / 255.0).clamp(0.02, 0.98));
    let a_b = expected::srgb_eotf_ch(0.02); // black byte 0 clamps to 0.02 in override path
    let k = expected::kd(expected::DIELECTRIC_F0, 0.0);

    let (lin_a, rw, rh) = render_furnace(alb_a_byte, RayQuality::Ultra);
    let (lin_b, _, _) = render_furnace(0, RayQuality::Ultra);
    let (lin_high, _, _) = render_furnace(alb_a_byte, RayQuality::High);

    let (x0, y0, cw, ch) = (rw / 2 - 32, rh / 2 - 18, 64u32, 36u32);
    let l_a = expected::luminance(region_mean_rgb(&lin_a, rw, x0, y0, cw, ch)) / p_exp;
    let l_b = expected::luminance(region_mean_rgb(&lin_b, rw, x0, y0, cw, ch)) / p_exp;
    let l_high = expected::luminance(region_mean_rgb(&lin_high, rw, x0, y0, cw, ch)) / p_exp;
    let l_e = l_b / (1.0 + a_b * k);

    let err_high = rel_error(l_high, l_e);
    let model_expect = l_e * (1.0 + a_a * k);
    let roadmap_expect = l_e * (1.0 + 0.8);
    let err_model = rel_error(l_a, model_expect);
    let err_roadmap = rel_error(l_a, roadmap_expect);

    let mut max_px_err = 0.0f32;
    for y in y0..(y0 + ch) {
        for x in x0..(x0 + cw) {
            let p = lin_a[(y * rw + x) as usize];
            let pl = expected::luminance([p[0], p[1], p[2]]) / p_exp;
            max_px_err = max_px_err.max(rel_error(pl, l_a));
        }
    }

    eprintln!(
        "R55a test 1 (furnace): L_e={l_e:.2}, L_high={l_high:.2} (err={err_high:.4}), L_A={l_a:.2}, model={model_expect:.2} (err={err_model:.4}), roadmap_1.8={roadmap_expect:.2} (err={err_roadmap:.4}), max_px_spread={max_px_err:.4}"
    );
    assert!(err_high <= 0.01, "High wall should equal L_e alone: L_high={l_high:.2} vs L_e={l_e:.2}");
    assert!(err_model <= 0.02, "furnace model energy mismatch: L_A={l_a:.2} vs {model_expect:.2} (rel={err_model:.4})");
    assert!(
        err_roadmap <= 0.05,
        "furnace roadmap 1+0.8 mismatch: L_A={l_a:.2} vs {roadmap_expect:.2} (rel={err_roadmap:.4})"
    );
    assert!(max_px_err <= 0.01, "furnace region has variance: max_px_err={max_px_err:.4}");
}

/// Test 2: Inverse square and rectangle form factor of a lit ceiling panel at two ceiling heights.
#[test]
fn inverse_square_of_rect_light() {
    let Some(ctx) = physical_context_or_skip("inverse_square_of_rect_light") else { return };

    let alb_byte = (expected::srgb_oetf(0.5) * 255.0).round() as u8;
    let a_lin = expected::srgb_eotf_ch((f32::from(alb_byte) / 255.0).clamp(0.02, 0.98));
    let k = expected::kd(expected::DIELECTRIC_F0, 0.0);
    let lc = expected::srgb_to_lin(FrameScene::default().light_color);
    let l_p = [
        expected::PANEL_RADIANCE[0] * lc[0] * STYL_TO_NITS,
        expected::PANEL_RADIANCE[1] * lc[1] * STYL_TO_NITS,
        expected::PANEL_RADIANCE[2] * lc[2] * STYL_TO_NITS,
    ];
    let ev100 = 5.0;
    let p_exp = ev100_to_exposure(ev100);

    // Normal-incidence specular BRDF for roughness 1, f0 = 0.04: D(1, 1) * Vis(1, 1, 1) * 0.04 * comp(0.04, 1, 1).
    let s_norm = (expected::ggx_d_f64(1.0, 1.0) * expected::smith_vis_f64(1.0, 1.0, 1.0)) as f32
        * expected::DIELECTRIC_F0
        * expected::spec_energy_comp(expected::DIELECTRIC_F0, 1.0, 1.0);

    let measure_height = |ceil_h: f32| -> (f32, f32, f32) {
        let mut b = WorldBuilder::new();
        let room = b.euclidean_room(1, 1, 0.0, ceil_h, FURNACE_MAT, FURNACE_MAT, mat::CEIL_TILE, false, 0);
        let c0 = room.at(0, 0);
        b.cell_mut(c0).light = Light::On;
        let world = b.finish(LevelMeta {
            geometry_mode: GeometryMode::Euclidean,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let baked = bake(&world, &BakeConfig::default());
        let gpu_cells = pack_cells(&world, &baked);
        let mut reg = AssetRegistry::empty();
        reg.set_material_override(FURNACE_MAT, solid_override(alb_byte, 255, 0, [0.0; 3], 0.0)).unwrap();

        let camera =
            Camera { cell: c0, pos: [0.5, 0.5, 0.4], yaw: 0.0, pitch: -89.0f32.to_radians(), ..Camera::default() };
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

        let frames = 16u32;
        let post = manual_exposure(ev100);
        let mut sum_rgb = [0.0f64; 3];
        for f_idx in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: f_idx == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            let (rw, rh) = r.render_size();
            let m = region_mean_rgb(&lin, rw, rw / 2 - 8, rh / 2 - 8, 16, 16);
            sum_rgb[0] += f64::from(m[0]);
            sum_rgb[1] += f64::from(m[1]);
            sum_rgb[2] += f64::from(m[2]);
        }
        let got_rgb = [
            (sum_rgb[0] / f64::from(frames)) as f32 / p_exp,
            (sum_rgb[1] / f64::from(frames)) as f32 / p_exp,
            (sum_rgb[2] / f64::from(frames)) as f32 / p_exp,
        ];
        let got_l = expected::luminance(got_rgb);
        let e_rgb = expected::rect_irradiance_centre(l_p, 0.26, 0.16, ceil_h - 0.02);
        let e_l = expected::luminance(e_rgb);
        let exp_l = e_l * (a_lin * k / PI + s_norm);
        (got_l, e_l, exp_l)
    };

    let (l1, e1, exp1) = measure_height(1.0);
    let (l2, e2, exp2) = measure_height(2.5);
    let ratio_err = rel_error(l1 / l2, e1 / e2);
    let err1 = rel_error(l1, exp1);
    let err2 = rel_error(l2, exp2);
    eprintln!(
        "R55a test 2 (inverse_square): h=1.0 got={l1:.3} exp={exp1:.3} (rel={err1:.4}); h=2.5 got={l2:.3} exp={exp2:.3} (rel={err2:.4}); ratio={:.3} vs {:.3} (rel={ratio_err:.4})",
        l1 / l2,
        e1 / e2
    );
    assert!(
        ratio_err <= 0.03,
        "inverse-square ratio mismatch: got {:.4} vs {:.4} (rel={ratio_err:.4})",
        l1 / l2,
        e1 / e2
    );
    assert!(err1 <= 0.05, "h=1.0 radiance mismatch: got={l1:.3} exp={exp1:.3} (rel={err1:.4})");
    assert!(err2 <= 0.05, "h=2.5 radiance mismatch: got={l2:.3} exp={exp2:.3} (rel={err2:.4})");
}

/// Test 3a: GPU integration of `light_phys_brdf.wgsl` (with prelude alone) against CPU f64 & fit.
#[test]
fn ggx_integral_matches_cpu_and_fit() {
    let Some(ctx) = physical_context_or_skip("ggx_integral_matches_cpu_and_fit") else { return };

    let test_shader_tail = r#"
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vi & 1u) << 2u) - 1.0;
  let y = f32((vi & 2u) << 1u) - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let ix = clamp(u32(pos.x), 0u, 2u);
  let iy = clamp(u32(pos.y), 0u, 2u);
  var roughs = array<f32, 3>(0.1, 0.5, 0.9);
  var mus = array<f32, 3>(0.3, 0.6, 0.9);
  let rough = roughs[ix];
  let mu = mus[iy];
  let a = rough * rough;
  let a2 = a * a;
  let n = vec3<f32>(0.0, 0.0, 1.0);
  let v = vec3<f32>(sqrt(max(1.0 - mu * mu, 0.0)), 0.0, mu);

  var sum_1 = 0.0;
  var sum_04 = 0.0;
  var sum_comp = 0.0;
  let N: u32 = 128u;
  let inv_n = 1.0 / f32(N);
  for (var j: u32 = 0u; j < N; j = j + 1u) {
    let u2 = (f32(j) + 0.5) * inv_n;
    let phi = 2.0 * PI * u2;
    let cp = cos(phi);
    let sp = sin(phi);
    for (var i: u32 = 0u; i < N; i = i + 1u) {
      let u1 = (f32(i) + 0.5) * inv_n;
      let cos_t = sqrt(max((1.0 - u1) / (1.0 + (a2 - 1.0) * u1), 0.0));
      let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
      let h = vec3<f32>(sin_t * cp, sin_t * sp, cos_t);
      let vdh = dot(v, h);
      if (vdh <= 0.0) { continue; }
      let l = normalize(2.0 * vdh * h - v);
      let ndl = l.z;
      if (ndl <= 0.0) { continue; }
      let ndh = clamp(h.z, 0.0, 1.0);
      let d = ggx_d(ndh, a2);
      let vis = smith_vis(mu, ndl, a2);
      let pdf = d * ndh / (4.0 * vdh);
      if (pdf > 0.0) {
        let f1 = fresnel_schlick(vec3<f32>(1.0), vdh).x;
        let f04 = fresnel_schlick(vec3<f32>(0.04), vdh).x;
        sum_1 = sum_1 + (d * vis * f1 * ndl) / pdf;
        sum_04 = sum_04 + (d * vis * f04 * ndl) / pdf;
        sum_comp = sum_comp + brdf_spec(n, v, l, vec3<f32>(1.0), rough).x / pdf;
      }
    }
  }
  let inv_total = inv_n * inv_n;
  return vec4<f32>(sum_1 * inv_total, sum_04 * inv_total, sum_comp * inv_total, 1.0);
}
"#;

    let src = format!(
        "{}\n{}\n{}",
        manifold_core::wgsl::prelude(),
        include_str!("../src/light_phys_brdf.wgsl"),
        test_shader_tail
    );
    // Validate with naga first (proves `light_phys_brdf.wgsl` needs `prelude()` alone).
    let parsed = naga::front::wgsl::parse_str(&src).expect("parse standalone light_phys_brdf.wgsl");
    let mut validator =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
    validator.validate(&parsed).expect("validate standalone light_phys_brdf.wgsl");

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("r55a-ggx-integrator"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline_layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("r55a-ggx-layout"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("r55a-ggx-pipe"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r55a-ggx-target"),
        size: wgpu::Extent3d { width: 3, height: 3, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let row_bytes = 256u32; // aligned to COPY_BYTES_PER_ROW_ALIGNMENT
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("r55a-ggx-readback"),
        size: u64::from(row_bytes * 3),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("r55a-ggx-enc") });
    {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("r55a-ggx-rp"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&pipeline);
        rp.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row_bytes), rows_per_image: Some(3) },
        },
        wgpu::Extent3d { width: 3, height: 3, depth_or_array_layers: 1 },
    );
    ctx.queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().unwrap();

    let roughs = [0.1f32, 0.5, 0.9];
    let mus = [0.3f32, 0.6, 0.9];
    for (j, &mu) in mus.iter().enumerate() {
        for (i, &rough) in roughs.iter().enumerate() {
            let off = j * row_bytes as usize + i * 16;
            let gpu_r = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            let gpu_g = f32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
            let gpu_b = f32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap());

            let cpu_1 = expected::dfg_integrated(1.0, f64::from(rough), f64::from(mu), 128) as f32;
            let cpu_04 = expected::dfg_integrated(0.04, f64::from(rough), f64::from(mu), 128) as f32;
            let fit_1 = expected::env_brdf_approx(1.0, rough, mu);
            let fit_04 = expected::env_brdf_approx(0.04, rough, mu);

            eprintln!(
                "R55a test 3a (r={rough:.1}, mu={mu:.1}): gpu=({gpu_r:.4}, {gpu_g:.4}, comp={gpu_b:.4}) cpu=({cpu_1:.4}, {cpu_04:.4}) fit=({fit_1:.4}, {fit_04:.4})"
            );
            assert!(
                (gpu_r - cpu_1).abs() <= 0.01 * cpu_1.abs() + 0.002,
                "(r={rough}, mu={mu}) GPU f0=1 ({gpu_r:.5}) != CPU ({cpu_1:.5})"
            );
            assert!(
                (gpu_g - cpu_04).abs() <= 0.01 * cpu_04.abs() + 0.002,
                "(r={rough}, mu={mu}) GPU f0=0.04 ({gpu_g:.5}) != CPU ({cpu_04:.5})"
            );
            assert!(
                rel_error(gpu_r, fit_1) <= 0.05,
                "(r={rough}, mu={mu}) GPU f0=1 ({gpu_r:.5}) vs fit ({fit_1:.5}) err={:.4}",
                rel_error(gpu_r, fit_1)
            );
            assert!(
                (gpu_g - fit_04).abs() <= 0.05 * fit_04.abs() + 0.005,
                "(r={rough}, mu={mu}) GPU f0=0.04 ({gpu_g:.5}) vs fit ({fit_04:.5})"
            );
            assert!(rel_error(gpu_b, 1.0) <= 0.05, "(r={rough}, mu={mu}) compensated white metal ({gpu_b:.5}) != 1.0");
        }
    }
    drop(data);
    staging.unmap();
}

/// Test 3b: Spheres of roughness 0.1, 0.5, 0.9 inside the furnace room match the physical model.
#[test]
fn furnace_spheres_match_model() {
    let Some(ctx) = physical_context_or_skip("furnace_spheres_match_model") else { return };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 2.0, FURNACE_MAT, FURNACE_MAT, FURNACE_MAT, false, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let alb_a_byte = (expected::srgb_oetf(0.8) * 255.0).round() as u8;
    let s_col_srgb = [204.0 / 255.0, 102.0 / 255.0, 51.0 / 255.0];
    let s_col = [s_col_srgb[0], s_col_srgb[1], s_col_srgb[2], 1.0];
    let a_s = expected::luminance(expected::srgb_eotf(s_col_srgb));
    let k = expected::kd(expected::DIELECTRIC_F0, 0.0);

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FURNACE_MAT, solid_override(alb_a_byte, 255, 0, [1.0, 1.0, 1.0], 0.2)).unwrap();
    let roughs = [0.1f32, 0.5, 0.9];
    let ids = ["sph_01", "sph_05", "sph_09"];
    for (&id, &r) in ids.iter().zip(&roughs) {
        reg.add_mesh(build_uv_sphere(id, 0.25, s_col, r, 0.0), false).unwrap();
    }

    // Place camera in cell (0, 1) looking +x at the three spheres 0.7 cells apart along y in column 2.
    let placements = [
        MeshPlacement {
            mesh_id: ids[0],
            pose: Pose::new(room.at(2, 0), 0.35, 0.80, 0.0),
            z_offset: 0.75,
            scale: 1.0,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: ids[1],
            pose: Pose::new(room.at(2, 1), 0.35, 0.50, 0.0),
            z_offset: 0.75,
            scale: 1.0,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: ids[2],
            pose: Pose::new(room.at(2, 2), 0.35, 0.20, 0.0),
            z_offset: 0.75,
            scale: 1.0,
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame(&world, &placements);

    let ev100 = 9.0;
    let p_exp = ev100_to_exposure(ev100);
    let camera = Camera { cell: room.at(0, 1), pos: [0.5, 0.5, 1.0], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    // Measure L_e directly from the room wall at High (no spheres, no GI bounce).
    let l_e = {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let post = manual_exposure(ev100);
        let _ = render_frames(&ctx, &mut r, 2, |reset| FrameScene {
            world: Some(&world),
            camera,
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let (rw, rh) = r.render_size();
        expected::luminance(region_mean_rgb(&lin, rw, rw / 2 - 16, rh / 2 - 16, 32, 32)) / p_exp
    };

    // Render the 3 spheres at Ultra for 32 frames and average resolved linear radiance.
    let cfg = RenderConfig {
        quality: RayQuality::Ultra,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let frames = 32u32;
    let post = manual_exposure(ev100);
    let mut acc: Vec<[f64; 3]> = Vec::new();
    let mut g_samples = Vec::new();
    let mut rw = 0u32;
    let mut rh = 0u32;
    for f_idx in 0..frames {
        let scene = FrameScene {
            world: Some(&world),
            camera,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: f_idx == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let lin = read_resolved_linear(&ctx, &r);
        if f_idx == 0 {
            let (w, h) = r.render_size();
            rw = w;
            rh = h;
            acc = vec![[0.0f64; 3]; lin.len()];
            g_samples = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
        }
        for (sum, px) in acc.iter_mut().zip(&lin) {
            sum[0] += f64::from(px[0]);
            sum[1] += f64::from(px[1]);
            sum[2] += f64::from(px[2]);
        }
    }

    // Group mesh pixels by sphere cell (room.at(2, 0), room.at(2, 1), room.at(2, 2)) and pick the
    // 6x6 patch around each sphere's screen centroid.
    let sphere_cells = [room.at(2, 0), room.at(2, 1), room.at(2, 2)];
    for (si, (&scell, &rough)) in sphere_cells.iter().zip(&roughs).enumerate() {
        let mut sx = 0u64;
        let mut sy = 0u64;
        let mut cnt = 0u64;
        for y in 0..rh {
            for x in 0..rw {
                let gs = g_samples[(y * rw + x) as usize];
                if gs.surf == GBufferSample::SURF_MESH && gs.cell == scell {
                    sx += u64::from(x);
                    sy += u64::from(y);
                    cnt += 1;
                }
            }
        }
        assert!(cnt >= 36, "sphere {si} (rough={rough}) too small on screen: {cnt} px");
        let cx = (sx / cnt) as u32;
        let cy = (sy / cnt) as u32;
        let mut rgb = [0.0f64; 3];
        let mut used = 0u32;
        for y in (cy - 3)..(cy + 3) {
            for x in (cx - 3)..(cx + 3) {
                let idx = (y * rw + x) as usize;
                assert_eq!(g_samples[idx].surf, GBufferSample::SURF_MESH, "sphere {si} centre patch missed mesh");
                for ch in 0..3 {
                    rgb[ch] += acc[idx][ch] / (f64::from(frames) * f64::from(p_exp));
                }
                used += 1;
            }
        }
        let got_l = expected::luminance([
            (rgb[0] / f64::from(used)) as f32,
            (rgb[1] / f64::from(used)) as f32,
            (rgb[2] / f64::from(used)) as f32,
        ]);
        let spec = if rough < expected::REFLECT_MAX_ROUGHNESS {
            expected::env_brdf_approx(expected::DIELECTRIC_F0, rough, 1.0)
                * expected::spec_energy_comp(expected::DIELECTRIC_F0, rough, 1.0)
        } else {
            0.0
        };
        let exp_l = l_e * (a_s * k + spec);
        let err = rel_error(got_l, exp_l);
        eprintln!(
            "R55a test 3b (sphere rough={rough:.1} at ({cx},{cy})): got={got_l:.2}, exp={exp_l:.2}, rel={err:.4}"
        );
        assert!(err <= 0.06, "sphere rough={rough} mismatch: got={got_l:.2} exp={exp_l:.2} rel={err:.4}");
    }
}

/// Test 4: No NaN, Inf, or scrubbed-black pixels with the sun in view at EV100 8 over mirror & glossy metal.
#[test]
fn no_nan_or_inf_with_sun_in_view_at_ev8() {
    let Some(ctx) = physical_context_or_skip("no_nan_or_inf_with_sun_in_view_at_ev8") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(8, 8, 0.0, 6.0, mat::MIRROR, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&patch);
    for y in 4..8 {
        for x in 0..8 {
            b.cell_mut(patch.at(x, y)).floor_mat = FURNACE_MAT;
        }
    }
    let elev = 15.0f32.to_radians();
    let sun_dir = [0.0, elev.cos(), elev.sin()];
    let sky = SkySettings { enabled: true, sun_dir, sun_illuminance_lux: 100_000.0, ..SkySettings::default() };
    let world =
        b.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, sky, fog_density: 0.0, ..LevelMeta::default() });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let alb_byte = (expected::srgb_oetf(0.9) * 255.0).round() as u8;
    let rough_byte = (0.05f32 * 255.0).round() as u8;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FURNACE_MAT, solid_override(alb_byte, rough_byte, 255, [0.0; 3], 0.0)).unwrap();

    let pitch = 8.0f32.to_radians();
    let camera = Camera { cell: patch.at(4, 1), pos: [0.0, 0.0, 1.0], yaw: FRAC_PI_2, pitch, ..Camera::default() };

    // Project sun direction into screen space using `Camera`'s forward/right/up basis.
    let (cy, sy) = (camera.yaw.cos(), camera.yaw.sin());
    let (cp, sp) = (camera.pitch.cos(), camera.pitch.sin());
    let fwd = [cy * cp, sy * cp, sp];
    let right = [sy, -cy, 0.0];
    let up = [-cy * sp, -sy * sp, cp];
    let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let d_f = dot3(sun_dir, fwd);
    let d_r = dot3(sun_dir, right);
    let d_u = dot3(sun_dir, up);
    assert!(d_f > 0.0, "sun must be in front of camera");
    let tan_half_y = (camera.fov_y * 0.5).tan();
    let aspect = W as f32 / H as f32;
    let ndc_x = (d_r / d_f) / (tan_half_y * aspect);
    let ndc_y = (d_u / d_f) / tan_half_y;
    let sun_px_x = ((ndc_x * 0.5 + 0.5) * W as f32).round() as i32;
    let sun_px_y = ((0.5 - ndc_y * 0.5) * H as f32).round() as i32;
    assert!(
        sun_px_x >= 4 && sun_px_x < W as i32 - 4 && sun_px_y >= 4 && sun_px_y < H as i32 - 4,
        "projected sun ({sun_px_x}, {sun_px_y}) must fall inside ({W}x{H})"
    );

    let ev100 = 8.0;
    for quality in [RayQuality::High, RayQuality::Ultra] {
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let post = manual_exposure(ev100);
        let rgba = render_frames(&ctx, &mut r, 4, |reset| FrameScene {
            world: Some(&world),
            camera,
            sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let (rw, rh) = r.render_size();
        assert_eq!((rw, rh), (W, H));

        for (i, px) in lin.iter().enumerate() {
            for &ch in px {
                assert!(ch.is_finite() && (0.0..=65504.0).contains(&ch), "{quality:?} px {i} bad resolved {px:?}");
            }
        }

        let mut sky_lum_sum = 0.0f64;
        let mut sky_count = 0u64;
        let mut glossy_max_lum = 0.0f32;
        let mut floor_count = 0u64;
        let mut glossy_count = 0u64;
        for (i, gs) in g.samples.iter().enumerate() {
            let lum = expected::luminance([lin[i][0], lin[i][1], lin[i][2]]);
            let o = i * 4;
            if gs.surf == 12 {
                sky_lum_sum += f64::from(lum);
                sky_count += 1;
            } else if gs.surf == GBufferSample::SURF_FLOOR {
                floor_count += 1;
                assert!(
                    rgba[o] != 0 || rgba[o + 1] != 0 || rgba[o + 2] != 0,
                    "{quality:?} floor px {i} (cell={}) was black [0,0,0]",
                    gs.cell
                );
                let cy = gs.cell / 8;
                if cy >= 4 {
                    glossy_count += 1;
                    glossy_max_lum = glossy_max_lum.max(lum);
                }
            }
        }
        assert!(sky_count > 100 && floor_count > 100 && glossy_count > 50, "unexpected visibility counts");

        let mut sun_max_lum = 0.0f32;
        for dy in -3i32..=3 {
            for dx in -3i32..=3 {
                let x = (sun_px_x + dx) as u32;
                let y = (sun_px_y + dy) as u32;
                let idx = (y * rw + x) as usize;
                let o = idx * 4;
                assert!(
                    rgba[o] != 0 || rgba[o + 1] != 0 || rgba[o + 2] != 0,
                    "{quality:?} sun neighborhood ({x},{y}) was black [0,0,0]"
                );
                sun_max_lum = sun_max_lum.max(expected::luminance([lin[idx][0], lin[idx][1], lin[idx][2]]));
            }
        }
        let mean_sky = (sky_lum_sum / sky_count as f64) as f32;
        let glint_floor = 100.0 * expected::PRE_EXPOSED_GREY;
        eprintln!(
            "R55a test 4 ({quality:?}): sun_max={sun_max_lum:.4} (mean_sky={mean_sky:.4}), glossy_max={glossy_max_lum:.2} (floor={glint_floor:.2})"
        );
        assert!(sun_max_lum >= mean_sky, "{quality:?} sun disc ({sun_max_lum}) < mean sky ({mean_sky})");
        assert!(
            glossy_max_lum >= glint_floor,
            "{quality:?} glossy floor glint ({glossy_max_lum:.2}) < 100 * PRE_EXPOSED_GREY ({glint_floor:.2})"
        );
    }
}
