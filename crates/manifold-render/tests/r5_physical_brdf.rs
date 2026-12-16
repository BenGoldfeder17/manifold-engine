//! GPU tests for R5: physical energy-conserving GGX + Lambert BRDF in cd/m2 and lux,
//! uniform panel luminaires, sky-portal skipping, and determinism.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LIGHTS_PER_CELL, LightRef, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, mean_luminance, physical_context_or_skip, read_light_targets,
    read_resolved_linear, rel_error, render_frames, renderer_for,
};
use manifold_render::{
    FrameScene, GBufferSample, RayQuality, RenderConfig, STYL_TO_NITS, ShadingModel, UpscaleMode, ev100_to_exposure,
};
use std::f32::consts::PI;

/// CPU twins of `crates/manifold-render/src/light_phys_brdf.wgsl` and `light_phys_lights.wgsl`.
#[allow(dead_code)]
mod twin {
    use std::f32::consts::PI;

    pub const ROUGH_MIN: f32 = 0.045;
    pub const DIELECTRIC_F0: f32 = 0.04;
    pub const GGX_D_DENOM_MIN: f32 = 1.0e-12;
    pub const SMITH_V_DENOM_MIN: f32 = 1.0e-7;
    pub const PANEL_SIZE: [f32; 2] = [0.52, 0.32];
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

    pub fn phys_luminance(c: [f32; 3]) -> f32 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    pub fn normalize3(v: [f32; 3]) -> [f32; 3] {
        let l = dot3(v, v).sqrt().max(1.0e-12);
        [v[0] / l, v[1] / l, v[2] / l]
    }

    pub fn fresnel_schlick(f0: [f32; 3], vdh: f32) -> [f32; 3] {
        let t = (1.0 - vdh.clamp(0.0, 1.0)).powi(5);
        [f0[0] + (1.0 - f0[0]) * t, f0[1] + (1.0 - f0[1]) * t, f0[2] + (1.0 - f0[2]) * t]
    }

    pub fn fresnel_avg(f0: [f32; 3]) -> [f32; 3] {
        const INV_21: f32 = 1.0 / 21.0;
        [
            f0[0] + (1.0 - f0[0]) * INV_21,
            f0[1] + (1.0 - f0[1]) * INV_21,
            f0[2] + (1.0 - f0[2]) * INV_21,
        ]
    }

    pub fn diffuse_factor(f0: [f32; 3], metallic: f32) -> [f32; 3] {
        let fa = fresnel_avg(f0);
        let om = 1.0 - metallic.clamp(0.0, 1.0);
        [(1.0 - fa[0]) * om, (1.0 - fa[1]) * om, (1.0 - fa[2]) * om]
    }

    pub fn ggx_d(ndh: f32, a2: f32) -> f32 {
        let ndh2 = ndh * ndh;
        let d = (1.0 - ndh2) + ndh2 * a2;
        a2 / (PI * d * d).max(GGX_D_DENOM_MIN)
    }

    pub fn smith_vis(ndv: f32, ndl: f32, a2: f32) -> f32 {
        let gv = ndl * (ndv * ndv * (1.0 - a2) + a2).sqrt();
        let gl = ndv * (ndl * ndl * (1.0 - a2) + a2).sqrt();
        0.5 / (gv + gl).max(SMITH_V_DENOM_MIN)
    }

    /// Analytic height-correlated Smith split-sum DFG fit matching `light_phys_brdf.wgsl` and
    /// `reference::brdf::karis_ab`.
    pub fn env_brdf_approx(f0: [f32; 3], rough: f32, ndv: f32) -> [f32; 3] {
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
        [f0[0] * a_term + b, f0[1] * a_term + b, f0[2] * a_term + b]
    }

    pub fn spec_energy_comp(f0: [f32; 3], rough: f32, ndv: f32) -> [f32; 3] {
        let e_ss = env_brdf_approx([1.0; 3], rough, ndv)[0].max(1.0e-3);
        let s = 1.0 / e_ss - 1.0;
        [1.0 + f0[0] * s, 1.0 + f0[1] * s, 1.0 + f0[2] * s]
    }

    pub fn brdf_spec(n: [f32; 3], v: [f32; 3], l: [f32; 3], f0: [f32; 3], rough: f32) -> [f32; 3] {
        let ndl = dot3(n, l);
        let ndv = dot3(n, v);
        if ndl <= 0.0 || ndv <= 0.0 {
            return [0.0; 3];
        }
        let h_raw = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
        let h_len = dot3(h_raw, h_raw).sqrt();
        if h_len <= 1.0e-8 {
            return [0.0; 3];
        }
        let h = [h_raw[0] / h_len, h_raw[1] / h_len, h_raw[2] / h_len];
        let ndh = dot3(n, h).clamp(0.0, 1.0);
        let vdh = dot3(v, h).clamp(0.0, 1.0);
        let r = rough.clamp(ROUGH_MIN, 1.0);
        let a = r * r;
        let a2 = a * a;
        let d = ggx_d(ndh, a2);
        let vis = smith_vis(ndv, ndl, a2);
        let f = fresnel_schlick(f0, vdh);
        let comp = spec_energy_comp(f0, r, ndv);
        let k = d * vis * ndl;
        [k * f[0] * comp[0], k * f[1] * comp[1], k * f[2] * comp[2]]
    }

    /// 64x64 midpoint-rule irradiance at `pos` (normal `n`) from one downward-facing Lambertian
    /// ceiling panel (`PANEL_SIZE`, centred at `panel_centre`, radiance `panel_rad` cd/m2).
    pub fn panel_irradiance_midpoint(
        pos: [f32; 3],
        n: [f32; 3],
        panel_centre: [f32; 3],
        panel_rad: [f32; 3],
    ) -> [f32; 3] {
        const N: usize = 64;
        let da = (PANEL_SIZE[0] as f64 / N as f64) * (PANEL_SIZE[1] as f64 / N as f64);
        let mut form = 0.0f64;
        for iy in 0..N {
            let fy = (iy as f64 + 0.5) / N as f64 - 0.5;
            let qy = panel_centre[1] as f64 + fy * PANEL_SIZE[1] as f64;
            for ix in 0..N {
                let fx = (ix as f64 + 0.5) / N as f64 - 0.5;
                let qx = panel_centre[0] as f64 + fx * PANEL_SIZE[0] as f64;
                let qz = panel_centre[2] as f64;
                let lx = qx - pos[0] as f64;
                let ly = qy - pos[1] as f64;
                let lz = qz - pos[2] as f64;
                let d2 = (lx * lx + ly * ly + lz * lz).max(1.0e-8);
                let d = d2.sqrt();
                let cos_l = (lz / d).max(0.0);
                let ndl = ((lx * n[0] as f64 + ly * n[1] as f64 + lz * n[2] as f64) / d).max(0.0);
                form += cos_l * ndl * da / d2;
            }
        }
        [
            (panel_rad[0] as f64 * form) as f32,
            (panel_rad[1] as f64 * form) as f32,
            (panel_rad[2] as f64 * form) as f32,
        ]
    }
}

const W: u32 = 256;
const H: u32 = 144;
const OVERRIDE_MAT: u8 = 200;

fn const_override(albedo_byte: u8, rough_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough_byte, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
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

fn default_panel_radiance() -> [f32; 3] {
    let lc = twin::srgb_to_lin(FrameScene::default().light_color);
    [
        twin::PANEL_RADIANCE[0] * lc[0] * STYL_TO_NITS,
        twin::PANEL_RADIANCE[1] * lc[1] * STYL_TO_NITS,
        twin::PANEL_RADIANCE[2] * lc[2] * STYL_TO_NITS,
    ]
}

/// Test 1: sunlit floor radiance minus sun-off render matches `E * (a * kd * sin(60°) / pi + brdf_spec)`.
#[test]
fn sunlit_floor_is_albedo_over_pi() {
    let Some(ctx) = physical_context_or_skip("sunlit_floor_is_albedo_over_pi") else { return };

    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(6, 6, 0.0, 3.0, OVERRIDE_MAT, mat::PLASTER, mat::SKY, false, 0);
    let world =
        b.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, fog_density: 0.0, ..LevelMeta::default() });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let alb_byte = (twin::srgb_oetf(0.5) * 255.0).round() as u8; // 188 -> 0.5029 linear
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, const_override(alb_byte, 255)).unwrap();

    let elev = 60.0f32.to_radians();
    let sun_dir = [-elev.cos(), 0.0, elev.sin()];
    let camera = Camera {
        cell: patch.at(2, 3),
        pos: [0.5, 0.5, 1.5],
        yaw: 0.0,
        pitch: -50.0f32.to_radians(),
        ..Camera::default()
    };
    let ev100 = 14.0;
    let p_exp = ev100_to_exposure(ev100);

    let render_with_lux = |lux: f32| -> (Vec<[f32; 4]>, u32, u32) {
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
        let sky = SkySettings {
            enabled: true,
            zenith_color: [0.0; 3],
            horizon_color: [0.0; 3],
            sun_intensity: 0.0,
            sun_dir,
            sun_color: [1.0, 1.0, 1.0],
            sun_illuminance_lux: lux,
            ..SkySettings::default()
        };
        let post = manual_exposure(ev100);
        let _ = render_frames(&ctx, &mut r, 8, |reset| FrameScene {
            world: Some(&world),
            camera,
            sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let (rw, rh) = r.render_size();
        (read_resolved_linear(&ctx, &r), rw, rh)
    };

    let (lin_on, rw, rh) = render_with_lux(100_000.0);
    let (lin_off, _, _) = render_with_lux(0.0);
    let x0 = rw / 2 - 16;
    let y0 = rh / 2 - 16;
    let mean_on = region_mean_rgb(&lin_on, rw, x0, y0, 32, 32);
    let mean_off = region_mean_rgb(&lin_off, rw, x0, y0, 32, 32);
    let measured = [
        (mean_on[0] - mean_off[0]) / p_exp,
        (mean_on[1] - mean_off[1]) / p_exp,
        (mean_on[2] - mean_off[2]) / p_exp,
    ];

    let a_lin = twin::srgb_eotf_ch((f32::from(alb_byte) / 255.0).clamp(0.02, 0.98));
    let kd = twin::diffuse_factor([twin::DIELECTRIC_F0; 3], 0.0)[0];
    let n = [0.0, 0.0, 1.0];
    let pitch = 50.0f32.to_radians();
    let v = twin::normalize3([-pitch.cos(), 0.0, pitch.sin()]);
    let spec = twin::brdf_spec(n, v, sun_dir, [twin::DIELECTRIC_F0; 3], 1.0)[0];
    let expected = 100_000.0 * (a_lin * kd * elev.sin() / PI + spec);
    let got_lum = twin::phys_luminance(measured);
    let err = rel_error(got_lum, expected);
    eprintln!(
        "R5 test 1 (sunlit_floor_is_albedo_over_pi): got={got_lum:.2} cd/m2, expected={expected:.2} cd/m2, rel={err:.4}"
    );
    assert!(err <= 0.04, "sunlit floor mismatch: got={got_lum:.2} expected={expected:.2} rel={err:.4}");
}

/// Test 2: no crevice darkening — floor 0.05 cells from a wall and at room centre both match panel irradiance / pi.
#[test]
fn no_crevice_darkening() {
    let Some(ctx) = physical_context_or_skip("no_crevice_darkening") else { return };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 1.5, OVERRIDE_MAT, OVERRIDE_MAT, mat::CEIL_TILE, false, 0);
    let mid = room.at(1, 1);
    b.cell_mut(mid).light = Light::On;
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let alb_byte = (twin::srgb_oetf(0.5) * 255.0).round() as u8;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, const_override(alb_byte, 255)).unwrap();

    let ev100 = 5.0;
    let p_exp = ev100_to_exposure(ev100);
    let kd = twin::diffuse_factor([twin::DIELECTRIC_F0; 3], 0.0)[0];
    let panel_rad = default_panel_radiance();

    let check_view = |label: &str, camera: Camera, expected_cell: u32, panel_in_cell_chart: [f32; 3]| {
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
        let mut acc = Vec::new();
        let mut rw = 0u32;
        let mut rh = 0u32;
        let mut g_samples = Vec::new();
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
            let lt = read_light_targets(&ctx, &r);
            if f_idx == 0 {
                rw = lt.width;
                rh = lt.height;
                acc = vec![[0.0f64; 3]; lt.diff.len()];
                g_samples = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
            }
            for (sum, px) in acc.iter_mut().zip(&lt.diff) {
                sum[0] += f64::from(px[0]);
                sum[1] += f64::from(px[1]);
                sum[2] += f64::from(px[2]);
            }
        }
        let x0 = rw / 2 - 6;
        let y0 = rh / 2 - 6;
        let mut got_sum = [0.0f64; 3];
        let mut exp_sum = [0.0f64; 3];
        let mut count = 0usize;
        for y in y0..(y0 + 12) {
            for x in x0..(x0 + 12) {
                let idx = (y * rw + x) as usize;
                let gs = g_samples[idx];
                assert_eq!(gs.surf, GBufferSample::SURF_FLOOR, "{label}: pixel ({x},{y}) not floor (surf={})", gs.surf);
                assert_eq!(gs.cell, expected_cell, "{label}: pixel ({x},{y}) in wrong cell {}", gs.cell);
                for ch in 0..3 {
                    got_sum[ch] += acc[idx][ch] / (f64::from(frames) * f64::from(p_exp) * f64::from(kd));
                }
                let irr = twin::panel_irradiance_midpoint(gs.pos, [0.0, 0.0, 1.0], panel_in_cell_chart, panel_rad);
                for ch in 0..3 {
                    exp_sum[ch] += f64::from(irr[ch] / PI);
                }
                count += 1;
            }
        }
        let got = [
            (got_sum[0] / count as f64) as f32,
            (got_sum[1] / count as f64) as f32,
            (got_sum[2] / count as f64) as f32,
        ];
        let exp = [
            (exp_sum[0] / count as f64) as f32,
            (exp_sum[1] / count as f64) as f32,
            (exp_sum[2] / count as f64) as f32,
        ];
        let got_l = twin::phys_luminance(got);
        let exp_l = twin::phys_luminance(exp);
        let err = rel_error(got_l, exp_l);
        eprintln!("R5 test 2 ({label}): got={got_l:.3}, expected={exp_l:.3}, rel={err:.4}");
        assert!(err <= 0.06, "{label}: mismatch got={got_l:.3} expected={exp_l:.3} rel={err:.4}");
    };

    // Near west wall of cell (0, 1), looking down at x ~= 0.05 (panel of cell (1, 1) is at [1.5, 0.5, 1.48] in (0, 1)'s chart).
    let wall_cam = Camera {
        cell: room.at(0, 1),
        pos: [0.05, 0.5, 0.25],
        yaw: 0.0,
        pitch: -89.0f32.to_radians(),
        ..Camera::default()
    };
    check_view("near_wall_0.05", wall_cam, room.at(0, 1), [1.5, 0.5, 1.48]);

    // Room centre in cell (1, 1) (panel at [0.5, 0.5, 1.48]).
    let centre_cam =
        Camera { cell: mid, pos: [0.5, 0.5, 0.5], yaw: 0.0, pitch: -89.0f32.to_radians(), ..Camera::default() };
    check_view("room_centre", centre_cam, mid, [0.5, 0.5, 1.48]);
}

/// Test 3: sky-portal luminaires created by `manifold_light::bake` are skipped in physical mode.
#[test]
fn sky_portal_luminaire_is_skipped() {
    let Some(ctx) = physical_context_or_skip("sky_portal_luminaire_is_skipped") else { return };
    if gpu_context_or_skip("sky_portal_luminaire_is_skipped_styl").is_none() {
        return;
    }

    let mut b = WorldBuilder::new();
    let indoor = b.euclidean_room(1, 1, 0.0, 1.5, OVERRIDE_MAT, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let open = b.euclidean_room(1, 1, 0.0, 1.5, OVERRIDE_MAT, mat::PLASTER, mat::SKY, false, 0);
    let r_cell = indoor.at(0, 0);
    let s_cell = open.at(0, 0);
    b.link_ex(r_cell, 0, s_cell, 2, EdgeKind::Open, false, 0.0);

    let sky = SkySettings {
        enabled: true,
        sun_dir: [0.0, 0.9539, -0.3],
        sun_illuminance_lux: 0.0,
        zenith_color: [0.15, 0.20, 0.30],
        horizon_color: [0.25, 0.30, 0.40],
        ..SkySettings::default()
    };
    let world =
        b.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, sky, fog_density: 0.0, ..LevelMeta::default() });

    let baked_with = bake(&world, &BakeConfig::default());
    assert!(
        baked_with.lights[r_cell as usize].iter().any(|l| l.src == s_cell && l.strength > 0.0),
        "bake must produce a sky-portal luminaire in indoor cell R"
    );
    let mut baked_none = baked_with.clone();
    baked_none.lights[r_cell as usize] = [LightRef::NONE; LIGHTS_PER_CELL];

    let cells_with = pack_cells(&world, &baked_with);
    let cells_none = pack_cells(&world, &baked_none);

    let alb_byte = (twin::srgb_oetf(0.5) * 255.0).round() as u8;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(OVERRIDE_MAT, const_override(alb_byte, 255)).unwrap();

    let camera =
        Camera { cell: r_cell, pos: [0.5, 0.5, 0.6], yaw: 0.0, pitch: -85.0f32.to_radians(), ..Camera::default() };

    let render_floor_lum = |shading: ShadingModel, cells: &[manifold_core::gpu::GpuCell]| -> f32 {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            shading,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, cells);
        r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
        let post = if shading == ShadingModel::Physical { manual_exposure(7.0) } else { Default::default() };
        let _ = render_frames(&ctx, &mut r, 8, |reset| FrameScene {
            world: Some(&world),
            camera,
            sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let lin = read_resolved_linear(&ctx, &r);
        let (rw, rh) = r.render_size();
        twin::phys_luminance(region_mean_rgb(&lin, rw, rw / 2 - 16, rh / 2 - 16, 32, 32))
    };

    let phys_with = render_floor_lum(ShadingModel::Physical, &cells_with);
    let phys_none = render_floor_lum(ShadingModel::Physical, &cells_none);
    let phys_err = rel_error(phys_with, phys_none);
    let styl_with = render_floor_lum(ShadingModel::Stylised, &cells_with);
    let styl_none = render_floor_lum(ShadingModel::Stylised, &cells_none);
    let styl_err = rel_error(styl_with, styl_none);
    eprintln!(
        "R5 test 3 (sky_portal_luminaire_is_skipped): phys with={phys_with:.5} none={phys_none:.5} rel={phys_err:.4}; styl with={styl_with:.5} none={styl_none:.5} rel={styl_err:.4}"
    );
    assert!(
        phys_err <= 0.01,
        "physical sky-portal luminaire was not skipped: with={phys_with:.5} none={phys_none:.5} rel={phys_err:.4}"
    );
    assert!(styl_err > 0.10, "stylised sanity failed: with={styl_with:.5} none={styl_none:.5} rel={styl_err:.4}");
}

/// Test 4: the visible ceiling panel radiance matches `luminaire_radiance` and does not light itself.
#[test]
fn panel_seen_equals_panel_that_lights() {
    let Some(ctx) = physical_context_or_skip("panel_seen_equals_panel_that_lights") else { return };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(1, 1, 0.0, 1.5, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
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

    let ev100 = 9.0;
    let p_exp = ev100_to_exposure(ev100);
    let camera = Camera { cell: c0, pos: [0.5, 0.5, 0.1], yaw: 0.0, pitch: 89.0f32.to_radians(), ..Camera::default() };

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

    let resolved = read_resolved_linear(&ctx, &r);
    let lt = read_light_targets(&ctx, &r);
    let aux = lt.aux.as_ref().expect("aux");
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let (rw, rh) = (lt.width, lt.height);
    let x0 = rw / 2 - 4;
    let y0 = rh / 2 - 4;
    for y in y0..(y0 + 8) {
        for x in x0..(x0 + 8) {
            let gs = g.samples[(y * rw + x) as usize];
            assert_eq!(gs.surf, 3, "centre pixel ({x},{y}) not ceiling");
        }
    }

    let expected_rad = default_panel_radiance();
    let expected_lum = twin::phys_luminance(expected_rad);
    let res_rgb = region_mean_rgb(&resolved, rw, x0, y0, 8, 8);
    let res_lum = twin::phys_luminance(res_rgb) / p_exp;
    let aux_rgb = region_mean_rgb(aux, rw, x0, y0, 8, 8);
    let aux_unexp = [aux_rgb[0] / p_exp, aux_rgb[1] / p_exp, aux_rgb[2] / p_exp];
    let diff_lum = twin::phys_luminance(region_mean_rgb(&lt.diff, rw, x0, y0, 8, 8)) / p_exp;
    let spec_lum = twin::phys_luminance(region_mean_rgb(&lt.spec, rw, x0, y0, 8, 8)) / p_exp;

    eprintln!(
        "R5 test 4 (panel_seen_equals_panel_that_lights): res={res_lum:.2}, aux={:.2}, exp={expected_lum:.2}, diff={diff_lum:.3}, spec={spec_lum:.3}",
        twin::phys_luminance(aux_unexp)
    );
    assert!(
        rel_error(res_lum, expected_lum) <= 0.02,
        "resolved panel mismatch: got={res_lum:.2} exp={expected_lum:.2}"
    );
    for ch in 0..3 {
        assert!(
            rel_error(aux_unexp[ch], expected_rad[ch]) <= 0.01,
            "aux ch {ch} mismatch: got={:.2} exp={:.2}",
            aux_unexp[ch],
            expected_rad[ch]
        );
    }
    assert!(diff_lum < expected_lum * 0.01, "panel lit itself in diff: {diff_lum:.3} vs {expected_lum:.2}");
    assert!(spec_lum < expected_lum * 0.01, "panel lit itself in spec: {spec_lum:.3} vs {expected_lum:.2}");
}

/// Test 5: physical output is byte-identical across two independent renders of `room_lights`.
#[test]
fn physical_output_is_deterministic() {
    let Some(ctx) = physical_context_or_skip("physical_output_is_deterministic") else { return };
    let f = fixture(FixtureId::RoomLights);
    let render_once = || -> (Vec<u8>, Vec<[f32; 4]>) {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let frame = render_fixture_with(&ctx, &mut r, &f, 4);
        let lin = read_resolved_linear(&ctx, &r);
        (frame.rgba, lin)
    };
    let (rgba_a, lin_a) = render_once();
    let (rgba_b, lin_b) = render_once();
    assert_eq!(rgba_a, rgba_b, "RGBA8 output not deterministic");
    assert_eq!(lin_a.len(), lin_b.len());
    for (i, (a, b)) in lin_a.iter().zip(&lin_b).enumerate() {
        for ch in 0..4 {
            assert_eq!(a[ch].to_bits(), b[ch].to_bits(), "resolved texel {i} ch {ch} differed");
        }
    }
    assert!(mean_luminance(&lin_a) > 0.0);
}
