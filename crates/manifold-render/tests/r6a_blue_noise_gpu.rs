//! GPU tests for R6a: blue-noise GI spectrum at Ultra and cross-frame / cross-run determinism.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{Denoise, FrameScene, GBufferSample, RayQuality, RenderConfig, ShadingModel, UpscaleMode};
use std::f64::consts::PI;

const W: u32 = 256;
const H: u32 = 144;
const MAT_FLOOR: u8 = 200;
const MAT_CEIL: u8 = 201;

fn srgb_oetf(lin: f32) -> f32 {
    let x = lin.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn solid_override(albedo_byte: u8, emissive: [f32; 3], strength: f32) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov.emissive = emissive;
    ov.emissive_strength = strength;
    ov
}

/// Separable 2-D DFT power spectrum of an `n x n` real grid, returning the ratio of mean power in
/// `r_low_lo..=r_low_hi` to mean power in `r_hi_lo..=r_hi_hi`.
fn radial_power_ratio(grid: &[f64], n: usize, r_low_lo: f64, r_low_hi: f64, r_hi_lo: f64, r_hi_hi: f64) -> f64 {
    let mean = grid.iter().sum::<f64>() / (n * n) as f64;
    let mut row_re = vec![0.0f64; n * n];
    let mut row_im = vec![0.0f64; n * n];
    let inv_n = 2.0 * PI / n as f64;

    // 1-D DFT along rows.
    for y in 0..n {
        for fx in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for x in 0..n {
                let v = grid[y * n + x] - mean;
                let ang = -inv_n * (fx * x) as f64;
                let (s, c) = ang.sin_cos();
                re += v * c;
                im += v * s;
            }
            row_re[y * n + fx] = re;
            row_im[y * n + fx] = im;
        }
    }

    // 1-D DFT along columns and accumulate radial power bands.
    let half = (n / 2) as isize;
    let mut low_sum = 0.0;
    let mut low_cnt = 0u64;
    let mut hi_sum = 0.0;
    let mut hi_cnt = 0u64;
    for fy in 0..n {
        let sfy = if fy as isize >= half { fy as isize - n as isize } else { fy as isize };
        for fx in 0..n {
            let sfx = if fx as isize >= half { fx as isize - n as isize } else { fx as isize };
            let r = ((sfx * sfx + sfy * sfy) as f64).sqrt();
            let in_low = r >= r_low_lo && r <= r_low_hi;
            let in_hi = r >= r_hi_lo && r <= r_hi_hi;
            if !in_low && !in_hi {
                continue;
            }
            let mut re = 0.0;
            let mut im = 0.0;
            for y in 0..n {
                let ang = -inv_n * (fy * y) as f64;
                let (s, c) = ang.sin_cos();
                let a = row_re[y * n + fx];
                let b = row_im[y * n + fx];
                re += a * c - b * s;
                im += a * s + b * c;
            }
            let pwr = re * re + im * im;
            if in_low {
                low_sum += pwr;
                low_cnt += 1;
            }
            if in_hi {
                hi_sum += pwr;
                hi_cnt += 1;
            }
        }
    }
    let low_mean = low_sum / low_cnt.max(1) as f64;
    let hi_mean = hi_sum / hi_cnt.max(1) as f64;
    low_mean / hi_mean.max(1.0e-30)
}

#[test]
fn gi_noise_is_blue_at_ultra() {
    let Some(ctx) = physical_context_or_skip("gi_noise_is_blue_at_ultra") else { return };

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(5, 5, 0.0, 1.5, MAT_FLOOR, MAT_FLOOR, MAT_CEIL, false, 0);
    let world = b.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let alb_byte = (srgb_oetf(0.5) * 255.0).round() as u8;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, solid_override(alb_byte, [0.0; 3], 0.0)).unwrap();
    reg.set_material_override(MAT_CEIL, solid_override(0, [1.0, 1.0, 1.0], 0.5)).unwrap();

    let camera = Camera {
        cell: room.at(2, 2),
        pos: [0.5, 0.5, 1.0],
        yaw: 0.0,
        pitch: -85.0f32.to_radians(),
        ..Camera::default()
    };

    let cfg = RenderConfig {
        quality: RayQuality::Ultra,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        shading: ShadingModel::Physical,
        denoise: Denoise::Raw,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

    let post = manual_exposure(8.5);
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
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let (rw, rh) = r.render_size();
    let n = 64usize;
    let x0 = (rw as usize - n) / 2;
    let y0 = (rh as usize - n) / 2;

    let lum_at = |x: usize, y: usize| -> f64 {
        let p = lin[y * rw as usize + x];
        0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
    };

    // Subtract a least-squares 2-D quadratic fit over the 64x64 floor patch to remove the smooth
    // geometry falloff without distorting the noise spectrum in `2 <= r <= 32` (a small 9x9 box
    // filter has its first zero at 64/9 ~= 7.1 cycles and strongly attenuates low frequencies even
    // for white noise).
    let mut raw = vec![0.0f64; n * n];
    let mut raw_mean = 0.0f64;
    let mut ata = [[0.0f64; 6]; 6];
    let mut atb = [0.0f64; 6];
    for dy in 0..n {
        let ny = (dy as f64 / (n - 1) as f64) * 2.0 - 1.0;
        for dx in 0..n {
            let nx = (dx as f64 / (n - 1) as f64) * 2.0 - 1.0;
            let px = x0 + dx;
            let py = y0 + dy;
            assert_eq!(g.samples[py * rw as usize + px].surf, GBufferSample::SURF_FLOOR, "centre region must be floor");
            let v = lum_at(px, py);
            raw[dy * n + dx] = v;
            raw_mean += v;
            let basis = [1.0, nx, ny, nx * nx, nx * ny, ny * ny];
            for i in 0..6 {
                atb[i] += basis[i] * v;
                for j in 0..6 {
                    ata[i][j] += basis[i] * basis[j];
                }
            }
        }
    }
    // Solve 6x6 symmetric positive-definite system via Gaussian elimination with partial pivoting.
    let mut aug = [[0.0f64; 7]; 6];
    for i in 0..6 {
        aug[i][..6].copy_from_slice(&ata[i]);
        aug[i][6] = atb[i];
    }
    for col in 0..6 {
        let mut piv = col;
        for r in (col + 1)..6 {
            if aug[r][col].abs() > aug[piv][col].abs() {
                piv = r;
            }
        }
        aug.swap(col, piv);
        let diag = aug[col][col];
        for r in (col + 1)..6 {
            let f = aug[r][col] / diag;
            for c in col..7 {
                aug[r][c] -= f * aug[col][c];
            }
        }
    }
    let mut coeff = [0.0f64; 6];
    for i in (0..6).rev() {
        let mut s = aug[i][6];
        for j in (i + 1)..6 {
            s -= aug[i][j] * coeff[j];
        }
        coeff[i] = s / aug[i][i];
    }
    let mut residual = vec![0.0f64; n * n];
    for dy in 0..n {
        let ny = (dy as f64 / (n - 1) as f64) * 2.0 - 1.0;
        for dx in 0..n {
            let nx = (dx as f64 / (n - 1) as f64) * 2.0 - 1.0;
            let trend =
                coeff[0] + coeff[1] * nx + coeff[2] * ny + coeff[3] * nx * nx + coeff[4] * nx * ny + coeff[5] * ny * ny;
            residual[dy * n + dx] = raw[dy * n + dx] - trend;
        }
    }
    raw_mean /= (n * n) as f64;
    let ratio = radial_power_ratio(&residual, n, 2.0, 8.0, 16.0, 32.0);
    eprintln!("R6a GPU (gi_noise_is_blue_at_ultra): floor_mean={raw_mean:.4}, low/high radial power ratio={ratio:.4}");
    assert!(raw_mean > 0.05 && raw_mean < 1.0, "floor exposure out of range: {raw_mean:.4}");
    assert!(ratio < 0.6, "GI noise is not blue: low/high radial power ratio = {ratio:.4} >= 0.6");
}

#[test]
fn physical_noise_is_deterministic() {
    let Some(ctx) = physical_context_or_skip("physical_noise_is_deterministic") else { return };

    for id in [FixtureId::CourtyardSun, FixtureId::RoomLights] {
        let f = fixture(id);
        let render_twice = || -> Vec<u8> {
            let cfg = RenderConfig {
                quality: RayQuality::Ultra,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (W, H),
                shading: ShadingModel::Physical,
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            upload_fixture(&ctx, &mut r, &f);
            render_fixture_with(&ctx, &mut r, &f, 2).rgba
        };
        let a = render_twice();
        let b = render_twice();
        assert_eq!(a, b, "{id:?} physical Ultra bytes were not deterministic across renderers");
    }

    // Frame 0 vs frame 1 on one renderer must differ in the floor region (per-frame R2 offset).
    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        quality: RayQuality::Ultra,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        shading: ShadingModel::Physical,
        denoise: Denoise::Raw,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    let s0 = f.scene(true);
    let (rgba0, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &s0);
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let s1 = f.scene(false);
    let (rgba1, _, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &s1);
    let mut diffs = 0usize;
    let mut floor_px = 0usize;
    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf == GBufferSample::SURF_FLOOR {
            floor_px += 1;
            let o = i * 4;
            if rgba0[o..o + 3] != rgba1[o..o + 3] {
                diffs += 1;
            }
        }
    }
    eprintln!("R6a GPU (frame 0 vs frame 1 floor diffs): {diffs}/{floor_px}");
    assert!(floor_px > 200 && diffs > floor_px / 4, "per-frame offset did not vary floor noise: {diffs}/{floor_px}");
}
