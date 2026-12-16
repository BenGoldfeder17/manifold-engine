//! GPU tests for R10b: roughness-gated specular a-trous filtering, exact physical resolve
//! composition (with exact sRGB EOTF and unfiltered emission), and end-to-end stability and
//! detail preservation proxies.

mod denoise_common;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, SkySettings, World};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    Denoise, DynamicLightInput, FrameScene, GBufferSample, RayQuality, RenderConfig, Renderer, ShadingModel,
    UpscaleMode,
};

const W: u32 = 192;
const H: u32 = 108;
const SURF_FLOOR: u32 = 2;

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn luma(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn luma3(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn is_lit(s: &GBufferSample) -> bool {
    s.surf >= 2 && s.surf != 12
}

fn srgb_eotf_ch(c: f32) -> f32 {
    let x = c.max(0.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

fn courtyard_world(sky: SkySettings) -> (World, Camera) {
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 3.0, mat::COBBLESTONE, mat::BRICK, mat::CEIL_TILE, true, 0);
    let annex = b.euclidean_room(2, 2, 0.0, 3.0, mat::COBBLESTONE, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.link(yard.at(0, 1), 2, annex.at(1, 0), 0, EdgeKind::Open);
    b.link(yard.at(0, 2), 2, annex.at(1, 1), 0, EdgeKind::Open);
    // One wall cell in direct camera view carries emissive neon trim so aux > 0 is tested.
    b.cell_mut(yard.at(0, 0)).wall_mat = mat::NEON_TRIM;
    let world = b.finish(LevelMeta {
        name: "r10b_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: yard.at(2, 2),
        pos: [0.6, 0.6, EYE],
        yaw: -2.45,
        pitch: -0.22,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, camera)
}

fn spec_yard_world(sky: SkySettings) -> (World, Camera) {
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 3.0, mat::MIRROR, mat::HAZARD_STRIPE, mat::CEIL_TILE, true, 0);
    let world = b.finish(LevelMeta {
        name: "r10b_spec_yard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: yard.at(2, 2),
        pos: [0.55, 0.55, EYE],
        yaw: -2.35,
        pitch: -0.22,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, camera)
}

fn make_renderer(ctx: &GpuContext, world: &World, quality: RayQuality, denoise: Denoise) -> Renderer {
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality,
        denoise,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    let cells = pack_cells(world, &LightBake::flat(world.len(), 0.35));
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r
}

fn render_one(
    ctx: &GpuContext,
    r: &mut Renderer,
    world: &World,
    camera: Camera,
    sky: SkySettings,
    ev100: f32,
    reset_history: bool,
) {
    let scene = FrameScene {
        world: Some(world),
        camera,
        sky,
        fog_density: 0.0,
        post: manual_exposure(ev100),
        reset_history,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
}

fn calibrate(ctx: &GpuContext, r: &mut Renderer, world: &World, camera: Camera, sky: SkySettings) -> f32 {
    denoise_common::calibrated_ev100(|ev| {
        render_one(ctx, r, world, camera, sky, ev, true);
        read_resolved_linear(ctx, r)
    })
}

fn sample_bilinear(img: &[f32], w: usize, h: usize, px: f32, py: f32) -> f32 {
    let u = px - 0.5;
    let v = py - 0.5;
    let x0 = u.floor() as i32;
    let y0 = v.floor() as i32;
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;
    let at = |x: i32, y: i32| -> f32 {
        let cx = x.clamp(0, w as i32 - 1) as usize;
        let cy = y.clamp(0, h as i32 - 1) as usize;
        img[cy * w + cx]
    };
    let a = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    let b = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    a * (1.0 - fy) + b * fy
}

#[test]
fn physical_resolve_is_exactly_the_composition() {
    let Some(ctx) = physical_context_or_skip("r10b physical_resolve_is_exactly_the_composition") else {
        return;
    };
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let (world, camera) = courtyard_world(sky);
    let mut r = make_renderer(&ctx, &world, RayQuality::High, Denoise::Filtered);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    for frame in 0..16u32 {
        if frame == 15 {
            r.set_denoise_capture(true);
            r.set_denoise_capture_composition(true);
        }
        render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
    }

    let resolved = read_resolved_linear(&ctx, &r);
    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");

    assert!(dn.reprojection.is_none(), "mode 2 must leave reprojection None");
    assert!(dn.raw_diff.is_none(), "mode 2 must leave raw_diff None");
    assert!(dn.raw_spec.is_none(), "mode 2 must leave raw_spec None");

    let albedo_rough = dn.albedo_rough.as_ref().expect("albedo_rough");
    let aux = dn.aux.as_ref().expect("aux");
    let sun_term = dn.sun_term.as_ref().expect("sun_term");
    let fdiff = dn.filtered_diff.as_ref().expect("filtered_diff");
    let fspec = dn.filtered_spec.as_ref().expect("filtered_spec");

    let mut lit = 0usize;
    let mut matched = 0usize;
    let mut emit_px = 0usize;
    let mut emit_matched = 0usize;
    let mut max_err = 0.0f32;

    for i in 0..(W * H) as usize {
        if !is_lit(&gb.samples[i]) {
            continue;
        }
        lit += 1;
        let vis = fdiff[i][3].max(0.0);
        let mut ok = true;
        for ch in 0..3 {
            let alb_lin = srgb_eotf_ch(albedo_rough[i][ch]);
            let comp = (alb_lin * fdiff[i][ch] + fspec[i][ch] + aux[i][ch] + sun_term[i][ch] * vis).clamp(0.0, 65000.0);
            let res = resolved[i][ch];
            let err = (res - comp).abs();
            let tol = 0.01 * res.max(comp) + 2.0e-4;
            if err > tol {
                ok = false;
            }
            max_err = max_err.max(err);
        }
        if ok {
            matched += 1;
        }
        if luma(aux[i]) > 0.0 {
            emit_px += 1;
            if ok {
                emit_matched += 1;
            }
        }
    }

    let frac = matched as f64 / lit.max(1) as f64;
    eprintln!(
        "r10b composition: lit={lit} matched={matched} ({:.2}%) emit={emit_px} emit_matched={emit_matched} max_err={max_err:.4e}",
        frac * 100.0
    );
    assert!(lit > 1000, "too few lit pixels: {lit}");
    assert!(frac >= 0.995, "composition matched only {:.2}% of lit pixels (< 99.5%)", frac * 100.0);
    assert!(emit_px >= 50, "expected >= 50 emissive aux pixels in view, got {emit_px}");
    assert_eq!(emit_matched, emit_px, "emissive aux pixels mismatched composition ({emit_matched}/{emit_px})");
}

#[test]
fn smooth_specular_passes_through_rough_is_filtered() {
    let Some(ctx) = physical_context_or_skip("r10b smooth_specular_passes_through_rough_is_filtered") else {
        return;
    };
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let (world, camera) = spec_yard_world(sky);
    let mut r = make_renderer(&ctx, &world, RayQuality::High, Denoise::Filtered);
    r.set_denoise_capture(true);
    r.set_denoise_capture_composition(true);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    let n_px = (W * H) as usize;
    let mut hs_sum = vec![0.0f64; n_px];
    let mut hs_sum2 = vec![0.0f64; n_px];
    let mut fs_sum = vec![0.0f64; n_px];
    let mut fs_sum2 = vec![0.0f64; n_px];

    for frame in 0..56u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
        if frame >= 40 {
            let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
            let hs = dn.history_spec.as_ref().expect("history_spec");
            let fs = dn.filtered_spec.as_ref().expect("filtered_spec");
            for i in 0..n_px {
                let hl = f64::from(luma(hs[i]));
                let fl = f64::from(luma(fs[i]));
                hs_sum[i] += hl;
                hs_sum2[i] += hl * hl;
                fs_sum[i] += fl;
                fs_sum2[i] += fl * fl;
            }
        }
    }

    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    let ar = dn.albedo_rough.as_ref().expect("albedo_rough");
    let hs = dn.history_spec.as_ref().expect("history_spec");
    let fs = dn.filtered_spec.as_ref().expect("filtered_spec");

    let mut smooth_count = 0usize;
    let mut rough_hist_cvs = Vec::new();
    let mut rough_flt_cvs = Vec::new();
    let nf = 16.0f64;

    for i in 0..n_px {
        if !is_lit(&gb.samples[i]) {
            continue;
        }
        let rough = ar[i][3];
        if rough < 0.3 {
            smooth_count += 1;
            for ch in 0..4 {
                assert_eq!(
                    fs[i][ch].to_bits(),
                    hs[i][ch].to_bits(),
                    "smooth specular pixel {i} (rough={rough:.3}) ch {ch} changed: fs={:?} hs={:?}",
                    fs[i],
                    hs[i]
                );
            }
        } else if (0.4..0.6).contains(&rough) {
            let hm = hs_sum[i] / nf;
            if hm <= 1.0e-5 {
                continue;
            }
            let fm = fs_sum[i] / nf;
            let h_sd = (hs_sum2[i] / nf - hm * hm).max(0.0).sqrt();
            let f_sd = (fs_sum2[i] / nf - fm * fm).max(0.0).sqrt();
            rough_hist_cvs.push((h_sd / hm) as f32);
            rough_flt_cvs.push((f_sd / fm.max(1.0e-7)) as f32);
        }
    }

    assert!(smooth_count > 500, "expected > 500 smooth specular pixels, got {smooth_count}");
    assert!(
        rough_hist_cvs.len() > 500,
        "expected > 500 rough [0.4, 0.6) specular pixels, got {}",
        rough_hist_cvs.len()
    );
    let med_hist = median(rough_hist_cvs);
    let med_flt = median(rough_flt_cvs);
    eprintln!(
        "r10b specular filter: smooth_exact={smooth_count}, rough_med_hist_cv={med_hist:.4}, rough_med_flt_cv={med_flt:.4}, ratio={:.4}",
        med_flt / med_hist.max(1.0e-6)
    );
    assert!(med_hist >= 0.01, "walls' raw specular is not noisy (history_spec median CoV = {med_hist:.4} < 0.01)");
    assert!(
        med_flt <= 0.7 * med_hist,
        "rough specular filtered CoV ({med_flt:.4}) > 0.7 * history_spec CoV ({med_hist:.4})"
    );
}

#[test]
fn static_camera_is_stable() {
    let Some(ctx) = physical_context_or_skip("r10b static_camera_is_stable") else {
        return;
    };
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let (world, camera) = courtyard_world(sky);
    let ev = {
        let mut r_cal = make_renderer(&ctx, &world, RayQuality::Ultra, Denoise::Filtered);
        calibrate(&ctx, &mut r_cal, &world, camera, sky)
    };

    let run = |mode: Denoise| -> (Vec<f64>, Vec<f64>, Vec<GBufferSample>) {
        let mut r = make_renderer(&ctx, &world, RayQuality::Ultra, mode);
        let n_px = (W * H) as usize;
        let mut sum = vec![0.0f64; n_px];
        let mut sum2 = vec![0.0f64; n_px];
        for frame in 0..64u32 {
            render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
            if frame >= 48 {
                let res = read_resolved_linear(&ctx, &r);
                for i in 0..n_px {
                    let l = f64::from(luma(res[i]));
                    sum[i] += l;
                    sum2[i] += l * l;
                }
            }
        }
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        (sum, sum2, gb.samples)
    };

    let (f_sum, f_sum2, gb) = run(Denoise::Filtered);
    let (r_sum, r_sum2, _) = run(Denoise::Raw);

    let nf = 16.0f64;
    let mut flt_cvs = Vec::new();
    let mut raw_cvs = Vec::new();
    for i in 0..(W * H) as usize {
        if !is_lit(&gb[i]) {
            continue;
        }
        let fm = f_sum[i] / nf;
        let rm = r_sum[i] / nf;
        if rm <= 1.0e-5 {
            continue;
        }
        let f_sd = (f_sum2[i] / nf - fm * fm).max(0.0).sqrt();
        let r_sd = (r_sum2[i] / nf - rm * rm).max(0.0).sqrt();
        flt_cvs.push((f_sd / fm.max(1.0e-7)) as f32);
        raw_cvs.push((r_sd / rm) as f32);
    }

    assert!(flt_cvs.len() > 1000);
    let med_flt = median(flt_cvs);
    let med_raw = median(raw_cvs);
    eprintln!(
        "r10b static stability (I3 target 0.03): flt_med_cov={med_flt:.4}, raw_med_cov={med_raw:.4}, ratio={:.4}",
        med_flt / med_raw.max(1.0e-6)
    );
    assert!(med_flt <= 0.05, "filtered static median CoV ({med_flt:.4}) > 0.05");
    assert!(
        med_flt <= 0.25 * med_raw,
        "filtered static median CoV ({med_flt:.4}) > 0.25 * raw median CoV ({med_raw:.4})"
    );
}

#[test]
fn moving_camera_changes_little() {
    let Some(ctx) = physical_context_or_skip("r10b moving_camera_changes_little") else {
        return;
    };
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let (world, mut camera) = courtyard_world(sky);
    let mut r = make_renderer(&ctx, &world, RayQuality::Ultra, Denoise::Filtered);
    r.set_denoise_capture(true);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    for frame in 0..48u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
    }

    let (_, right, _) = camera.basis();
    let mut prev_lum: Vec<f32> = read_resolved_linear(&ctx, &r).into_iter().map(luma).collect();
    let mut rels = Vec::new();

    for step in 0..16u32 {
        camera.pos[0] += right[0] * 0.01;
        camera.pos[1] += right[1] * 0.01;
        render_one(&ctx, &mut r, &world, camera, sky, ev, false);
        let cur_lum: Vec<f32> = read_resolved_linear(&ctx, &r).into_iter().map(luma).collect();
        if step >= 8 {
            let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
            let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
            let reproj = dn.reprojection.as_ref().expect("reprojection");
            for i in 0..(W * H) as usize {
                if !is_lit(&gb.samples[i]) || reproj[i][2] < 0.99 {
                    continue;
                }
                let prev_l = sample_bilinear(&prev_lum, W as usize, H as usize, reproj[i][0], reproj[i][1]);
                let cur_l = cur_lum[i];
                let denom = cur_l.max(prev_l);
                if denom > 1.0e-4 {
                    rels.push((cur_l - prev_l).abs() / denom);
                }
            }
        }
        prev_lum = cur_lum;
    }

    assert!(rels.len() > 10_000, "too few reprojected moving samples: {}", rels.len());
    let med = median(rels);
    eprintln!("r10b motion stability (I3 target 0.04): median_rel={med:.4}");
    assert!(med <= 0.08, "moving camera median relative difference ({med:.4}) > 0.08");
}

#[test]
fn diffuse_detail_survives_the_filter() {
    let Some(ctx) = physical_context_or_skip("r10b diffuse_detail_survives_the_filter") else {
        return;
    };
    // `COBBLESTONE`'s 5-degree bump is below the 128-frame Ultra GI noise floor in an open-sky
    // courtyard; use `ACOUSTIC_FOAM` (35-degree pyramid bump, rough 0.96) with a raking point light
    // alongside Ultra's 1-spp GI bounce so both per-texel bump detail and GI noise are present in
    // `raw_diff`.
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 3.0, mat::ACOUSTIC_FOAM, mat::BRICK, mat::CEIL_TILE, true, 0);
    let annex = b.euclidean_room(2, 2, 0.0, 3.0, mat::ACOUSTIC_FOAM, mat::BRICK, mat::CEIL_TILE, false, 0);
    b.link(yard.at(0, 1), 2, annex.at(1, 0), 0, EdgeKind::Open);
    b.link(yard.at(0, 2), 2, annex.at(1, 1), 0, EdgeKind::Open);
    let world = b.finish(LevelMeta {
        name: "r10b_detail_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: yard.at(2, 2),
        pos: [0.6, 0.6, EYE],
        yaw: -2.45,
        pitch: -0.22,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    // Aim the raking lights across the floor (60 deg half-angle cones) so they illuminate the
    // acoustic-foam bump directly without blasting the surrounding courtyard brick walls to
    // hundreds of times daylight sky radiance in secondary GI bounces.
    let dyn_lights = [
        DynamicLightInput {
            cell: yard.at(0, 1),
            pos: [0.5, 0.5, 0.9],
            color: [1.0, 0.96, 0.90],
            intensity: 1200.0,
            radius: 10.0,
            spot_dir: norm3([1.0, 0.2, -0.9]),
            spot_cos: 0.5,
            ..DynamicLightInput::default()
        },
        DynamicLightInput {
            cell: yard.at(2, 2),
            pos: [0.5, 0.5, 1.5],
            color: [1.0, 0.96, 0.90],
            intensity: 450.0,
            radius: 10.0,
            spot_dir: norm3([-1.3, -1.3, -1.5]),
            spot_cos: 0.5,
            ..DynamicLightInput::default()
        },
    ];
    let render_detail = |r: &mut Renderer, ev100: f32, reset_history: bool| {
        let scene = FrameScene {
            world: Some(&world),
            camera,
            sky,
            fog_density: 0.0,
            dynamic_lights: &dyn_lights,
            post: manual_exposure(ev100),
            reset_history,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    };

    let mut r = make_renderer(&ctx, &world, RayQuality::Ultra, Denoise::Filtered);
    r.set_denoise_capture(true);
    let ev = denoise_common::calibrated_ev100(|ev100| {
        render_detail(&mut r, ev100, true);
        read_resolved_linear(&ctx, &r)
    });

    let n_px = (W * H) as usize;
    let n_frames = 128u32;
    let nf = f64::from(n_frames);
    let mut raw_rgb_sum = vec![[0.0f64; 3]; n_px];
    let mut raw_l_sum = vec![0.0f64; n_px];
    let mut raw_l_sum2 = vec![0.0f64; n_px];

    for frame in 0..n_frames {
        render_detail(&mut r, ev, frame == 0);
        let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
        let raw = dn.raw_diff.as_ref().expect("raw_diff");
        for i in 0..n_px {
            for ch in 0..3 {
                raw_rgb_sum[i][ch] += f64::from(raw[i][ch]);
            }
            let l = f64::from(luma(raw[i]));
            raw_l_sum[i] += l;
            raw_l_sum2[i] += l * l;
        }
    }

    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    let flt = dn.filtered_diff.as_ref().expect("filtered_diff");

    let mut ref_lum = vec![0.0f64; n_px];
    let mut res_lum = vec![0.0f64; n_px];
    let mut var_p = vec![0.0f64; n_px];
    for i in 0..n_px {
        let ref_rgb = [raw_rgb_sum[i][0] / nf, raw_rgb_sum[i][1] / nf, raw_rgb_sum[i][2] / nf];
        ref_lum[i] = luma3(ref_rgb);
        res_lum[i] = f64::from(luma(flt[i]));
        let lm = raw_l_sum[i] / nf;
        var_p[i] = (raw_l_sum2[i] / nf - lm * lm).max(0.0);
    }

    let wi = W as i32;
    let hi = H as i32;
    let mut region = Vec::new();
    for y in 2..(hi - 2) {
        for x in 2..(wi - 2) {
            let mut all_floor = true;
            'nbr: for dy in -2..=2 {
                for dx in -2..=2 {
                    let ni = ((y + dy) * wi + (x + dx)) as usize;
                    if gb.samples[ni].surf != SURF_FLOOR {
                        all_floor = false;
                        break 'nbr;
                    }
                }
            }
            if all_floor {
                region.push((y * wi + x) as usize);
            }
        }
    }
    assert!(region.len() > 200, "too few interior cobblestone floor pixels: {}", region.len());

    let mut rel_err_sum = 0.0f64;
    let mut e_res = 0.0f64;
    let mut e_ref = 0.0f64;
    let mut var_sum = 0.0f64;
    let wu = W as usize;

    for &i in &region {
        let ref_rgb = [raw_rgb_sum[i][0] / nf, raw_rgb_sum[i][1] / nf, raw_rgb_sum[i][2] / nf];
        let mut ch_err = 0.0f64;
        let mut ch_ref = 0.0f64;
        for ch in 0..3 {
            ch_err += (f64::from(flt[i][ch]) - ref_rgb[ch]).abs();
            ch_ref += ref_rgb[ch];
        }
        rel_err_sum += ch_err / ch_ref.max(1.0e-6);

        let lap_res = 4.0 * res_lum[i] - res_lum[i - 1] - res_lum[i + 1] - res_lum[i - wu] - res_lum[i + wu];
        let lap_ref = 4.0 * ref_lum[i] - ref_lum[i - 1] - ref_lum[i + 1] - ref_lum[i - wu] - ref_lum[i + wu];
        e_res += lap_res * lap_res;
        e_ref += lap_ref * lap_ref;
        var_sum += var_p[i];
    }

    let mean_rel_err = rel_err_sum / region.len() as f64;
    let noise_energy = 20.0 * var_sum / nf;
    let signal_energy = e_ref - noise_energy;
    eprintln!(
        "r10b diffuse detail: floor_px={}, mean_rel_err={mean_rel_err:.4}, E(result)={e_res:.4e}, E(reference)={e_ref:.4e}, N={noise_energy:.4e}, ratio={:.4}",
        region.len(),
        e_res / signal_energy.max(1.0e-12)
    );
    assert!(
        signal_energy >= noise_energy,
        "no floor bump detail measurable above noise: E(ref)-N={signal_energy:.4e} < N={noise_energy:.4e}"
    );
    assert!(mean_rel_err <= 0.10, "mean absolute relative error ({mean_rel_err:.4}) > 0.10");
    assert!(
        e_res >= 0.85 * signal_energy,
        "high-frequency diffuse detail lost: E(result)={e_res:.4e} < 0.85 * (E(ref)-N)={:.4e}",
        0.85 * signal_energy
    );
}
