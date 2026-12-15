//! GPU and config tests for R8b: temporal diffuse and sun-visibility accumulation, exposure-ratio
//! history rescaling, antilag response to lighting changes, and `RenderConfig::denoise`.

mod denoise_common;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, SkySettings, World};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    Denoise, DenoiseTuning, FrameScene, GBufferSample, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};
use serde::Deserialize;

const W: u32 = 192;
const H: u32 = 108;

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn luma(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn is_lit(s: &GBufferSample) -> bool {
    s.surf >= 2 && s.surf != 12
}

fn courtyard_world(sky: SkySettings) -> (World, Camera) {
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let annex = b.euclidean_room(2, 2, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    // Link closed 2x2 annex off the west wall so walls and the annex roof cast shade across the yard.
    b.link(yard.at(0, 1), 2, annex.at(1, 0), 0, EdgeKind::Open);
    b.link(yard.at(0, 2), 2, annex.at(1, 1), 0, EdgeKind::Open);
    let world = b.finish(LevelMeta {
        name: "courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let camera = Camera {
        cell: yard.at(2, 2),
        pos: [0.6, 0.6, EYE],
        yaw: -2.45,
        pitch: -0.18,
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
    r.set_denoise_capture(true);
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

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

#[test]
fn filtered_diffuse_is_temporally_stable() {
    let Some(ctx) = physical_context_or_skip("r8b filtered_diffuse_is_temporally_stable") else {
        return;
    };
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let (world, camera) = courtyard_world(sky);
    let mut r = make_renderer(&ctx, &world, RayQuality::Ultra, Denoise::Filtered);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    let n_px = (W * H) as usize;
    let mut raw_sum = vec![0.0f64; n_px];
    let mut raw_sum2 = vec![0.0f64; n_px];
    let mut hist_sum = vec![0.0f64; n_px];
    let mut hist_sum2 = vec![0.0f64; n_px];
    let mut last_len = vec![0.0f32; n_px];

    for frame in 0..56u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
        if frame >= 40 {
            let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
            let raw = dn.raw_diff.as_ref().expect("raw_diff captured");
            let hist = dn.history_diff.as_ref().expect("history_diff present");
            for i in 0..n_px {
                let rl = f64::from(luma(raw[i]));
                let hl = f64::from(luma(hist[i]));
                raw_sum[i] += rl;
                raw_sum2[i] += rl * rl;
                hist_sum[i] += hl;
                hist_sum2[i] += hl * hl;
                if frame == 55 {
                    last_len[i] = hist[i][3];
                }
            }
        }
    }
    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let mut raw_cvs = Vec::new();
    let mut hist_cvs = Vec::new();
    let mut long_hist = 0usize;
    let mut count = 0usize;
    let nf = 16.0f64;
    for i in 0..n_px {
        if !is_lit(&gb.samples[i]) {
            continue;
        }
        let rm = raw_sum[i] / nf;
        if rm <= 1.0e-4 {
            continue;
        }
        count += 1;
        let hm = hist_sum[i] / nf;
        let r_sd = (raw_sum2[i] / nf - rm * rm).max(0.0).sqrt();
        let h_sd = (hist_sum2[i] / nf - hm * hm).max(0.0).sqrt();
        raw_cvs.push((r_sd / rm) as f32);
        hist_cvs.push((h_sd / hm.max(1.0e-6)) as f32);
        if last_len[i] >= 31.0 {
            long_hist += 1;
        }
    }
    assert!(count > 100, "expected >100 lit diffuse pixels, got {count}");
    let med_raw = median(raw_cvs);
    let med_hist = median(hist_cvs);
    let long_frac = long_hist as f64 / count as f64;
    eprintln!(
        "r8b stability: lit={count} med_raw_cv={med_raw:.4} med_hist_cv={med_hist:.4} ratio={:.4} len>=31: {:.2}%",
        med_hist / med_raw.max(1.0e-6),
        long_frac * 100.0
    );
    assert!(med_raw >= 0.03, "scene is not noisy enough to test temporal stability: med_raw_cv={med_raw:.4} < 0.03");
    assert!(med_hist <= 0.25 * med_raw, "accumulated diffuse CV ({med_hist:.4}) > 0.25 * raw CV ({med_raw:.4})");
    assert!(long_frac >= 0.95, "history length >= 31 only on {:.2}% of lit pixels (< 95%)", long_frac * 100.0);
}

#[test]
fn exposure_change_rescales_history() {
    let Some(ctx) = physical_context_or_skip("r8b exposure_change_rescales_history") else {
        return;
    };
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let (world, camera) = courtyard_world(sky);
    let mut r = make_renderer(&ctx, &world, RayQuality::High, Denoise::Filtered);
    r.set_probe_updates(false);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    for frame in 0..20u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
    }
    render_one(&ctx, &mut r, &world, camera, sky, ev + 1.0, false);

    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    let raw = dn.raw_diff.as_ref().expect("raw_diff");
    let hist = dn.history_diff.as_ref().expect("history_diff");

    let mut lit = 0usize;
    let mut close = 0usize;
    for i in 0..(W * H) as usize {
        if !is_lit(&gb.samples[i]) {
            continue;
        }
        lit += 1;
        let rl = luma(raw[i]);
        let hl = luma(hist[i]);
        if (hl - rl).abs() <= 0.02 * rl.max(1.0e-5) {
            close += 1;
        }
    }
    assert!(lit > 100);
    let frac = close as f64 / lit as f64;
    eprintln!("r8b exposure rescale: {close}/{lit} ({:.2}%) within 2%", frac * 100.0);
    assert!(frac >= 0.99, "only {:.2}% of lit pixels within 2% after +1 EV change (< 99%)", frac * 100.0);
}

#[test]
fn antilag_follows_a_sky_change() {
    let Some(ctx) = physical_context_or_skip("r8b antilag_follows_a_sky_change") else {
        return;
    };
    let sky_bright = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, -0.5]), ..SkySettings::default() };
    let sky_dim = SkySettings {
        zenith_color: sky_bright.zenith_color.map(|c| c * 0.3),
        horizon_color: sky_bright.horizon_color.map(|c| c * 0.3),
        sun_color: sky_bright.sun_color.map(|c| c * 0.3),
        ..sky_bright
    };
    let (world, camera) = courtyard_world(sky_bright);

    let run = |tuning: DenoiseTuning| -> (f32, f32, f64, f64) {
        let mut r = make_renderer(&ctx, &world, RayQuality::High, Denoise::Filtered);
        r.set_probe_updates(false);
        r.set_denoise_tuning(tuning);
        let ev = calibrate(&ctx, &mut r, &world, camera, sky_bright);

        for frame in 0..40u32 {
            render_one(&ctx, &mut r, &world, camera, sky_bright, ev, frame == 0);
        }
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let dn_before = r.read_denoise_state(&ctx.device, &ctx.queue).expect("before");
        let raw_before = dn_before.raw_diff.as_ref().unwrap();
        let med_before =
            median((0..(W * H) as usize).filter(|&i| is_lit(&gb.samples[i])).map(|i| luma(raw_before[i])).collect());

        let mut med_after_first = 0.0f32;
        for step in 0..3u32 {
            render_one(&ctx, &mut r, &world, camera, sky_dim, ev, false);
            if step == 0 {
                let dn1 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("after 1");
                let raw1 = dn1.raw_diff.as_ref().unwrap();
                med_after_first =
                    median((0..(W * H) as usize).filter(|&i| is_lit(&gb.samples[i])).map(|i| luma(raw1[i])).collect());
            }
        }
        let dn3 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("after 3");
        let raw3 = dn3.raw_diff.as_ref().unwrap();
        let hist3 = dn3.history_diff.as_ref().unwrap();
        let mut lit = 0usize;
        let mut within_15 = 0usize;
        let mut above_2x = 0usize;
        for i in 0..(W * H) as usize {
            if !is_lit(&gb.samples[i]) {
                continue;
            }
            lit += 1;
            let rl = luma(raw3[i]);
            let hl = luma(hist3[i]);
            if (hl - rl).abs() <= 0.15 * rl.max(1.0e-6) {
                within_15 += 1;
            }
            if hl > 2.0 * rl {
                above_2x += 1;
            }
        }
        (med_before, med_after_first, within_15 as f64 / lit as f64, above_2x as f64 / lit as f64)
    };

    let (med_before, med_after, frac_close_on, _) = run(DenoiseTuning::default());
    eprintln!(
        "r8b antilag on: med_before={med_before:.4e} med_after={med_after:.4e} within_15%={:.2}%",
        frac_close_on * 100.0
    );
    assert!(
        med_after <= 0.2 * med_before,
        "the sky change did not reach the diffuse: is the sky SH re-projected? (before={med_before:.4e}, after={med_after:.4e})"
    );
    assert!(
        frac_close_on >= 0.90,
        "with antilag on, only {:.2}% of lit pixels within 15% of raw after 3 frames (< 90%)",
        frac_close_on * 100.0
    );

    let (_, _, _, frac_lag_off) = run(DenoiseTuning { antilag_k: 0.0, ..DenoiseTuning::default() });
    eprintln!("r8b antilag off: above_2x={:.2}%", frac_lag_off * 100.0);
    assert!(
        frac_lag_off >= 0.90,
        "with antilag off, only {:.2}% of lit pixels stayed above 2x raw (< 90%)",
        frac_lag_off * 100.0
    );
}

#[test]
fn raw_mode_and_the_first_filtered_frame_agree() {
    let Some(ctx) = physical_context_or_skip("r8b raw_mode_and_the_first_filtered_frame_agree") else {
        return;
    };
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let (world, camera) = courtyard_world(sky);

    let ev = {
        let mut r_cal = make_renderer(&ctx, &world, RayQuality::High, Denoise::Raw);
        calibrate(&ctx, &mut r_cal, &world, camera, sky)
    };
    let mut r_raw = make_renderer(&ctx, &world, RayQuality::High, Denoise::Raw);
    let mut r_flt = make_renderer(&ctx, &world, RayQuality::High, Denoise::Filtered);
    // Disable the spatial a-trous passes for the fresh-accumulate byte-identity check (with default
    // iterations > 0, the spatial variance fallback filters frame 0 across shadow edges).
    r_flt.set_denoise_tuning(DenoiseTuning { filter_iterations: 0, ..DenoiseTuning::default() });

    render_one(&ctx, &mut r_raw, &world, camera, sky, ev, true);
    render_one(&ctx, &mut r_flt, &world, camera, sky, ev, true);

    let res_raw = r_raw.read_resolved(&ctx.device, &ctx.queue).expect("raw resolved");
    let res_flt = r_flt.read_resolved(&ctx.device, &ctx.queue).expect("filtered resolved");
    assert_eq!(res_raw.color.len(), res_flt.color.len());
    for (i, (a, b)) in res_raw.color.iter().zip(&res_flt.color).enumerate() {
        assert_eq!(
            [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()],
            [b[0].to_bits(), b[1].to_bits(), b[2].to_bits()],
            "reset frame pixel {i} differs between Raw ({a:?}) and Filtered ({b:?})"
        );
    }

    // Raw for 5 frames followed by 1 Filtered frame (default tuning): histories restart (len == 1).
    r_flt.set_denoise_tuning(DenoiseTuning::default());
    r_flt.config.denoise = Denoise::Raw;
    for frame in 0..5u32 {
        render_one(&ctx, &mut r_flt, &world, camera, sky, ev, frame == 0);
    }
    r_flt.config.denoise = Denoise::Filtered;
    render_one(&ctx, &mut r_flt, &world, camera, sky, ev, false);

    let gb = r_flt.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r_flt.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    let hist = dn.history_diff.as_ref().expect("history_diff");
    for (i, s) in gb.samples.iter().enumerate() {
        if is_lit(s) {
            assert_eq!(hist[i][3], 1.0, "pixel {i} must restart at len 1 after Raw frames, got {}", hist[i][3]);
        }
    }
}

#[test]
fn denoise_config_names() {
    assert_eq!(RenderConfig::default().denoise, Denoise::Filtered);
    let de = |s: &str| Denoise::deserialize(serde::de::value::StrDeserializer::<serde::de::value::Error>::new(s));
    assert_eq!(de("raw"), Ok(Denoise::Raw));
    assert_eq!(de("filtered"), Ok(Denoise::Filtered));
    assert!(de("Raw").is_err());
    assert!(de("denoised").is_err());
}
