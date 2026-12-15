//! GPU tests for R10a: variance-guided a-trous filtering of diffuse irradiance and sun visibility,
//! edge stopping at depth silhouettes, normal creases, and view-model boundaries, and iteration-0
//! history feedback.

mod denoise_common;

use manifold_core::blueprint::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, SkySettings, World};
use manifold_render::device::GpuContext;
use manifold_render::fixtures::{FixtureId, fixture, upload_fixture};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    Denoise, DenoiseTuning, FrameScene, GBufferSample, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};
use std::f32::consts::FRAC_PI_2;

const W: u32 = 192;
const H: u32 = 108;

const TWO_DOORWAYS_SKY_TOML: &str = r#"
name = "two_doorways_sky"
geometry_mode = "non_euclidean"
fog_density = 0.0

[spawn]
room = "a"
x = 1.5
y = 1.5
yaw_deg = 0.0

[[rooms]]
id = "a"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
open_sky = true
light_every = 0

[[rooms]]
id = "b"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
open_sky = true
light_every = 0

[[rooms]]
id = "c"
width = 3
depth = 3
floor_mat = "white_tile"
wall_mat = "plaster"
ceil_mat = "ceil_tile"
open_sky = true
light_every = 0

[[connections]]
from_room = "a"
from_side = "east"
from_offset = 1
to_room = "b"
to_side = "south"
to_offset = 1
kind = "open"

[[connections]]
from_room = "a"
from_side = "north"
from_offset = 1
to_room = "c"
to_side = "south"
to_offset = 1
kind = "open"
flip = true
"#;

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

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

fn courtyard_shadow_world(sun_dir: [f32; 3]) -> (World, Camera, SkySettings) {
    let sky = SkySettings { enabled: true, sun_dir: norm3(sun_dir), ..SkySettings::default() };
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let annex = b.euclidean_room(2, 2, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.link(yard.at(3, 1), 0, annex.at(0, 0), 2, EdgeKind::Open);
    b.link(yard.at(3, 2), 0, annex.at(0, 1), 2, EdgeKind::Open);
    let world = b.finish(LevelMeta {
        name: "courtyard_shadow".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    // Look across the courtyard floor where the east 3-cell wall casts a sun shadow edge.
    let camera = Camera {
        cell: yard.at(2, 1),
        pos: [0.3, 0.5, EYE],
        yaw: -2.4,
        pitch: -0.35,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, camera, sky)
}

fn make_renderer(ctx: &GpuContext, world: &World, quality: RayQuality) -> Renderer {
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality,
        denoise: Denoise::Filtered,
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

#[test]
fn penumbra_is_smoothed_and_hard_edges_stay() {
    let Some(ctx) = physical_context_or_skip("r10a penumbra_is_smoothed_and_hard_edges_stay") else {
        return;
    };
    let (world, camera, sky) = courtyard_shadow_world([0.5, 0.2, 0.6]);
    let mut r = make_renderer(&ctx, &world, RayQuality::High);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    let n_px = (W * H) as usize;
    let mut ref_sum = vec![0.0f64; n_px];
    let mut ref_cnt = vec![0u32; n_px];
    let mut raw_w_sum = vec![0.0f64; n_px];
    let mut raw_w_sum2 = vec![0.0f64; n_px];
    let mut flt_w_sum = vec![0.0f64; n_px];
    let mut flt_w_sum2 = vec![0.0f64; n_px];
    let mut last_flt_vis = vec![-1.0f32; n_px];
    let mut last_raw_vis = vec![-1.0f32; n_px];

    for frame in 0..72u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
        if frame >= 8 {
            let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
            let raw = dn.raw_diff.as_ref().expect("raw_diff");
            let flt = dn.filtered_diff.as_ref().expect("filtered_diff");
            for i in 0..n_px {
                let rv = raw[i][3];
                if rv >= 0.0 {
                    ref_sum[i] += f64::from(rv);
                    ref_cnt[i] += 1;
                }
                if frame >= 56 {
                    let rv_c = rv.max(0.0);
                    let fv_c = flt[i][3].max(0.0);
                    raw_w_sum[i] += f64::from(rv_c);
                    raw_w_sum2[i] += f64::from(rv_c) * f64::from(rv_c);
                    flt_w_sum[i] += f64::from(fv_c);
                    flt_w_sum2[i] += f64::from(fv_c) * f64::from(fv_c);
                }
                if frame == 71 {
                    last_raw_vis[i] = rv;
                    last_flt_vis[i] = flt[i][3];
                }
            }
        }
    }
    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    let ref_mean: Vec<f32> =
        (0..n_px).map(|i| if ref_cnt[i] > 0 { (ref_sum[i] / f64::from(ref_cnt[i])) as f32 } else { -1.0 }).collect();

    let mut raw_cvs = Vec::new();
    let mut flt_cvs = Vec::new();
    let nf = 16.0f64;
    for i in 0..n_px {
        if !is_lit(&gb.samples[i]) || ref_mean[i] < 0.1 || ref_mean[i] > 0.9 {
            continue;
        }
        let rm = raw_w_sum[i] / nf;
        let fm = flt_w_sum[i] / nf;
        if rm <= 1.0e-4 {
            continue;
        }
        let r_sd = (raw_w_sum2[i] / nf - rm * rm).max(0.0).sqrt();
        let f_sd = (flt_w_sum2[i] / nf - fm * fm).max(0.0).sqrt();
        raw_cvs.push((r_sd / rm) as f32);
        flt_cvs.push((f_sd / fm.max(1.0e-4)) as f32);
    }

    if raw_cvs.is_empty() {
        eprintln!("r10a penumbra: no penumbra pixels (hard shadow branch)");
        for i in 0..n_px {
            if is_lit(&gb.samples[i]) && last_raw_vis[i] >= 0.0 {
                assert!(
                    (last_flt_vis[i] - last_raw_vis[i]).abs() <= 1.0e-3,
                    "hard shadow blurred at px {i}: raw={} flt={}",
                    last_raw_vis[i],
                    last_flt_vis[i]
                );
            }
        }
        return;
    }

    let med_raw = median(raw_cvs.clone());
    let med_flt = median(flt_cvs.clone());
    eprintln!(
        "r10a penumbra: penumbra_px={} med_raw_cv={med_raw:.4} med_flt_cv={med_flt:.4} ratio={:.4}",
        raw_cvs.len(),
        med_flt / med_raw.max(1.0e-6)
    );
    assert!(med_flt <= 0.3 * med_raw, "filtered penumbra CoV {med_flt:.4} > 0.3 * raw CoV {med_raw:.4}");

    // Along every floor row that crosses the shadow edge (<=0.1 to >=0.9 or vice versa), check
    // 10%-90% transition width and mean absolute difference within 6 px of the edge.
    let mut edge_rows = 0usize;
    let mut mad_sum = 0.0f64;
    let mut mad_cnt = 0usize;
    for y in 0..H {
        let mut cross_x = None;
        for x in 6..(W - 6) {
            let i0 = (y * W + x) as usize;
            let i1 = (y * W + x + 1) as usize;
            if gb.samples[i0].surf != GBufferSample::SURF_FLOOR || gb.samples[i1].surf != GBufferSample::SURF_FLOOR {
                continue;
            }
            let a = ref_mean[i0];
            let b = ref_mean[i1];
            if a >= 0.0 && b >= 0.0 && ((a < 0.5 && b >= 0.5) || (a >= 0.5 && b < 0.5)) {
                cross_x = Some(x);
                break;
            }
        }
        let Some(cx) = cross_x else { continue };
        let x_lo = cx.saturating_sub(6);
        let x_hi = (cx + 6).min(W - 1);
        let mut ref_band = 0u32;
        let mut flt_band = 0u32;
        let mut all_floor = true;
        for x in x_lo..=x_hi {
            let idx = (y * W + x) as usize;
            if gb.samples[idx].surf != GBufferSample::SURF_FLOOR || ref_mean[idx] < 0.0 {
                all_floor = false;
                break;
            }
            if ref_mean[idx] > 0.1 && ref_mean[idx] < 0.9 {
                ref_band += 1;
            }
            if last_flt_vis[idx] > 0.1 && last_flt_vis[idx] < 0.9 {
                flt_band += 1;
            }
            mad_sum += f64::from((last_flt_vis[idx] - ref_mean[idx]).abs());
            mad_cnt += 1;
        }
        if all_floor {
            edge_rows += 1;
            assert!(flt_band <= ref_band + 2, "row {y}: filtered 10%-90% width ({flt_band}) > ref ({ref_band}) + 2");
        }
    }
    assert!(edge_rows > 0 && mad_cnt > 0, "expected floor shadow edge rows");
    let mad = mad_sum / mad_cnt as f64;
    eprintln!("r10a penumbra edge: rows={edge_rows} mad_within_6px={mad:.4}");
    assert!(mad <= 0.1, "mean abs diff within 6 px of shadow edge ({mad:.4}) > 0.1");
}

#[test]
fn creases_and_portal_silhouettes_are_edges() {
    let Some(ctx) = physical_context_or_skip("r10a creases_and_portal_silhouettes_are_edges") else {
        return;
    };
    let world = LevelBlueprint::from_toml_str(TWO_DOORWAYS_SKY_TOML)
        .and_then(|b| b.compile())
        .expect("two_doorways_sky compiles");
    let sky = world.meta.sky;
    assert!(sky.enabled, "open_sky rooms must enable world.meta.sky");

    let mut r = make_renderer(&ctx, &world, RayQuality::High);
    r.set_probe_updates(false);
    let views = [
        (
            "rotated",
            Camera { cell: 5, pos: [0.4, 0.5, EYE], yaw: 0.0, fov_y: 64.0_f32.to_radians(), ..Camera::default() },
        ),
        (
            "mirrored",
            Camera { cell: 7, pos: [0.5, 0.4, EYE], yaw: FRAC_PI_2, fov_y: 64.0_f32.to_radians(), ..Camera::default() },
        ),
    ];

    for (label, cam) in views {
        let ev = calibrate(&ctx, &mut r, &world, cam, sky);
        for f in 0..24u32 {
            render_one(&ctx, &mut r, &world, cam, sky, ev, f == 0);
        }
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
        let hd = dn.history_diff.as_ref().expect("history_diff");
        let fd = dn.filtered_diff.as_ref().expect("filtered_diff");

        // Mark pixels within 3 px of a depth jump > 1 cell or a normal change > 45 deg.
        let cos_45 = 45.0_f32.to_radians().cos();
        let mut is_edge = vec![false; (W * H) as usize];
        for y in 0..H {
            for x in 0..W {
                let s0 = gb.at(x, y);
                if !is_lit(s0) {
                    continue;
                }
                let mut hit_edge = false;
                for (dx, dy) in [(1i32, 0i32), (0, 1)] {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx >= W as i32 || ny >= H as i32 {
                        continue;
                    }
                    let s1 = gb.at(nx as u32, ny as u32);
                    if !is_lit(s1) {
                        continue;
                    }
                    let depth_jump = (s0.t - s1.t).abs() > 1.0;
                    // Compare normals only when in the same chart (same cell/portal steps) or use depth jump.
                    let same_chart = s0.portal_steps == s1.portal_steps && s0.mirrored == s1.mirrored;
                    let dot_n = s0.normal[0] * s1.normal[0] + s0.normal[1] * s1.normal[1] + s0.normal[2] * s1.normal[2];
                    let crease = same_chart && dot_n < cos_45;
                    if depth_jump || crease {
                        hit_edge = true;
                    }
                }
                if hit_edge {
                    for oy in -3i32..=3 {
                        for ox in -3i32..=3 {
                            let ex = x as i32 + ox;
                            let ey = y as i32 + oy;
                            if ex >= 0 && ey >= 0 && ex < W as i32 && ey < H as i32 {
                                is_edge[(ey as u32 * W + ex as u32) as usize] = true;
                            }
                        }
                    }
                }
            }
        }

        let mut lit = 0usize;
        let mut lit_bright = 0usize;
        let mut within_1 = 0usize;
        let mut edge_cnt = 0usize;
        let mut edge_within_3 = 0usize;
        for i in 0..(W * H) as usize {
            if !is_lit(&gb.samples[i]) {
                continue;
            }
            lit += 1;
            let hl = luma(hd[i]);
            if hl > 1.0e-4 {
                lit_bright += 1;
            }
            let diff_rel =
                (0..3).map(|c| (fd[i][c] - hd[i][c]).abs() / hd[i][c].abs().max(1.0e-4)).fold(0.0f32, f32::max);
            if diff_rel <= 0.01 {
                within_1 += 1;
            }
            if is_edge[i] {
                edge_cnt += 1;
                if diff_rel <= 0.03 {
                    edge_within_3 += 1;
                }
            }
        }
        assert!(lit_bright * 2 > lit, "{label}: diffuse fill too dark ({lit_bright}/{lit} > 1e-4)");
        assert!(edge_cnt > 100, "{label}: expected >100 edge/crease pixels, got {edge_cnt}");
        let frac_1 = within_1 as f64 / lit as f64;
        let frac_edge = edge_within_3 as f64 / edge_cnt as f64;
        eprintln!(
            "r10a edges ({label}): lit={lit} within_1%={:.2}% edge_px={edge_cnt} edge_within_3%={:.2}%",
            frac_1 * 100.0,
            frac_edge * 100.0
        );
        assert!(frac_1 >= 0.98, "{label}: only {:.2}% within 1% of history_diff (< 98%)", frac_1 * 100.0);
        assert!(frac_edge >= 0.98, "{label}: only {:.2}% of edge/crease pixels within 3%", frac_edge * 100.0);
    }
}

#[test]
fn filter_and_feedback_reduce_noise() {
    let Some(ctx) = physical_context_or_skip("r10a filter_and_feedback_reduce_noise") else {
        return;
    };
    let (world, camera, sky) = courtyard_shadow_world([0.4, 0.3, 0.85]);

    let run = |iters: u32| -> (f32, f32) {
        let mut r = make_renderer(&ctx, &world, RayQuality::Ultra);
        r.set_denoise_tuning(DenoiseTuning { filter_iterations: iters, ..DenoiseTuning::default() });
        let ev = calibrate(&ctx, &mut r, &world, camera, sky);

        let n_px = (W * H) as usize;
        let mut flt_sum = vec![0.0f64; n_px];
        let mut flt_sum2 = vec![0.0f64; n_px];
        let mut hist_sum = vec![0.0f64; n_px];
        let mut hist_sum2 = vec![0.0f64; n_px];

        for frame in 0..56u32 {
            render_one(&ctx, &mut r, &world, camera, sky, ev, frame == 0);
            if frame >= 40 {
                let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
                let flt = dn.filtered_diff.as_ref().expect("filtered_diff");
                let hist = dn.history_diff.as_ref().expect("history_diff");
                for i in 0..n_px {
                    let fl = f64::from(luma(flt[i]));
                    let hl = f64::from(luma(hist[i]));
                    flt_sum[i] += fl;
                    flt_sum2[i] += fl * fl;
                    hist_sum[i] += hl;
                    hist_sum2[i] += hl * hl;
                }
            }
        }
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let nf = 16.0f64;
        let mut flt_cvs = Vec::new();
        let mut hist_cvs = Vec::new();
        for i in 0..n_px {
            if !is_lit(&gb.samples[i]) {
                continue;
            }
            let fm = flt_sum[i] / nf;
            let hm = hist_sum[i] / nf;
            if fm <= 1.0e-4 || hm <= 1.0e-4 {
                continue;
            }
            let f_sd = (flt_sum2[i] / nf - fm * fm).max(0.0).sqrt();
            let h_sd = (hist_sum2[i] / nf - hm * hm).max(0.0).sqrt();
            flt_cvs.push((f_sd / fm) as f32);
            hist_cvs.push((h_sd / hm) as f32);
        }
        (median(flt_cvs), median(hist_cvs))
    };

    let (flt_3, hist_3) = run(3);
    let (flt_0, hist_0) = run(0);
    eprintln!(
        "r10a filter+feedback: flt_cv 3-iter={flt_3:.4} vs 0-iter={flt_0:.4} (ratio={:.4}); hist_cv 3-iter={hist_3:.4} vs 0-iter={hist_0:.4}",
        flt_3 / flt_0.max(1.0e-6)
    );
    assert!(flt_3 <= 0.6 * flt_0, "3-iter filtered CoV ({flt_3:.4}) > 0.6 * 0-iter ({flt_0:.4})");
    assert!(hist_0 >= hist_3, "0-iter history CoV ({hist_0:.4}) < 3-iter feedback history CoV ({hist_3:.4})");
}

#[test]
fn view_model_pixels_are_not_mixed_with_the_world() {
    let Some(ctx) = physical_context_or_skip("r10a view_model_pixels_are_not_mixed_with_the_world") else {
        return;
    };
    let f = fixture(FixtureId::Meshes);
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r, &f);
    r.set_denoise_capture(true);

    let ev = denoise_common::calibrated_ev100(|ev| {
        let mut s = f.scene(true);
        s.post = manual_exposure(ev);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
        read_resolved_linear(&ctx, &r)
    });

    for frame in 0..16u32 {
        let mut s = f.scene(frame == 0);
        s.post = manual_exposure(ev);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &s);
    }

    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    let hd = dn.history_diff.as_ref().expect("history_diff");
    let fd = dn.filtered_diff.as_ref().expect("filtered_diff");

    let is_vm = |x: u32, y: u32| gb.at(x, y).motion[0] == -16.0;
    let mut border_vm = 0usize;
    let mut ok_vm = 0usize;
    for y in 0..H {
        for x in 0..W {
            if !is_vm(x, y) {
                continue;
            }
            let mut near_world = false;
            for oy in -2i32..=2 {
                for ox in -2i32..=2 {
                    let nx = x as i32 + ox;
                    let ny = y as i32 + oy;
                    if nx >= 0 && ny >= 0 && nx < W as i32 && ny < H as i32 && !is_vm(nx as u32, ny as u32) {
                        near_world = true;
                    }
                }
            }
            if !near_world {
                continue;
            }
            border_vm += 1;
            let i = (y * W + x) as usize;
            let diff_rel =
                (0..3).map(|c| (fd[i][c] - hd[i][c]).abs() / hd[i][c].abs().max(1.0e-4)).fold(0.0f32, f32::max);
            if diff_rel <= 0.03 {
                ok_vm += 1;
            }
        }
    }
    eprintln!("r10a view_model outline: border_vm={border_vm} within_3%={ok_vm}");
    assert!(border_vm >= 20, "expected >=20 view-model outline pixels in meshes fixture, got {border_vm}");
    assert_eq!(ok_vm, border_vm, "some view-model outline pixels mixed with world ({ok_vm}/{border_vm})");
}
