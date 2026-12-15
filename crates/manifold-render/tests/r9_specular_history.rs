//! GPU tests for R9: roughness-limited specular history, virtual-point mirror reprojection,
//! and keeping lighting histories across dynamic render-size steps.

mod denoise_common;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, SkySettings, World};
use manifold_render::device::GpuContext;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    Denoise, DenoiseTuning, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel,
    UpscaleMode,
};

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

fn q8(r: f32) -> f32 {
    (r * 255.0).round() / 255.0
}

fn dn_spec_max_len(rough: f32, t: DenoiseTuning) -> f32 {
    let f = ((rough - 0.1) / 0.7).clamp(0.0, 1.0);
    t.spec_len_smooth + (t.spec_len_rough - t.spec_len_smooth) * f
}

fn mirror_yard_world() -> (World, Camera, SkySettings, u32) {
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 3.0, mat::MIRROR, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let neon_cell = yard.at(3, 1);
    b.cell_mut(neon_cell).wall_mat = mat::NEON_TRIM;
    let world = b.finish(LevelMeta {
        name: "mirror_yard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    // Looking east and slightly down so both the mirror floor reflecting the NEON_TRIM east wall
    // and the surrounding plaster east/north/south walls fill the frame.
    let camera = Camera {
        cell: yard.at(1, 1),
        pos: [0.2, 0.5, EYE],
        yaw: 0.0,
        pitch: -0.32,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, camera, sky, neon_cell)
}

fn courtyard_world() -> (World, Camera, SkySettings) {
    let sky = SkySettings { enabled: true, sun_dir: norm3([0.4, 0.3, 0.85]), ..SkySettings::default() };
    let mut b = WorldBuilder::new();
    let yard = b.euclidean_room(4, 4, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let annex = b.euclidean_room(2, 2, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    b.link(yard.at(3, 1), 0, annex.at(0, 0), 2, EdgeKind::Open);
    b.link(yard.at(3, 2), 0, annex.at(0, 1), 2, EdgeKind::Open);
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
        yaw: -2.35,
        pitch: -0.18,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, camera, sky)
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

fn make_renderer(ctx: &GpuContext, world: &World, cfg: RenderConfig) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    let cells = pack_cells(world, &LightBake::flat(world.len(), 0.35));
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.set_denoise_capture(true);
    r
}

fn denoise_memory_entries(r: &Renderer) -> Vec<(String, u64)> {
    r.memory_report()
        .entries
        .into_iter()
        .filter(|e| e.label.starts_with("manifold-denoise-"))
        .map(|e| (e.label, e.bytes))
        .collect()
}

#[test]
fn specular_history_length_follows_roughness() {
    let Some(ctx) = physical_context_or_skip("r9 specular_history_length_follows_roughness") else {
        return;
    };
    let (world, camera, sky, neon_cell) = mirror_yard_world();
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (192, 108),
        ..RenderConfig::default()
    };
    let mut r = make_renderer(&ctx, &world, cfg);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    for f in 0..40u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, f == 0);
    }

    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    let hs = dn.history_spec.as_ref().expect("history_spec");
    let t = DenoiseTuning::default();

    let mirror_cap = dn_spec_max_len(q8(0.01), t);
    let frame_cap = dn_spec_max_len(q8(0.45), t);
    let plaster_cap = dn_spec_max_len(q8(0.68), t);

    let mut floor_n = 0usize;
    let mut floor_mirror = 0usize;
    let mut wall_lens = Vec::new();
    for (i, s) in gb.samples.iter().enumerate() {
        let len = hs[i][3];
        if s.surf == GBufferSample::SURF_FLOOR {
            floor_n += 1;
            if len <= mirror_cap + 1.0e-3 {
                floor_mirror += 1;
            }
            assert!(
                len <= frame_cap + 0.02,
                "floor px {i} specular len {len:.4} exceeds mirror-frame cap {:.4}",
                frame_cap + 0.02
            );
        } else if s.surf == GBufferSample::SURF_WALL && !(s.cell == neon_cell && s.index == 0) {
            assert!(
                len <= plaster_cap + 0.02,
                "plaster wall px {i} specular len {len:.4} exceeds plaster cap {:.4}",
                plaster_cap + 0.02
            );
            wall_lens.push(len);
        }
    }
    assert!(floor_n > 500, "expected >500 floor pixels, got {floor_n}");
    assert!(wall_lens.len() > 500, "expected >500 plaster wall pixels, got {}", wall_lens.len());

    let mirror_frac = floor_mirror as f64 / floor_n as f64;
    wall_lens.sort_by(f32::total_cmp);
    let wall_med = wall_lens[wall_lens.len() / 2];
    eprintln!(
        "r9 rough lengths: floor_mirror={floor_mirror}/{floor_n} ({:.2}%), wall_med={wall_med:.3} (cap={plaster_cap:.3})",
        mirror_frac * 100.0
    );
    assert!(mirror_frac >= 0.85, "mirror floor fraction {:.2}% < 85%", mirror_frac * 100.0);
    assert!(wall_med >= plaster_cap - 1.0, "plaster wall median spec len {wall_med:.3} < {:.3}", plaster_cap - 1.0);
}

#[test]
fn mirror_reflection_follows_the_virtual_point() {
    let Some(ctx) = physical_context_or_skip("r9 mirror_reflection_follows_the_virtual_point") else {
        return;
    };
    let (world, camera, sky, _) = mirror_yard_world();
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (192, 108),
        ..RenderConfig::default()
    };

    let run = |tuning: DenoiseTuning| -> (f64, usize) {
        let mut r = make_renderer(&ctx, &world, cfg);
        r.set_denoise_tuning(tuning);
        let ev = calibrate(&ctx, &mut r, &world, camera, sky);

        for f in 0..20u32 {
            render_one(&ctx, &mut r, &world, camera, sky, ev, f == 0);
        }
        let (_, right, _) = camera.basis();
        let mut c = camera;
        for _ in 0..8u32 {
            c.pos = [c.pos[0] + right[0] * 0.04, c.pos[1] + right[1] * 0.04, c.pos[2]];
            render_one(&ctx, &mut r, &world, c, sky, ev, false);
        }

        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
        let raw = dn.raw_spec.as_ref().expect("raw_spec");
        let hs = dn.history_spec.as_ref().expect("history_spec");

        let mut max_floor_lum = 0.0f32;
        for (i, s) in gb.samples.iter().enumerate() {
            if s.surf == GBufferSample::SURF_FLOOR && hs[i][3] <= 4.5 {
                max_floor_lum = max_floor_lum.max(luma(raw[i]));
            }
        }
        assert!(max_floor_lum > 1.0e-4, "mirror floor reflection too dark: max_lum={max_floor_lum}");
        let thresh = 0.1 * max_floor_lum;

        let mut err_sum = 0.0f64;
        let mut count = 0usize;
        for (i, s) in gb.samples.iter().enumerate() {
            if s.surf != GBufferSample::SURF_FLOOR || hs[i][3] > 4.5 {
                continue;
            }
            let rl = luma(raw[i]);
            if rl <= thresh {
                continue;
            }
            let diff_norm =
                ((hs[i][0] - raw[i][0]).abs() + (hs[i][1] - raw[i][1]).abs() + (hs[i][2] - raw[i][2]).abs())
                    / (raw[i][0].abs() + raw[i][1].abs() + raw[i][2].abs()).max(1.0e-5);
            err_sum += f64::from(diff_norm);
            count += 1;
        }
        assert!(count > 50, "expected >50 bright reflected mirror pixels, got {count}");
        (err_sum / count as f64, count)
    };

    let (err_virtual, n_v) = run(DenoiseTuning::default());
    let (err_surface, n_s) = run(DenoiseTuning { virtual_max_rough: 0.0, ..DenoiseTuning::default() });
    eprintln!(
        "r9 virtual reproj: virtual_err={err_virtual:.4} (n={n_v}), surface_err={err_surface:.4} (n={n_s}), ratio={:.2}x",
        err_surface / err_virtual.max(1.0e-6)
    );
    assert!(err_virtual <= 0.15, "virtual reprojection mean rel error {err_virtual:.4} > 0.15");
    assert!(
        err_surface >= 2.0 * err_virtual,
        "surface-only error {err_surface:.4} is not >= 2x virtual error {err_virtual:.4}"
    );
}

#[test]
fn size_step_keeps_lighting_history() {
    let Some(ctx) = physical_context_or_skip("r9 size_step_keeps_lighting_history") else {
        return;
    };
    let (world, camera, sky) = courtyard_world();
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::Ultra,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        max_render_height: 0,
        ..RenderConfig::default()
    };
    let mut r = make_renderer(&ctx, &world, cfg);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    for f in 0..40u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, f == 0);
    }
    let mem_before = denoise_memory_entries(&r);
    assert!(!mem_before.is_empty());

    // Step render height down to 120 (traced 213x120): keep history, no reallocation.
    r.config.max_render_height = 120;
    render_one(&ctx, &mut r, &world, camera, sky, ev, false);
    assert_eq!(r.render_size(), (213, 120));
    let mem_step = denoise_memory_entries(&r);
    assert_eq!(mem_before, mem_step, "step down must not reallocate denoise targets");

    let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let dn = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise state");
    assert_eq!((dn.width, dn.height), (213, 120));
    let hd = dn.history_diff.as_ref().expect("history_diff");
    let hs = dn.history_spec.as_ref().expect("history_spec");
    let mut lit = 0usize;
    let mut kept_d = 0usize;
    let mut kept_s = 0usize;
    for (i, s) in gb.samples.iter().enumerate() {
        if !is_lit(s) {
            continue;
        }
        lit += 1;
        if hd[i][3] >= 20.0 {
            kept_d += 1;
        }
        if hs[i][3] >= 1.0 {
            kept_s += 1;
        }
    }
    let frac_d = kept_d as f64 / lit as f64;
    let frac_s = kept_s as f64 / lit as f64;
    eprintln!("r9 step down 213x120: diff>=20 {:.2}%, spec>=1 {:.2}%", frac_d * 100.0, frac_s * 100.0);
    assert!(frac_d >= 0.95, "step down kept diff>=20 on only {:.2}% (< 95%)", frac_d * 100.0);
    assert!(frac_s >= 0.95, "step down kept spec>=1 on only {:.2}% (< 95%)", frac_s * 100.0);

    // Resolved colour finite everywhere and rightmost column agrees with its neighbour within 20%.
    let res = r.read_resolved(&ctx.device, &ctx.queue).expect("resolved");
    assert_eq!((res.width, res.height), (213, 120));
    assert!(res.color.iter().all(|c| c.iter().all(|v| v.is_finite())), "non-finite resolved colour after size step");
    let col_mean = |x: u32| -> f64 {
        (0..res.height)
            .map(|y| {
                let c = res.color[(y * res.width + x) as usize];
                0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
            })
            .sum::<f64>()
            / f64::from(res.height)
    };
    let c_last = col_mean(res.width - 1);
    let c_prev = col_mean(res.width - 2);
    let col_rel = (c_last - c_prev).abs() / c_prev.max(1.0e-6);
    eprintln!("r9 rightmost col: last={c_last:.4} prev={c_prev:.4} rel={col_rel:.4}");
    assert!(col_rel <= 0.20, "rightmost column luminance differs by {:.1}% (> 20%)", col_rel * 100.0);

    // Step back up to 256x144 (still inside allocation): history kept.
    r.config.max_render_height = 0;
    render_one(&ctx, &mut r, &world, camera, sky, ev, false);
    assert_eq!(r.render_size(), (256, 144));
    let gb_up = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer up");
    let dn_up = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise up");
    let hd_up = dn_up.history_diff.as_ref().expect("history_diff up");
    let (mut lit_up, mut kept_up) = (0usize, 0usize);
    for (i, s) in gb_up.samples.iter().enumerate() {
        if is_lit(s) {
            lit_up += 1;
            if hd_up[i][3] >= 20.0 {
                kept_up += 1;
            }
        }
    }
    let frac_up = kept_up as f64 / lit_up as f64;
    eprintln!("r9 step up 256x144: diff>=20 {:.2}%", frac_up * 100.0);
    assert!(frac_up >= 0.95, "step back up kept diff>=20 on only {:.2}% (< 95%)", frac_up * 100.0);

    // Output size change to (320, 180): reallocates and drops history.
    r.config.output_size = (320, 180);
    render_one(&ctx, &mut r, &world, camera, sky, ev, false);
    let dn_out = r.read_denoise_state(&ctx.device, &ctx.queue).expect("denoise output change");
    let hd_out = dn_out.history_diff.as_ref().expect("history_diff out");
    assert!(hd_out.iter().all(|p| p[3] <= 1.0), "output size change must restart history (len <= 1)");
    let mem_after = denoise_memory_entries(&r);
    let sum_before: u64 = mem_before.iter().map(|(_, b)| *b).sum();
    let sum_after: u64 = mem_after.iter().map(|(_, b)| *b).sum();
    assert!(sum_after > sum_before, "expected denoise memory to grow on output resize ({sum_before} -> {sum_after})");
}

#[test]
fn size_step_in_another_cell_drops_history() {
    let Some(ctx) = physical_context_or_skip("r9 size_step_in_another_cell_drops_history") else {
        return;
    };
    let (world, mut camera, sky) = courtyard_world();
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        denoise: Denoise::Filtered,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        max_render_height: 0,
        ..RenderConfig::default()
    };
    let mut r = make_renderer(&ctx, &world, cfg);
    let ev = calibrate(&ctx, &mut r, &world, camera, sky);

    for f in 0..10u32 {
        render_one(&ctx, &mut r, &world, camera, sky, ev, f == 0);
    }

    // Step size AND cross into neighbouring cell on the same frame: history must drop.
    r.config.max_render_height = 120;
    let neighbour = world.cell(camera.cell).edges[2].to; // west neighbour inside courtyard
    camera.cell = neighbour;
    camera.pos[0] = 0.95;
    render_one(&ctx, &mut r, &world, camera, sky, ev, false);

    let dn1 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("dn1");
    let hd1 = dn1.history_diff.as_ref().expect("hd1");
    assert!(hd1.iter().all(|p| p[3] <= 1.0), "size step across cell boundary must drop history");

    // Next frame at the same size & cell recovers history.
    render_one(&ctx, &mut r, &world, camera, sky, ev, false);
    let gb2 = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gb2");
    let dn2 = r.read_denoise_state(&ctx.device, &ctx.queue).expect("dn2");
    let hd2 = dn2.history_diff.as_ref().expect("hd2");
    let (mut lit, mut hist) = (0usize, 0usize);
    for (i, s) in gb2.samples.iter().enumerate() {
        if is_lit(s) {
            lit += 1;
            if hd2[i][3] >= 1.5 {
                hist += 1;
            }
        }
    }
    assert!(hist as f64 / lit as f64 >= 0.90, "history did not recover after cell-crossing size step");
}
