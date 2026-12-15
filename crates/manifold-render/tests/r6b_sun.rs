//! GPU and CPU tests for R6b: physical sun disc penumbra, 96-cell reach and open-sky run-out with
//! per-pixel caps, sun turning through rotated and mirrored portals, visible sun disc radiance,
//! and `dir_root_to_chart` inverse identity.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshNode, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::pack_cells;
use manifold_core::topo::xf_of;
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::device::GpuContext;
use manifold_render::shading::{dir_hit_to_root, dir_in_hit_chart};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
    ev100_to_exposure,
};
use std::f32::consts::{FRAC_PI_2, PI};

const FLOOR_MAT: u8 = 200;

fn srgb_oetf(lin: f32) -> f32 {
    let x = lin.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn srgb_eotf_ch(c: f32) -> f32 {
    let x = c.max(0.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

fn phys_luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn flat_override(albedo_byte: u8, rough_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough_byte, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn upload_flat_floor_override(ctx: &GpuContext, r: &mut Renderer) {
    let b = (srgb_oetf(0.5) * 255.0).round() as u8;
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FLOOR_MAT, flat_override(b, 255)).expect("override");
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

/// CPU twin of `light_phys_brdf.wgsl` specular + Lambert for test 2's expected lit radiance.
fn expected_sun_floor_lum(elev_rad: f32, view_dir: [f32; 3], sun_dir: [f32; 3], lux: f32, albedo_lin: f32) -> f32 {
    let f0 = 0.04f32;
    let f_avg = f0 + (1.0 - f0) / 21.0;
    let kd = 1.0 - f_avg;
    let ndl = elev_rad.sin().max(0.0);
    let diff = albedo_lin * kd * ndl / PI;

    let ndv = view_dir[2].max(0.0);
    let h = [view_dir[0] + sun_dir[0], view_dir[1] + sun_dir[1], view_dir[2] + sun_dir[2]];
    let hl = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt().max(1.0e-8);
    let ndh = (h[2] / hl).clamp(0.0, 1.0);
    let vdh = ((view_dir[0] * h[0] + view_dir[1] * h[1] + view_dir[2] * h[2]) / hl).clamp(0.0, 1.0);
    let d = 1.0 / (PI * ((1.0 - ndh * ndh) + ndh * ndh).powi(2));
    let vis = 0.5 / (ndl + ndv).max(1.0e-7);
    let om = 1.0 - vdh;
    let f = f0 + (1.0 - f0) * om.powi(5);
    let u = 1.0 / (1.0 + ndv);
    let u2 = u * u;
    let inv_e_m1 = -2.334_653 - 0.381_639_3 - 0.108_439_5 + 0.189_038_3 * ndv + 2.944_453 * ndv
        - 0.730_963_9 * ndv * ndv
        - 0.037_294_14 * u
        + 1.534_879 * u2
        - 1.882_206 * u * u2
        + 1.311_699 * u
        + 1.888_81 * u2
        + 2.643_497 * u * ndv;
    let e_ss = (1.0 / (1.0 + inv_e_m1.max(0.0))).max(1.0e-3);
    let comp = 1.0 + f0 * (1.0 / e_ss - 1.0);
    let spec = f * comp * d * vis * ndl;
    lux * (diff + spec)
}

#[test]
fn penumbra_width_grows_with_distance() {
    let Some(ctx) = physical_context_or_skip("penumbra_width_grows_with_distance") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(12, 8, 0.0, 8.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
    b.open_boundary(&p);
    // Two-cell wall along y = 7 (cells (4,6)-(4,7) and (5,6)-(5,7)); vertical end at x = 6 casts
    // a straight shadow edge along x = 6 into y < 7.
    b.set_kind(p.at(4, 6), 1, EdgeKind::Wall);
    b.set_kind(p.at(5, 6), 1, EdgeKind::Wall);

    let elev = 30.0f32.to_radians();
    let radius = 0.05f32;
    let sky = SkySettings {
        enabled: true,
        sun_dir: [0.0, elev.cos(), elev.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        sun_angular_radius: radius,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r6b_penumbra".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    let (w, h) = (512u32, 288u32);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    upload_flat_floor_override(&ctx, &mut r);

    // Camera straight down from z = 6 over (6.01, 3.5): yaw=0 -> right=-y, up=+x.
    let cam = Camera {
        cell: p.at(6, 3),
        pos: [0.01, 0.5, 6.0],
        yaw: 0.0,
        pitch: -FRAC_PI_2,
        fov_y: 50.0f32.to_radians(),
        ..Camera::default()
    };
    let ev100 = 14.0;
    let post = manual_exposure(ev100);
    let (rw, rh) = r.render_size();
    assert_eq!((rw, rh), (w, h));

    let frames = 64usize;
    let mut lum_sum = vec![0.0f64; (rw * rh) as usize];
    for frame in 0..frames {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            sky,
            fog_density: 0.0,
            post,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let res = read_resolved_linear(&ctx, &r);
        for (acc, px) in lum_sum.iter_mut().zip(&res) {
            *acc += f64::from(phys_luminance([px[0], px[1], px[2]]));
        }
    }
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    // Measure 10-90% penumbra width across x = 6 at horizontal distances d = 2, 4, 6 behind y = 7.
    let distances = [2.0f32, 4.0, 6.0];
    let mut widths = [0.0f64; 3];
    for (di, &dist) in distances.iter().enumerate() {
        let target_y = 7.0 - dist;
        let x_min = 4.8f32;
        let x_max = 7.2f32;
        let bins = 120usize; // 0.02 cells per bin
        let mut bin_sum = vec![0.0f64; bins];
        let mut bin_cnt = vec![0usize; bins];
        let mut lit_sum = 0.0f64;
        let mut lit_cnt = 0usize;
        let mut dark_sum = 0.0f64;
        let mut dark_cnt = 0usize;

        for (i, gs) in g.samples.iter().enumerate() {
            if gs.surf != GBufferSample::SURF_FLOOR {
                continue;
            }
            let cx = (gs.cell - p.base) % p.w;
            let cy = (gs.cell - p.base) / p.w;
            let wx = cx as f32 + gs.pos[0];
            let wy = cy as f32 + gs.pos[1];
            if (wy - target_y).abs() > 0.12 {
                continue;
            }
            let lum = lum_sum[i] / frames as f64;
            if (6.6..=7.2).contains(&wx) {
                lit_sum += lum;
                lit_cnt += 1;
            } else if (4.8..=5.4).contains(&wx) {
                dark_sum += lum;
                dark_cnt += 1;
            }
            if wx >= x_min && wx < x_max {
                let bi = (((wx - x_min) / (x_max - x_min)) * bins as f32) as usize;
                if bi < bins {
                    bin_sum[bi] += lum;
                    bin_cnt[bi] += 1;
                }
            }
        }
        assert!(lit_cnt > 20 && dark_cnt > 20, "d={dist}: insufficient lit ({lit_cnt}) or dark ({dark_cnt}) samples");
        let lit = lit_sum / lit_cnt as f64;
        let dark = dark_sum / dark_cnt as f64;
        assert!(lit > dark * 10.0 + 1.0e-5, "d={dist}: poor contrast lit={lit:.5}, dark={dark:.5}");

        let bin_w = f64::from(x_max - x_min) / bins as f64;
        let mut xs = Vec::with_capacity(bins);
        let mut vs = Vec::with_capacity(bins);
        for bi in 0..bins {
            if bin_cnt[bi] > 0 {
                xs.push(f64::from(x_min) + (bi as f64 + 0.5) * bin_w);
                vs.push((bin_sum[bi] / bin_cnt[bi] as f64 - dark) / (lit - dark));
            }
        }
        let find_crossing = |thresh: f64| -> f64 {
            for k in 1..vs.len() {
                if vs[k - 1] < thresh && vs[k] >= thresh {
                    let frac = (thresh - vs[k - 1]) / (vs[k] - vs[k - 1]).max(1.0e-12);
                    return xs[k - 1] + frac * (xs[k] - xs[k - 1]);
                }
            }
            panic!("d={dist}: threshold {thresh} not crossed in penumbra profile");
        };
        let x10 = find_crossing(0.10);
        let x90 = find_crossing(0.90);
        let width = x90 - x10;
        let expected = 1.374 * f64::from(radius) * f64::from(dist) / f64::from(elev.cos());
        let rel = (width - expected).abs() / expected;
        eprintln!(
            "R6b test 1 (d={dist}): x10={x10:.4}, x90={x90:.4}, width={width:.4}, expected={expected:.4}, rel={rel:.4}"
        );
        assert!(
            rel <= 0.20,
            "d={dist}: 10-90% penumbra width {width:.4} differs from expected {expected:.4} by {:.1}% (> 20%)",
            rel * 100.0
        );
        widths[di] = width;
    }
    assert!(widths[0] < widths[1] && widths[1] < widths[2], "penumbra widths did not grow monotonically: {widths:?}");
}

#[test]
fn low_sun_under_high_lid_lights_the_ground_with_meshes() {
    let Some(ctx) = physical_context_or_skip("low_sun_under_high_lid_lights_the_ground_with_meshes") else {
        return;
    };
    let mut b = WorldBuilder::new();
    // 100 x 6 open-sky patch WITHOUT open_boundary, lid at z = 15.
    let p = b.euclidean_room(100, 6, 0.0, 15.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
    // Wall across x = 65 for y in 0..3 only (east edge of (64, y)).
    for y in 0..3 {
        b.set_kind(p.at(64, y), 0, EdgeKind::Wall);
    }

    let elev = 10.0f32.to_radians();
    let sun_dir = [elev.cos(), 0.0, elev.sin()];
    let sky = SkySettings {
        enabled: true,
        sun_dir,
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = b.finish(LevelMeta {
        name: "r6b_low_sun".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut baked = bake(&world, &BakeConfig::default());
    baked.ambient.fill([0.0; 4]);
    let gpu_cells = pack_cells(&world, &baked);

    // One box mesh instance at (3, 1), in view and NOT in the sun's path from x = 5 (+x).
    let mut reg = AssetRegistry::empty();
    let alb_byte = (srgb_oetf(0.5) * 255.0).round() as u8;
    reg.set_material_override(FLOOR_MAT, flat_override(alb_byte, 255)).expect("override");
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.22, -0.22, 0.0], [0.22, 0.22, 0.48], [0.76, 0.34, 0.24, 1.0], 0.8, 0.0);
    let asset = MeshAsset::finish_full(
        "r6b_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        0.48,
    );
    reg.add_mesh(asset, false).expect("add box");
    let placements = [MeshPlacement {
        mesh_id: "r6b_box",
        pose: Pose::new(p.at(3, 1), 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        ..Default::default()
    }];
    let mesh_gpu = reg.build_gpu_frame(&world, &placements);
    assert!(!mesh_gpu.instances.is_empty(), "box instance must be prepared");

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);

    // Camera straight down over (5.5, 3.0) from z = 4.0 so (5, 4), (5, 1), and (3, 1) are visible.
    let cam = Camera { cell: p.at(5, 3), pos: [0.5, 0.01, 4.0], yaw: 0.0, pitch: -FRAC_PI_2, ..Camera::default() };

    let ev100 = 14.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);
    let (rw, rh) = r.render_size();

    let frames = 8usize;
    let mut lum_sum = vec![0.0f64; (rw * rh) as usize];
    for frame in 0..frames {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&mesh_gpu),
            sky,
            fog_density: 0.0,
            post,
            reset_history: frame == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let res = read_resolved_linear(&ctx, &r);
        for (acc, px) in lum_sum.iter_mut().zip(&res) {
            *acc += f64::from(phys_luminance([px[0], px[1], px[2]]));
        }
    }
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

    // Measure lit floor at (5, 4) (y around 4.5) and shadowed floor at (5, 1) (y around 1.5).
    let mut lit_sum = 0.0f64;
    let mut lit_cnt = 0usize;
    let mut lit_pixels = Vec::new();
    let mut dark_sum = 0.0f64;
    let mut dark_cnt = 0usize;
    for (i, gs) in g.samples.iter().enumerate() {
        if gs.surf != GBufferSample::SURF_FLOOR {
            continue;
        }
        if gs.cell == p.at(5, 4) && (0.2..=0.8).contains(&gs.pos[0]) && (0.2..=0.8).contains(&gs.pos[1]) {
            lit_sum += lum_sum[i] / frames as f64;
            lit_cnt += 1;
            lit_pixels.push(i);
        } else if gs.cell == p.at(5, 1) && (0.2..=0.8).contains(&gs.pos[0]) && (0.2..=0.8).contains(&gs.pos[1]) {
            dark_sum += lum_sum[i] / frames as f64;
            dark_cnt += 1;
        }
    }
    assert!(lit_cnt >= 20 && dark_cnt >= 20, "insufficient samples: lit={lit_cnt}, dark={dark_cnt}");

    let lit_cd = (lit_sum / lit_cnt as f64) / f64::from(p_exp);
    let dark_cd = (dark_sum / dark_cnt as f64) / f64::from(p_exp);
    let a_lin = srgb_eotf_ch(f32::from(alb_byte) / 255.0);
    let vd = [0.0f32, -1.49, 4.0];
    let vl = (vd[1] * vd[1] + vd[2] * vd[2]).sqrt();
    let view_dir = [0.0, vd[1] / vl, vd[2] / vl];
    let expected_cd = f64::from(expected_sun_floor_lum(elev, view_dir, sun_dir, 100_000.0, a_lin));

    // Check walk cost on the same scene: jobs_cut_short[4] over the lit region < 0.01.
    let mut wc_cfg = cfg;
    wc_cfg.debug_view = DebugView::WalkCost;
    let mut r_wc = renderer_for(&ctx, wc_cfg);
    r_wc.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
    r_wc.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    let _ = render_frames(&ctx, &mut r_wc, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&mesh_gpu),
        sky,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    let wc = r_wc.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost pixels");
    let cut4 = lit_pixels.iter().filter(|&&i| wc.pixels[i].job_cut_short(4)).count();
    let cut4_ratio = cut4 as f64 / lit_pixels.len() as f64;
    let iters4_mean =
        lit_pixels.iter().map(|&i| f64::from(wc.pixels[i].job_iterations[4])).sum::<f64>() / lit_pixels.len() as f64;

    eprintln!(
        "R6b test 2 (low_sun): lit={lit_cd:.2} cd/m2 (exp={expected_cd:.2}), dark={dark_cd:.2} cd/m2 (ratio={:.4}), job4_iters={iters4_mean:.2}, cut4={cut4_ratio:.4}",
        dark_cd / lit_cd.max(1.0e-6)
    );
    assert!(lit_cd >= 0.90 * expected_cd, "lit floor {lit_cd:.2} < 0.9 * expected {expected_cd:.2}");
    assert!(dark_cd < 0.10 * lit_cd, "shadowed floor {dark_cd:.2} >= 0.1 * lit {lit_cd:.2}");
    assert!(cut4_ratio < 0.01, "job 4 cut ratio in lit region {cut4_ratio:.4} >= 0.01");
}

#[test]
fn sun_turns_through_rotated_and_mirrored_doorways() {
    let Some(ctx) = physical_context_or_skip("sun_turns_through_rotated_and_mirrored_doorways") else {
        return;
    };
    for flip in [false, true] {
        let mut b = WorldBuilder::new();
        let a = b.euclidean_room(3, 3, 0.0, 6.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
        let br = b.euclidean_room(3, 3, 0.0, 6.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
        b.open_boundary(&a);
        b.open_boundary(&br);
        // Link A(2, 1) east (0) to B(1, 0) south (3), optionally mirrored.
        b.link_ex(a.at(2, 1), 0, br.at(1, 0), 3, EdgeKind::Open, flip, 0.0);

        let xf = xf_of(0, b.edge(a.at(2, 1), 0));
        let fwd_b = xf.dir([1.0, 0.0]);
        let sun_xy_b = xf.dir([0.0, 1.0]);
        assert!((fwd_b[0]).abs() < 1.0e-5 && (fwd_b[1] - 1.0).abs() < 1.0e-5, "flip={flip}: root +x -> {fwd_b:?}");
        if !flip {
            assert!(
                (sun_xy_b[0] + 1.0).abs() < 1.0e-5 && sun_xy_b[1].abs() < 1.0e-5,
                "unmirrored root +y should map to B's -x, got {sun_xy_b:?}"
            );
        }
        let stub_edge = if sun_xy_b[0] > 0.5 {
            0u8
        } else if sun_xy_b[1] > 0.5 {
            1u8
        } else if sun_xy_b[0] < -0.5 {
            2u8
        } else {
            3u8
        };
        b.set_kind(br.at(1, 2), stub_edge, EdgeKind::Wall);

        let elev = 45.0f32.to_radians();
        let sky = SkySettings {
            enabled: true,
            sun_dir: [0.0, elev.cos(), elev.sin()],
            sun_color: [1.0, 1.0, 1.0],
            sun_illuminance_lux: 100_000.0,
            ..SkySettings::default()
        };
        let world = b.finish(LevelMeta {
            name: format!("r6b_portal_sun_flip_{flip}"),
            geometry_mode: GeometryMode::NonEuclidean,
            sky,
            fog_density: 0.0,
            ..LevelMeta::default()
        });
        let mut baked = bake(&world, &BakeConfig::default());
        baked.ambient.fill([0.0; 4]);
        let gpu_cells = pack_cells(&world, &baked);

        let (w, h) = (256u32, 144u32);
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (w, h),
            debug_view: DebugView::None,
            shading: ShadingModel::Physical,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        upload_flat_floor_override(&ctx, &mut r);

        let cam = Camera {
            cell: a.at(1, 1),
            pos: [0.5, 0.5, 1.2],
            yaw: 0.0,
            pitch: -25.0f32.to_radians(),
            ..Camera::default()
        };
        let post = manual_exposure(14.0);
        let (rw, rh) = r.render_size();
        let frames = 16usize;
        let mut lum_sum = vec![0.0f64; (rw * rh) as usize];
        for frame in 0..frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                sky,
                fog_density: 0.0,
                post,
                reset_history: frame == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let res = read_resolved_linear(&ctx, &r);
            for (acc, px) in lum_sum.iter_mut().zip(&res) {
                *acc += f64::from(phys_luminance([px[0], px[1], px[2]]));
            }
        }
        let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");

        let mut b11_sum = 0.0f64;
        let mut b11_cnt = 0usize;
        let mut b12_sum = 0.0f64;
        let mut b12_cnt = 0usize;
        for (i, gs) in g.samples.iter().enumerate() {
            if gs.surf != GBufferSample::SURF_FLOOR {
                continue;
            }
            if gs.cell == br.at(1, 1) {
                b11_sum += lum_sum[i] / frames as f64;
                b11_cnt += 1;
            } else if gs.cell == br.at(1, 2) {
                b12_sum += lum_sum[i] / frames as f64;
                b12_cnt += 1;
            }
        }
        assert!(b11_cnt >= 20 && b12_cnt >= 20, "flip={flip}: insufficient samples b11={b11_cnt}, b12={b12_cnt}");
        let l11 = b11_sum / b11_cnt as f64;
        let l12 = b12_sum / b12_cnt as f64;
        let ratio = l12 / l11.max(1.0e-12);
        eprintln!(
            "R6b test 3 (flip={flip}, stub_edge={stub_edge}): B(1,1)={l11:.5} ({b11_cnt} px), B(1,2)={l12:.5} ({b12_cnt} px), ratio={ratio:.4}"
        );
        assert!(l11 > 1.0e-4, "flip={flip}: B(1,1) should be sunlit, got {l11}");
        assert!(ratio < 0.30, "flip={flip}: B(1,2) was not shadowed by stub wall: ratio={ratio:.4} >= 0.30");
    }
}

#[test]
fn sun_disc_in_view_has_its_radiance() {
    let Some(ctx) = physical_context_or_skip("sun_disc_in_view_has_its_radiance") else {
        return;
    };
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 6.0, FLOOR_MAT, mat::PLASTER, mat::SKY, true, 0);
    b.open_boundary(&p);

    let elev = 20.0f32.to_radians();
    let sun_dir = [elev.cos(), 0.0, elev.sin()];
    let radius = 0.05f32;
    let lux = 100_000.0f32;
    let sky_on = SkySettings {
        enabled: true,
        sun_dir,
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: lux,
        sun_angular_radius: radius,
        ..SkySettings::default()
    };
    let sky_off = SkySettings { sun_illuminance_lux: 0.0, ..sky_on };
    let world = b.finish(LevelMeta {
        name: "r6b_sun_disc".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: sky_on,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let baked = bake(&world, &BakeConfig::default());
    let gpu_cells = pack_cells(&world, &baked);

    let (w, h) = (256u32, 144u32);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (w, h),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);

    let cam = Camera { cell: p.at(1, 1), pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: elev, ..Camera::default() };
    let ev100 = 15.0;
    let p_exp = ev100_to_exposure(ev100);
    let post = manual_exposure(ev100);
    let (rw, rh) = r.render_size();

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky: sky_on,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    let res_on = read_resolved_linear(&ctx, &r);

    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky: sky_off,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    let res_off = read_resolved_linear(&ctx, &r);

    let cx = (rw / 2) as i32;
    let cy = (rh / 2) as i32;
    let mut centre_diff = 0.0f64;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let idx = ((cy + dy) as u32 * rw + (cx + dx) as u32) as usize;
            let l_on = phys_luminance([res_on[idx][0], res_on[idx][1], res_on[idx][2]]);
            let l_off = phys_luminance([res_off[idx][0], res_off[idx][1], res_off[idx][2]]);
            centre_diff += f64::from(l_on - l_off) / f64::from(p_exp);
        }
    }
    centre_diff /= 9.0;
    let expected = f64::from(lux) / (f64::from(PI) * f64::from(radius.sin()).powi(2));
    let rel = (centre_diff - expected).abs() / expected;

    // 2.5 radii away vertically: angle = 0.125 rad -> pixel offset = tan(0.125) / tan(fov_y/2) * (rh/2).
    let dy_off = ((2.5 * radius).tan() / (cam.fov_y * 0.5).tan() * (rh as f32 * 0.5)).round() as i32;
    let off_idx = ((cy - dy_off) as u32 * rw + cx as u32) as usize;
    let off_diff = (f64::from(phys_luminance([res_on[off_idx][0], res_on[off_idx][1], res_on[off_idx][2]]))
        - f64::from(phys_luminance([res_off[off_idx][0], res_off[off_idx][1], res_off[off_idx][2]])))
    .abs()
        / f64::from(p_exp);
    eprintln!(
        "R6b test 4 (sun_disc): centre={centre_diff:.1} cd/m2, expected={expected:.1} cd/m2 (rel={rel:.4}), 2.5r_diff={off_diff:.2}"
    );
    assert!(rel <= 0.05, "sun disc radiance {centre_diff:.1} differs from {expected:.1} by {:.2}% (> 5%)", rel * 100.0);
    assert!(off_diff < 0.01 * expected, "2.5 radii away diff {off_diff:.2} >= 1% of {expected:.1}");

    // Default radius (0.00465 rad) at EV100 8: every resolved value finite and <= 65504.
    let sky_real = SkySettings { sun_angular_radius: 0.004_65, ..sky_on };
    let post_ev8 = manual_exposure(8.0);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        sky: sky_real,
        fog_density: 0.0,
        post: post_ev8,
        reset_history: reset,
        ..FrameScene::default()
    });
    let res_real = read_resolved_linear(&ctx, &r);
    for (i, px) in res_real.iter().enumerate() {
        for (ch, &val) in px.iter().enumerate().take(3) {
            assert!(val.is_finite() && val <= 65_504.0, "px {i} ch {ch} non-finite or > 65504: {val}");
        }
    }
}

/// CPU twin of `dir_root_to_chart` in `light_phys_secondary.wgsl`.
fn dir_root_to_chart(d: [f32; 3], code: u32, walk_mirrored: bool, cam_m: bool) -> [f32; 3] {
    let mut v = d;
    if cam_m {
        v[0] = -v[0];
    }
    dir_in_hit_chart(v, code, walk_mirrored != cam_m)
}

#[test]
fn root_to_chart_inverts_hit_to_root() {
    let mut dirs = Vec::with_capacity(26);
    for ix in -1..=1 {
        for iy in -1..=1 {
            for iz in -1..=1 {
                if ix == 0 && iy == 0 && iz == 0 {
                    continue;
                }
                let v = [ix as f32, iy as f32, iz as f32];
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                dirs.push([v[0] / l, v[1] / l, v[2] / l]);
            }
        }
    }
    assert_eq!(dirs.len(), 26);

    for code in 0..4u32 {
        for walk_m in [false, true] {
            for cam_m in [false, true] {
                for &v in &dirs {
                    let chart_v = dir_root_to_chart(v, code, walk_m, cam_m);
                    let back = dir_hit_to_root(chart_v, code, walk_m != cam_m, cam_m);
                    for ch in 0..3 {
                        assert!(
                            (back[ch] - v[ch]).abs() < 1.0e-6,
                            "round-trip failed code={code} walk_m={walk_m} cam_m={cam_m} v={v:?} -> {chart_v:?} -> {back:?}"
                        );
                    }
                }
            }
        }
    }
    // Probe identity: code=0, walk_mirrored=false stays identity even when camera is mirrored.
    for &v in &dirs {
        let out = dir_root_to_chart(v, 0, false, true);
        for ch in 0..3 {
            assert!((out[ch] - v[ch]).abs() < 1.0e-6, "probe identity failed v={v:?} -> {out:?}");
        }
    }
}
