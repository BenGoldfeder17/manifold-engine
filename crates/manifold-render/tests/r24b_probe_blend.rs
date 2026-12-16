//! CPU and GPU tests for probe ray folding, temporal blending, validity, warm-up, and debug view (R24b).

use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, MeshPlacement, PartBuilder};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::{GpuCell, LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{EdgeKind, LevelMeta, Plane, Pose, SkySettings};
use manifold_render::fixtures::{FixtureId, fixture, fnv1a64, render_fixture_with, upload_fixture};
use manifold_render::probes::{
    PROBE_DIST_UNKNOWN, PROBE_RAMP_FULL, PROBES_PER_CELL, fold_probe_rays, probe_blend_constant, probe_ray_dir,
    probe_texels_valid,
};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for,
};
use manifold_render::{
    DEFAULT_PHYSICAL_EV100, DebugView, DynamicLightInput, FrameScene, RayQuality, RenderConfig, Renderer, ShadingModel,
    UpscaleMode,
};
use std::collections::BTreeSet;
use std::f32::consts::PI;

fn phys_config(size: (u32, u32), debug_view: DebugView) -> RenderConfig {
    RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: size,
        debug_view,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

fn setup_renderer(
    ctx: &manifold_render::GpuContext,
    cells: &[GpuCell],
    reg: &AssetRegistry,
    cfg: RenderConfig,
) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    r.upload_material_overrides(&ctx.device, &ctx.queue, reg);
    r.upload_cells(&ctx.device, &ctx.queue, cells);
    r
}

fn single_root_node() -> Vec<MeshNode> {
    vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])]
}

fn build_sunlit_wall_world() -> (manifold_core::world::World, u32) {
    let mut wb = WorldBuilder::new();
    let patch = wb.grid(8, 8);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(10.0);
        wb.cell_mut(c).ceil_mat = mat::SKY;
        wb.cell_mut(c).floor_mat = mat::CONCRETE;
    }
    wb.open_boundary(&patch);
    for y in 0..8u32 {
        wb.set_kind(patch.at(3, y), 0, EdgeKind::Wall);
    }
    let sunlit = patch.at(6, 4);
    (wb.finish(LevelMeta::default()), sunlit)
}

fn build_box_cell_world(
    half_xy: f32,
) -> (manifold_core::world::World, Vec<GpuCell>, AssetRegistry, manifold_assets::MeshGpuFrame) {
    let mut wb = WorldBuilder::new();
    let c0 = wb.add_cell();
    wb.cell_mut(c0).floor = Plane::flat(0.0);
    wb.cell_mut(c0).ceil = Plane::flat(1.5);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(1, 0.5));

    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half_xy, -half_xy, 0.0], [half_xy, half_xy, 0.95], [0.7, 0.7, 0.7, 1.0], 0.8, 0.0);
    let asset = MeshAsset::finish_full(
        "probe_blend_box",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        single_root_node(),
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        0.95,
    );
    reg.add_mesh(asset, false).expect("add box mesh");
    let placement = MeshPlacement {
        mesh_id: "probe_blend_box",
        pose: Pose::new(0, 0.5, 0.5, 0.0),
        z_offset: 0.05,
        ..Default::default()
    };
    let mesh_frame = reg.build_gpu_frame(&world, &[placement]);
    (world, packed, reg, mesh_frame)
}

#[test]
fn blend_matches_the_cpu_fold() {
    let Some(ctx) = physical_context_or_skip("blend_matches_the_cpu_fold") else { return };

    let (world, cam_cell) = build_sunlit_wall_world();
    let n = world.len();
    let packed = pack_cells(&world, &LightBake::flat(n, 0.0));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, phys_config((64, 36), DebugView::None));

    let sky = SkySettings { enabled: true, sun_dir: [0.707_106_77, 0.0, 0.707_106_77], ..SkySettings::default() };

    let mut model = vec![[[[0.0f32; 4]; 5]; PROBES_PER_CELL as usize]; n];
    let mut prev_gpu = vec![[[[0.0f32; 4]; 5]; PROBES_PER_CELL as usize]; n];
    let mut updates = vec![0u8; n];

    for frame_num in 1..=6u32 {
        let scene = FrameScene {
            world: Some(&world),
            camera: Camera { cell: cam_cell, pos: [0.5, 0.5, EYE], ..Camera::default() },
            sky,
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: frame_num == 1,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let rays_rb = r.read_probe_rays(&ctx.device, &ctx.queue).expect("probe rays");
        let atlas_rb = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");

        let batch_set: BTreeSet<u32> = rays_rb.cells.iter().copied().collect();
        let mut step_expect = prev_gpu.clone();
        for (bi, &cell) in rays_rb.cells.iter().enumerate() {
            let c = probe_blend_constant(updates[cell as usize]);
            for p in 0..PROBES_PER_CELL {
                let mut pr = [[0.0f32; 4]; 8];
                for (ray, slot) in pr.iter_mut().enumerate() {
                    *slot = rays_rb.ray(bi, p, ray as u32);
                }
                if let Some(folded) = fold_probe_rays(cell, p, rays_rb.frame, &pr) {
                    let cur = &mut model[cell as usize][p as usize];
                    let step = &mut step_expect[cell as usize][p as usize];
                    for k in 0..5 {
                        for ch in 0..4 {
                            cur[k][ch] = folded[k][ch] * (1.0 - c) + cur[k][ch] * c;
                            step[k][ch] = folded[k][ch] * (1.0 - c) + step[k][ch] * c;
                        }
                    }
                    if frame_num == 1 {
                        let got = atlas_rb.probe(cell, p);
                        assert!((got[4][3] - 1.0).abs() < 1.0e-3, "frame 1 cell {cell} probe {p} w={}", got[4][3]);
                    }
                }
            }
            updates[cell as usize] = updates[cell as usize].saturating_add(1).min(PROBE_RAMP_FULL);
        }

        for (cell, cell_model) in model.iter().enumerate() {
            for (p, probe_model) in cell_model.iter().enumerate() {
                let got = atlas_rb.probe(cell as u32, p as u32);
                let step = step_expect[cell][p];
                for k in 0..5 {
                    for ch in 0..4 {
                        let want = probe_model[k][ch];
                        let scale =
                            if k < 3 { want.abs().max(probe_model[k][0].abs()).max(1.0) } else { want.abs().max(1.0) };
                        let step_tol = 2.0e-3 * scale;
                        assert!(
                            (got[k][ch] - step[k][ch]).abs() <= step_tol,
                            "step frame {frame_num} cell {cell} (in_batch={}) probe {p} kind {k} ch {ch}: got {} step {} (tol {step_tol})",
                            batch_set.contains(&(cell as u32)),
                            got[k][ch],
                            step[k][ch],
                        );
                        // Across 6 frames, hardware Rgba16Float truncation can accumulate ~0.5 ULP/frame.
                        let cum_tol = 4.0e-3 * scale;
                        assert!(
                            (got[k][ch] - want).abs() <= cum_tol,
                            "cum frame {frame_num} cell {cell} (in_batch={}) probe {p} kind {k} ch {ch}: got {} want {want} (tol {cum_tol})",
                            batch_set.contains(&(cell as u32)),
                            got[k][ch],
                        );
                    }
                }
                prev_gpu[cell][p] = got;
            }
        }
    }
}

#[test]
fn counts_saturate_and_valid_is_reported() {
    let Some(ctx) = physical_context_or_skip("counts_saturate_and_valid_is_reported") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(6, 6);
    for c in patch.cells() {
        wb.cell_mut(c).floor = Plane::flat(0.0);
        wb.cell_mut(c).ceil = Plane::flat(1.5);
    }
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, phys_config((64, 36), DebugView::None));

    for f in 0..40u32 {
        let scene = FrameScene {
            world: Some(&world),
            camera: Camera { cell: patch.at(3, 3), pos: [0.5, 0.5, EYE], ..Camera::default() },
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    }

    for c in 0..36u32 {
        assert_eq!(r.probe_updates(c), PROBE_RAMP_FULL, "cell {c} updates");
    }
    let stats = r.probe_stats();
    assert!(stats.valid);
    assert_eq!(stats.updated_cells, 36);
}

#[test]
fn back_face_probes_are_invalid() {
    let Some(ctx) = physical_context_or_skip("back_face_probes_are_invalid") else { return };

    let (world, packed, reg, mesh_frame) = build_box_cell_world(0.42);
    let mut r = setup_renderer(&ctx, &packed, &reg, phys_config((64, 36), DebugView::None));

    for f in 0..4u32 {
        let scene = FrameScene {
            world: Some(&world),
            camera: Camera { cell: 0, pos: [0.5, 0.5, 1.3], ..Camera::default() },
            meshes: Some(&mesh_frame),
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    }

    let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
    for p in 0..12u32 {
        let vis1 = atlas.probe(0, p)[4];
        assert!(vis1[2] >= 0.85, "inside probe {p}: backface frac {} < 0.85", vis1[2]);
        assert!(!probe_texels_valid(vis1), "inside probe {p} must be invalid: {vis1:?}");
    }
    for p in 12..16u32 {
        let vis1 = atlas.probe(0, p)[4];
        assert!(vis1[2] <= 1.0e-4, "above-box probe {p}: backface frac {} != 0", vis1[2]);
        assert!(probe_texels_valid(vis1), "above-box probe {p} must be valid: {vis1:?}");
    }
}

#[test]
fn level_upload_clears_the_atlas() {
    let Some(ctx) = physical_context_or_skip("level_upload_clears_the_atlas") else { return };

    // 700 cells (> 640 batch size) so both batch and non-batch cells are tested after level swap.
    let make_grid = |wall_mat: u8| {
        let mut wb = WorldBuilder::new();
        let patch = wb.grid(35, 20);
        for c in patch.cells() {
            wb.cell_mut(c).floor = Plane::flat(0.0);
            wb.cell_mut(c).ceil = Plane::flat(1.5);
            wb.cell_mut(c).floor_mat = wall_mat;
            wb.cell_mut(c).wall_mat = wall_mat;
        }
        let cam = patch.at(17, 10);
        (wb.finish(LevelMeta::default()), cam)
    };

    let (world_a, cam_a) = make_grid(mat::PLASTER);
    let (world_b, cam_b) = make_grid(mat::BRICK);
    let packed_a = pack_cells(&world_a, &LightBake::flat(world_a.len(), 0.8));
    let packed_b = pack_cells(&world_b, &LightBake::flat(world_b.len(), 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed_a, &reg, phys_config((64, 36), DebugView::None));

    for f in 0..8u32 {
        let scene = FrameScene {
            world: Some(&world_a),
            camera: Camera { cell: cam_a, pos: [0.5, 0.5, EYE], ..Camera::default() },
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
    }
    assert!(r.read_probe_atlas(&ctx.device, &ctx.queue).is_some());

    // Upload world B (same cell count): atlas must be cleared immediately until the next frame.
    r.upload_cells(&ctx.device, &ctx.queue, &packed_b);
    assert!(r.read_probe_atlas(&ctx.device, &ctx.queue).is_none());

    let scene_b = FrameScene {
        world: Some(&world_b),
        camera: Camera { cell: cam_b, pos: [0.5, 0.5, EYE], ..Camera::default() },
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene_b);
    let rays_b = r.read_probe_rays(&ctx.device, &ctx.queue).expect("rays B");
    let atlas_b = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("atlas B");
    let batch_set: BTreeSet<u32> = rays_b.cells.iter().copied().collect();
    assert!(batch_set.len() < world_b.len(), "need non-batch cells to verify zero-clear");

    for (bi, &cell) in rays_b.cells.iter().enumerate() {
        for p in 0..PROBES_PER_CELL {
            let mut pr = [[0.0f32; 4]; 8];
            for (ray, slot) in pr.iter_mut().enumerate() {
                *slot = rays_b.ray(bi, p, ray as u32);
            }
            if let Some(want) = fold_probe_rays(cell, p, rays_b.frame, &pr) {
                let got = atlas_b.probe(cell, p);
                for k in 0..5 {
                    for ch in 0..4 {
                        let tol = 2.0e-3 * want[k][ch].abs().max(1.0);
                        assert!(
                            (got[k][ch] - want[k][ch]).abs() <= tol,
                            "world B snap cell {cell} probe {p} kind {k} ch {ch}: got {} want {}",
                            got[k][ch],
                            want[k][ch]
                        );
                    }
                }
            }
        }
    }

    let mut unbatched_checked = 0usize;
    for cell in 0..world_b.len() as u32 {
        if batch_set.contains(&cell) {
            continue;
        }
        for p in 0..PROBES_PER_CELL {
            assert_eq!(atlas_b.probe(cell, p), [[0.0; 4]; 5], "unbatched cell {cell} probe {p} not zero");
        }
        unbatched_checked += 1;
    }
    assert!(unbatched_checked >= 50);
}

#[test]
fn atlas_stays_finite() {
    let Some(ctx) = physical_context_or_skip("atlas_stays_finite") else { return };

    let mut f = fixture(FixtureId::CourtyardSun);
    f.post = manual_exposure(8.0);
    f.dynamic_lights.push(DynamicLightInput {
        cell: f.camera.cell,
        pos: [0.15, 0.5, 0.5],
        color: [1.0, 0.9, 0.7],
        intensity: 1.0e6,
        radius: 12.0,
        spot_dir: [0.0; 3],
        spot_cos: 0.0,
        ..DynamicLightInput::default()
    });
    let mut r = renderer_for(&ctx, phys_config((64, 36), DebugView::None));
    upload_fixture(&ctx, &mut r, &f);
    let _ = render_fixture_with(&ctx, &mut r, &f, 8);

    let atlas = r.read_probe_atlas(&ctx.device, &ctx.queue).expect("probe atlas");
    assert!(!atlas.texels.is_empty());
    for (i, t) in atlas.texels.iter().enumerate() {
        for (ch, &v) in t.iter().enumerate() {
            assert!(v.is_finite() && v.abs() <= 65_504.0, "texel {i} ch {ch} out of f16 range: {v}");
        }
    }
}

#[test]
fn fold_twin_rules() {
    // 1. All 8 rays unknown -> None.
    let all_unknown = [[0.0, 0.0, 0.0, PROBE_DIST_UNKNOWN]; 8];
    assert!(fold_probe_rays(3, 2, 5, &all_unknown).is_none());

    // 2. Constant scaled radiance L and distance 2.
    let l = [0.25f32, 0.5, 0.75];
    let const_rays = [[l[0], l[1], l[2], 2.0]; 8];
    let folded = fold_probe_rays(7, 4, 13, &const_rays).expect("const fold");
    const Y0: f32 = 0.282_095;
    for (ch, &l_ch) in l.iter().enumerate() {
        let want_dc = 4.0 * PI * Y0 * l_ch;
        assert!((folded[ch][0] - want_dc).abs() < 1.0e-4, "ch {ch} L00={} want {want_dc}", folded[ch][0]);
        for (k, &v) in folded[ch].iter().enumerate().skip(1) {
            assert!(v.abs() < 1.0e-4, "ch {ch} L1[{k}]={v} not 0");
        }
    }
    for (k, &v) in folded[3].iter().enumerate() {
        assert!((v - 2.0).abs() < 1.0e-4, "vis0[{k}]={v}");
    }
    assert!((folded[4][0] - 2.0).abs() < 1.0e-4);
    assert!((folded[4][1] - 2.0).abs() < 1.0e-4);
    assert_eq!(folded[4][2], 0.0);
    assert_eq!(folded[4][3], 1.0);
    assert!(probe_texels_valid(folded[4]));

    // 3. 3 of 8 back faces -> fraction 0.375, invalid.
    let mut bf_rays = [[0.1, 0.1, 0.1, 1.5]; 8];
    for r in bf_rays.iter_mut().take(3) {
        *r = [0.0, 0.0, 0.0, -1.0];
    }
    let bf = fold_probe_rays(1, 0, 2, &bf_rays).expect("bf fold");
    assert!((bf[4][2] - 0.375).abs() < 1.0e-6);
    assert!(!probe_texels_valid(bf[4]));

    // 4. Only +x rays usable -> -x face takes the mean distance.
    let mut px_rays = [[0.0, 0.0, 0.0, PROBE_DIST_UNKNOWN]; 8];
    let mut sum_d = 0.0f32;
    let mut count = 0usize;
    for (r, slot) in px_rays.iter_mut().enumerate() {
        let d = probe_ray_dir(9, 1, r as u32, 3);
        if d[0] > 0.0 {
            let dist = 1.0 + r as f32 * 0.5;
            *slot = [0.2, 0.2, 0.2, dist];
            sum_d += dist;
            count += 1;
        }
    }
    assert!(count >= 3);
    let px = fold_probe_rays(9, 1, 3, &px_rays).expect("px fold");
    let dmean = sum_d / count as f32;
    assert!((px[3][1] - dmean).abs() < 1.0e-4, "-x face {} != mean {dmean}", px[3][1]);
}

#[test]
fn debug_view_probes() {
    let Some(ctx) = physical_context_or_skip("debug_view_probes") else { return };

    // Part 1: sunlit grid warmed up for 40 frames; DebugView::Probes vs DebugView::Depth.
    let (world, sunlit) = build_sunlit_wall_world();
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, phys_config((128, 72), DebugView::None));

    let sky = SkySettings { enabled: true, sun_dir: [0.707_106_77, 0.0, 0.707_106_77], ..SkySettings::default() };
    let cam = Camera { cell: sunlit, pos: [0.5, 0.5, 1.2], yaw: 0.0, pitch: -0.9, ..Camera::default() };
    let scene = FrameScene {
        world: Some(&world),
        camera: cam,
        sky,
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 40), 40);

    r.config.debug_view = DebugView::Probes;
    let scene_probe = FrameScene { reset_history: false, ..scene };
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene_probe);
    let probes_img = read_resolved_linear(&ctx, &r);

    r.config.debug_view = DebugView::Depth;
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene_probe);
    let depth_img = read_resolved_linear(&ctx, &r);

    let mut lum_sum = 0.0f64;
    let mut diff_sum = 0.0f64;
    let mut depth_sum = 0.0f64;
    for (p, d) in probes_img.iter().zip(&depth_img) {
        assert!(p.iter().all(|v| v.is_finite()), "non-finite probe debug pixel: {p:?}");
        lum_sum += 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
        for ch in 0..3 {
            diff_sum += f64::from((p[ch] - d[ch]).abs());
            depth_sum += f64::from(d[ch].abs());
        }
    }
    let mean_lum = lum_sum / probes_img.len() as f64;
    let rel_diff = diff_sum / depth_sum.max(1.0e-6);
    assert!(mean_lum > 0.0, "sunlit DebugView::Probes mean luminance not positive: {mean_lum}");
    assert!(rel_diff > 0.05, "DebugView::Probes too close to Depth: rel_diff={rel_diff}");

    // Part 2: box-in-a-cell world -> floor pixels see invalid layer-0 probes -> magenta (r, b > 3*g).
    // Half-width 0.38 ([0.12, 0.88]^2) encloses probes at {0.25, 0.75} while leaving a floor strip at x in [0.06, 0.12].
    let (bworld, bpacked, breg, bmeshes) = build_box_cell_world(0.38);
    let mut rb = setup_renderer(&ctx, &bpacked, &breg, phys_config((64, 36), DebugView::Probes));
    let bscene = FrameScene {
        world: Some(&bworld),
        camera: Camera { cell: 0, pos: [0.09, 0.5, 0.30], yaw: 0.0, pitch: -1.35, ..Camera::default() },
        meshes: Some(&bmeshes),
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    let _ = rb.warm_up_lighting(&ctx.device, &ctx.queue, &bscene, 4);
    let _ = rb.render_to_rgba8(&ctx.device, &ctx.queue, &FrameScene { reset_history: false, ..bscene });
    let gbuf = rb.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
    let img = read_resolved_linear(&ctx, &rb);

    let mut floor_px = 0usize;
    let mut magenta_px = 0usize;
    for (s, px) in gbuf.samples.iter().zip(&img) {
        if s.surf == manifold_render::GBufferSample::SURF_FLOOR {
            floor_px += 1;
            if px[0] > px[1] * 3.0 && px[2] > px[1] * 3.0 && px[0] > 0.01 {
                magenta_px += 1;
            }
        }
    }
    assert!(floor_px >= 20, "expected >= 20 floor pixels in box cell, got {floor_px}");
    assert_eq!(magenta_px, floor_px, "expected all {floor_px} floor pixels to be magenta, got {magenta_px}");
}

#[test]
fn warm_up_lighting_runs_frames() {
    let Some(ctx) = physical_context_or_skip("warm_up_lighting_runs_frames") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(4, 4);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();
    let mut r = setup_renderer(&ctx, &packed, &reg, phys_config((64, 36), DebugView::None));

    let scene = FrameScene {
        world: Some(&world),
        camera: Camera { cell: patch.at(1, 1), pos: [0.5, 0.5, EYE], ..Camera::default() },
        post: manual_exposure(DEFAULT_PHYSICAL_EV100),
        reset_history: true,
        ..FrameScene::default()
    };
    assert_eq!(r.warm_up_lighting(&ctx.device, &ctx.queue, &scene, 40), 40);
    for c in patch.cells() {
        assert_eq!(r.probe_updates(c), PROBE_RAMP_FULL);
    }
}

#[test]
fn warm_up_lighting_is_a_stylised_noop() {
    let Some(ctx) = gpu_context_or_skip("warm_up_lighting_is_a_stylised_noop") else { return };

    let f = fixture(FixtureId::RoomLights);
    let cfg = RenderConfig {
        output_size: (128, 72),
        upscale_mode: UpscaleMode::Bilinear,
        shading: ShadingModel::Stylised,
        ..RenderConfig::default()
    };

    let mut r1 = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r1, &f);
    let s1 = f.scene(true);
    assert_eq!(r1.warm_up_lighting(&ctx.device, &ctx.queue, &s1, 10), 0);
    let out1 = render_fixture_with(&ctx, &mut r1, &f, 1);

    let mut r2 = renderer_for(&ctx, cfg);
    upload_fixture(&ctx, &mut r2, &f);
    let out2 = render_fixture_with(&ctx, &mut r2, &f, 1);

    assert_eq!(fnv1a64(&out1.rgba), fnv1a64(&out2.rgba));
    assert_eq!(fnv1a64(&out1.resolved), fnv1a64(&out2.resolved));
}

#[test]
fn views_keep_their_own_probes() {
    let Some(ctx) = physical_context_or_skip("views_keep_their_own_probes") else { return };

    let mut wb = WorldBuilder::new();
    let patch = wb.grid(60, 60);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let reg = AssetRegistry::empty();

    let c_a = patch.at(10, 30);
    let c_b = patch.at(40, 30);
    let mut r_a = setup_renderer(&ctx, &packed, &reg, phys_config((64, 36), DebugView::None));
    let mut r_b = setup_renderer(&ctx, &packed, &reg, phys_config((64, 36), DebugView::None));

    for f in 0..4u32 {
        let s_a = FrameScene {
            world: Some(&world),
            camera: Camera { cell: c_a, pos: [0.5, 0.5, EYE], ..Camera::default() },
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let s_b = FrameScene {
            world: Some(&world),
            camera: Camera { cell: c_b, pos: [0.5, 0.5, EYE], ..Camera::default() },
            post: manual_exposure(DEFAULT_PHYSICAL_EV100),
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let _ = r_a.render_to_rgba8(&ctx.device, &ctx.queue, &s_a);
        let _ = r_b.render_to_rgba8(&ctx.device, &ctx.queue, &s_b);
        if f == 0 {
            assert_eq!(r_a.probe_stats().last_batch[0], c_a);
            assert_eq!(r_b.probe_stats().last_batch[0], c_b);
        }
    }

    let atlas_a = r_a.read_probe_atlas(&ctx.device, &ctx.queue).expect("atlas A");
    let atlas_b = r_b.read_probe_atlas(&ctx.device, &ctx.queue).expect("atlas B");
    assert_ne!(atlas_a.texels, atlas_b.texels);
}

#[test]
fn debug_view_names() {
    assert_eq!(DebugView::from_name("probes"), Some(DebugView::Probes));
    assert_eq!(DebugView::from_name("probe"), Some(DebugView::Probes));
    assert_eq!(DebugView::Probes.as_u32(), 11);
}
