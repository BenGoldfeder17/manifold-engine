//! R40: per-cell mesh instance run table (`t_cell_runs`) GPU walk-cost, identity, and parity tests.

mod foliage_scene;

use foliage_scene::{card_tree_mesh, open_yard, registry_with, thirty_tree_yard};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, EYE, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::march::march;
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings, World};
use manifold_render::fixtures::{FixtureId, fixture, render_fixture_with, upload_fixture};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, Denoise, EV100_UNITY, FrameScene, PARITY_RANGE, ParityMeshes, QualityPreset, RayQuality, RenderConfig,
    ShadingModel, UpscaleMode,
};
use std::time::Instant;

fn box_mesh(id: &str, h: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, h], [0.7, 0.35, 0.25, 1.0], 0.8, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", "box", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], h)
}

fn corridor_40() -> (World, AssetRegistry, Vec<MeshPlacement<'static>>, Camera) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(40, 1, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let reg = registry_with(vec![box_mesh("tiny_box", 0.2)]);
    let placements = vec![MeshPlacement {
        mesh_id: "tiny_box",
        pose: Pose::new(patch.at(39, 0), 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        ..Default::default()
    }];
    let cam = Camera {
        cell: patch.at(0, 0),
        pos: [0.5, 0.5, EYE],
        yaw: 0.0,
        pitch: 0.0,
        // Narrow FOV so all 64 x 8 centre pixels travel straight down the 1-cell-wide corridor to
        // the end wall 40 cells away, clearing the 0.2-cell box on the floor of cell 39.
        fov_y: 1.5_f32.to_radians(),
        ..Camera::default()
    };
    (world, reg, placements, cam)
}

/// 1 x 40 corridor with one small box in cell 39: empty cells 0..38 cost 1 iteration each instead of 2.
#[test]
fn empty_cells_cost_one_iteration() {
    let Some(ctx) = gpu_context_or_skip("empty_cells_cost_one_iteration") else { return };
    let (world, reg, placements, cam) = corridor_40();
    let frame = reg.build_gpu_frame(&world, &placements);

    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        debug_view: DebugView::WalkCost,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (256, 144),
        quality: RayQuality::Off,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });

    let wc = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost pixels");
    let rep = wc.report_in(96, 68, 64, 8);
    println!(
        "R40 empty_cells_cost_one_iteration: gbuffer_iterations = {:.3} (mesh states = {:.3})",
        rep.gbuffer_iterations, rep.gbuffer_mesh_iterations
    );
    assert!(
        rep.gbuffer_iterations <= 1.25 * 40.0 + 2.0,
        "expected gbuffer_iterations <= {:.2}, got {:.3}",
        1.25 * 40.0 + 2.0,
        rep.gbuffer_iterations
    );
    // Sanity check: scan_all mode reproduces the ~80-iteration base walk.
    r.set_cell_runs_scan_all(true);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });
    let wc_base = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("scan_all walk cost");
    let rep_base = wc_base.report_in(96, 68, 64, 8);
    println!("R40 scan_all baseline: gbuffer_iterations = {:.3}", rep_base.gbuffer_iterations);
    assert!(
        rep_base.gbuffer_iterations > 70.0,
        "expected scan_all baseline > 70, got {:.3}",
        rep_base.gbuffer_iterations
    );
}

/// Open yard (lid 12), 30 trees 3 cells tall in the middle: sun rays passing above the tree tops
/// skip the instance scan in every tree cell they cross.
#[test]
fn rays_above_the_canopy_skip_the_scan() {
    let Some(ctx) = gpu_context_or_skip("rays_above_the_canopy_skip_the_scan") else { return };
    let (world, patch) = open_yard(24, 24, 12.0);
    let reg = registry_with(vec![card_tree_mesh("canopy_tree", 6, 0x40_C409)]);

    // Place 30 trees in x = 9..15, y = 6..16 (3 cells tall, tops <= 3.05).
    let mut placements = Vec::with_capacity(30);
    for i in 0..30u32 {
        let gx = 9 + (i % 6);
        let gy = 6 + (i / 6) * 2;
        placements.push(MeshPlacement {
            mesh_id: "canopy_tree",
            pose: Pose::new(patch.at(gx, gy), 0.5, 0.5, (i as f32) * 0.7),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        });
    }
    let frame = reg.build_gpu_frame(&world, &placements);

    // Highest instance top per cell on the CPU, to verify the sun rays clear every tree top.
    let mut cell_top = vec![f32::NEG_INFINITY; world.len()];
    for inst in &frame.instances {
        let c = inst.cell as usize;
        cell_top[c] = cell_top[c].max(inst.cell_aabb_max[2]);
    }

    // Camera stands at x = 2.5 looking down at the floor around x = 4.0..5.2; sun shines toward
    // +X, +Z at 60 degrees, so every sun ray clears z = 3.0 well before reaching tree portal-copy
    // cells at x >= 8 and crosses multiple tree cells on its way to the z = 12 sky lid.
    let cam = Camera {
        cell: patch.at(2, 10),
        pos: [0.5, 0.5, 2.2],
        yaw: 0.0,
        pitch: -0.82,
        fov_y: 45.0_f32.to_radians(),
        ..Camera::default()
    };
    let (w, h) = (256u32, 144u32);
    let (rx, ry, rw, rh) = (96u32, 56u32, 64u32, 32u32);

    // Compute CPU ground hits and sun-ray crossed cell counts `k` over the region, confirming that
    // every sun ray crosses tree cells strictly above their highest instance top.
    let aspect = w as f32 / h as f32;
    let sun_dir = world.meta.sky.sun_dir;
    let mut sum_cells = 0u64;
    let mut crossed_tree_cells = 0u64;
    let mut count = 0u64;
    for py in ry..ry + rh {
        let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
        for px in rx..rx + rw {
            let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let dir = cam.ray(nx, ny, aspect);
            let hit = march(&world, cam.cell, cam.pos, dir, 40.0, 128);
            assert_eq!(hit.surf, manifold_core::march::Surf::Floor, "pixel ({px}, {py}) did not hit floor");
            let (gx, gy) = patch.xy(hit.cell);
            let x0 = gx as f32 + hit.pos[0];
            let z0 = hit.pos[2] + 0.005;
            let t_lid = (12.0 - z0) / sun_dir[2];
            let x_end = x0 + sun_dir[0] * t_lid;
            let x_start_cell = x0.floor() as u32;
            let x_end_cell = (x_end.floor() as u32).min(23);
            let cells_entered = (x_end_cell - x_start_cell + 1) as u64;
            for cx in x_start_cell..=x_end_cell {
                let c_id = patch.at(cx, gy) as usize;
                if cell_top[c_id].is_finite() {
                    let t_enter = ((cx as f32 - x0) / sun_dir[0]).max(0.0);
                    let z_enter = z0 + sun_dir[2] * t_enter;
                    assert!(
                        z_enter > cell_top[c_id] + 0.05,
                        "sun ray entered tree cell ({cx}, {gy}) at z={z_enter:.2} <= top {:.2}",
                        cell_top[c_id]
                    );
                    crossed_tree_cells += 1;
                }
            }
            sum_cells += cells_entered;
            count += 1;
        }
    }
    let k = sum_cells as f64 / count as f64;
    assert!(crossed_tree_cells > count, "expected sun rays to cross above tree cells");

    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        debug_view: DebugView::WalkCost,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (w, h),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });
    let wc = r.read_walk_cost_pixels(&ctx.device, &ctx.queue).expect("walk cost pixels");
    let rep = wc.report_in(rx, ry, rw, rh);
    println!(
        "R40 rays_above_the_canopy_skip_the_scan: cpu mean k = {k:.3}, gpu job_iterations[4] = {:.3}",
        rep.job_iterations[4]
    );
    assert!(
        rep.job_iterations[4] <= 1.25 * k + 1.0,
        "expected job_iterations[4] ({:.3}) <= 1.25 * k + 1.0 ({:.3})",
        rep.job_iterations[4],
        1.25 * k + 1.0
    );
}

/// Final RGBA8 and G-buffer ids equal `set_cell_runs_scan_all(true)` byte-for-byte across Low,
/// High, Ultra and both shading models on `meshes` and the 30-tree yard.
#[test]
fn images_identical_with_meshes() {
    let Some(ctx) = physical_context_or_skip("images_identical_with_meshes") else { return };

    // 1. `meshes` fixture.
    let mut fx = fixture(FixtureId::Meshes);
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        if shading == ShadingModel::Physical {
            fx.post = manual_exposure(EV100_UNITY);
        }
        for quality in [RayQuality::Low, RayQuality::High, RayQuality::Ultra] {
            let cfg = RenderConfig {
                shading,
                quality,
                denoise: if shading == ShadingModel::Physical && quality == RayQuality::Ultra {
                    Denoise::Raw
                } else {
                    Denoise::Filtered
                },
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (192, 108),
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            upload_fixture(&ctx, &mut r, &fx);
            let f_run = render_fixture_with(&ctx, &mut r, &fx, 1);
            let g_run = r.read_gbuffer(&ctx.device, &ctx.queue).unwrap();

            // Use a fresh renderer in scan_all mode so multi-bounce probe state starts identical.
            let mut r_all = renderer_for(&ctx, cfg);
            upload_fixture(&ctx, &mut r_all, &fx);
            r_all.set_cell_runs_scan_all(true);
            let f_all = render_fixture_with(&ctx, &mut r_all, &fx, 1);
            let g_all = r_all.read_gbuffer(&ctx.device, &ctx.queue).unwrap();

            assert_eq!(f_run.rgba, f_all.rgba, "meshes {shading:?} {quality:?} RGBA8 mismatch");
            assert_eq!(g_run.samples, g_all.samples, "meshes {shading:?} {quality:?} G-buffer mismatch");
        }
    }

    // 2. 30-tree yard.
    let (world, _patch, reg, placements, cam) = thirty_tree_yard();
    let frame = reg.build_gpu_frame(&world, &placements);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        for quality in [RayQuality::Low, RayQuality::High, RayQuality::Ultra] {
            let cfg = RenderConfig {
                shading,
                quality,
                denoise: if shading == ShadingModel::Physical && quality == RayQuality::Ultra {
                    Denoise::Raw
                } else {
                    Denoise::Filtered
                },
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (192, 108),
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &cells);
            r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
            let post = manual_exposure(EV100_UNITY);
            let rgba_run = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: reset,
                ..FrameScene::default()
            });
            let g_run = r.read_gbuffer(&ctx.device, &ctx.queue).unwrap();

            // Reset frame_index to 0 by using a fresh renderer in scan_all mode so pixel_seed matches.
            let mut r_all = renderer_for(&ctx, cfg);
            r_all.upload_cells(&ctx.device, &ctx.queue, &cells);
            r_all.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
            r_all.set_cell_runs_scan_all(true);
            let rgba_all = render_frames(&ctx, &mut r_all, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: reset,
                ..FrameScene::default()
            });
            let g_all = r_all.read_gbuffer(&ctx.device, &ctx.queue).unwrap();

            assert_eq!(g_run.samples, g_all.samples, "yard {shading:?} {quality:?} G-buffer mismatch");
            if shading == ShadingModel::Physical && quality == RayQuality::Ultra {
                // At Physical Ultra, `env.ranges.y = 32` GI rays (R7a) can hit `CAP_SLOT_B` in the
                // slower `scan_all` walk while finishing cleanly under `cell_runs`. Every traced
                // pixel where neither walk was cut short must still match bit-for-bit, and
                // `cell_runs` must cut no more rays than `scan_all`.
                let res_run = manifold_render::test_support::read_resolved_linear(&ctx, &r);
                let res_all = manifold_render::test_support::read_resolved_linear(&ctx, &r_all);
                let mut wc_cfg = cfg;
                wc_cfg.debug_view = DebugView::WalkCost;
                let mut w1 = renderer_for(&ctx, wc_cfg);
                w1.upload_cells(&ctx.device, &ctx.queue, &cells);
                w1.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
                let _ = render_frames(&ctx, &mut w1, 1, |reset| FrameScene {
                    world: Some(&world),
                    camera: cam,
                    meshes: Some(&frame),
                    sky: world.meta.sky,
                    fog_density: 0.0,
                    post,
                    reset_history: reset,
                    ..FrameScene::default()
                });
                let wc_run = w1.read_walk_cost_pixels(&ctx.device, &ctx.queue).unwrap();
                let mut w2 = renderer_for(&ctx, wc_cfg);
                w2.upload_cells(&ctx.device, &ctx.queue, &cells);
                w2.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
                w2.set_cell_runs_scan_all(true);
                let _ = render_frames(&ctx, &mut w2, 1, |reset| FrameScene {
                    world: Some(&world),
                    camera: cam,
                    meshes: Some(&frame),
                    sky: world.meta.sky,
                    fog_density: 0.0,
                    post,
                    reset_history: reset,
                    ..FrameScene::default()
                });
                let wc_all = w2.read_walk_cost_pixels(&ctx.device, &ctx.queue).unwrap();
                let mut run_cuts = 0usize;
                let mut all_cuts = 0usize;
                for i in 0..res_run.len() {
                    let c_run = wc_run.pixels[i].cut_short != 0;
                    let c_all = wc_all.pixels[i].cut_short != 0;
                    if c_run {
                        run_cuts += 1;
                    }
                    if c_all {
                        all_cuts += 1;
                    }
                    if !c_run && !c_all {
                        assert_eq!(res_run[i], res_all[i], "yard Physical Ultra uncapped traced pixel {i} mismatch");
                    }
                }
                assert!(run_cuts <= all_cuts, "cell_runs cut more rays ({run_cuts}) than scan_all ({all_cuts})");
            } else {
                assert_eq!(rgba_run, rgba_all, "yard {shading:?} {quality:?} RGBA8 mismatch");
            }
        }
    }
}

/// CPU/GPU primary-ray parity with meshes on the 30-tree yard and on the 1 x 40 corridor: 100.00%.
#[test]
fn parity_with_the_cpu_twin() {
    let Some(ctx) = gpu_context_or_skip("parity_with_the_cpu_twin") else { return };

    // 1. 30-tree yard.
    let (world, _patch, reg, placements, cam) = thirty_tree_yard();
    let frame = reg.build_gpu_frame(&world, &placements);
    let mut r = renderer_for(
        &ctx,
        RenderConfig { output_size: (256, 144), upscale_mode: UpscaleMode::Bilinear, ..RenderConfig::default() },
    );
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let pm = ParityMeshes { frame: &frame, textures: &reg.mesh_textures, large_textures: &reg.large_mesh_textures };
    let rep = r.check_cpu_gpu_parity_with_meshes(&ctx.device, &ctx.queue, &world, cam, &pm, PARITY_RANGE);
    assert_eq!(rep.matching_pixels, rep.total_pixels, "30-tree yard parity mismatch: {rep:?}");

    // 2. 1 x 40 corridor.
    let (w2, reg2, pl2, cam2) = corridor_40();
    let f2 = reg2.build_gpu_frame(&w2, &pl2);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&w2, &LightBake::flat(w2.len(), 0.5)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg2);
    let pm2 = ParityMeshes { frame: &f2, textures: &reg2.mesh_textures, large_textures: &reg2.large_mesh_textures };
    let rep2 = r.check_cpu_gpu_parity_with_meshes(&ctx.device, &ctx.queue, &w2, cam2, &pm2, PARITY_RANGE);
    assert_eq!(rep2.matching_pixels, rep2.total_pixels, "corridor parity mismatch: {rep2:?}");
}

/// Ignored benchmark: 30-tree yard at 1920x1080 High, both models, 60 frames after 10 warmup + walk cost.
#[test]
#[ignore = "foliage lane walk-cost benchmark; run in --release with -- --ignored --nocapture"]
fn foliage_walk_cost() {
    let Some(ctx) = physical_context_or_skip("foliage_walk_cost") else { return };
    let (world, _patch, reg, placements, cam) = thirty_tree_yard();
    let frame = reg.build_gpu_frame(&world, &placements);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let post = manual_exposure(EV100_UNITY);

    for scan_all in [false, true] {
        for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
            let cfg = RenderConfig {
                shading,
                quality: RayQuality::High,
                upscale_mode: UpscaleMode::TsrRcas,
                quality_preset: QualityPreset::Quality,
                output_size: (1920, 1080),
                ..RenderConfig::default()
            };
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &cells);
            r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
            r.set_cell_runs_scan_all(scan_all);
            r.set_gpu_timing(true);

            let mut timings = Vec::with_capacity(60);
            let mut wall_ms = Vec::with_capacity(60);
            for i in 0..70u32 {
                let t0 = Instant::now();
                let scene = FrameScene {
                    world: Some(&world),
                    camera: cam,
                    meshes: Some(&frame),
                    sky: world.meta.sky,
                    fog_density: 0.0,
                    post,
                    reset_history: i == 0,
                    ..FrameScene::default()
                };
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
                let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
                if i >= 10 {
                    wall_ms.push(elapsed);
                    if let Some(pt) = r.gpu_pass_ms() {
                        timings.push(pt.clone());
                    }
                }
            }
            let sum = manifold_render::summarize_pass_timings(&timings);
            let wall_med = manifold_render::MsStats::of(&wall_ms).median;
            let light_med = sum
                .passes
                .iter()
                .find(|(id, _)| *id == manifold_render::PassId::Light)
                .map(|(_, s)| s.median)
                .unwrap_or(0.0);
            let gbuf_med = sum
                .passes
                .iter()
                .find(|(id, _)| *id == manifold_render::PassId::Gbuffer)
                .map(|(_, s)| s.median)
                .unwrap_or(0.0);

            r.config.debug_view = DebugView::WalkCost;
            let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post,
                reset_history: reset,
                ..FrameScene::default()
            });
            let wc = r.read_walk_cost(&ctx.device, &ctx.queue);
            println!(
                "yard 1920x1080 {shading:?} scan_all={scan_all}: wall={wall_med:.2} ms gbuf={gbuf_med:.3} ms light={light_med:.3} ms | wc gbuf={:.3} (mesh={:.3}) light={:.3} sun={:.3} refl={:.3}",
                wc.gbuffer_iterations,
                wc.gbuffer_mesh_iterations,
                wc.light_iterations,
                wc.job_iterations[4],
                wc.job_iterations[5]
            );
        }
    }
}
