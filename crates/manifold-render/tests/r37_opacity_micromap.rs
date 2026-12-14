//! R37: opacity micro-maps GPU identity (G-buffer ids and RGBA8 byte-for-byte with and without
//! micro-maps across Low/High/Ultra, stylised/physical, cutout level overrides, and baseline-256
//! devices) plus ignored A/B frame-time benchmark.

mod foliage_scene;

use foliage_scene::{cutout_card_mesh, frame_without_micromaps, open_yard, registry_with, thirty_tree_yard};
use manifold_assets::bvh::MeshGpuFrame;
use manifold_assets::mesh_texture::{LARGE_MESH_TEX_SIZE, MESH_TEX_LARGE_BIT};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, MeshNode, PartBuilder};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::fixtures::{FixtureId, fixture};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{
    BackendPreference, DebugView, EV100_UNITY, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig,
    ShadingModel, UpscaleMode, create_headless_context_with_texture_layers,
};
use std::time::Instant;

type GbufKey = (u32, u32, u32, u32, u32, u32, bool);

#[allow(clippy::too_many_arguments)]
fn assert_frames_byte_identical(
    ctx: &GpuContext,
    world: &World,
    reg: &AssetRegistry,
    frame_with: &MeshGpuFrame,
    frame_without: &MeshGpuFrame,
    camera: Camera,
    cfg: RenderConfig,
    cutout_override: Option<u32>,
    label: &str,
) {
    let cells = pack_cells(world, &LightBake::flat(world.len(), 0.5));
    let post = manual_exposure(EV100_UNITY);

    let run = |frame: &MeshGpuFrame| -> (Vec<u8>, Vec<GbufKey>) {
        let mut r = renderer_for(ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
        r.set_cutout_level_override(cutout_override);
        let rgba = render_frames(ctx, &mut r, 1, |reset| FrameScene {
            world: Some(world),
            camera,
            meshes: Some(frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        let gbuf = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer readback");
        let ids = gbuf
            .samples
            .iter()
            .map(|s| (s.cell, s.surf, s.index, s.part, s.extra, s.portal_steps, s.mirrored))
            .collect();
        (rgba, ids)
    };

    let (rgba_a, ids_a) = run(frame_with);
    let (rgba_b, ids_b) = run(frame_without);

    let id_diffs = ids_a.iter().zip(ids_b.iter()).filter(|(a, b)| a != b).count();
    let px_diffs =
        rgba_a.as_chunks::<4>().0.iter().zip(rgba_b.as_chunks::<4>().0.iter()).filter(|(a, b)| a != b).count();
    assert_eq!(
        id_diffs,
        0,
        "{label}: G-buffer ids differed on {id_diffs}/{} pixels (rgba diffs {px_diffs})",
        ids_a.len()
    );
    assert_eq!(px_diffs, 0, "{label}: RGBA8 differed on {px_diffs}/{} pixels", rgba_a.len() / 4);
}

fn card_tree_1024(id: &str, cards: usize, seed: u64) -> MeshAsset {
    let mut rng = manifold_core::Rng::new(seed);
    let tex = foliage_scene::leaf_blob_layer(LARGE_MESH_TEX_SIZE, seed ^ 0x3737_1024);
    let mut pb = PartBuilder::new(0);
    pb.set_alpha_cutoff(0.0);
    pb.add_box([-0.10, -0.10, 0.0], [0.10, 0.10, 1.4], [0.36, 0.25, 0.16, 1.0], 0.9, 0.0);
    pb.set_texture(MESH_TEX_LARGE_BIT);
    pb.set_alpha_cutoff(0.5);
    for i in 0..cards {
        let ang = (i as f32 / cards.max(1) as f32) * std::f32::consts::PI + (rng.f32() - 0.5) * 0.18;
        let (sa, ca) = ang.sin_cos();
        let rad = 0.72 + rng.f32() * 0.25;
        let z0 = 1.10 + rng.f32() * 0.35;
        let z1 = (z0 + 1.45 + rng.f32() * 0.25).min(3.0);
        let ox = (rng.f32() - 0.5) * 0.20;
        let oy = (rng.f32() - 0.5) * 0.20;
        let p0 = [ox - ca * rad, oy - sa * rad, z0];
        let p1 = [ox + ca * rad, oy + sa * rad, z0];
        let p2 = [ox + ca * rad, oy + sa * rad, z1];
        let p3 = [ox - ca * rad, oy - sa * rad, z1];
        let n = [-sa, ca, 0.0];
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        };
        let pt = |s: f32, t: f32| lerp3(lerp3(p0, p1, s), lerp3(p3, p2, s), t);
        for gy in 0..2 {
            let t0 = gy as f32 * 0.5;
            let t1 = (gy + 1) as f32 * 0.5;
            let v0 = 1.0 - t0;
            let v1 = 1.0 - t1;
            for gx in 0..2 {
                let s0 = gx as f32 * 0.5;
                let s1 = (gx + 1) as f32 * 0.5;
                pb.add_quad_uv(
                    [pt(s0, t0), pt(s1, t0), pt(s1, t1), pt(s0, t1)],
                    [[s0, v0], [s1, v0], [s1, v1], [s0, v1]],
                    n,
                    [1.0; 4],
                    0.75,
                    0.0,
                );
            }
        }
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let opts = MeshImportOptions::target_height(3.0).with_texture_size(1024);
    let mut asset = MeshAsset::finish_full_with_options(
        id,
        "foliage",
        "1024 card tree",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        opts,
    )
    .with_large_textures(vec![tex]);
    asset.refresh_micromaps();
    asset
}

#[test]
fn images_identical_with_and_without_micromaps() {
    let Some(ctx) = physical_context_or_skip("images_identical_with_and_without_micromaps") else { return };

    // 1. 30-tree yard (256-layer cut-out cards) across Low / High / Ultra, Stylised / Physical,
    //    and Physical with cut-out level overrides 1 and 3.
    let (yard_world, _yard_patch, yard_reg, yard_placements, yard_cam) = thirty_tree_yard();
    let yard_with = yard_reg.build_gpu_frame(&yard_world, &yard_placements);
    assert!(
        yard_reg.mesh("yard_tree").unwrap().rest_bvh.tris.iter().any(|t| t.uv2[2].to_bits() != 0),
        "yard_tree must carry non-zero micro-map words"
    );
    let yard_without = frame_without_micromaps(&yard_with);

    let size = (320, 180);
    for quality in [RayQuality::Low, RayQuality::High, RayQuality::Ultra] {
        for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
            let cfg = RenderConfig {
                shading,
                quality,
                upscale_mode: UpscaleMode::Bilinear,
                quality_preset: QualityPreset::NativeAA,
                output_size: size,
                ..RenderConfig::default()
            };
            assert_frames_byte_identical(
                &ctx,
                &yard_world,
                &yard_reg,
                &yard_with,
                &yard_without,
                yard_cam,
                cfg,
                None,
                &format!("yard {shading:?} {quality:?}"),
            );
        }
    }
    for lvl in [1u32, 3] {
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: size,
            ..RenderConfig::default()
        };
        assert_frames_byte_identical(
            &ctx,
            &yard_world,
            &yard_reg,
            &yard_with,
            &yard_without,
            yard_cam,
            cfg,
            Some(lvl),
            &format!("yard Physical override={lvl}"),
        );
    }

    // 2. `meshes` fixture across Low / High / Ultra, Stylised / Physical, and Physical overrides 1 & 3.
    let fx = fixture(FixtureId::Meshes);
    let fx_with = &fx.meshes;
    let fx_without = frame_without_micromaps(fx_with);
    let fx_reg = &fx.registry;
    for quality in [RayQuality::Low, RayQuality::High, RayQuality::Ultra] {
        for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
            let cfg = RenderConfig {
                shading,
                quality,
                upscale_mode: UpscaleMode::Bilinear,
                quality_preset: QualityPreset::NativeAA,
                output_size: size,
                ..RenderConfig::default()
            };
            assert_frames_byte_identical(
                &ctx,
                &fx.world,
                fx_reg,
                fx_with,
                &fx_without,
                fx.camera,
                cfg,
                None,
                &format!("meshes {shading:?} {quality:?}"),
            );
        }
    }
    for lvl in [1u32, 3] {
        let cfg = RenderConfig {
            shading: ShadingModel::Physical,
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: size,
            ..RenderConfig::default()
        };
        assert_frames_byte_identical(
            &ctx,
            &fx.world,
            fx_reg,
            fx_with,
            &fx_without,
            fx.camera,
            cfg,
            Some(lvl),
            &format!("meshes Physical override={lvl}"),
        );
    }

    // 3. 1024-layer card + tree on both full-1024 and baseline-256 devices.
    let (w1024, p1024) = open_yard(12, 12, 8.0);
    let card_1024 = cutout_card_mesh("card_1024", LARGE_MESH_TEX_SIZE, 0.5, 0x37_1024);
    let tree_1024 = card_tree_1024("tree_1024", 10, 0x37_1025);
    let reg_1024 = registry_with(vec![card_1024, tree_1024]);
    assert!(
        reg_1024.mesh("card_1024").unwrap().rest_bvh.tris.iter().any(|t| t.uv2[2].to_bits() != 0),
        "card_1024 must carry non-zero micro-map words"
    );
    assert!(
        reg_1024.mesh("tree_1024").unwrap().rest_bvh.tris.iter().any(|t| t.uv2[2].to_bits() != 0),
        "tree_1024 must carry non-zero micro-map words"
    );
    let pl_1024 = vec![
        MeshPlacement {
            mesh_id: "card_1024",
            pose: Pose::new(p1024.at(5, 6), 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.4,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "tree_1024",
            pose: Pose::new(p1024.at(7, 6), 0.5, 0.5, 0.4),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        },
    ];
    let f1024_with = reg_1024.build_gpu_frame(&w1024, &pl_1024);
    let f1024_without = frame_without_micromaps(&f1024_with);
    let cam_1024 = Camera {
        cell: p1024.at(2, 6),
        pos: [0.5, 0.5, 1.3],
        yaw: 0.0,
        pitch: -0.04,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };

    // Full 1024 device:
    for (shading, ovr) in [
        (ShadingModel::Stylised, None),
        (ShadingModel::Physical, Some(0)),
        (ShadingModel::Physical, Some(1)),
        (ShadingModel::Physical, Some(3)),
    ] {
        let cfg = RenderConfig {
            shading,
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: size,
            ..RenderConfig::default()
        };
        assert_frames_byte_identical(
            &ctx,
            &w1024,
            &reg_1024,
            &f1024_with,
            &f1024_without,
            cam_1024,
            cfg,
            ovr,
            &format!("1024-full {shading:?} ovr={ovr:?}"),
        );
    }

    // Baseline 256 device:
    let baseline = create_headless_context_with_texture_layers(BackendPreference::Auto, 256)
        .expect("baseline 256 headless context");
    {
        let mut check_r = renderer_for(
            &baseline,
            RenderConfig {
                shading: ShadingModel::Stylised,
                quality: RayQuality::Low,
                upscale_mode: UpscaleMode::Bilinear,
                quality_preset: QualityPreset::NativeAA,
                output_size: size,
                ..RenderConfig::default()
            },
        );
        check_r.upload_mesh_assets(&baseline.device, &baseline.queue, &reg_1024);
        assert_eq!(check_r.large_mesh_texture_size(), 256, "baseline device must reduce large layers to 256");
    }
    for (shading, ovr) in [
        (ShadingModel::Stylised, None),
        (ShadingModel::Physical, Some(0)),
        (ShadingModel::Physical, Some(1)),
        (ShadingModel::Physical, Some(3)),
    ] {
        let cfg = RenderConfig {
            shading,
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: size,
            ..RenderConfig::default()
        };
        assert_frames_byte_identical(
            &baseline,
            &w1024,
            &reg_1024,
            &f1024_with,
            &f1024_without,
            cam_1024,
            cfg,
            ovr,
            &format!("1024-baseline-256 {shading:?} ovr={ovr:?}"),
        );
    }
}

/// Ignored A/B timing benchmark: 30-tree yard (256-layer standard foliage_walk_cost scene) AND
/// 30-tree 1024-layer card-tree yard, 3 AB + 3 BA alternated pairs, both shading models, 1920x1080 High.
#[test]
#[ignore = "R37 GPU micro-map timing benchmark; run in --release with -- --ignored --nocapture"]
fn micromap_cost() {
    let Some(ctx) = physical_context_or_skip("micromap_cost") else { return };

    // Build both the 256-layer `foliage_walk_cost` 30-tree yard and a 1024-layer 30-tree yard.
    let (yard_w, yard_patch, yard_reg, yard_pl, yard_cam) = thirty_tree_yard();
    let yard_with = yard_reg.build_gpu_frame(&yard_w, &yard_pl);
    let yard_without = frame_without_micromaps(&yard_with);

    let tree_1024 = card_tree_1024("yard_tree_1024", 16, 0x0040_7EE5);
    let reg_1024 = registry_with(vec![tree_1024]);
    let mut rng = manifold_core::Rng::new(0x4030_7EE5);
    let mut pl_1024 = Vec::with_capacity(30);
    for i in 0..30u32 {
        let gx = 9 + (i % 6) + (i / 18);
        let gy = 5 + (i / 6) * 3;
        let fx = 0.25 + rng.f32() * 0.5;
        let fy = 0.25 + rng.f32() * 0.5;
        let yaw = rng.f32() * std::f32::consts::TAU;
        pl_1024.push(MeshPlacement {
            mesh_id: "yard_tree_1024",
            pose: Pose::new(yard_patch.at(gx, gy), fx, fy, yaw),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        });
    }
    let y1024_with = reg_1024.build_gpu_frame(&yard_w, &pl_1024);
    let y1024_without = frame_without_micromaps(&y1024_with);

    let cells = pack_cells(&yard_w, &LightBake::flat(yard_w.len(), 0.5));
    let post = manual_exposure(EV100_UNITY);

    let measure_one = |reg: &AssetRegistry, frame: &MeshGpuFrame, shading: ShadingModel| -> (f64, f64, f64) {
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
        r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
        r.set_gpu_timing(true);

        let mut timings = Vec::with_capacity(40);
        let mut wall_ms = Vec::with_capacity(40);
        for i in 0..50u32 {
            let t0 = Instant::now();
            let scene = FrameScene {
                world: Some(&yard_w),
                camera: yard_cam,
                meshes: Some(frame),
                sky: yard_w.meta.sky,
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
        let wall = manifold_render::MsStats::of(&wall_ms).median;
        let gbuf = sum
            .passes
            .iter()
            .find(|(id, _)| *id == manifold_render::PassId::Gbuffer)
            .map(|(_, s)| s.median)
            .unwrap_or(0.0);
        let light = sum
            .passes
            .iter()
            .find(|(id, _)| *id == manifold_render::PassId::Light)
            .map(|(_, s)| s.median)
            .unwrap_or(0.0);
        (wall, gbuf, light)
    };

    // 3 AB + 3 BA alternated pairs (A = without words / base, B = with words / head).
    let order = [
        (false, true),
        (false, true),
        (false, true),
        (true, false),
        (true, false),
        (true, false),
    ];

    for (scene_name, reg, f_with, f_without) in [
        ("yard_256_30trees", &yard_reg, &yard_with, &yard_without),
        ("yard_1024_30trees", &reg_1024, &y1024_with, &y1024_without),
    ] {
        for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
            let mut base_traced = Vec::new();
            let mut head_traced = Vec::new();
            let mut base_gbuf = Vec::new();
            let mut head_gbuf = Vec::new();
            let mut base_light = Vec::new();
            let mut head_light = Vec::new();
            let mut base_wall = Vec::new();
            let mut head_wall = Vec::new();
            for &(first_head, second_head) in &order {
                for &is_head in &[first_head, second_head] {
                    let f = if is_head { f_with } else { f_without };
                    let (w, g, l) = measure_one(reg, f, shading);
                    if is_head {
                        head_wall.push(w);
                        head_gbuf.push(g);
                        head_light.push(l);
                        head_traced.push(g + l);
                    } else {
                        base_wall.push(w);
                        base_gbuf.push(g);
                        base_light.push(l);
                        base_traced.push(g + l);
                    }
                }
            }
            let med = |xs: &[f64]| manifold_render::MsStats::of(xs).median;
            let bt = med(&base_traced);
            let ht = med(&head_traced);
            let bg = med(&base_gbuf);
            let hg = med(&head_gbuf);
            let bl = med(&base_light);
            let hl = med(&head_light);
            let bw = med(&base_wall);
            let hw = med(&head_wall);
            let pct = |b: f64, h: f64| if b > 0.0 { (h - b) / b * 100.0 } else { 0.0 };
            println!(
                "R37 {scene_name} {shading:?}: traced {bt:.3} -> {ht:.3} ms ({:+.2}%), gbuf {bg:.3} -> {hg:.3} ms ({:+.2}%), light {bl:.3} -> {hl:.3} ms ({:+.2}%), wall {bw:.2} -> {hw:.2} ms ({:+.2}%)",
                pct(bt, ht),
                pct(bg, hg),
                pct(bl, hl),
                pct(bw, hw)
            );
        }
    }

    // Walk-cost iteration count check (should be identical with vs without words).
    let cfg_wc = RenderConfig {
        shading: ShadingModel::Physical,
        debug_view: DebugView::WalkCost,
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (640, 360),
        ..RenderConfig::default()
    };
    let mut r_wc = renderer_for(&ctx, cfg_wc);
    r_wc.upload_cells(&ctx.device, &ctx.queue, &cells);
    r_wc.upload_mesh_assets(&ctx.device, &ctx.queue, &yard_reg);
    let wc_of = |r: &mut manifold_render::Renderer, f: &MeshGpuFrame| {
        let _ = render_frames(&ctx, r, 1, |reset| FrameScene {
            world: Some(&yard_w),
            camera: yard_cam,
            meshes: Some(f),
            sky: yard_w.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: reset,
            ..FrameScene::default()
        });
        r.read_walk_cost(&ctx.device, &ctx.queue)
    };
    let wc_head = wc_of(&mut r_wc, &yard_with);
    let wc_base = wc_of(&mut r_wc, &yard_without);
    println!(
        "R37 yard_256 walk-cost: base gbuf={:.3} (mesh={:.3}) light={:.3} | head gbuf={:.3} (mesh={:.3}) light={:.3}",
        wc_base.gbuffer_iterations,
        wc_base.gbuffer_mesh_iterations,
        wc_base.light_iterations,
        wc_head.gbuffer_iterations,
        wc_head.gbuffer_mesh_iterations,
        wc_head.light_iterations
    );
}
