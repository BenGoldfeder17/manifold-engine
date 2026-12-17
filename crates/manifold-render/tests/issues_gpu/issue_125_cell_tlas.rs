//! Issue 125 (GPU): cells holding many mesh instances are walked through a per-cell instance BVH.
//! The picture must not change, and the walk must get cheaper.

use crate::foliage_scene::{open_yard, registry_with};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshGpuFrame, MeshNode, PartBuilder};
use manifold_core::Rng;
use manifold_core::builder::Patch;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::{Pose, World};
use manifold_render::test_support::{gpu_context_or_skip, manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferReadback, GBufferSample, PassId, QualityPreset, RayQuality, RenderConfig, Renderer,
    ShadingModel, UpscaleMode, summarize_pass_timings,
};

/// A grass tuft: a thin 6 cm x 6 cm x 16 cm box.
fn tuft(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.015, -0.015, 0.0], [0.015, 0.015, 0.08], [0.25, 0.55, 0.2, 1.0], 0.8, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 0.08)
}

/// A 10 x 10 yard with `per_cell` tufts scattered in each cell of a 4 x 3 block ahead of the
/// camera, which looks along the block from just above the tufts ([`low_camera`] looks through
/// them instead).
fn cover_scene(per_cell: usize) -> (World, Patch, AssetRegistry, Vec<MeshPlacement<'static>>, Camera) {
    let (world, patch) = open_yard(10, 10, 10.0);
    let reg = registry_with(vec![tuft("tuft")]);
    let mut rng = Rng::new(0x125_C0FE);
    let mut placements = Vec::new();
    for cx in 3..7 {
        for cy in 4..7 {
            for _ in 0..per_cell {
                let (x, y) = (0.03 + rng.f32() * 0.94, 0.03 + rng.f32() * 0.94);
                placements.push(MeshPlacement {
                    mesh_id: "tuft",
                    pose: Pose::new(patch.at(cx, cy), x, y, rng.f32() * std::f32::consts::TAU),
                    scale: 0.7 + rng.f32() * 0.8,
                    ..Default::default()
                });
            }
        }
    }
    let cam = Camera {
        cell: patch.at(1, 5),
        pos: [0.5, 0.5, 0.45],
        yaw: 0.0,
        pitch: -0.10,
        fov_y: 62.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, patch, reg, placements, cam)
}

/// The same view from tuft height: most rays run through several crowded cells below the tops
/// of their tufts (the case the height skip of the run table cannot help).
fn low_camera(cam: Camera) -> Camera {
    Camera { pos: [0.5, 0.5, 0.09], pitch: -0.01, ..cam }
}

fn config(shading: ShadingModel, debug_view: DebugView, size: (u32, u32)) -> RenderConfig {
    RenderConfig {
        shading,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        quality: RayQuality::High,
        debug_view,
        ..RenderConfig::default()
    }
}

fn scene<'a>(
    world: &'a World,
    frame: &'a MeshGpuFrame,
    cam: Camera,
    post: PostEffectsState,
    reset: bool,
) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera: cam,
        meshes: Some(frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    }
}

fn setup(ctx: &manifold_render::GpuContext, cfg: RenderConfig, world: &World, reg: &AssetRegistry) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    r
}

/// Surface, cell, distance and position bits, and the hit instance's transform rows and triangle.
type HitKey = (u32, u32, u32, [u32; 3], Option<([u32; 4], [u32; 4], u32)>);

/// What a G-buffer sample hit, independent of where its instance sits in the uploaded list.
fn hit_key(gb: &GBufferReadback, s: &GBufferSample) -> HitKey {
    let mesh = s.mesh_hit().map(|(inst, tri)| {
        let i = gb.instances[inst as usize];
        (i.c2l_row0.map(f32::to_bits), i.c2l_row1.map(f32::to_bits), tri)
    });
    (s.surf, s.cell, s.t.to_bits(), s.pos.map(f32::to_bits), mesh)
}

#[test]
fn picture_is_unchanged_and_the_walk_is_cheaper() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("picture_is_unchanged_and_the_walk_is_cheaper") else { return };
    let (world, _patch, reg, placements, cam) = cover_scene(220);
    let frame = reg.build_gpu_frame(&world, &placements);
    assert!(frame.instances.len() >= 2_600, "{} instances", frame.instances.len());
    let post = PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() };

    // 1. Same G-buffer and the same picture with the instance BVHs on and off, from above the
    //    tufts and from among them.
    let mut shots = Vec::new();
    for view in [cam, low_camera(cam)] {
        for tlas in [true, false] {
            let mut r = setup(&ctx, config(ShadingModel::Stylised, DebugView::None, (320, 180)), &world, &reg);
            r.set_cell_tlas_enabled(tlas);
            let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, view, post, true)).0;
            let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
            shots.push((img, gb));
        }
    }
    for pair in shots.as_chunks::<2>().0 {
        let ((img_on, gb_on), (img_off, gb_off)) = (&pair[0], &pair[1]);
        let mesh_px = gb_on.samples.iter().filter(|s| s.mesh_hit().is_some()).count();
        assert!(mesh_px > 2_000, "the tufts cover {mesh_px} px");
        let differing =
            gb_on.samples.iter().zip(&gb_off.samples).filter(|(a, b)| hit_key(gb_on, a) != hit_key(gb_off, b)).count();
        assert_eq!(differing, 0, "G-buffer samples that differ between the BVH walk and the linear scan");
        let img_diff = img_on.iter().zip(img_off.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(img_diff, 0, "final picture bytes that differ");
    }
    let (gb_on, gb_off) = (&shots[0].1, &shots[1].1);
    // The instances are reordered by the BVH build, not changed.
    assert_ne!(gb_on.instances, gb_off.instances, "crowded cells are in leaf order");
    let sorted = |v: &[manifold_assets::GpuMeshInst]| {
        let mut k: Vec<Vec<u8>> = v.iter().map(|i| bytemuck::bytes_of(i).to_vec()).collect();
        k.sort();
        k
    };
    assert_eq!(sorted(&gb_on.instances), sorted(&gb_off.instances));

    // 2. Fewer loop iterations in the instance-scan and BVH states, for camera and light rays.
    let mut reports = Vec::new();
    for tlas in [true, false] {
        let mut r = setup(&ctx, config(ShadingModel::Stylised, DebugView::WalkCost, (320, 180)), &world, &reg);
        r.set_cell_tlas_enabled(tlas);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, low_camera(cam), post, true));
        reports.push(r.read_walk_cost(&ctx.device, &ctx.queue));
    }
    let (on, off) = (&reports[0], &reports[1]);
    println!(
        "issue 125 walk cost per pixel (220 tufts per cell): G-buffer mesh iterations {:.2} with the BVH vs {:.2} \
         linear; G-buffer iterations {:.2} vs {:.2}; light iterations {:.2} vs {:.2}",
        on.gbuffer_mesh_iterations,
        off.gbuffer_mesh_iterations,
        on.gbuffer_iterations,
        off.gbuffer_iterations,
        on.light_iterations,
        off.light_iterations
    );
    assert!(on.pixels > 0 && off.pixels > 0);
    assert!(
        on.gbuffer_mesh_iterations * 2.0 < off.gbuffer_mesh_iterations,
        "G-buffer mesh iterations {:.2} (BVH) vs {:.2} (linear)",
        on.gbuffer_mesh_iterations,
        off.gbuffer_mesh_iterations
    );
    assert!(on.light_iterations < off.light_iterations * 0.95, "light iterations did not drop");
    assert!(on.gbuffer_exhausted <= off.gbuffer_exhausted && on.light_exhausted <= off.light_exhausted);

    // 3. A scene whose instances do not move builds its trees once.
    let mut r = setup(&ctx, config(ShadingModel::Stylised, DebugView::None, (320, 180)), &world, &reg);
    for f in 0..5 {
        let mut c = cam;
        c.yaw = 0.02 * f as f32;
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, c, post, f == 0));
    }
    assert_eq!(r.cell_tlas_counts(), (1, 4), "(builds, reuses) over 5 frames of a static scene");
}

/// Sparse cells (fewer instances than the threshold) are not touched at all.
#[test]
fn sparse_cells_keep_the_linear_scan() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("sparse_cells_keep_the_linear_scan") else { return };
    let (world, _patch, reg, placements, cam) = cover_scene(6);
    let frame = reg.build_gpu_frame(&world, &placements);
    let post = PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() };
    let mut lists = Vec::new();
    for tlas in [true, false] {
        let mut r = setup(&ctx, config(ShadingModel::Stylised, DebugView::None, (160, 90)), &world, &reg);
        r.set_cell_tlas_enabled(tlas);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, cam, post, true));
        lists.push(r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").instances);
    }
    assert_eq!(lists[0], lists[1], "no cell reaches the threshold: the uploaded order is the old one");
}

/// The physical model's walks (light jobs and probe rays) use the same trees: its picture stays
/// the same too.
#[test]
fn physical_picture_is_unchanged() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("physical_picture_is_unchanged") else { return };
    let (world, _patch, reg, placements, cam) = cover_scene(120);
    let frame = reg.build_gpu_frame(&world, &placements);
    let post = manual_exposure(manifold_render::EV100_UNITY + 12.0);
    let mut imgs = Vec::new();
    for tlas in [true, false] {
        let mut r = setup(&ctx, config(ShadingModel::Physical, DebugView::None, (256, 144)), &world, &reg);
        r.set_cell_tlas_enabled(tlas);
        let mut img = Vec::new();
        for f in 0..3 {
            img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, cam, post, f == 0)).0;
        }
        imgs.push(img);
    }
    let lit = imgs[0].as_chunks::<4>().0.iter().filter(|p| p[0] as u32 + p[1] as u32 + p[2] as u32 > 30).count();
    assert!(lit > 256 * 144 / 4, "the frame is exposed ({lit} lit px)");
    let differing = imgs[0].as_chunks::<4>().0.iter().zip(imgs[1].as_chunks::<4>().0).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 0, "physical picture pixels that differ between the BVH walk and the linear scan");
}

/// Frame times with and without the instance BVHs (printed; run with `--ignored --nocapture`).
#[test]
#[ignore = "timing measurement: run alone on an idle GPU"]
fn measure_frame_times() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("measure_frame_times") else { return };
    for (per_cell, label) in [(220usize, "220 tufts per cell, 12 cells"), (40, "40 tufts per cell, 12 cells")] {
        let (world, _patch, reg, placements, cam) = cover_scene(per_cell);
        let frame = reg.build_gpu_frame(&world, &placements);
        let post = PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() };
        for tlas in [false, true] {
            let mut r = setup(&ctx, config(ShadingModel::Stylised, DebugView::None, (1920, 1080)), &world, &reg);
            r.set_cell_tlas_enabled(tlas);
            r.set_gpu_timing(true);
            let mut samples = Vec::new();
            for f in 0..90 {
                let view = low_camera(cam);
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, view, post, f == 0));
                if f >= 20
                    && let Some(t) = r.gpu_pass_ms()
                {
                    samples.push(t);
                }
            }
            let summary = summarize_pass_timings(&samples);
            let ms = |id: PassId| summary.passes.iter().find(|(p, _)| *p == id).map_or(0.0, |(_, s)| s.median);
            println!(
                "issue 125 [{label}] instance BVH {}: G-buffer {:.2} ms, light {:.2} ms (medians of {} frames, \
                 1920x1080 traced, stylised High)",
                if tlas { "on " } else { "off" },
                ms(PassId::Gbuffer),
                ms(PassId::Light),
                samples.len()
            );
        }
    }
}
