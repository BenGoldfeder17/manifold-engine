//! Issue 161 (GPU): alpha-card tree crowns are walked through direction-ordered BVHs. The picture
//! must not change, and rays through the crowns must do less work.

use crate::foliage_scene::open_yard;
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, INST_FLAG_ORDERED_BVH, MeshGpuFrame, MeshImportOptions, load_gltf_bytes_with_options,
};
use manifold_core::builder::Patch;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::{Pose, World};
use manifold_render::test_support::{gpu_context_or_skip, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferReadback, GBufferSample, GpuContext, PassId, QualityPreset, RayQuality, RenderConfig,
    Renderer, ShadingModel, UpscaleMode, summarize_pass_timings,
};

/// A registry holding the realism kit's first tree at `profile`, its BVH ordered or not.
fn tree_registry(profile: KitProfile, ordered: bool) -> AssetRegistry {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate trees");
    let entry = manifest.meshes.iter().find(|m| m.name == "kit_tree_00").expect("kit_tree_00");
    let import = MeshImportOptions::real_scale().keep_origin().with_texture_size(1024);
    let mesh = load_gltf_bytes_with_options("tree", sink.files.get(&entry.file).unwrap(), &import).expect("import");
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    if !ordered {
        reg.set_ordered_bvh("tree", Some(false)).unwrap();
    }
    reg
}

/// A yard with a grove of nine trees, and two cameras looking at it from opposite sides.
fn grove() -> (World, Patch, Vec<MeshPlacement<'static>>, [Camera; 2]) {
    let (world, patch) = open_yard(16, 16, 14.0);
    let mut placements = Vec::new();
    for (k, (x, y)) in [(6, 6), (8, 6), (10, 6), (6, 8), (8, 8), (10, 8), (6, 10), (8, 10), (10, 10)].iter().enumerate()
    {
        placements.push(MeshPlacement {
            mesh_id: "tree",
            pose: Pose::new(patch.at(*x, *y), 0.5, 0.5, 0.7 * k as f32),
            ..Default::default()
        });
    }
    let cam = |x: u32, yaw: f32| Camera {
        cell: patch.at(x, 8),
        pos: [0.5, 0.5, 1.6],
        yaw,
        pitch: 0.22,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, patch, placements, [cam(2, 0.0), cam(14, std::f32::consts::PI)])
}

fn config(debug_view: DebugView, size: (u32, u32)) -> RenderConfig {
    RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        quality: RayQuality::High,
        debug_view,
        ..RenderConfig::default()
    }
}

fn setup(ctx: &GpuContext, cfg: RenderConfig, world: &World, reg: &AssetRegistry) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    r
}

fn scene<'a>(world: &'a World, frame: &'a MeshGpuFrame, cam: Camera, reset: bool) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera: cam,
        meshes: Some(frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() },
        reset_history: reset,
        ..FrameScene::default()
    }
}

/// Where a sample's ray ended (the triangle is left out: two cards that cross can be hit at the
/// same distance, and which of the two wins may depend on the visiting order).
fn hit_key(gb: &GBufferReadback, s: &GBufferSample) -> (u32, u32, u32, [u32; 3], Option<[u32; 4]>) {
    let inst = s.mesh_hit().map(|(inst, _)| gb.instances[inst as usize].c2l_row0.map(f32::to_bits));
    (s.surf, s.cell, s.t.to_bits(), s.pos.map(f32::to_bits), inst)
}

#[test]
fn picture_is_unchanged_and_crown_rays_do_less_work() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("picture_is_unchanged_and_crown_rays_do_less_work") else { return };
    let (world, _patch, placements, cams) = grove();
    let regs = [tree_registry(KitProfile::Quick, true), tree_registry(KitProfile::Quick, false)];
    let frames: Vec<MeshGpuFrame> = regs.iter().map(|r| r.build_gpu_frame(&world, &placements)).collect();
    assert!(frames[0].instances.iter().all(|i| i.meta[2] & INST_FLAG_ORDERED_BVH != 0));
    assert!(frames[1].instances.iter().all(|i| i.meta[2] & INST_FLAG_ORDERED_BVH == 0));

    for cam in cams {
        // 1. Same G-buffer and picture.
        let mut shots = Vec::new();
        for (reg, frame) in regs.iter().zip(&frames) {
            let mut r = setup(&ctx, config(DebugView::None, (320, 180)), &world, reg);
            let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, frame, cam, true)).0;
            shots.push((img, r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer")));
        }
        let ((img_on, gb_on), (img_off, gb_off)) = (&shots[0], &shots[1]);
        let crown_px = gb_on.samples.iter().filter(|s| s.mesh_hit().is_some()).count();
        assert!(crown_px > 6_000, "the trees cover {crown_px} px");
        let moved = gb_on.samples.iter().zip(&gb_off.samples).filter(|(a, b)| hit_key(gb_on, a) != hit_key(gb_off, b));
        assert_eq!(moved.count(), 0, "primary hits that moved");
        let n_px = img_on.len() / 4;
        let differing =
            img_on.as_chunks::<4>().0.iter().zip(img_off.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
        assert!(
            differing * 500 <= n_px,
            "{differing} of {n_px} picture pixels differ (equal-distance card crossings only)"
        );

        // 2. Fewer loop iterations in the mesh states.
        let mut reports = Vec::new();
        for (reg, frame) in regs.iter().zip(&frames) {
            let mut r = setup(&ctx, config(DebugView::WalkCost, (320, 180)), &world, reg);
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, frame, cam, true));
            reports.push(r.read_walk_cost(&ctx.device, &ctx.queue));
        }
        let (on, off) = (&reports[0], &reports[1]);
        println!(
            "issue 161 walk cost per pixel (yaw {:.2}): G-buffer mesh iterations {:.2} ordered vs {:.2} fixed order; \
             light iterations {:.2} vs {:.2}",
            cam.yaw, on.gbuffer_mesh_iterations, off.gbuffer_mesh_iterations, on.light_iterations, off.light_iterations
        );
        assert!(
            on.gbuffer_mesh_iterations < off.gbuffer_mesh_iterations,
            "ordered {:.3} vs fixed {:.3} G-buffer mesh iterations",
            on.gbuffer_mesh_iterations,
            off.gbuffer_mesh_iterations
        );
        assert!(on.light_iterations < off.light_iterations, "light iterations did not drop");
    }
}

/// Frame times with the kit's full-size trees, ordered and not (printed; run with
/// `--ignored --nocapture`).
#[test]
#[ignore = "timing measurement: run alone on an idle GPU"]
fn measure_frame_times() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("measure_frame_times") else { return };
    let (world, _patch, placements, cams) = grove();
    for ordered in [false, true] {
        let reg = tree_registry(KitProfile::Full, ordered);
        let frame = reg.build_gpu_frame(&world, &placements);
        for cam in cams {
            let mut r = setup(&ctx, config(DebugView::None, (1920, 1080)), &world, &reg);
            r.set_gpu_timing(true);
            let mut samples = Vec::new();
            for f in 0..90 {
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, cam, f == 0));
                if f >= 20
                    && let Some(t) = r.gpu_pass_ms()
                {
                    samples.push(t);
                }
            }
            let summary = summarize_pass_timings(&samples);
            let ms = |id: PassId| summary.passes.iter().find(|(p, _)| *p == id).map_or(0.0, |(_, s)| s.median);
            println!(
                "issue 161 [nine full kit trees, yaw {:.2}] {}: G-buffer {:.2} ms, light {:.2} ms ({} tris and {} nodes \
                 in the frame; medians of {} frames, 1920x1080 traced, stylised High)",
                cam.yaw,
                if ordered { "ordered BVH    " } else { "fixed-order BVH" },
                ms(PassId::Gbuffer),
                ms(PassId::Light),
                frame.tri_count(),
                frame.node_count(),
                samples.len()
            );
        }
    }
}
