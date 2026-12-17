//! Issue 161 (GPU), second half: an alpha-card tree's ordered BVH has copies whose boxes are
//! clipped to the opaque parts of its cards, used at cut-out levels 0 and 1, and copies with full
//! boxes, used by instances the physical model draws at coarser cut-out levels. Both must give
//! the hits of the plain BVH, and the clipped copies must save work over the merely ordered ones.

use crate::foliage_scene::open_yard;
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, INST_FLAG_CLIPPED_BVH, INST_FLAG_ORDERED_BVH, MeshGpuFrame, MeshImportOptions,
    load_gltf_bytes_with_options,
};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::{Pose, World};
use manifold_render::test_support::{gpu_context_or_skip, manual_exposure, physical_context_or_skip, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferReadback, GBufferSample, GpuContext, PassId, QualityPreset, RayQuality, RenderConfig,
    Renderer, ShadingModel, UpscaleMode, summarize_pass_timings,
};

/// The BVH layouts compared.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    /// Sixteen copies, clipped and full (the default for the kit tree).
    Clipped,
    /// Eight ordered copies: a pool budget too small for sixteen.
    Ordered,
    /// One fixed-order tree.
    Plain,
}

fn tree_registry(layout: Layout, profile: KitProfile) -> AssetRegistry {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate trees");
    let entry = manifest.meshes.iter().find(|m| m.name == "kit_tree_00").expect("kit_tree_00");
    let import = MeshImportOptions::real_scale().keep_origin().with_texture_size(1024);
    let mesh = load_gltf_bytes_with_options("tree", sink.files.get(&entry.file).unwrap(), &import).expect("import");
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    match layout {
        Layout::Clipped => {}
        Layout::Ordered => {
            // Room in the pool's node budget for eight copies of the tree, not sixteen.
            let n = reg.mesh("tree").unwrap().rest_bvh_ref().unwrap().nodes.len();
            reg.set_mesh_pool_budget((n * 8).div_ceil(3) + 16);
        }
        Layout::Plain => reg.set_ordered_bvh("tree", Some(false)).unwrap(),
    }
    reg
}

/// Nine trees and a camera looking into them.
fn grove() -> (World, Vec<MeshPlacement<'static>>, Camera) {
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
    let cam = Camera {
        cell: patch.at(3, 8),
        pos: [0.5, 0.5, 1.6],
        yaw: 0.0,
        pitch: 0.22,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    (world, placements, cam)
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

fn setup(ctx: &GpuContext, cfg: RenderConfig, world: &World, reg: &AssetRegistry) -> Renderer {
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, reg);
    r
}

fn scene<'a>(world: &'a World, frame: &'a MeshGpuFrame, cam: Camera, post: PostEffectsState) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera: cam,
        meshes: Some(frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: true,
        ..FrameScene::default()
    }
}

/// Where a sample's ray ended (not which of two crossing cards at the same distance won).
fn hit_key(gb: &GBufferReadback, s: &GBufferSample) -> (u32, u32, u32, [u32; 3], Option<[u32; 4]>) {
    let inst = s.mesh_hit().map(|(inst, _)| gb.instances[inst as usize].c2l_row0.map(f32::to_bits));
    (s.surf, s.cell, s.t.to_bits(), s.pos.map(f32::to_bits), inst)
}

/// Physical model: at cut-out level 0 (clipped copies) and at level 3 (full copies) the primary
/// hits are those of the plain BVH.
#[test]
fn physical_hits_match_at_fine_and_coarse_cutout_levels() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("physical_hits_match_at_fine_and_coarse_cutout_levels") else { return };
    let (world, placements, cam) = grove();
    let regs = [
        tree_registry(Layout::Clipped, KitProfile::Quick),
        tree_registry(Layout::Plain, KitProfile::Quick),
    ];
    let frames: Vec<MeshGpuFrame> = regs.iter().map(|r| r.build_gpu_frame(&world, &placements)).collect();
    let both = INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH;
    assert!(frames[0].instances.iter().all(|i| i.meta[2] & both == both));
    assert!(frames[1].instances.iter().all(|i| i.meta[2] & both == 0));
    let post = manual_exposure(manifold_render::EV100_UNITY + 12.0);
    for level in [0u32, 3] {
        let mut shots = Vec::new();
        for (reg, frame) in regs.iter().zip(&frames) {
            let mut r = setup(&ctx, config(ShadingModel::Physical, DebugView::None, (256, 144)), &world, reg);
            r.set_cutout_level_override(Some(level));
            let img = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, frame, cam, post)).0;
            shots.push((img, r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer")));
        }
        let ((img_on, gb_on), (img_off, gb_off)) = (&shots[0], &shots[1]);
        let crown_px = gb_on.samples.iter().filter(|s| s.mesh_hit().is_some()).count();
        assert!(crown_px > 3_000, "level {level}: the trees cover {crown_px} px");
        let moved =
            gb_on.samples.iter().zip(&gb_off.samples).filter(|(a, b)| hit_key(gb_on, a) != hit_key(gb_off, b)).count();
        assert_eq!(moved, 0, "level {level}: primary hits that moved");
        let n_px = img_on.len() / 4;
        let differing =
            img_on.as_chunks::<4>().0.iter().zip(img_off.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
        assert!(differing * 100 <= n_px, "level {level}: {differing} of {n_px} picture pixels differ");
    }
}

/// Stylised walk cost through the crowns: clipped copies under ordered ones under the plain tree.
#[test]
fn clipped_copies_save_walk_iterations() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("clipped_copies_save_walk_iterations") else { return };
    let (world, placements, cam) = grove();
    let post = PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() };
    let mut reports = Vec::new();
    for layout in [Layout::Clipped, Layout::Ordered, Layout::Plain] {
        let reg = tree_registry(layout, KitProfile::Quick);
        let frame = reg.build_gpu_frame(&world, &placements);
        let flags = frame.instances[0].meta[2] & (INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH);
        let expect = match layout {
            Layout::Clipped => INST_FLAG_ORDERED_BVH | INST_FLAG_CLIPPED_BVH,
            Layout::Ordered => INST_FLAG_ORDERED_BVH,
            Layout::Plain => 0,
        };
        assert_eq!(flags, expect, "{layout:?}");
        let mut r = setup(&ctx, config(ShadingModel::Stylised, DebugView::WalkCost, (320, 180)), &world, &reg);
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(&world, &frame, cam, post));
        reports.push(r.read_walk_cost(&ctx.device, &ctx.queue));
    }
    let [clipped, ordered, plain] = [&reports[0], &reports[1], &reports[2]];
    println!(
        "issue 161 walk cost per pixel: G-buffer mesh iterations {:.2} clipped, {:.2} ordered, {:.2} fixed order; \
         light iterations {:.2}, {:.2}, {:.2}",
        clipped.gbuffer_mesh_iterations,
        ordered.gbuffer_mesh_iterations,
        plain.gbuffer_mesh_iterations,
        clipped.light_iterations,
        ordered.light_iterations,
        plain.light_iterations
    );
    assert!(clipped.gbuffer_mesh_iterations < ordered.gbuffer_mesh_iterations);
    assert!(ordered.gbuffer_mesh_iterations < plain.gbuffer_mesh_iterations);
    assert!(clipped.light_iterations < ordered.light_iterations);
}

/// Frame times with the kit's full-size trees in the three layouts, stylised and physical
/// (printed; run with `--ignored --nocapture`).
#[test]
#[ignore = "timing measurement: run alone on an idle GPU"]
fn measure_frame_times() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("measure_frame_times") else { return };
    let (world, placements, cam) = grove();
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let post = match shading {
            ShadingModel::Physical => manual_exposure(manifold_render::EV100_UNITY + 12.0),
            _ => PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() },
        };
        for layout in [Layout::Plain, Layout::Ordered, Layout::Clipped] {
            let reg = tree_registry(layout, KitProfile::Full);
            let frame = reg.build_gpu_frame(&world, &placements);
            let mut r = setup(&ctx, config(shading, DebugView::None, (1920, 1080)), &world, &reg);
            r.set_gpu_timing(true);
            let mut samples = Vec::new();
            for f in 0..90 {
                let mut sc = scene(&world, &frame, cam, post);
                sc.reset_history = f == 0;
                let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &sc);
                if f >= 20
                    && let Some(t) = r.gpu_pass_ms()
                {
                    samples.push(t);
                }
            }
            let summary = summarize_pass_timings(&samples);
            let ms = |id: PassId| summary.passes.iter().find(|(p, _)| *p == id).map_or(0.0, |(_, s)| s.median);
            println!(
                "issue 161 [nine full kit trees, {shading:?}] {layout:?}: G-buffer {:.2} ms, light {:.2} ms \
                 ({} nodes in the frame; medians of {} frames, 1920x1080 traced, High)",
                ms(PassId::Gbuffer),
                ms(PassId::Light),
                frame.node_count(),
                samples.len()
            );
        }
    }
}
