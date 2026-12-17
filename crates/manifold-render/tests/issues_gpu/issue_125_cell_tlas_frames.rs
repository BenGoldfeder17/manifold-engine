//! Issue 125 (GPU), across frames: a crowded cell's instance BVH is reused while its boxes stay
//! the same, also when cells before it in the instance list gain or lose instances (an NPC
//! changing cell, an extra mesh culled), which moves the crowded cell's run in the list. Every
//! frame's G-buffer must match the linear scan.

use crate::foliage_scene::{open_yard, registry_with};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::Rng;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::Pose;
use manifold_render::test_support::{gpu_context_or_skip, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferReadback, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode,
};

/// A grass tuft: a thin 6 cm x 6 cm x 16 cm box.
fn tuft(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.015, -0.015, 0.0], [0.015, 0.015, 0.08], [0.25, 0.55, 0.2, 1.0], 0.8, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 0.08)
}

/// Surface, cell, distance and position bits, and the hit instance's transform rows and triangle
/// (`None` for an index past the uploaded list).
type HitKey = (u32, u32, u32, [u32; 3], Option<Option<([u32; 4], [u32; 4], u32)>>);

fn hit_key(gb: &GBufferReadback, s: &GBufferSample) -> HitKey {
    let mesh = s.mesh_hit().map(|(inst, tri)| {
        gb.instances.get(inst as usize).map(|i| (i.c2l_row0.map(f32::to_bits), i.c2l_row1.map(f32::to_bits), tri))
    });
    (s.surf, s.cell, s.t.to_bits(), s.pos.map(f32::to_bits), mesh)
}

#[test]
fn reused_trees_stay_right_when_earlier_cells_change() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("reused_trees_stay_right_when_earlier_cells_change") else { return };
    let (world, patch) = open_yard(10, 10, 10.0);
    let reg = registry_with(vec![tuft("tuft")]);
    let mut rng = Rng::new(0x125_F4A3);
    // The crowded block: 60 tufts in each cell of a 4 x 3 block ahead of the camera.
    let mut crowded = Vec::new();
    for cx in 3..7 {
        for cy in 4..7 {
            for _ in 0..60 {
                crowded.push(MeshPlacement {
                    mesh_id: "tuft",
                    pose: Pose::new(patch.at(cx, cy), 0.03 + rng.f32() * 0.94, 0.03 + rng.f32() * 0.94, rng.f32()),
                    scale: 0.7 + rng.f32() * 0.8,
                    ..Default::default()
                });
            }
        }
    }
    // Sparse cells that come before crowded ones in the instance list: cell (0, 0) before all of
    // them, and (8, 4) between the block's first row and its second.
    let (early, between) = (patch.at(0, 0), patch.at(8, 4));
    assert!(early < patch.at(3, 4) && patch.at(6, 4) < between && between < patch.at(3, 5));
    let sparse = |cell: u32, n: usize| -> Vec<MeshPlacement<'static>> {
        (0..n)
            .map(|k| MeshPlacement {
                mesh_id: "tuft",
                pose: Pose::new(cell, 0.15 + 0.13 * k as f32, 0.5, 0.0),
                ..Default::default()
            })
            .collect()
    };
    let cam = Camera {
        cell: patch.at(1, 5),
        pos: [0.5, 0.5, 0.09],
        yaw: 0.0,
        pitch: -0.01,
        fov_y: 62.0_f32.to_radians(),
        ..Camera::default()
    };
    let config = RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (320, 180),
        quality: RayQuality::High,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let post = PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() };
    let mut renderers = [true, false].map(|tlas| {
        let mut r = renderer_for(&ctx, config);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        r.set_cell_tlas_enabled(tlas);
        r
    });

    // (tufts in the early cell, tufts in the in-between cell) per frame.
    let steps = [(3usize, 2usize), (2, 2), (5, 0), (5, 4), (0, 1), (4, 3)];
    for (f, &(n_early, n_between)) in steps.iter().enumerate() {
        let mut placements = sparse(early, n_early);
        placements.extend(sparse(between, n_between));
        placements.extend(crowded.iter().cloned());
        let frame = reg.build_gpu_frame(&world, &placements);
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post,
            reset_history: f == 0,
            ..FrameScene::default()
        };
        let gbs = renderers.each_mut().map(|r| {
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer")
        });
        let (on, off) = (&gbs[0], &gbs[1]);
        let mesh_px = off.samples.iter().filter(|s| s.mesh_hit().is_some()).count();
        assert!(mesh_px > 2_000, "frame {f}: the tufts cover {mesh_px} px");
        let differing = on.samples.iter().zip(&off.samples).filter(|(a, b)| hit_key(on, a) != hit_key(off, b)).count();
        assert_eq!(
            differing, 0,
            "frame {f} ({n_early} + {n_between} tufts before crowded cells): G-buffer samples that differ between \
             the reused instance BVHs and the linear scan"
        );
    }
    // The crowded boxes never changed: built once, reused on every later frame.
    assert_eq!(renderers[0].cell_tlas_counts(), (1, steps.len() as u64 - 1), "(builds, reuses)");
}
