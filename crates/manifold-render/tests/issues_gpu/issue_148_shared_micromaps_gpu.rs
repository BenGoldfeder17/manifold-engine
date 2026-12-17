//! Issue #148 on the GPU: cut-out cards on a shared atlas carry opacity micro-maps, and the
//! shortcut never changes a pixel (images equal those rendered with the words cleared).

use crate::foliage_scene::{frame_without_micromaps, leaf_blob_layer, open_yard};
use manifold_assets::mesh_texture::LARGE_MESH_TEX_SIZE;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshNode, PartBuilder};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::Pose;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{EV100_UNITY, FrameScene, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

/// A trunk and `cards` crossed cut-out cards, all cards on the shared layer `leaf_word`.
fn shared_leaf_tree(id: &str, cards: usize, leaf_word: u32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.08, -0.08, 0.0], [0.08, 0.08, 1.2], [0.36, 0.25, 0.16, 1.0], 0.9, 0.0);
    pb.set_shared_texture(leaf_word);
    pb.set_alpha_cutoff(0.5);
    for i in 0..cards {
        let ang = i as f32 / cards as f32 * std::f32::consts::PI;
        let (s, c) = ang.sin_cos();
        let z0 = 0.8 + 0.15 * (i % 3) as f32;
        let (r, h) = (0.7, 1.1);
        // A 2x2 grid per card, as curved foliage cards have.
        for gy in 0..2 {
            for gx in 0..2 {
                let (s0, s1) = (gx as f32 * 0.5, (gx + 1) as f32 * 0.5);
                let (t0, t1) = (gy as f32 * 0.5, (gy + 1) as f32 * 0.5);
                let p = |a: f32, t: f32| [c * r * (2.0 * a - 1.0), s * r * (2.0 * a - 1.0), z0 + h * t];
                pb.add_quad_uv(
                    [p(s0, t0), p(s1, t0), p(s1, t1), p(s0, t1)],
                    [[s0, 1.0 - t0], [s1, 1.0 - t0], [s1, 1.0 - t1], [s0, 1.0 - t1]],
                    [-s, c, 0.0],
                    [1.0; 4],
                    0.75,
                    0.0,
                );
            }
        }
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        id,
        "foliage",
        "tree",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        2.5,
    )
}

#[test]
fn shared_atlas_cards_use_micromaps_without_changing_the_image() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("shared_atlas_cards_use_micromaps_without_changing_the_image") else {
        return;
    };
    let (world, patch) = open_yard(12, 9, 8.0);

    let mut reg = AssetRegistry::empty();
    let small = reg.add_texture_layer(leaf_blob_layer(MESH_TEX_SIZE, 0x148A)).unwrap();
    let large = reg.add_large_texture_layer(leaf_blob_layer(LARGE_MESH_TEX_SIZE, 0x148B)).unwrap();
    // Two trees per atlas: none of the four owns a layer.
    for (id, word) in [("small_a", small), ("small_b", small), ("large_a", large), ("large_b", large)] {
        reg.add_mesh(shared_leaf_tree(id, 6, word), false).unwrap();
        let known = reg.mesh(id).unwrap().rest_bvh.tris.iter().filter(|t| t.uv2[2].to_bits() != 0).count();
        assert!(known >= 24, "tree '{id}' on a shared atlas has micro-map words on only {known} triangles");
    }

    let placements: Vec<MeshPlacement> = [("small_a", 5, 2), ("large_a", 6, 4), ("small_b", 7, 6), ("large_b", 8, 3)]
        .into_iter()
        .enumerate()
        .map(|(i, (id, x, y))| MeshPlacement {
            mesh_id: id,
            pose: Pose::new(patch.at(x, y), 0.5, 0.5, 0.7 * i as f32),
            ..Default::default()
        })
        .collect();
    let with = reg.build_gpu_frame(&world, &placements);
    let without = frame_without_micromaps(&with);
    assert!(with.to_flat().tris.iter().any(|t| t.uv2[2].to_bits() != 0));
    assert!(without.tris.iter().all(|t| t.uv2[2].to_bits() == 0));

    let camera = Camera {
        cell: patch.at(1, 4),
        pos: [0.5, 0.5, 1.2],
        yaw: 0.0,
        pitch: 0.05,
        fov_y: 65f32.to_radians(),
        ..Camera::default()
    };
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    for (shading, quality, level) in [
        (ShadingModel::Stylised, RayQuality::Low, None),
        (ShadingModel::Physical, RayQuality::High, None),
        (ShadingModel::Physical, RayQuality::High, Some(1)),
    ] {
        let cfg = RenderConfig {
            shading,
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (320, 180),
            ..RenderConfig::default()
        };
        let run = |frame| {
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &cells);
            r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
            r.set_cutout_level_override(level);
            render_frames(&ctx, &mut r, 1, |reset| FrameScene {
                world: Some(&world),
                camera,
                meshes: Some(frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(EV100_UNITY),
                reset_history: reset,
                ..FrameScene::default()
            })
        };
        let a = run(&with);
        let b = run(&without);
        let diffs = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(x, y)| x != y).count();
        assert_eq!(diffs, 0, "{shading:?} {quality:?} level {level:?}: {diffs} pixels differ with micro-maps");
        // The trees are in view: the image is not one flat colour.
        let first = &a[..4];
        assert!(a.as_chunks::<4>().0.iter().filter(|p| p.as_slice() != first).count() > 2000);
    }
}
