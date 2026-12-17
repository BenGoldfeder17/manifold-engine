//! Issue 97 (GPU): a placement's tint multiplies its base colour, and an opacity below 1 lets a
//! matching share of camera rays through.

use crate::foliage_scene::{open_yard, registry_with};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::Pose;
use manifold_render::test_support::{gpu_context_or_skip, render_frames, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

fn grey_box(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.6, -0.6, 0.0], [0.6, 0.6, 1.2], [0.8, 0.8, 0.8, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 1.2)
}

#[test]
fn tint_and_opacity_show_on_screen() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("tint_and_opacity_show_on_screen") else { return };
    let (world, patch) = open_yard(12, 12, 10.0);
    let reg = registry_with(vec![grey_box("box")]);
    let cam = Camera {
        cell: patch.at(2, 6),
        pos: [0.5, 0.5, 1.2],
        yaw: 0.0,
        pitch: -0.15,
        fov_y: 60.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = Pose::new(patch.at(6, 6), 0.5, 0.5, 0.0);

    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let cfg = RenderConfig {
            shading,
            upscale_mode: UpscaleMode::Bilinear,
            quality_preset: QualityPreset::NativeAA,
            output_size: (256, 144),
            quality: RayQuality::Low,
            debug_view: DebugView::Albedo,
            ..RenderConfig::default()
        };
        let mut r = renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let mut shot = |tint: [f32; 3], opacity: f32, frames: u32| {
            let frame = reg.build_gpu_frame(
                &world,
                &[MeshPlacement { mesh_id: "box", pose, tint, opacity, ..Default::default() }],
            );
            let mut hits = Vec::new();
            let mut img = Vec::new();
            for f in 0..frames {
                img = render_frames(&ctx, &mut r, 1, |_| FrameScene {
                    world: Some(&world),
                    camera: cam,
                    meshes: Some(&frame),
                    sky: world.meta.sky,
                    fog_density: 0.0,
                    post: PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() },
                    reset_history: f == 0,
                    ..FrameScene::default()
                });
                let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
                hits.push(gb.samples.iter().map(|s| s.surf == GBufferSample::SURF_MESH).collect::<Vec<bool>>());
            }
            (img, hits)
        };

        let (img_plain, plain) = shot([1.0; 3], 1.0, 1);
        let box_px: Vec<usize> = plain[0].iter().enumerate().filter(|&(_, &h)| h).map(|(i, _)| i).collect();
        assert!(box_px.len() > 800, "{shading:?}: the box covers {} px", box_px.len());
        let mean_rgb = |img: &[u8]| {
            let mut s = [0.0f64; 3];
            for &i in &box_px {
                for k in 0..3 {
                    s[k] += img[i * 4 + k] as f64 / 255.0;
                }
            }
            s.map(|v| v / box_px.len() as f64)
        };
        let base = mean_rgb(&img_plain);

        // Tint: red stays, green and blue drop to about the tint's share (the albedo view shows
        // the sRGB-encoded base colour the tint multiplies).
        let (img_red, red_hits) = shot([1.0, 0.5, 0.25], 1.0, 1);
        assert_eq!(red_hits[0], plain[0], "{shading:?}: a tint does not change what the camera hits");
        let red = mean_rgb(&img_red);
        println!("issue 97 {shading:?}: albedo plain {base:.3?}, tinted {red:.3?}");
        assert!((red[0] / base[0] - 1.0).abs() < 0.03, "{shading:?}: red {:.3} vs {:.3}", red[0], base[0]);
        assert!((red[1] / base[1] - 0.5).abs() < 0.05, "{shading:?}: green ratio {:.3}", red[1] / base[1]);
        assert!((red[2] / base[2] - 0.25).abs() < 0.05, "{shading:?}: blue ratio {:.3}", red[2] / base[2]);

        // Opacity: the share of box pixels the camera still hits follows the opacity, and the
        // pattern changes from frame to frame (so the upscaler averages it to translucency).
        for opacity in [0.25f32, 0.5, 0.75] {
            let (_, hits) = shot([1.0; 3], opacity, 8);
            let share = |h: &Vec<bool>| box_px.iter().filter(|&&i| h[i]).count() as f32 / box_px.len() as f32;
            let outside = hits.iter().all(|h| h.iter().enumerate().all(|(i, &hit)| !hit || plain[0][i]));
            assert!(outside, "{shading:?}: no hit outside the box's silhouette");
            let per_frame: Vec<f32> = hits.iter().map(share).collect();
            println!("issue 97 {shading:?}: opacity {opacity} -> hit share per frame {per_frame:.3?}");
            for s in &per_frame {
                assert!((s - opacity).abs() < 0.05, "{shading:?}: opacity {opacity}: share {s:.3}");
            }
            // Over 8 frames each pixel is hit about `opacity` of the time: nearly every pixel is
            // both hit at least once and passed at least once.
            let mixed = box_px.iter().filter(|&&i| hits.iter().any(|h| h[i]) && hits.iter().any(|h| !h[i])).count()
                as f32
                / box_px.len() as f32;
            assert!(mixed > 0.85, "{shading:?}: opacity {opacity}: only {mixed:.3} of pixels vary over 8 frames");
        }
    }
}
