//! Issue 97 (GPU): an opacity below 1 is a stochastic cut-out for camera rays whose pattern
//! changes every frame. Through TSR it must settle into a steady blend of the mesh and what is
//! behind it, not stay a flickering dither. Measured here, and documented as measured: TSR gets
//! the mix right and holds it still, but leaves a fixed fine grain (about half the per-pixel
//! spread of the raw dither). Here the box's visible face is in shadow and the sky behind it is
//! bright, so the blend shows as brightness.

use crate::foliage_scene::{open_yard, registry_with};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::Pose;
use manifold_render::test_support::{gpu_context_or_skip, renderer_for};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
};

fn red_box(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.6, -0.6, 0.0], [0.6, 0.6, 1.2], [0.9, 0.08, 0.06, 1.0], 0.9, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 1.2)
}

/// How a half-opaque box looks after many frames: `mean` is how far each pixel sits from the
/// background toward the opaque box (0..1, averaged over the box), `spread` its standard
/// deviation across the box, `flicker` the mean change of that share between the last two frames.
#[derive(Debug)]
struct Blend {
    mean: f32,
    spread: f32,
    flicker: f32,
}

#[test]
fn half_opacity_settles_into_a_steady_blend_under_tsr() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("half_opacity_settles_into_a_steady_blend_under_tsr") else { return };
    let (world, patch) = open_yard(12, 12, 10.0);
    let reg = registry_with(vec![red_box("box")]);
    let cam = Camera {
        cell: patch.at(3, 6),
        pos: [0.5, 0.5, 1.0],
        yaw: 0.0,
        pitch: -0.12,
        fov_y: 50.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = Pose::new(patch.at(6, 6), 0.5, 0.5, 0.0);
    const FRAMES: u32 = 48;
    let (ow, oh) = (256usize, 144usize);

    let measure = |upscale_mode: UpscaleMode, quality_preset: QualityPreset| -> Blend {
        let cfg = RenderConfig {
            shading: ShadingModel::Stylised,
            upscale_mode,
            quality_preset,
            output_size: (ow as u32, oh as u32),
            quality: RayQuality::Low,
            debug_view: DebugView::None,
            ..RenderConfig::default()
        };
        // The last two pictures of `FRAMES` with the box at `opacity`, and the last G-buffer.
        let run = |opacity: f32| {
            let mut r = renderer_for(&ctx, cfg);
            r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
            r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
            let frame =
                reg.build_gpu_frame(&world, &[MeshPlacement { mesh_id: "box", pose, opacity, ..Default::default() }]);
            let scene = |first: bool| FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() },
                reset_history: first,
                ..FrameScene::default()
            };
            let mut shots = Vec::new();
            for f in 0..FRAMES {
                shots.push(r.render_to_rgba8(&ctx.device, &ctx.queue, &scene(f == 0)).0);
            }
            let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
            let last = shots.pop().unwrap();
            (shots.pop().unwrap(), last, gb)
        };
        let (_, solid, gb_solid) = run(1.0);
        let (_, empty, _) = run(0.0);
        let (half_prev, half, _) = run(0.5);

        // Output pixels at least two pixels inside the box's silhouette.
        let (rw, rh) = (gb_solid.width as usize, gb_solid.height as usize);
        let box_at = |x: i32, y: i32| {
            x >= 0 && y >= 0 && (x as usize) < ow && (y as usize) < oh && {
                let (gx, gy) = (x as usize * rw / ow, y as usize * rh / oh);
                gb_solid.samples[gy * rw + gx].surf == GBufferSample::SURF_MESH
            }
        };
        let inside =
            |x: usize, y: usize| (-2i32..=2).all(|dy| (-2i32..=2).all(|dx| box_at(x as i32 + dx, y as i32 + dy)));
        // Brightness in linear light (the pictures are sRGB-encoded).
        let lin = |c: u8| {
            let c = c as f32 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        let key = |img: &[u8], i: usize| lin(img[i * 4]) + lin(img[i * 4 + 1]) + lin(img[i * 4 + 2]);
        let (mut shares, mut flicker) = (Vec::new(), 0.0f32);
        for y in 0..oh {
            for x in 0..ow {
                let i = y * ow + x;
                let (s, e) = (key(&solid, i), key(&empty, i));
                if !inside(x, y) || (s - e).abs() < 0.3 {
                    continue;
                }
                shares.push((key(&half, i) - e) / (s - e));
                flicker += (key(&half, i) - key(&half_prev, i)).abs() / (s - e).abs();
            }
        }
        assert!(shares.len() > 1_000, "{upscale_mode:?} {quality_preset:?}: {} box pixels", shares.len());
        let n = shares.len() as f32;
        let mean = shares.iter().sum::<f32>() / n;
        let spread = (shares.iter().map(|b| (b - mean) * (b - mean)).sum::<f32>() / n).sqrt();
        let blend = Blend { mean, spread, flicker: flicker / n };
        println!("issue 97 opacity 0.5 through {upscale_mode:?} {quality_preset:?} after {FRAMES} frames: {blend:.3?}");
        blend
    };

    // The raw dither: half the pixels show the box and half the background, swapping every frame.
    let dither = measure(UpscaleMode::Bilinear, QualityPreset::NativeAA);
    assert!(dither.spread > 0.4 && dither.flicker > 0.4, "the single-frame picture is a dither: {dither:?}");
    for preset in [QualityPreset::NativeAA, QualityPreset::Quality] {
        let tsr = measure(UpscaleMode::TsrRcas, preset);
        assert!((0.4..=0.65).contains(&tsr.mean), "{preset:?}: the blend is {:.3} of the box", tsr.mean);
        assert!(tsr.flicker < 0.08, "{preset:?}: the blend still flickers ({:.3} a frame)", tsr.flicker);
        // Measured: about 0.25 against 0.49 for the dither (a fine fixed grain remains).
        assert!(tsr.spread < 0.65 * dither.spread, "{preset:?}: grain {:.3} vs {:.3}", tsr.spread, dither.spread);
    }
}
