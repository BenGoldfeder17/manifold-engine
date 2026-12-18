//! Issue 97 (GPU): a placement's tint multiplies its base colour, and an opacity below 1 lets a
//! matching share of camera rays through. A tint above 1 is clamped after the base texture is
//! multiplied in, on the GPU and in the CPU reference integrator alike.

use crate::foliage_scene::{open_yard, registry_with};
use manifold_assets::math::linear_to_srgb;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshNode, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_render::reference::{
    EngineUnits, RefCamera, RefConfig, RefCrop, RefEnvironment, RefPose, ref_scene_from_pose, render_reference,
};
use manifold_render::test_support::{
    gpu_context_or_skip, manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
    ev100_to_exposure,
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

const TINT_W: u32 = 128;
const TINT_H: u32 = 72;
const TINT_PLATE_Z: f32 = 0.5;
/// Red tinted 1.5 (above 1), green and blue untinted.
const TINT_ABOVE_ONE: [f32; 3] = [1.5, 1.0, 1.0];

/// A horizontal plate of colour 0.9 (sRGB) with a flat 0.6 (sRGB) base texture, tinted by
/// `TINT_ABOVE_ONE`, in an open-sky room under a black sky and a sun 60 degrees up. Red is 0.9 x 1.5
/// = 1.35 before the texture and 0.81 after it: clamping before the texture gives 0.6, after it
/// 0.81.
fn tint_scene() -> (World, u32, SkySettings, AssetRegistry) {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, 200, 200, mat::SKY, false, 0);
    wb.open_boundary(&room);
    let el = 60.0f32.to_radians();
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [el.cos(), 0.0, el.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue97_tint_above_one".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let tex = [153u8, 153, 153, 255].repeat(256 * 256);
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    let (lo, hi) = (0.05f32, 0.95f32);
    pb.add_quad_uv(
        [
            [lo, lo, TINT_PLATE_Z],
            [hi, lo, TINT_PLATE_Z],
            [hi, hi, TINT_PLATE_Z],
            [lo, hi, TINT_PLATE_Z],
        ],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        [0.0, 0.0, 1.0],
        [0.9, 0.9, 0.9, 1.0],
        1.0,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let plate = MeshAsset::finish_full_with_options(
        "tinted_plate",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        vec![tex],
        MeshImportOptions::scale(1.0).keep_origin(),
    );
    let v = (linear_to_srgb(0.01) * 255.0).round() as u8;
    let mut dark = MaterialOverride::new(AtlasImage { width: 4, height: 4, rgba: [v, v, v, 255].repeat(16) });
    dark.orm = Some(AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) });
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(200, dark).expect("dark");
    reg.add_mesh(plate, false).expect("plate");
    (world, room.at(1, 1), sky, reg)
}

fn tint_camera(cell: u32) -> Camera {
    Camera { cell, pos: [0.5, 0.5, TINT_PLATE_Z + 0.5], yaw: 0.0, pitch: -1.5, ..Camera::default() }
}

fn tint_placement(cell: u32) -> [MeshPlacement<'static>; 1] {
    [MeshPlacement {
        mesh_id: "tinted_plate",
        pose: Pose::new(cell, 0.0, 0.0, 0.0),
        tint: TINT_ABOVE_ONE,
        ..Default::default()
    }]
}

#[test]
fn a_tint_above_one_is_clamped_after_the_texture_on_the_gpu_and_in_the_reference() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) =
        physical_context_or_skip("a_tint_above_one_is_clamped_after_the_texture_on_the_gpu_and_in_the_reference")
    else {
        return;
    };
    let (world, cell, sky, reg) = tint_scene();
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let frame = reg.build_gpu_frame(&world, &tint_placement(cell));

    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (TINT_W, TINT_H),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let ev100 = 14.0;
    let _ = render_frames(&ctx, &mut r, 8, |reset| FrameScene {
        world: Some(&world),
        camera: tint_camera(cell),
        meshes: Some(&frame),
        sky,
        fog_density: 0.0,
        post: manual_exposure(ev100),
        reset_history: reset,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(&ctx, &r);
    let (rw, rh) = r.render_size();
    let p_exp = ev100_to_exposure(ev100);
    let mut gpu = [0.0f64; 3];
    let mut n = 0usize;
    for y in (rh / 2 - 6)..(rh / 2 + 6) {
        for x in (rw / 2 - 6)..(rw / 2 + 6) {
            let c = lin[(y * rw + x) as usize];
            for k in 0..3 {
                gpu[k] += f64::from(c[k]) / f64::from(p_exp);
            }
            n += 1;
        }
    }
    let gpu = gpu.map(|s| s / n as f64);

    let cam = tint_camera(cell);
    let pose = RefPose {
        world: &world,
        cells: &cells,
        meshes: Some(&frame),
        registry: &reg,
        camera: cam,
        sky,
        dynamic_lights: &[],
        light_color: [1.0; 3],
        time_secs: 0.0,
    };
    let tr = ref_scene_from_pose(&pose, RefEnvironment::Black, &EngineUnits::default()).expect("translate");
    let (w, h) = (48u32, 27u32);
    let img = render_reference(
        &tr.scene,
        &RefCamera::new(cam, w, h),
        RefCrop::full(w, h),
        &RefConfig { spp: 8, max_bounces: 0, threads: 2, ..RefConfig::default() },
    )
    .expect("render");
    let mut reference = [0.0f64; 3];
    let mut m = 0usize;
    for y in (h / 2 - 4)..(h / 2 + 4) {
        for x in (w / 2 - 4)..(w / 2 + 4) {
            let c = img.radiance[(y * w + x) as usize];
            for k in 0..3 {
                reference[k] += f64::from(c[k]);
            }
            m += 1;
        }
    }
    let reference = reference.map(|s| s / m as f64);

    // Red over green: the lighting cancels. With the clamp after the texture red is about 2.5 times
    // green (0.81 against 0.54 sRGB); clamping first would give about 1.3 (0.6 against 0.54).
    let gpu_rg = gpu[0] / gpu[1];
    let ref_rg = reference[0] / reference[1];
    println!(
        "issue 97 tint above 1: GPU {gpu:.0?}, reference {reference:.0?} cd/m2; red / green {gpu_rg:.3} / {ref_rg:.3}"
    );
    assert!(gpu_rg > 2.0, "GPU: red is clamped after the texture ({gpu_rg:.3})");
    assert!((ref_rg / gpu_rg - 1.0).abs() < 0.08, "reference red / green {ref_rg:.3} against the GPU's {gpu_rg:.3}");
}
