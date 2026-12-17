//! Issue #158, measured: a wire thinner than a traced pixel breaks into dots at the default shot
//! settings. Tracing at native resolution for more frames (`--preset native --sharpness 0
//! --shot-frames 32` on a game binary) helps but does not make it a line, because the temporal
//! pass rejects a feature that most frames miss. Two things do: a wire at least one traced pixel
//! across (`pixel_footprint`), and a still rendered at twice the size and scaled down.

use manifold_assets::gltf_mesh::{MeshImportOptions, MeshOrigin};
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, MeshPlacement, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{gpu_context_or_skip, render_frames, renderer_for};
use manifold_render::{FrameScene, GpuContext, QualityPreset, RenderConfig, UpscaleMode, pixel_footprint};

const W: u32 = 640;
const H: u32 = 360;
const FOV_Y: f32 = std::f32::consts::FRAC_PI_3; // 60 degrees
/// Distance from the camera to the wire, in cells (4 m).
const DIST: f32 = 2.0;

struct Line {
    /// Share of the wire's columns in which it is missing (under a quarter of its usual contrast).
    gaps: f32,
    /// Columns measured.
    columns: usize,
}

/// Renders a glowing, slightly slanted wire of `radius` cells across a dark room.
/// `scale` renders at `scale` times the size and box-filters the picture down.
fn shoot(
    ctx: &GpuContext,
    radius: f32,
    preset: QualityPreset,
    frames: u32,
    sharpness: Option<f32>,
    scale: u32,
) -> Line {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 1, 0.0, CEIL, mat::CONCRETE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta {
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let (cam_cell, wire_cell) = (room.at(0, 0), room.at(2, 0));

    let mut pb = PartBuilder::new(0);
    let n = pb.add_wire(&[[0.5, 0.1, 0.62], [0.5, 0.9, 0.70]], radius, [1.0, 1.0, 1.0, 1.0], 0.9, 2.0);
    assert_eq!(n, 16);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let asset = MeshAsset::finish_full_with_options(
        "wire",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    );
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(asset, false).unwrap();
    let placements =
        [MeshPlacement { mesh_id: "wire", pose: Pose::new(wire_cell, 0.0, 0.0, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&world, &placements);

    let mut cfg = RenderConfig {
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: preset,
        output_size: (W * scale, H * scale),
        ..RenderConfig::default()
    };
    if let Some(s) = sharpness {
        cfg.rcas_sharpness = s;
    }
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.05)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let camera =
        Camera { cell: cam_cell, pos: [0.5, 0.5, 0.66], yaw: 0.0, pitch: 0.0, fov_y: FOV_Y, ..Camera::default() };
    let rgba = render_frames(ctx, &mut r, frames, |reset| FrameScene {
        world: Some(&world),
        camera,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        reset_history: reset,
        ..FrameScene::default()
    });
    assert_eq!(rgba.len(), (W * scale * H * scale * 4) as usize);

    // The wire crosses the middle of the view: for each column it spans, its contrast is the
    // brightest pixel of a band of rows around the centre over that band's median.
    let luma = |x: u32, y: u32| {
        let mut sum = 0.0;
        for sy in 0..scale {
            for sx in 0..scale {
                let o = (((y * scale + sy) * W * scale + x * scale + sx) * 4) as usize;
                sum += 0.2126 * rgba[o] as f32 + 0.7152 * rgba[o + 1] as f32 + 0.0722 * rgba[o + 2] as f32;
            }
        }
        sum / (255.0 * (scale * scale) as f32)
    };
    let half_span = 0.36 / (DIST * (FOV_Y * 0.5).tan() * (W as f32 / H as f32)); // |y - 0.5| <= 0.36
    let (x0, x1) = (((0.5 - half_span * 0.5) * W as f32) as u32, ((0.5 + half_span * 0.5) * W as f32) as u32);
    let mut signal: Vec<f32> = Vec::new();
    for x in x0..x1 {
        let mut band: Vec<f32> = (H * 2 / 5..H * 3 / 5).map(|y| luma(x, y)).collect();
        band.sort_by(f32::total_cmp);
        signal.push(band[band.len() - 1] - band[band.len() / 2]);
    }
    let mut sorted = signal.clone();
    sorted.sort_by(f32::total_cmp);
    let usual = sorted[sorted.len() * 9 / 10];
    assert!(usual > 0.05, "the wire must be visible somewhere (contrast {usual})");
    let gaps = signal.iter().filter(|s| **s < usual * 0.25).count() as f32 / signal.len() as f32;
    Line { gaps, columns: signal.len() }
}

#[test]
fn a_sub_pixel_wire_is_dotted_and_a_pixel_wide_or_supersampled_one_is_a_line() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("a_sub_pixel_wire_is_dotted") else { return };
    // The default preset traces two thirds of the output: 240 rows here.
    let traced_rows = (H as f32 * QualityPreset::Quality.render_scale()).round() as u32;
    let pixel = pixel_footprint(DIST, FOV_Y, traced_rows);
    // A wire a third of a traced pixel across (the report's 3-4 mm wires at a few metres).
    let thin = pixel / 6.0;

    let default_shot = shoot(&ctx, thin, QualityPreset::Quality, 4, None, 1);
    let native_shot = shoot(&ctx, thin, QualityPreset::NativeAA, 32, Some(0.0), 1);
    let supersampled = shoot(&ctx, thin, QualityPreset::NativeAA, 8, Some(0.0), 3);
    let thick_default = shoot(&ctx, pixel * 0.5, QualityPreset::Quality, 4, None, 1);
    println!(
        "#158 wire {DIST} cells away, traced pixel {:.1} mm. A {:.1} mm wire: default shot (quality, 4 frames) {:.0} % of {} columns missing; native, 32 frames, unsharpened {:.0} %; native at 3x the size, scaled down {:.0} %. A {:.1} mm wire (one traced pixel), default shot: {:.0} %",
        pixel * 2000.0,
        thin * 4000.0,
        default_shot.gaps * 100.0,
        default_shot.columns,
        native_shot.gaps * 100.0,
        supersampled.gaps * 100.0,
        pixel * 2000.0,
        thick_default.gaps * 100.0,
    );
    assert!(
        default_shot.gaps > 0.15,
        "the report: a sub-pixel wire is dotted in a default shot ({})",
        default_shot.gaps
    );
    assert!(
        native_shot.gaps < default_shot.gaps,
        "a native shot with more frames has fewer gaps ({})",
        native_shot.gaps
    );
    assert!(supersampled.gaps < 0.05, "a supersampled still draws the wire as a line ({})", supersampled.gaps);
    assert!(
        thick_default.gaps < 0.05,
        "a wire one traced pixel across is a line in a default shot ({})",
        thick_default.gaps
    );
}
