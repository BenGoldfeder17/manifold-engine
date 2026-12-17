//! Issue #101 on the GPU: what the shader library draws for `GRASS_TURF` and `AUTUMN_LEAVES` is a
//! muted natural tone, and it matches the CPU bake that feeds the starter maps and the GI means.

use manifold_assets::{bake_pbr_texture_maps, builtin_material_defs};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::LevelMeta;
use manifold_render::test_support::{gpu_context_or_skip, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{DebugView, FrameScene, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

const W: u32 = 256;
const H: u32 = 144;

/// Mean sRGB albedo (0..1) of the floor seen straight down from the middle of a 3x3 room.
fn drawn_mean(ctx: &manifold_render::GpuContext, shading: ShadingModel, floor: u8) -> [f32; 3] {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 3, 0.0, 2.0, floor, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { fog_density: 0.0, ..LevelMeta::default() });
    let cfg = RenderConfig {
        shading,
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.0)));
    // 0.9 cells up: the view is about one cell tall, one full repeat of the material.
    let camera = Camera {
        cell: patch.at(1, 1),
        pos: [0.5, 0.5, 0.9],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -1.55,
        ..Camera::default()
    };
    let rgba = render_frames(ctx, &mut r, 3, |_| FrameScene {
        world: Some(&world),
        camera,
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    });
    let mut sum = [0.0f64; 3];
    let mut n = 0.0f64;
    for y in H / 8..H * 7 / 8 {
        for x in W / 8..W * 7 / 8 {
            let i = ((y * W + x) * 4) as usize;
            for k in 0..3 {
                sum[k] += rgba[i + k] as f64 / 255.0;
            }
            n += 1.0;
        }
    }
    [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32]
}

fn baked_mean(id: u8) -> [f32; 3] {
    let def = builtin_material_defs().into_iter().find(|d| d.id == id).unwrap();
    let maps = bake_pbr_texture_maps(&def, 64);
    let mut sum = [0.0f64; 3];
    for px in maps.albedo_rgba.chunks(4) {
        for k in 0..3 {
            sum[k] += px[k] as f64 / 255.0;
        }
    }
    let n = (maps.albedo_rgba.len() / 4) as f64;
    [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32]
}

#[test]
fn drawn_grass_and_leaves_are_muted_and_match_the_bake() {
    let _gpu = crate::gpu_lock();
    let mut contexts = Vec::new();
    if let Some(ctx) = gpu_context_or_skip("drawn_grass_and_leaves_are_muted_and_match_the_bake") {
        contexts.push((ctx, ShadingModel::Stylised));
    }
    if let Some(ctx) = physical_context_or_skip("drawn_grass_and_leaves_are_muted_and_match_the_bake") {
        contexts.push((ctx, ShadingModel::Physical));
    }
    for (ctx, shading) in contexts {
        let grass = drawn_mean(&ctx, shading, mat::GRASS_TURF);
        let leaves = drawn_mean(&ctx, shading, mat::AUTUMN_LEAVES);
        let (grass_cpu, leaves_cpu) = (baked_mean(mat::GRASS_TURF), baked_mean(mat::AUTUMN_LEAVES));
        eprintln!(
            "{shading:?}: grass drawn {grass:?} baked {grass_cpu:?}; leaves drawn {leaves:?} baked {leaves_cpu:?}"
        );

        // Grass: green, but no longer 2.25 times its red (the old lime was about (0.20, 0.45, 0.16)).
        assert!(grass[1] > grass[0] && grass[0] > grass[2], "{shading:?}: grass is not green: {grass:?}");
        assert!(grass[1] / grass[0] < 1.5, "{shading:?}: grass is a lime: {grass:?}");
        assert!(grass[1] < 0.40, "{shading:?}: grass is too bright: {grass:?}");
        // Leaves: brown, no longer the old orange of about (0.78, 0.44, 0.12).
        assert!(leaves[0] > leaves[1] && leaves[1] > leaves[2], "{shading:?}: leaves are not brown: {leaves:?}");
        assert!(leaves[0] < 0.48 && leaves[1] < 0.30, "{shading:?}: leaves are orange: {leaves:?}");

        // The bake (starter maps, probe means) shows the same tone as the shader.
        for (name, drawn, baked) in [("grass", grass, grass_cpu), ("leaves", leaves, leaves_cpu)] {
            for k in 0..3 {
                assert!(
                    (drawn[k] - baked[k]).abs() < 0.06,
                    "{shading:?}: {name} drawn {drawn:?} and baked {baked:?} differ"
                );
            }
        }
    }
}
