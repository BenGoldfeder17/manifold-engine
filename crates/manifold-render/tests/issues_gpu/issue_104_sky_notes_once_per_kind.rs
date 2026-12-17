//! Issue #104 follow-up: each note about a stylised-only sky value names the value it found, so a
//! game that animated `sun_intensity` (or `fog_color`) under physical shading printed a new note
//! for every value, up to the cap of 32. The renderer now prints one note per kind of setting,
//! naming the first value it met; the engine's `SkySettings::soft_daylight` preset prints none.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, World};
use manifold_core::{SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode};

fn courtyard() -> World {
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(4, 4, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    wb.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, ..LevelMeta::default() })
}

fn config() -> RenderConfig {
    RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    }
}

#[test]
fn an_animated_stylised_sun_and_fog_give_one_note_each() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("an_animated_stylised_sun_and_fog_give_one_note_each") else { return };
    let world = courtyard();
    let mut r: Renderer = renderer_for(&ctx, config());
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &bake(&world, &BakeConfig::default())));
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };

    // A day/night cycle written for stylised shading: the sun's strength and the fog's colour
    // change every frame, the lux and the fog albedo stay at their defaults.
    for i in 0..12 {
        let sky = SkySettings { enabled: true, sun_intensity: 0.10 + 0.05 * i as f32, ..SkySettings::default() };
        let fog_color = [0.20 + 0.01 * i as f32, 0.10, 0.40];
        let _ = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky,
            fog_color,
            fog_density: 0.02,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
    }
    let notes = r.sky_notes();
    assert_eq!(notes.len(), 2, "one note for the sun and one for the fog: {notes:#?}");
    assert!(notes[0].contains("sky.sun_intensity = 0.1 "), "the first value is named: {}", notes[0]);
    assert!(notes[1].starts_with("fog_color = [0.2, 0.1, 0.4]"), "{}", notes[1]);
}

#[test]
fn the_soft_daylight_preset_prints_no_note() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("the_soft_daylight_preset_prints_no_note") else { return };
    let world = courtyard();
    let mut r: Renderer = renderer_for(&ctx, config());
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &bake(&world, &BakeConfig::default())));
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };
    let sky = SkySettings::soft_daylight();
    assert_eq!(sky.model, SkyModel::Gradient);
    let _ = render_frames(&ctx, &mut r, 2, |reset| FrameScene {
        camera: cam,
        world: Some(&world),
        sky,
        fog_color: LevelMeta::default().fog_color,
        fog_density: 0.0,
        post: manual_exposure(14.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    assert!(r.sky_notes().is_empty(), "{:?}", r.sky_notes());
}
