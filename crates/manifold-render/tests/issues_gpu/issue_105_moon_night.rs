//! Issue #105: physical shading had one directional light and no moon, so twilight and moonlight
//! could not coexist, and nothing lit the night.
//!
//! GPU half (the CPU half is `src/sky_cache_tests.rs`): a moonlit night frame is finite, the
//! moon lights the ground and casts shadows, and the night layers reach the rendered sky.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta};
use manifold_core::{SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode,
};

const SIZE: u32 = 96;

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

fn luminance(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// An 8 x 8 courtyard under a sky lid 3 cells up. Its edge walls stand to the lid, so a light
/// 45 degrees up shades the three cells next to the wall it shines over.
fn walled_courtyard() -> manifold_core::World {
    let mut wb = WorldBuilder::new();
    let _ = wb.euclidean_room(8, 8, 0.0, 3.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.finish(LevelMeta {
        name: "issue_105_walled_courtyard".into(),
        geometry_mode: GeometryMode::Euclidean,
        fog_density: 0.0,
        ..LevelMeta::default()
    })
}

fn renderer(ctx: &GpuContext, world: &manifold_core::World) -> Renderer {
    let cfg = RenderConfig {
        output_size: (SIZE, SIZE),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    let baked = bake(world, &BakeConfig::default());
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &baked));
    r
}

fn night(moon: bool) -> SkySettings {
    let mut sky = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(-35.0, 0.0),
        ..SkySettings::default()
    };
    sky.moon.enabled = moon;
    sky.moon.dir = dir_from_el_az(45.0, 0.0);
    sky
}

/// Render `frames` frames at EV100 -4 (a night exposure) and return the linear pixels.
fn shoot(
    ctx: &GpuContext,
    r: &mut Renderer,
    world: &manifold_core::World,
    cam: Camera,
    sky: SkySettings,
) -> Vec<[f32; 4]> {
    let _ = render_frames(ctx, r, 12, |reset| FrameScene {
        camera: cam,
        world: Some(world),
        sky,
        post: manual_exposure(-4.0),
        reset_history: reset,
        ..FrameScene::default()
    });
    read_resolved_linear(ctx, r)
}

/// Mean luminance of the `w x h` block of pixels at `(x, y)`.
fn block(px: &[[f32; 4]], x: u32, y: u32, w: u32, h: u32) -> f32 {
    let mut sum = 0.0;
    for yy in y..y + h {
        for xx in x..x + w {
            sum += luminance(px[(yy * SIZE + xx) as usize]);
        }
    }
    sum / ((w * h) as f32)
}

#[test]
fn moon_lights_the_ground_and_casts_shadows() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("moon_lights_the_ground_and_casts_shadows") else { return };
    let world = walled_courtyard();
    // Above the middle of the yard, looking straight down at the floor.
    let cam = Camera { cell: 4 * 8 + 4, pos: [0.5, 0.5, 2.6], pitch: -88.0_f32.to_radians(), ..Camera::default() };

    let mut r = renderer(&ctx, &world);
    let dark = shoot(&ctx, &mut r, &world, cam, night(false));
    assert_eq!(dark.len(), (SIZE * SIZE) as usize);
    let dark_mean = block(&dark, 0, 0, SIZE, SIZE);

    let mut r = renderer(&ctx, &world);
    let lit = shoot(&ctx, &mut r, &world, cam, night(true));
    assert!(lit.iter().all(|p| p.iter().all(|v| v.is_finite())), "a moonlit frame must be finite");
    let info = r.last_sky_frame().unwrap();
    assert!(info.sun_lux > 0.1 && info.sun_lux < 0.25, "the moon is the direct light: {} lux", info.sun_lux);
    let lit_mean = block(&lit, 0, 0, SIZE, SIZE);
    assert!(lit_mean > 1.0e-4, "the moon lights the floor: {lit_mean}");
    assert!(lit_mean > 50.0 * dark_mean, "moon {lit_mean} against no moon {dark_mean}");

    // The wall the moon shines over shades the floor next to it: one edge of the view is in
    // shadow, the opposite one in moonlight.
    let s = SIZE / 6;
    let edges = [
        block(&lit, SIZE / 2 - s / 2, 2, s, s),
        block(&lit, SIZE / 2 - s / 2, SIZE - s - 2, s, s),
        block(&lit, 2, SIZE / 2 - s / 2, s, s),
        block(&lit, SIZE - s - 2, SIZE / 2 - s / 2, s, s),
    ];
    let brightest = edges.iter().cloned().fold(0.0f32, f32::max);
    let darkest = edges.iter().cloned().fold(f32::MAX, f32::min);
    assert!(brightest > 2.5 * darkest, "moon shadow: edge blocks {edges:?}");
}

#[test]
fn twilight_and_the_night_layers_reach_the_frame() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("twilight_and_the_night_layers_reach_the_frame") else { return };
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(8, 8, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    let world =
        wb.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, fog_density: 0.0, ..LevelMeta::default() });
    // Looking up at the sky.
    let cam = Camera { cell: 4 * 8 + 4, pos: [0.5, 0.5, 0.8], pitch: 70.0_f32.to_radians(), ..Camera::default() };
    let sky_mean = |sky: SkySettings| -> f32 {
        let mut r = renderer(&ctx, &world);
        let px = shoot(&ctx, &mut r, &world, cam, sky);
        assert!(px.iter().all(|p| p.iter().all(|v| v.is_finite())));
        block(&px, 0, 0, SIZE, SIZE)
    };

    let black = sky_mean(night(false));
    let mut glow = night(false);
    glow.night.airglow_lux = 0.002;
    let glowing = sky_mean(glow);
    assert!(glowing > 1.0e-5 && glowing > 20.0 * black, "airglow {glowing} against black {black}");

    let mut starry = night(false);
    starry.night.stars = 4.0;
    assert!(sky_mean(starry) > 5.0 * black.max(1.0e-9), "stars reach the frame");

    // Twilight with the moon up: the sky is the twilight sky (far brighter than the moonlit sky
    // alone), while the direct light is the moon.
    let mut dusk = night(true);
    dusk.sun_dir = dir_from_el_az(-6.0, 180.0);
    let mut r = renderer(&ctx, &world);
    let px = shoot(&ctx, &mut r, &world, cam, dusk);
    let dusk_mean = block(&px, 0, 0, SIZE, SIZE);
    let moon_only = sky_mean(night(true));
    assert!(dusk_mean > 10.0 * moon_only, "twilight sky {dusk_mean} against the moonlit sky {moon_only}");
    let info = r.last_sky_frame().unwrap();
    assert!((info.sun_dir[2] - dir_from_el_az(45.0, 0.0)[2]).abs() < 1.0e-5, "the moon holds the direct light");
}
