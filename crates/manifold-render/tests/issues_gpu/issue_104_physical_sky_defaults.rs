//! Issue #104: physical shading silently ignored the stylised sky settings, and a sun below the
//! horizon left a full daylight sky.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta};
use manifold_core::{SkyModel, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::env::gradient_sky_radiance;
use manifold_render::env_map::{
    GRADIENT_SKY_NITS_PER_LUX, dir_to_uv, gradient_sky_source, gradient_twilight_factor, uv_to_dir,
};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{FrameScene, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

fn dir_from_el_az(el_deg: f32, az_deg: f32) -> [f32; 3] {
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn gradient_sky(el_deg: f32) -> SkySettings {
    SkySettings { enabled: true, sun_dir: dir_from_el_az(el_deg, 0.0), ..SkySettings::default() }
}

/// Mean luminance of the upper hemisphere of the physical-mode gradient dome.
fn dome_luminance(sky: &SkySettings) -> f32 {
    let map = gradient_sky_source(sky, 128, 64);
    let mut sum = 0.0;
    let mut n = 0u32;
    for y in 0..28 {
        for x in 0..128 {
            sum += luminance(map.texel(x, y));
            n += 1;
        }
    }
    sum / (n as f32)
}

#[test]
fn gradient_sky_goes_dark_when_the_sun_is_down() {
    let _gpu = crate::gpu_lock();
    let day = dome_luminance(&gradient_sky(30.0));
    assert!(day > 1_000.0, "daylight dome {day} cd/m2");
    // Before the fix the dome kept its daylight level for any sun direction.
    let night = dome_luminance(&gradient_sky(-20.0));
    assert!(night < 1.0e-3 * day, "sun 20 degrees down: {night} cd/m2 against {day} by day");
    assert!(night > 0.0, "the night dome keeps a floor");
    // It falls steadily through twilight.
    let levels: Vec<f32> =
        [0.0f32, -3.0, -6.0, -9.0, -12.0, -15.0, -18.0].iter().map(|el| dome_luminance(&gradient_sky(*el))).collect();
    for pair in levels.windows(2) {
        assert!(pair[1] < pair[0], "twilight must dim monotonically: {levels:?}");
    }
    assert_eq!(gradient_twilight_factor(dir_from_el_az(-18.0, 0.0)[2]), 1.0e-4);
    assert_eq!(gradient_twilight_factor(-1.0), 1.0e-4);
}

#[test]
fn gradient_sky_is_unchanged_while_the_sun_is_up() {
    let _gpu = crate::gpu_lock();
    for el in [0.0f32, 0.5, 10.0, 55.0, 90.0] {
        assert_eq!(gradient_twilight_factor(dir_from_el_az(el, 0.0)[2].max(0.0)), 1.0);
        let sky = gradient_sky(el);
        let map = gradient_sky_source(&sky, 128, 64);
        for probe in [
            dir_from_el_az(80.0, 10.0),
            dir_from_el_az(30.0, 200.0),
            dir_from_el_az(5.0, 90.0),
        ] {
            let uv = dir_to_uv(probe);
            let (x, y) = (((uv[0] * 128.0) as u32).min(127), ((uv[1] * 64.0) as u32).min(63));
            let centre = uv_to_dir([(x as f32 + 0.5) / 128.0, (y as f32 + 0.5) / 64.0]);
            let want = gradient_sky_radiance(&sky, centre).map(|v| v * GRADIENT_SKY_NITS_PER_LUX * 100_000.0);
            assert_eq!(map.texel(x, y), want, "sun {el}: the dome is the gradient at its daylight scale");
        }
    }
    assert_eq!(gradient_twilight_factor(f32::NAN), 1.0);
}

#[test]
fn renderer_notes_ignored_stylised_settings_once() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("renderer_notes_ignored_stylised_settings_once") else { return };
    let mut wb = WorldBuilder::new();
    let patch = wb.euclidean_room(4, 4, 0.0, 40.0, mat::CONCRETE, mat::PLASTER, mat::SKY, true, 0);
    wb.open_boundary(&patch);
    let world = wb.finish(LevelMeta { geometry_mode: GeometryMode::Euclidean, ..LevelMeta::default() });
    let cfg = RenderConfig {
        output_size: (64, 64),
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        shading: ShadingModel::Physical,
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    let baked = bake(&world, &BakeConfig::default());
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &baked));
    let cam = Camera { cell: 0, pos: [0.5, 0.5, EYE], ..Camera::default() };
    let frame = |r: &mut manifold_render::Renderer, sky: SkySettings, fog_color: [f32; 3]| {
        let _ = render_frames(&ctx, r, 1, |reset| FrameScene {
            camera: cam,
            world: Some(&world),
            sky,
            fog_color,
            fog_density: 0.02,
            post: manual_exposure(14.0),
            reset_history: reset,
            ..FrameScene::default()
        });
    };
    let default_fog = LevelMeta::default().fog_color;

    // A level that sets the physical values has nothing to note.
    let tuned = SkySettings { enabled: true, model: SkyModel::Physical, ..SkySettings::default() };
    frame(&mut r, tuned, default_fog);
    assert!(r.sky_notes().is_empty(), "{:?}", r.sky_notes());

    // The reported level: a dim stylised moon as the sun, with stylised colours and fog.
    let mut night = SkySettings {
        enabled: true,
        model: SkyModel::Physical,
        sun_dir: dir_from_el_az(40.0, 0.0),
        sun_intensity: 0.12,
        sun_color: [0.6, 0.7, 1.0],
        zenith_color: [0.01, 0.02, 0.05],
        ..SkySettings::default()
    };
    frame(&mut r, night, [0.2, 0.1, 0.4]);
    let notes: Vec<String> = r.sky_notes().to_vec();
    assert_eq!(notes.len(), 4, "{notes:?}");
    assert!(notes[0].contains("sun_intensity = 0.12") && notes[0].contains("sun_illuminance_lux"));
    assert!(notes.iter().any(|n| n.contains("fog_color")));

    // The same settings on later frames, and a moving sun, add nothing.
    for i in 0..3 {
        night.sun_dir = dir_from_el_az(40.0 + (i as f32), 0.0);
        frame(&mut r, night, [0.2, 0.1, 0.4]);
    }
    assert_eq!(r.sky_notes(), &notes[..]);

    // Setting the physical counterparts answers the notes: nothing new is added.
    let fixed = night.with_physical_from_stylised([0.2, 0.1, 0.4]);
    let mut r2 = renderer_for(&ctx, cfg);
    r2.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &baked));
    frame(&mut r2, SkySettings { model: SkyModel::Gradient, ..fixed }, [0.2, 0.1, 0.4]);
    assert!(r2.sky_notes().is_empty(), "{:?}", r2.sky_notes());
}
