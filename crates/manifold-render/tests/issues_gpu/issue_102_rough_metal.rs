//! Issue 102: stylised reflections respect roughness (a partly metallic surface at roughness 0.6
//! must not show a mirror image of its surroundings), the default sun is softer than the old 2.6,
//! and `SkySettings::soft_daylight` lowers the contrast between sun and shade further.

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::EYE;
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Light, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::fixtures::{FixtureId, fixture, upload_fixture};
use manifold_render::test_support::{gpu_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{FrameScene, GBufferSample, GpuContext, QualityPreset, RayQuality, RenderConfig, UpscaleMode};

const W: u32 = 160;
const H: u32 = 90;
const MAT_FLOOR: u8 = 200;
const MAT_DARK: u8 = 201;
const FRAMES: u32 = 48;

fn flat_override(albedo: u8, rough: u8, metal: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo, albedo, albedo, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough, metal, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn luma(p: [f32; 4]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// What the reflection rays add to the floor's specular (`High` minus `Low`, which differs only
/// by those rays; the lights' own highlights cancel), averaged over `FRAMES` frames, in a dark
/// room with three lit ceiling panels above a floor of the given roughness and metalness;
/// `None` off the floor.
fn floor_reflection(ctx: &GpuContext, rough: f32, metal: f32) -> Vec<Option<f32>> {
    let high = floor_specular(ctx, rough, metal, RayQuality::High);
    let low = floor_specular(ctx, rough, metal, RayQuality::Low);
    high.iter().zip(&low).map(|(h, l)| Some((*h)? - (*l)?)).collect()
}

fn floor_specular(ctx: &GpuContext, rough: f32, metal: f32, quality: RayQuality) -> Vec<Option<f32>> {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(5, 5, 0.0, 1.5, MAT_FLOOR, MAT_DARK, MAT_DARK, false, 0);
    for (x, y) in [(1, 2), (3, 2), (2, 4)] {
        b.cell_mut(room.at(x, y)).light = Light::On;
    }
    let world = b.finish(LevelMeta {
        name: "issue 102 room".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cells = pack_cells(&world, &bake(&world, &BakeConfig::default()));
    let mut reg = AssetRegistry::empty();
    let byte = |v: f32| (v * 255.0).round() as u8;
    reg.set_material_override(MAT_FLOOR, flat_override(150, byte(rough), byte(metal))).expect("floor");
    reg.set_material_override(MAT_DARK, flat_override(12, 255, 0)).expect("dark");

    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &cells);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    let camera = Camera {
        cell: room.at(2, 0),
        pos: [0.5, 0.2, EYE],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.45,
        ..Camera::default()
    };
    let mut sum = vec![0.0f64; (W * H) as usize];
    for i in 0..FRAMES {
        let scene = FrameScene {
            world: Some(&world),
            camera,
            fog_density: 0.0,
            reset_history: i == 0,
            ..FrameScene::default()
        };
        let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        for (acc, p) in sum.iter_mut().zip(&read_light_targets(ctx, &r).spec) {
            *acc += f64::from(luma(*p));
        }
    }
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
    sum.iter()
        .zip(&g)
        .map(|(s, gs)| (gs.surf == GBufferSample::SURF_FLOOR).then_some((*s / f64::from(FRAMES)) as f32))
        .collect()
}

fn mean(values: impl Iterator<Item = f32>) -> f32 {
    let v: Vec<f32> = values.collect();
    if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
}

#[test]
fn rough_metal_does_not_mirror_the_room() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("rough_metal_does_not_mirror_the_room") else { return };
    // A polished floor shows the ceiling panels as sharp bright shapes.
    let polished = floor_reflection(&ctx, 0.05, 0.4);
    let floor: Vec<usize> = (0..polished.len()).filter(|&i| polished[i].is_some()).collect();
    assert!(floor.len() > 3000, "floor pixels: {}", floor.len());
    let peak = floor.iter().map(|&i| polished[i].unwrap()).fold(0.0f32, f32::max);
    // Pixels where the mirror image of a panel is, and pixels where it is not.
    let on_panel: Vec<usize> = floor.iter().copied().filter(|&i| polished[i].unwrap() > 0.5 * peak).collect();
    let off_panel: Vec<usize> = floor.iter().copied().filter(|&i| polished[i].unwrap() < 0.1 * peak).collect();
    assert!(on_panel.len() > 100 && off_panel.len() > 1000, "{} on, {} off", on_panel.len(), off_panel.len());
    // How much of the panels' image is left: the share of the reflected light that falls where
    // the mirror image is, over the share of the floor that image covers (1 = no image at all).
    let contrast = |img: &[Option<f32>]| {
        let on = mean(on_panel.iter().map(|&i| img[i].unwrap()));
        let all = mean(floor.iter().map(|&i| img[i].unwrap()));
        on / all.max(1.0e-9)
    };
    let c_polished = contrast(&polished);

    // The camper's hubcaps: metallic 0.4, roughness 0.6. The panels' image must be gone, leaving
    // a soft glow that is only a little brighter under the panels.
    let rough = floor_reflection(&ctx, 0.6, 0.4);
    let c_rough = contrast(&rough);
    // A glossy surface in between keeps a blurred image.
    let glossy = floor_reflection(&ctx, 0.3, 0.4);
    let c_glossy = contrast(&glossy);
    let level = |img: &[Option<f32>]| mean(floor.iter().map(|&i| img[i].unwrap()));
    eprintln!(
        "issue 102: panel contrast polished {c_polished:.2}, glossy {c_glossy:.2}, rough {c_rough:.2}; \
         mean reflection {:.5} / {:.5} / {:.5}",
        level(&polished),
        level(&glossy),
        level(&rough)
    );
    eprintln!("issue 102: {} floor pixels, {} of them in the panels' mirror image", floor.len(), on_panel.len());
    assert!(c_polished > 2.5, "the polished floor mirrors the panels: contrast {c_polished}");
    assert!(c_rough < 2.0, "roughness 0.6 still shows a mirror image: contrast {c_rough}");
    assert!(c_glossy > c_rough && c_glossy < c_polished, "blur grows with roughness: {c_glossy}");
    // It still reflects its surroundings, as a blur: not black.
    assert!(level(&rough) > 0.15 * level(&polished), "rough metal lost its reflection");
}

/// Diffuse light on the sunlit courtyard floor of the `courtyard_sun` fixture under `sky`.
fn courtyard_floor_light(ctx: &GpuContext, sky: SkySettings) -> Vec<Option<f32>> {
    let mut f = fixture(FixtureId::CourtyardSun);
    f.sky = SkySettings { sun_dir: f.sky.sun_dir, ..sky };
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    upload_fixture(ctx, &mut r, &f);
    let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &f.scene(true));
    let diff = read_light_targets(ctx, &r).diff;
    let g = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
    diff.iter().zip(&g).map(|(d, gs)| (gs.surf == GBufferSample::SURF_FLOOR).then_some(luma(*d))).collect()
}

#[test]
fn soft_daylight_has_less_contrast_than_the_default_sun() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("soft_daylight_has_less_contrast_than_the_default_sun") else { return };
    let default = SkySettings { enabled: true, ..SkySettings::default() };
    let soft = SkySettings::soft_daylight();
    // The same sky without its sun shows what shade gets: the sky's fill light alone.
    let no_sun = |s: SkySettings| SkySettings { sun_intensity: 0.0, ..s };
    let (lit_d, shade_d) = (courtyard_floor_light(&ctx, default), courtyard_floor_light(&ctx, no_sun(default)));
    let (lit_s, shade_s) = (courtyard_floor_light(&ctx, soft), courtyard_floor_light(&ctx, no_sun(soft)));
    // Floor pixels the sun reaches (under the default sky).
    let sunlit: Vec<usize> = (0..lit_d.len())
        .filter(|&i| matches!((lit_d[i], shade_d[i]), (Some(l), Some(s)) if l > 1.5 * s && s > 0.0))
        .collect();
    assert!(sunlit.len() > 1000, "sunlit floor pixels: {}", sunlit.len());
    let ratio = |lit: &[Option<f32>], shade: &[Option<f32>]| {
        mean(sunlit.iter().map(|&i| lit[i].unwrap())) / mean(sunlit.iter().map(|&i| shade[i].unwrap()))
    };
    let (c_default, c_soft) = (ratio(&lit_d, &shade_d), ratio(&lit_s, &shade_s));
    // The old default sun (2.6) under the same sky.
    let old = SkySettings { sun_intensity: 2.6, ..default };
    let (lit_o, shade_o) = (courtyard_floor_light(&ctx, old), courtyard_floor_light(&ctx, no_sun(old)));
    let c_old = ratio(&lit_o, &shade_o);
    eprintln!(
        "issue 102: sunlit / shaded floor light: old default sun {c_old:.2}, default sky {c_default:.2}, \
         soft_daylight {c_soft:.2}"
    );
    assert!(c_default < 0.85 * c_old, "the default is softer than the old 2.6 sun: {c_default} against {c_old}");
    assert!(c_soft < 0.7 * c_default, "soft daylight: {c_soft} against {c_default}");
    assert!(c_soft > 1.5, "the sun still reads as a sun: {c_soft}");
    // The shade is brighter and the sunlit ground no brighter than before.
    let level = |img: &[Option<f32>]| mean(sunlit.iter().map(|&i| img[i].unwrap()));
    assert!(level(&lit_d) < level(&lit_o), "sunlit ground is less bright than under the old default");
    assert!(level(&shade_s) > 1.15 * level(&shade_d), "shade {} -> {}", level(&shade_d), level(&shade_s));
    assert!(level(&lit_s) < level(&lit_d), "sunlit {} -> {}", level(&lit_d), level(&lit_s));
}
