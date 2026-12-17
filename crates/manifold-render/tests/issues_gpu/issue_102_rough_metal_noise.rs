//! Issue 102 follow-up: the wider stylised reflection lobe of rough surfaces (one ray per pixel,
//! no denoiser) must not turn into visible per-frame speckle or flicker. A rough, partly metallic
//! floor in a sunlit open-sky yard with bright green walls (the camper's hubcaps reflecting grass)
//! is measured on the raw reflection of single frames and on the frame the player sees (after TSR).

use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{EYE, mat};
use manifold_core::gpu::pack_cells;
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, SkySettings};
use manifold_light::{BakeConfig, bake};
use manifold_render::test_support::{gpu_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{
    FrameScene, GBufferSample, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer, UpscaleMode,
};

const W: u32 = 160;
const H: u32 = 90;
const MAT_FLOOR: u8 = 200;
const MAT_WALL: u8 = 201;
/// Frames before measuring (TSR history filled), and frames measured.
const WARM: u32 = 24;
const MEASURED: u32 = 24;

fn override_rgb(rgb: [u8; 3], rough: u8, metal: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [rgb[0], rgb[1], rgb[2], 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, rough, metal, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn luma(p: [f32; 4]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

struct Yard {
    world: manifold_core::world::World,
    reg: AssetRegistry,
    camera: Camera,
}

fn yard(rough: f32, metal: f32) -> Yard {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 6, 0.0, 3.0, MAT_FLOOR, MAT_WALL, mat::CEIL_TILE, true, 0);
    let world = b.finish(LevelMeta {
        name: "issue 102 noise yard".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: true, sun_dir: [-0.3, -0.55, 0.78], sun_intensity: 2.6, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut reg = AssetRegistry::empty();
    let byte = |v: f32| (v * 255.0).round() as u8;
    reg.set_material_override(MAT_FLOOR, override_rgb([150, 150, 150], byte(rough), byte(metal))).expect("floor");
    reg.set_material_override(MAT_WALL, override_rgb([40, 200, 40], 255, 0)).expect("wall");
    // Looking north-east across the floor at the sunlit north wall.
    let camera = Camera { cell: r.at(1, 1), pos: [0.5, 0.3, EYE], yaw: 1.2, pitch: -0.35, ..Camera::default() };
    Yard { world, reg, camera }
}

fn renderer(ctx: &GpuContext, y: &Yard, quality: RayQuality) -> Renderer {
    let cfg = RenderConfig {
        quality,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&y.world, &bake(&y.world, &BakeConfig::default())));
    r.upload_material_overrides(&ctx.device, &ctx.queue, &y.reg);
    r
}

/// Mean over `idx` of each pixel's standard deviation over time, divided by the mean value.
fn rel_std(series: &[Vec<f32>], idx: &[usize]) -> f32 {
    let (mut sd, mut mean) = (0.0f64, 0.0f64);
    for &k in idx {
        let s = &series[k];
        let m = s.iter().map(|&v| f64::from(v)).sum::<f64>() / s.len() as f64;
        let var = s.iter().map(|&v| (f64::from(v) - m).powi(2)).sum::<f64>() / s.len() as f64;
        sd += var.sqrt();
        mean += m.abs();
    }
    (sd / mean.max(1.0e-12)) as f32
}

/// `(flicker, speckle, reflection share)` of the floor: the displayed frame's luminance (sRGB
/// bytes / 255, after TSR) and the raw reflection of single frames (`High` minus `Low` specular,
/// rendered in lockstep so everything but the reflection ray cancels), each as the mean
/// per-pixel standard deviation over time over the mean; and the reflection's share of the
/// floor's displayed-frame specular.
fn floor_noise(ctx: &GpuContext, rough: f32, metal: f32) -> (f32, f32, f32) {
    let y = yard(rough, metal);
    let (mut high, mut low) = (renderer(ctx, &y, RayQuality::High), renderer(ctx, &y, RayQuality::Low));
    let n = (W * H) as usize;
    let (mut shown, mut refl) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    let (mut refl_sum, mut spec_sum) = (0.0f64, 0.0f64);
    for i in 0..WARM + MEASURED {
        let scene = FrameScene {
            world: Some(&y.world),
            camera: y.camera,
            sky: y.world.meta.sky,
            fog_density: 0.0,
            reset_history: i == 0,
            ..FrameScene::default()
        };
        let (rgba, ..) = high.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        let _ = low.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        if i >= WARM {
            for (k, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
                shown[k].push(luma([px[0], px[1], px[2], px[3]].map(|v| f32::from(v) / 255.0)));
            }
            let (h, l) = (read_light_targets(ctx, &high).spec, read_light_targets(ctx, &low).spec);
            for k in 0..n {
                let r = luma(h[k]) - luma(l[k]);
                refl[k].push(r);
                refl_sum += f64::from(r);
                spec_sum += f64::from(luma(h[k]));
            }
        }
    }
    let g = high.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer").samples;
    let floor: Vec<usize> = (0..n).filter(|&k| g[k].surf == GBufferSample::SURF_FLOOR).collect();
    assert!(floor.len() > 3000, "floor pixels: {}", floor.len());
    (rel_std(&shown, &floor), rel_std(&refl, &floor), (refl_sum / spec_sum.max(1.0e-12)) as f32)
}

#[test]
fn rough_metal_reflections_do_not_flicker() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("rough_metal_reflections_do_not_flicker") else { return };
    let (f_rough, s_rough, share_rough) = floor_noise(&ctx, 0.6, 0.4);
    let (f_glossy, s_glossy, share_glossy) = floor_noise(&ctx, 0.3, 0.4);
    let (f_polished, s_polished, share_polished) = floor_noise(&ctx, 0.05, 0.4);
    eprintln!(
        "issue 102 noise: displayed flicker rough {f_rough:.4}, glossy {f_glossy:.4}, polished {f_polished:.4}; \
         raw reflection speckle rough {s_rough:.4}, glossy {s_glossy:.4}, polished {s_polished:.4}; \
         reflection share of the specular {share_rough:.2} / {share_glossy:.2} / {share_polished:.2}"
    );
    // Measured on an RTX 5060 Ti: the old narrow lobe (a mirror image at roughness 0.6) gave
    // flicker 0.0041 and speckle 0.091; the wide lobe 0.0113 and 0.548 while rays leaving under
    // the floor were dropped, and 0.0101 and 0.358 now that they are folded back above it. The
    // flicker that reaches the screen is about one 8-bit level on this floor.
    assert!(f_rough < 0.015, "displayed flicker of the rough floor: {f_rough}");
    assert!(s_rough < 0.45, "raw speckle of the rough floor's reflection: {s_rough}");
    // Smoother floors keep their narrow lobes and stay steadier than the rough one.
    assert!(s_polished < s_glossy && s_glossy < s_rough, "speckle grows with roughness");
    assert!(f_polished <= f_rough && f_glossy <= f_rough, "flicker grows with roughness");
    // The reflection is most of the floor's specular here, so the measure sees it.
    assert!(share_rough > 0.5, "the reflection's share of the specular: {share_rough}");
}
