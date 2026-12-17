//! Issue #157: rough transmissive glass must not turn into sparkle noise.
//!
//! A pane of glass stands in front of a sunlit wall, with a small bright lamp panel behind the
//! camera for it to reflect. With a fixed camera the picture of the pane must be as steady from
//! frame to frame at roughness 0.25 and 0.5 as it is for smooth glass.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    MeshPlacement, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
    ev100_to_exposure,
};

const W: u32 = 320;
const H: u32 = 180;
const MAT_FLOOR: u8 = 200;
const MAT_WALL: u8 = 201;

fn grey_override(lin: [f32; 3]) -> MaterialOverride {
    let b = |v: f32| (linear_to_srgb(v) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [b(lin[0]), b(lin[1]), b(lin[2]), 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn quad_mesh(id: &str, hy: f32, z0: f32, z1: f32, rough: f32, material: MeshMaterial) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_quad(
        [[0.0, -hy, z0], [0.0, hy, z0], [0.0, hy, z1], [0.0, -hy, z1]],
        [-1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        rough,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![material])
}

struct Steadiness {
    /// Mean over the pane's pixels of the frame-to-frame standard deviation of their luminance,
    /// in 8-bit steps.
    flicker: f32,
    /// Largest such standard deviation of any one pixel.
    worst: f32,
    /// Mean luminance of the pane, in 8-bit steps.
    mean: f32,
}

fn pane_steadiness(ctx: &GpuContext, roughness: f32) -> Steadiness {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_FLOOR, MAT_WALL, mat::SKY, false, 0);
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [-0.5, 0.0, 0.866_025_4],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue157_glass".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, grey_override([0.2, 0.2, 0.2])).expect("floor");
    reg.set_material_override(MAT_WALL, grey_override([0.02, 0.02, 0.02])).expect("wall");
    let glass =
        MeshMaterial { name: "glass".into(), double_sided: true, transmission: 0.92, ior: 1.5, ..Default::default() }
            .with_surface(roughness, 0.0);
    reg.add_mesh(quad_mesh("pane", 0.6, 0.0, 1.4, roughness, glass), false).expect("pane");
    // A small, very bright panel behind the camera: what a rough reflection lobe only partly covers.
    let lamp =
        MeshMaterial { name: "lamp".into(), emissive: [400.0, 400.0, 400.0], double_sided: true, ..Default::default() };
    reg.add_mesh(quad_mesh("lamp", 0.12, 0.65, 0.9, 1.0, lamp), false).expect("lamp");

    let places = [
        MeshPlacement { mesh_id: "pane", pose: Pose::new(room.at(1, 1), 0.30, 0.50, 0.0), ..Default::default() },
        MeshPlacement {
            mesh_id: "lamp",
            pose: Pose::new(room.at(0, 1), 0.10, 0.50, std::f32::consts::PI),
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame(&world, &places);
    // The settings a game runs with: temporal upscaling at the default preset.
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::TsrRcas,
        quality_preset: QualityPreset::Quality,
        output_size: (W, H),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let post = manual_exposure(11.0);
    let cam = Camera { cell: room.at(0, 1), pos: [0.65, 0.50, 0.75], yaw: 0.0, pitch: 0.0, ..Camera::default() };

    let (x0, x1, y0, y1) = (W * 3 / 8, W * 5 / 8, H * 3 / 8, H * 5 / 8);
    let n_px = ((x1 - x0) * (y1 - y0)) as usize;
    let (mut sum, mut sum2) = (vec![0.0f64; n_px], vec![0.0f64; n_px]);
    let (warmup, measured) = (16u32, 24u32);
    for f in 0..warmup + measured {
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky,
            fog_density: 0.0,
            post,
            reset_history: f == 0,
            time_secs: f as f32 / 60.0,
            ..FrameScene::default()
        };
        let (rgba, w, _) = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        if f < warmup {
            continue;
        }
        let mut i = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let o = ((y * w + x) * 4) as usize;
                let l = 0.2126 * f64::from(rgba[o]) + 0.7152 * f64::from(rgba[o + 1]) + 0.0722 * f64::from(rgba[o + 2]);
                sum[i] += l;
                sum2[i] += l * l;
                i += 1;
            }
        }
    }
    let n = f64::from(measured);
    let sd: Vec<f64> = sum.iter().zip(&sum2).map(|(s, s2)| (s2 / n - (s / n) * (s / n)).max(0.0).sqrt()).collect();
    Steadiness {
        flicker: (sd.iter().sum::<f64>() / n_px as f64) as f32,
        worst: sd.iter().copied().fold(0.0, f64::max) as f32,
        mean: (sum.iter().sum::<f64>() / (n * n_px as f64)) as f32,
    }
}

#[test]
fn rough_glass_is_as_steady_as_smooth_glass() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("rough_glass_is_as_steady_as_smooth_glass") else { return };
    let smooth = pane_steadiness(&ctx, 0.03);
    let mut report =
        format!("smooth 0.03: flicker {:.2} (worst {:.1}, mean {:.0})", smooth.flicker, smooth.worst, smooth.mean);
    let mut failures = Vec::new();
    for roughness in [0.1f32, 0.25, 0.5] {
        let s = pane_steadiness(&ctx, roughness);
        report += &format!("; {roughness}: flicker {:.2} (worst {:.1}, mean {:.0})", s.flicker, s.worst, s.mean);
        // Steady means: within twice the smooth pane's frame-to-frame change (or one 8-bit step).
        if s.flicker > (2.0 * smooth.flicker).max(1.0) {
            failures.push(format!("roughness {roughness}: flicker {:.2}", s.flicker));
        }
        assert!(s.mean > 1.0, "the pane must show something at roughness {roughness}");
    }
    println!("#157 glass pane, frame-to-frame luminance deviation in 8-bit steps: {report}");
    assert!(failures.is_empty(), "rough glass sparkles: {failures:?} against smooth {:.2}", smooth.flicker);
}

/// Mean linear luminance (cd/m2) of the middle of the pane at `roughness`, traced at the output
/// size (no upscaler): the room of `pane_steadiness` with bright walls, no lamp and the sun behind
/// the pane, so the probes (which a frosted reflection reads) hold bright light on the camera's side.
fn pane_luminance(ctx: &GpuContext, roughness: f32) -> f32 {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_FLOOR, MAT_WALL, mat::SKY, false, 0);
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        // The sun behind the pane: it lights the wall behind the camera, which the pane reflects,
        // and leaves the wall seen through the pane in shade.
        sun_dir: [0.5, 0.0, 0.866_025_4],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue157_glass_limit".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, grey_override([0.2, 0.2, 0.2])).expect("floor");
    reg.set_material_override(MAT_WALL, grey_override([0.8, 0.8, 0.8])).expect("wall");
    let glass =
        MeshMaterial { name: "glass".into(), double_sided: true, transmission: 0.92, ior: 1.5, ..Default::default() }
            .with_surface(roughness, 0.0);
    reg.add_mesh(quad_mesh("pane", 0.6, 0.0, 1.4, roughness, glass), false).expect("pane");
    let places =
        [MeshPlacement { mesh_id: "pane", pose: Pose::new(room.at(1, 1), 0.30, 0.50, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&world, &places);
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let ev100 = 13.0;
    let cam = Camera { cell: room.at(0, 1), pos: [0.65, 0.50, 0.75], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let _ = render_frames(ctx, &mut r, 24, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky,
        fog_density: 0.0,
        post: manual_exposure(ev100),
        reset_history: reset,
        ..FrameScene::default()
    });
    let lin = read_resolved_linear(ctx, &r);
    let (rw, rh) = r.render_size();
    let p_exp = ev100_to_exposure(ev100);
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in (rh * 3 / 8)..(rh * 5 / 8) {
        for x in (rw * 3 / 8)..(rw * 5 / 8) {
            let c = lin[(y * rw + x) as usize];
            sum += f64::from(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / f64::from(p_exp);
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

/// At roughness 0.6 and above no reflection ray is traced; such glass must still reflect what the
/// fully frosted reflection just below 0.6 shows (the probes' light along the mirror direction),
/// not drop its reflection: the pane looks the same just below and just above the limit.
#[test]
fn glass_keeps_its_reflection_past_the_reflection_ray_limit() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("glass_keeps_its_reflection_past_the_reflection_ray_limit") else {
        return;
    };
    let below = pane_luminance(&ctx, 0.58);
    let above = pane_luminance(&ctx, 0.62);
    let far = pane_luminance(&ctx, 0.9);
    println!("#157 glass pane luminance (cd/m2): roughness 0.58 {below:.1}, 0.62 {above:.1}, 0.9 {far:.1}");
    assert!(below > 0.0);
    // Below the limit the frost is 0.99, so a sliver of the sharp reflection is left: within 3 %.
    // Before the fix the reflection vanished at 0.6 and this pane lost 44 % of its light.
    assert!((above / below - 1.0).abs() < 0.03, "no jump at roughness 0.6: {below} -> {above}");
    assert!((far / above - 1.0).abs() < 0.01, "rougher glass looks the same: {above} -> {far}");
}
