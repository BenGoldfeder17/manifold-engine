//! Issue #156 (review follow-up): a translucent sheet never sends out more light than it receives.
//! Its near side reflects `1 - translucency` of the light on it and its far side passes on the
//! share `translucency`, as in the CPU reference integrator; before, the near side was not dimmed,
//! so a white sheet at translucency 1 lit on one side sent out about 1.8 times what it received.
//!
//! A horizontal white plate (linear base 0.9, roughness 0.9, a two-sided translucent material) in
//! an open-sky room under a black sky and a sun 60 degrees up; the camera looks straight down at
//! its lit side, or straight up at its far side from below. For a diffuse sheet the light leaving
//! a side is pi times its radiance, so `pi (L_lit + L_far) / E` is the share of the sun's
//! irradiance `E` that the plate sends out.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};
use manifold_render::reference::{
    EngineUnits, RefCamera, RefConfig, RefCrop, RefEnvironment, RefPose, ref_scene_from_pose, render_reference,
};
use manifold_render::test_support::{
    manual_exposure, physical_context_or_skip, read_resolved_linear, render_frames, renderer_for,
};
use manifold_render::{
    DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode,
    ev100_to_exposure,
};

const W: u32 = 128;
const H: u32 = 72;
const MAT_DARK: u8 = 200;
const PLATE_Z: f32 = 0.5;
const SUN_ELEVATION_DEG: f32 = 60.0;
const SUN_LUX: f32 = 100_000.0;
const BASE: f32 = 0.9;
/// Largest difference allowed between the share of the light the GPU's sheet sends out and the
/// reference's, at each translucency.
const ENERGY_TOLERANCE: f32 = 0.01;

fn dark_override() -> MaterialOverride {
    let v = (linear_to_srgb(0.01) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [v, v, v, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn scene(translucency: f32) -> (World, u32, SkySettings, AssetRegistry) {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_DARK, MAT_DARK, mat::SKY, false, 0);
    wb.open_boundary(&room);
    let el = SUN_ELEVATION_DEG.to_radians();
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [el.cos(), 0.0, el.sin()],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: SUN_LUX,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue156_sheet_energy".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let c = linear_to_srgb(BASE);
    let mut pb = PartBuilder::new(0);
    let (lo, hi) = (0.05f32, 0.95f32);
    pb.add_quad(
        [[lo, lo, PLATE_Z], [hi, lo, PLATE_Z], [hi, hi, PLATE_Z], [lo, hi, PLATE_Z]],
        [0.0, 0.0, 1.0],
        [c, c, c, 1.0],
        0.9,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let material = MeshMaterial { name: "sheet".into(), double_sided: true, translucency, ..MeshMaterial::default() }
        .with_surface(0.9, 0.0);
    let plate = MeshAsset::finish_full_with_options(
        "sheet",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![material]);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_DARK, dark_override()).expect("dark");
    reg.add_mesh(plate, false).expect("sheet");
    (world, room.at(1, 1), sky, reg)
}

/// Looking straight down at the lit side (`from_below = false`) or straight up at the far side.
fn camera(cell: u32, from_below: bool) -> Camera {
    if from_below {
        Camera { cell, pos: [0.5, 0.5, PLATE_Z - 0.3], yaw: 0.0, pitch: 1.5, ..Camera::default() }
    } else {
        Camera { cell, pos: [0.5, 0.5, PLATE_Z + 0.5], yaw: 0.0, pitch: -1.5, ..Camera::default() }
    }
}

fn placement(cell: u32) -> [MeshPlacement<'static>; 1] {
    [MeshPlacement { mesh_id: "sheet", pose: Pose::new(cell, 0.0, 0.0, 0.0), ..Default::default() }]
}

fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Mean linear luminance (cd/m2) of the middle of the GPU picture of the plate.
fn gpu_side(ctx: &GpuContext, translucency: f32, from_below: bool) -> f32 {
    let (world, cell, sky, reg) = scene(translucency);
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let frame = reg.build_gpu_frame(&world, &placement(cell));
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
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let ev100 = 14.0;
    let _ = render_frames(ctx, &mut r, 8, |reset| FrameScene {
        world: Some(&world),
        camera: camera(cell, from_below),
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
    for y in (rh / 2 - 6)..(rh / 2 + 6) {
        for x in (rw / 2 - 6)..(rw / 2 + 6) {
            let c = lin[(y * rw + x) as usize];
            sum += f64::from(lum([c[0], c[1], c[2]])) / f64::from(p_exp);
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

/// Mean linear luminance (cd/m2) of the middle of the reference integrator's picture (direct light).
fn reference_side(translucency: f32, from_below: bool) -> f32 {
    let (world, cell, sky, reg) = scene(translucency);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let frame = reg.build_gpu_frame(&world, &placement(cell));
    let cam = camera(cell, from_below);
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
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in (h / 2 - 4)..(h / 2 + 4) {
        for x in (w / 2 - 4)..(w / 2 + 4) {
            sum += f64::from(lum(img.radiance[(y * w + x) as usize]));
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

#[test]
fn a_lit_translucent_sheet_never_sends_out_more_than_it_receives() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_lit_translucent_sheet_never_sends_out_more_than_it_receives") else {
        return;
    };
    let e = SUN_LUX * SUN_ELEVATION_DEG.to_radians().sin();
    for t in [0.0f32, 0.3, 0.6, 1.0] {
        let lit = gpu_side(&ctx, t, false);
        let far = gpu_side(&ctx, t, true);
        let out = std::f32::consts::PI * (lit + far) / e;
        // What the CPU reference integrator (which conserves energy) sends out for the same sheet.
        let want = std::f32::consts::PI * (reference_side(t, false) + reference_side(t, true)) / e;
        println!(
            "#156 sheet energy, translucency {t}: lit side {lit:.0} cd/m2, far side {far:.0} cd/m2, sent out {out:.4} of what it receives (reference {want:.4})"
        );
        assert!(out <= 1.0, "translucency {t}: the sheet sends out {out:.4} times what it receives");
        // Against the expected value: the measured spread over repeated runs is far below this
        // (see the lane report), so a gain of a few percent on any of the sun's paths fails here.
        assert!(
            (out - want).abs() <= ENERGY_TOLERANCE,
            "translucency {t}: the sheet sends out {out:.4} of what it receives, the reference {want:.4}"
        );
        // The far side passes on the share `t` of the light, tinted by the base colour.
        let far_share = std::f32::consts::PI * far / e;
        assert!(
            (far_share - t * BASE).abs() <= 0.03 + 0.05 * t * BASE,
            "translucency {t}: the far side sends out {far_share:.3}, the sheet passes on {:.3}",
            t * BASE
        );
    }
}

#[test]
fn a_translucent_sheet_matches_the_reference_integrator() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_translucent_sheet_matches_the_reference_integrator") else {
        return;
    };
    for t in [0.0f32, 0.6] {
        for from_below in [false, true] {
            let gpu = gpu_side(&ctx, t, from_below);
            let reference = reference_side(t, from_below);
            let side = if from_below { "far" } else { "lit" };
            println!("#156 translucency {t}, {side} side: GPU {gpu:.0} cd/m2, reference {reference:.0} cd/m2");
            if t == 0.0 && from_below {
                // An opaque sheet's far side is unlit in both.
                assert!(gpu < 50.0 && reference < 50.0, "opaque far side: GPU {gpu}, reference {reference}");
                continue;
            }
            assert!(
                (gpu / reference - 1.0).abs() < 0.08,
                "translucency {t}, {side} side: GPU {gpu:.0} against reference {reference:.0} cd/m2"
            );
        }
    }
}
