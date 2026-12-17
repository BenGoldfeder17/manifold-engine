//! Issue #144: `SubsurfaceClass` (skin, wax, marble) is shaded, not stored and ignored. A white
//! horizontal plate under a black sky and a sun at a known elevation shows, per colour channel,
//! the class's response `SubsurfaceClass::diffuse_response(cos)` in place of Lambert's `cos`: on
//! the GPU (physical shading) and in the CPU reference integrator alike. Skin is red-tinted where
//! the sun grazes the plate and a little less red where the sun is overhead; the class's constants
//! in the shaders are the Rust ones.

use manifold_assets::math::linear_to_srgb;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    PartBuilder, SUBSURFACE_WRAP_MARBLE, SUBSURFACE_WRAP_SKIN, SUBSURFACE_WRAP_WAX, SubsurfaceClass,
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
    ev100_to_exposure, light_shader_source_for,
};

const W: u32 = 128;
const H: u32 = 72;
const MAT_DARK: u8 = 200;
const PLATE_Z: f32 = 0.3;

fn dark_override() -> MaterialOverride {
    let v = (linear_to_srgb(0.01) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [v, v, v, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

/// Both plates have a table material (double-sided gives one) with the same matte surface, so the
/// class is the only difference.
fn plate_material(class: SubsurfaceClass) -> MeshMaterial {
    MeshMaterial { name: "plate".into(), double_sided: true, subsurface: class, ..MeshMaterial::default() }
        .with_surface(1.0, 0.0)
}

/// A white horizontal plate, 0.8 cells square, at `PLATE_Z` above the floor of an open-sky room
/// under a black sky and a sun at `elevation` (radians), its normal `+z`: the sun meets it at
/// cosine `sin(elevation)`.
fn scene(class: SubsurfaceClass, elevation: f32) -> (World, u32, SkySettings, AssetRegistry) {
    scene_lit(class, elevation, false)
}

/// As [`scene`]; `sky_only` lights it with a grey sky and no sun instead.
fn scene_lit(class: SubsurfaceClass, elevation: f32, sky_only: bool) -> (World, u32, SkySettings, AssetRegistry) {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_DARK, MAT_DARK, mat::SKY, false, 0);
    wb.open_boundary(&room);
    let sky_col = if sky_only { [0.6; 3] } else { [0.0; 3] };
    let sky = SkySettings {
        enabled: true,
        zenith_color: sky_col,
        horizon_color: sky_col,
        sun_intensity: 0.0,
        // Sky only: the sun below the horizon (it neither lights the plate nor shows).
        sun_dir: if sky_only { [0.95, 0.0, -0.3] } else { [elevation.cos(), 0.0, elevation.sin()] },
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue144_subsurface".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let mut pb = PartBuilder::new(0);
    let (lo, hi) = (0.1f32, 0.9f32);
    pb.add_quad(
        [[lo, lo, PLATE_Z], [hi, lo, PLATE_Z], [hi, hi, PLATE_Z], [lo, hi, PLATE_Z]],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        1.0,
        0.0,
    );
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let plate = MeshAsset::finish_full_with_options(
        "plate",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![plate_material(class)]);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_DARK, dark_override()).expect("dark");
    reg.add_mesh(plate, false).expect("plate");
    (world, room.at(1, 1), sky, reg)
}

fn camera(cell: u32) -> Camera {
    Camera { cell, pos: [0.5, 0.5, PLATE_Z + 0.5], yaw: 0.0, pitch: -1.5, ..Camera::default() }
}

fn placement(cell: u32) -> [MeshPlacement<'static>; 1] {
    [MeshPlacement { mesh_id: "plate", pose: Pose::new(cell, 0.0, 0.0, 0.0), ..Default::default() }]
}

/// Mean linear RGB (cd/m2) of the middle of the GPU picture of the plate.
fn gpu_plate(ctx: &GpuContext, class: SubsurfaceClass, elevation: f32) -> [f32; 3] {
    gpu_plate_lit(ctx, class, elevation, false)
}

fn gpu_plate_lit(ctx: &GpuContext, class: SubsurfaceClass, elevation: f32, sky_only: bool) -> [f32; 3] {
    let (world, cell, sky, reg) = scene_lit(class, elevation, sky_only);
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
    r.set_probe_updates(sky_only);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let ev100 = if sky_only { 10.0 } else { 14.0 };
    let frames = if sky_only { 48 } else { 8 };
    let _ = render_frames(ctx, &mut r, frames, |reset| FrameScene {
        world: Some(&world),
        camera: camera(cell),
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
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for y in (rh / 2 - 6)..(rh / 2 + 6) {
        for x in (rw / 2 - 6)..(rw / 2 + 6) {
            let c = lin[(y * rw + x) as usize];
            for k in 0..3 {
                sum[k] += f64::from(c[k]) / f64::from(p_exp);
            }
            n += 1;
        }
    }
    sum.map(|s| (s / n as f64) as f32)
}

/// Mean linear RGB (cd/m2) of the middle of the reference integrator's picture (direct light).
fn reference_plate(class: SubsurfaceClass, elevation: f32) -> [f32; 3] {
    let (world, cell, sky, reg) = scene(class, elevation);
    let cells = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let frame = reg.build_gpu_frame(&world, &placement(cell));
    let cam = camera(cell);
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
        &RefConfig { spp: 4, max_bounces: 0, threads: 2, ..RefConfig::default() },
    )
    .expect("render");
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for y in (h / 2 - 4)..(h / 2 + 4) {
        for x in (w / 2 - 4)..(w / 2 + 4) {
            let c = img.radiance[(y * w + x) as usize];
            for k in 0..3 {
                sum[k] += f64::from(c[k]);
            }
            n += 1;
        }
    }
    sum.map(|s| (s / n as f64) as f32)
}

/// Checks `class / none` per channel against the response over the cosine, within `tol`.
fn check_ratio(what: &str, class: SubsurfaceClass, cos: f32, with: [f32; 3], without: [f32; 3], tol: f32) {
    let want = class.diffuse_ratio(cos);
    for k in 0..3 {
        assert!(without[k] > 0.0, "{what}: the plate is lit ({without:?})");
        let got = with[k] / without[k];
        assert!(
            (got / want[k] - 1.0).abs() < tol,
            "{what}: channel {k} of {class:?} / none = {got:.3}, the response gives {:.3} at cos {cos:.2}",
            want[k]
        );
    }
}

#[test]
fn the_shader_constants_are_the_rust_ones() {
    let _gpu = crate::gpu_lock();
    let module = naga::front::wgsl::parse_str(&light_shader_source_for(ShadingModel::Physical)).expect("parse");
    let wgsl_vec3 = |name: &str| -> [f32; 3] {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("WGSL constant {name} missing"));
        let naga::Expression::Compose { ref components, .. } = module.global_expressions[c.init] else {
            panic!("{name} is not a vec3 literal");
        };
        let mut out = [0.0f32; 3];
        for (k, h) in components.iter().enumerate() {
            let naga::Expression::Literal(naga::Literal::F32(v)) = module.global_expressions[*h] else {
                panic!("{name}: component {k} is not an f32 literal");
            };
            out[k] = v;
        }
        out
    };
    assert_eq!(wgsl_vec3("SUBSURFACE_WRAP_SKIN"), SUBSURFACE_WRAP_SKIN);
    assert_eq!(wgsl_vec3("SUBSURFACE_WRAP_WAX"), SUBSURFACE_WRAP_WAX);
    assert_eq!(wgsl_vec3("SUBSURFACE_WRAP_MARBLE"), SUBSURFACE_WRAP_MARBLE);
}

#[test]
fn the_gpu_shades_the_subsurface_response() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("the_gpu_shades_the_subsurface_response") else { return };
    // The sun 12 degrees above the plate (cosine 0.21) and straight overhead.
    for (elevation, tol) in [(0.21f32.asin(), 0.12), (std::f32::consts::FRAC_PI_2 - 0.01, 0.08)] {
        let cos = elevation.sin();
        let none = gpu_plate(&ctx, SubsurfaceClass::None, elevation);
        let skin = gpu_plate(&ctx, SubsurfaceClass::Skin, elevation);
        let wax = gpu_plate(&ctx, SubsurfaceClass::Wax, elevation);
        println!("#144 GPU plate at sun cosine {cos:.2}: none {none:.1?}, skin {skin:.1?}, wax {wax:.1?} cd/m2");
        check_ratio("GPU", SubsurfaceClass::Skin, cos, skin, none, tol);
        check_ratio("GPU", SubsurfaceClass::Wax, cos, wax, none, tol);
    }
    // The visible effect: a grazing sun leaves a skin plate red-tinted, a plain one neutral.
    let grazing = 0.21f32.asin();
    let none = gpu_plate(&ctx, SubsurfaceClass::None, grazing);
    let skin = gpu_plate(&ctx, SubsurfaceClass::Skin, grazing);
    assert!((none[0] / none[1] - 1.0).abs() < 0.05, "a white Lambert plate stays neutral: {none:?}");
    let resp = SubsurfaceClass::Skin.diffuse_response(0.21);
    assert!(skin[0] / skin[1] > 1.2, "skin carries red toward the terminator: {skin:?}");
    assert!(((skin[0] / skin[1]) / (resp[0] / resp[1]) - 1.0).abs() < 0.05, "red over green as the response: {skin:?}");
}

#[test]
fn the_reference_integrator_shades_the_same_response() {
    let _gpu = crate::gpu_lock();
    for elevation in [0.21f32.asin(), std::f32::consts::FRAC_PI_2 - 0.01] {
        let cos = elevation.sin();
        let none = reference_plate(SubsurfaceClass::None, elevation);
        let skin = reference_plate(SubsurfaceClass::Skin, elevation);
        let marble = reference_plate(SubsurfaceClass::Marble, elevation);
        println!("#144 reference plate at sun cosine {cos:.2}: none {none:.1?}, skin {skin:.1?}, marble {marble:.1?}");
        check_ratio("reference", SubsurfaceClass::Skin, cos, skin, none, 0.08);
        check_ratio("reference", SubsurfaceClass::Marble, cos, marble, none, 0.08);
    }
}

/// Sky light reaches a subsurface plate through the probes, softened but with about the same
/// energy: under a sky above a dark floor the plate's directional light is scaled by the band-1
/// factor, so it is a few percent darker than a Lambert plate, red (which scatters furthest on
/// skin) the most.
#[test]
fn sky_light_through_the_probes_is_softened_but_keeps_its_energy() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("sky_light_through_the_probes_is_softened_but_keeps_its_energy") else {
        return;
    };
    let none = gpu_plate_lit(&ctx, SubsurfaceClass::None, 1.0, true);
    let skin = gpu_plate_lit(&ctx, SubsurfaceClass::Skin, 1.0, true);
    println!("#144 GPU plate under a grey sky (probes): none {none:.2?}, skin {skin:.2?} cd/m2");
    let ratio: Vec<f32> = (0..3).map(|k| skin[k] / none[k]).collect();
    for (k, r) in ratio.iter().enumerate() {
        assert!(none[k] > 0.0, "the sky lights the plate: {none:?}");
        assert!((0.85..=1.0).contains(r), "channel {k}: skin / none = {r} under sky light");
    }
    assert!(ratio[0] < ratio[2], "red is softened the most: {ratio:?}");
}
