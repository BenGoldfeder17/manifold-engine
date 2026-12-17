//! Issue #156: `MeshMaterial::translucency` is thin-sheet diffuse transmission for any material
//! (cloth, canvas, leaves), and not for direct sun on the visible surface alone: light also comes
//! through a sheet from local lights, and the far side of a sheet lights what is behind it through
//! bounce rays and probes, so the inside of a sunlit tent is no longer black.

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
    DebugView, DynamicLightInput, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode, ev100_to_exposure,
};

const W: u32 = 160;
const H: u32 = 90;
const MAT_FLOOR: u8 = 200;
const MAT_WALL: u8 = 201;

fn phys_cfg(quality: RayQuality) -> RenderConfig {
    RenderConfig {
        quality,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (W, H),
        debug_view: DebugView::None,
        shading: ShadingModel::Physical,
        ..RenderConfig::default()
    }
}

fn grey_override(lin: f32) -> MaterialOverride {
    let v = (linear_to_srgb(lin) * 255.0).round() as u8;
    let alb = AtlasImage { width: 4, height: 4, rgba: [v, v, v, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

fn cloth(translucency: f32) -> MeshMaterial {
    MeshMaterial { name: "canvas".into(), double_sided: true, translucency, ..MeshMaterial::default() }
        .with_surface(0.9, 0.0)
}

fn mesh(id: &str, pb: PartBuilder, translucency: f32) -> MeshAsset {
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
    .with_materials(vec![cloth(translucency)])
}

/// Mean linear luminance (cd/m2) of the middle of the picture.
fn centre_luminance(ctx: &GpuContext, r: &manifold_render::Renderer, ev100: f32) -> f32 {
    let lin = read_resolved_linear(ctx, r);
    let (rw, rh) = r.render_size();
    let p_exp = ev100_to_exposure(ev100);
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in (rh / 2 - 8)..(rh / 2 + 8) {
        for x in (rw / 2 - 8)..(rw / 2 + 8) {
            let c = lin[(y * rw + x) as usize];
            sum += f64::from(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / f64::from(p_exp);
            n += 1;
        }
    }
    (sum / n as f64) as f32
}

/// A tent (four walls and a roof of one-sided canvas, no floor) under a 45-degree sun and a black
/// sky; the camera is inside and looks straight down at the floor, which the sun cannot reach.
/// Returns the floor's luminance.
fn tent_floor(ctx: &GpuContext, translucency: f32, quality: RayQuality, probes: bool, frames: u32) -> f32 {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, 3.0, MAT_FLOOR, MAT_WALL, mat::SKY, false, 0);
    wb.open_boundary(&room);
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let sky = SkySettings {
        enabled: true,
        zenith_color: [0.0; 3],
        horizon_color: [0.0; 3],
        sun_intensity: 0.0,
        sun_dir: [s, 0.0, s],
        sun_color: [1.0, 1.0, 1.0],
        sun_illuminance_lux: 100_000.0,
        ..SkySettings::default()
    };
    let world = wb.finish(LevelMeta {
        name: "issue156_tent".into(),
        geometry_mode: GeometryMode::Euclidean,
        sky,
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let (lo, hi, top) = (0.1f32, 0.9f32, 0.8f32);
    let col = [0.8, 0.8, 0.8, 1.0];
    let mut pb = PartBuilder::new(0);
    pb.add_quad([[hi, lo, 0.0], [hi, hi, 0.0], [hi, hi, top], [hi, lo, top]], [1.0, 0.0, 0.0], col, 0.9, 0.0);
    pb.add_quad([[lo, hi, 0.0], [lo, lo, 0.0], [lo, lo, top], [lo, hi, top]], [-1.0, 0.0, 0.0], col, 0.9, 0.0);
    pb.add_quad([[hi, hi, 0.0], [lo, hi, 0.0], [lo, hi, top], [hi, hi, top]], [0.0, 1.0, 0.0], col, 0.9, 0.0);
    pb.add_quad([[lo, lo, 0.0], [hi, lo, 0.0], [hi, lo, top], [lo, lo, top]], [0.0, -1.0, 0.0], col, 0.9, 0.0);
    pb.add_quad([[lo, lo, top], [hi, lo, top], [hi, hi, top], [lo, hi, top]], [0.0, 0.0, 1.0], col, 0.9, 0.0);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, grey_override(0.5)).expect("floor");
    reg.set_material_override(MAT_WALL, grey_override(0.05)).expect("wall");
    reg.add_mesh(mesh("tent", pb, translucency), false).expect("tent");

    let cell = room.at(1, 1);
    let places = [MeshPlacement { mesh_id: "tent", pose: Pose::new(cell, 0.0, 0.0, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&world, &places);
    let mut r = renderer_for(ctx, phys_cfg(quality));
    r.set_probe_updates(probes);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let ev100 = 10.0;
    let post = manual_exposure(ev100);
    let cam = Camera { cell, pos: [0.5, 0.5, 0.6], yaw: 0.0, pitch: -1.5, ..Camera::default() };
    let _ = render_frames(ctx, &mut r, frames, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    centre_luminance(ctx, &r, ev100)
}

#[test]
fn the_inside_of_a_sunlit_tent_is_lit_through_its_canvas() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("the_inside_of_a_sunlit_tent_is_lit_through_its_canvas") else { return };
    // Bounce rays alone (Ultra traces a full bounce when probes are off).
    let opaque = tent_floor(&ctx, 0.0, RayQuality::Ultra, false, 8);
    let half = tent_floor(&ctx, 0.3, RayQuality::Ultra, false, 8);
    let full = tent_floor(&ctx, 0.6, RayQuality::Ultra, false, 8);
    // The default path: probes carry the light (they converge over some frames).
    let probes_opaque = tent_floor(&ctx, 0.0, RayQuality::High, true, 48);
    let probes_full = tent_floor(&ctx, 0.6, RayQuality::High, true, 48);
    println!(
        "#156 tent floor luminance (cd/m2): bounce rays, translucency 0 / 0.3 / 0.6 = {opaque:.2} / {half:.2} / {full:.2}; probes, 0 / 0.6 = {probes_opaque:.2} / {probes_full:.2}"
    );
    assert!(opaque < 1.0, "an opaque tent is dark inside under a black sky, got {opaque}");
    assert!(full > 100.0, "canvas at translucency 0.6 must light the floor inside, got {full}");
    assert!(full > 50.0 * opaque.max(0.01));
    let ratio = full / half;
    assert!((1.6..=2.4).contains(&ratio), "the light inside follows the translucency: 0.6 / 0.3 gave {ratio}");
    // With probes the opaque tent is not black: the cell's probe grid is coarser than the tent, so
    // some light from outside reaches the floor (an existing limit of the probes). The canvas
    // must add clearly to it.
    assert!(
        probes_full > probes_opaque + 500.0,
        "probes: the canvas lights the tent's floor ({probes_opaque} -> {probes_full})"
    );
}

/// A sheet across a closed, unlit room with a lamp behind it; the camera looks at the side the
/// lamp does not reach. Returns that side's luminance.
fn sheet_with_lamp_behind(ctx: &GpuContext, translucency: f32, casts_shadow: bool, quality: RayQuality) -> f32 {
    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(1, 1, 0.0, 1.4, MAT_FLOOR, MAT_WALL, mat::CEIL_TILE, false, 0);
    let world = wb.finish(LevelMeta {
        name: "issue156_lamp".into(),
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let cell = room.at(0, 0);
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let mut pb = PartBuilder::new(0);
    pb.add_quad(
        [[0.6, 0.94, 0.0], [0.6, 0.06, 0.0], [0.6, 0.06, 1.4], [0.6, 0.94, 1.4]],
        [-1.0, 0.0, 0.0],
        [0.8, 0.8, 0.8, 1.0],
        0.9,
        0.0,
    );
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(MAT_FLOOR, grey_override(0.02)).expect("floor");
    reg.set_material_override(MAT_WALL, grey_override(0.02)).expect("wall");
    reg.add_mesh(mesh("sheet", pb, translucency), false).expect("sheet");
    let places = [MeshPlacement { mesh_id: "sheet", pose: Pose::new(cell, 0.0, 0.0, 0.0), ..Default::default() }];
    let frame = reg.build_gpu_frame(&world, &places);
    let mut r = renderer_for(ctx, phys_cfg(quality));
    r.set_probe_updates(false);
    r.upload_cells(&ctx.device, &ctx.queue, &packed);
    r.upload_material_overrides(&ctx.device, &ctx.queue, &reg);
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let lights = [DynamicLightInput {
        cell,
        pos: [0.8, 0.5, 0.7],
        color: [1.0, 1.0, 1.0],
        intensity: 4.0,
        radius: 6.0,
        casts_shadow,
        ..DynamicLightInput::default()
    }];
    let ev100 = 6.0;
    let post = manual_exposure(ev100);
    let cam = Camera { cell, pos: [0.15, 0.5, 0.7], yaw: 0.0, pitch: 0.0, ..Camera::default() };
    let _ = render_frames(ctx, &mut r, 16, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        dynamic_lights: &lights,
        sky: world.meta.sky,
        fog_density: 0.0,
        post,
        reset_history: reset,
        ..FrameScene::default()
    });
    centre_luminance(ctx, &r, ev100)
}

#[test]
fn a_lamp_behind_a_translucent_sheet_lights_its_near_side() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("a_lamp_behind_a_translucent_sheet_lights_its_near_side") else { return };
    for (casts_shadow, quality, what) in [
        (true, RayQuality::High, "shadowed lamp (sampled light job)"),
        (false, RayQuality::High, "unshadowed lamp"),
        (true, RayQuality::Off, "ray quality off"),
    ] {
        let opaque = sheet_with_lamp_behind(&ctx, 0.0, casts_shadow, quality);
        let half = sheet_with_lamp_behind(&ctx, 0.3, casts_shadow, quality);
        let full = sheet_with_lamp_behind(&ctx, 0.6, casts_shadow, quality);
        println!("#156 sheet, {what}: translucency 0 / 0.3 / 0.6 = {opaque:.3} / {half:.3} / {full:.3} cd/m2");
        assert!(full > 20.0 * opaque.max(1.0e-3), "{what}: the lamp must show through ({opaque} -> {full})");
        let ratio = full / half;
        assert!((1.6..=2.4).contains(&ratio), "{what}: the light through follows the translucency, ratio {ratio}");
    }
}
