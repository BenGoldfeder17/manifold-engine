//! Issue #122 (GPU, physical shading): a first-person view model is lit by dynamic lights and
//! the flashlight as if it were at least 0.75 cells (1.5 m) from each, so a light held near the
//! camera no longer burns it out; the same mesh placed as world geometry keeps true
//! inverse-square falloff.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshNode, MeshOrigin,
    NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{
    Denoise, DynamicLightInput, FlashlightState, FrameScene, LightUnits, RayQuality, RenderConfig, ShadingModel,
    UpscaleMode,
};

const DARK_MAT: u8 = 202;
/// The clamp distance in cells (`VIEW_MODEL_MIN_LIGHT_DIST` in `light_phys_lights.wgsl`).
const CLAMP_CELLS: f32 = 0.75;

/// A matte grey 0.08-cell cube centred on its origin.
fn cube() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-0.04; 3], [0.04; 3], [0.6, 0.6, 0.6, 1.0], 0.95, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        "cube",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
}

#[test]
fn lights_near_the_camera_do_not_burn_out_a_view_model() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_122_view_model_clamp") else { return };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 1, 0.0, 1.6, DARK_MAT, DARK_MAT, DARK_MAT, false, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));
    let mut reg = AssetRegistry::empty();
    let alb = AtlasImage { width: 4, height: 4, rgba: [5, 5, 5, 255].repeat(16) };
    reg.set_material_override(DARK_MAT, MaterialOverride::new(alb)).unwrap();
    reg.add_mesh(cube(), false).unwrap();

    let c0 = room.at(0, 0);
    let camera = Camera {
        cell: c0,
        pos: [0.55, 0.5, 0.8],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 40.0_f32.to_radians(),
        ..Camera::default()
    };
    // The cube's near face is 0.30 cells ahead of the eye.
    let face_dist = 0.30f32;
    let place = |view_model: bool| MeshPlacement {
        mesh_id: "cube",
        pose: Pose::new(c0, camera.pos[0] + face_dist + 0.04, 0.5, 0.0),
        z_offset: camera.pos[2],
        absolute_z: true,
        view_model,
        ..Default::default()
    };
    let frame_vm = reg.build_gpu_frame(&world, &[place(true)]);
    let frame_world = reg.build_gpu_frame(&world, &[place(false)]);

    // Mean luminance of the 6 x 6 pixels at the centre of the view (the cube's near face).
    let centre = |frame: &manifold_assets::MeshGpuFrame, lights: &[DynamicLightInput], flashlight: FlashlightState| {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading: ShadingModel::Physical,
                quality: RayQuality::Off,
                denoise: Denoise::Raw,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (64, 64),
                ..RenderConfig::default()
            },
        );
        r.set_probe_updates(false);
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.sync_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        for f in 0..2 {
            let scene = FrameScene {
                world: Some(&world),
                camera,
                meshes: Some(frame),
                dynamic_lights: lights,
                flashlight,
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(8.0),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        let lin = read_resolved_linear(&ctx, &r);
        let mut sum = 0.0f32;
        for y in 29..35 {
            for x in 29..35 {
                let p = lin[y * 64 + x];
                sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            }
        }
        sum / 36.0
    };
    let no_flash = FlashlightState::default();

    // A 1,800 cd lantern 0.05 cells ahead of the eye: 0.25 cells (0.5 m) from the cube's face.
    let lantern = DynamicLightInput {
        cell: c0,
        pos: [camera.pos[0] + 0.05, 0.5, camera.pos[2]],
        color: [1.0; 3],
        intensity: 1_800.0,
        radius: 6.0,
        units: LightUnits::Candela,
        casts_shadow: false,
        ..DynamicLightInput::default()
    };
    let world_l = centre(&frame_world, &[lantern], no_flash);
    let vm_l = centre(&frame_vm, &[lantern], no_flash);
    let want = (0.25f32 / CLAMP_CELLS).powi(2);
    eprintln!(
        "issue 122 lantern: world {world_l:.4}, view model {vm_l:.4} (ratio {:.4}, want {want:.4})",
        vm_l / world_l
    );
    assert!(world_l > 0.05, "the lantern must light the cube ({world_l})");
    assert!((vm_l / world_l / want - 1.0).abs() < 0.05, "view model {vm_l} vs world {world_l}: want ratio {want}");

    // A shadow-casting lantern is clamped just the same (view models take every light unshadowed).
    let vm_shadowed = centre(&frame_vm, &[DynamicLightInput { casts_shadow: true, ..lantern }], no_flash);
    assert!((vm_shadowed / vm_l - 1.0).abs() < 0.02, "{vm_shadowed} vs {vm_l}");

    // The headlamp: the face is 0.30 cells (0.6 m) from the eye.
    let flash = FlashlightState { enabled: true, ..FlashlightState::default() };
    let world_f = centre(&frame_world, &[], flash);
    let vm_f = centre(&frame_vm, &[], flash);
    let want = (face_dist / CLAMP_CELLS).powi(2);
    eprintln!(
        "issue 122 headlamp: world {world_f:.4}, view model {vm_f:.4} (ratio {:.4}, want {want:.4})",
        vm_f / world_f
    );
    assert!(world_f > 0.05);
    assert!((vm_f / world_f / want - 1.0).abs() < 0.05, "view model {vm_f} vs world {world_f}: want ratio {want}");

    // A light farther away than the clamp (0.78 cells behind the face) lights the view model
    // exactly as it lights the world.
    let far = DynamicLightInput { pos: [0.07, 0.5, camera.pos[2]], intensity: 20_000.0, ..lantern };
    let world_far = centre(&frame_world, &[far], no_flash);
    let vm_far = centre(&frame_vm, &[far], no_flash);
    eprintln!("issue 122 far light: world {world_far:.4}, view model {vm_far:.4}");
    assert!(world_far > 0.05);
    assert!((vm_far / world_far - 1.0).abs() < 0.02, "beyond the clamp nothing changes: {vm_far} vs {world_far}");
}
