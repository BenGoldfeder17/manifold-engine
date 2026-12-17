//! Issue #110 (GPU): a glowing mesh placed with `emits_light: false` is still seen glowing, but
//! lights nothing: no fitted area light (High RIS) and no bounce light from its emission (Ultra GI).

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, AtlasImage, CoordSpace, MaterialOverride, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    MeshOrigin, NO_MESH_TEX, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_resolved_linear, renderer_for};
use manifold_render::{Denoise, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

const FLOOR_MAT: u8 = 201;
const DARK_MAT: u8 = 202;

fn matte(albedo_byte: u8) -> MaterialOverride {
    let alb = AtlasImage { width: 4, height: 4, rgba: [albedo_byte, albedo_byte, albedo_byte, 255].repeat(16) };
    let orm = AtlasImage { width: 4, height: 4, rgba: [255, 255, 0, 255].repeat(16) };
    let mut ov = MaterialOverride::new(alb);
    ov.orm = Some(orm);
    ov
}

/// A glowing 0.85-cell square panel facing down.
fn ceiling_panel(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    let h = 0.425;
    pb.add_quad([[-h, -h, 0.0], [-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0]], [0.0, 0.0, -1.0], [1.0; 4], 0.9, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let mat =
        MeshMaterial { name: "glow".into(), emissive: [4.0, 4.0, 4.0], roughness: 0.9, ..MeshMaterial::default() };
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
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(vec![mat])
}

fn mean_luma(pixels: &[[f32; 4]], w: u32, x0: u32, y0: u32, rw: u32, rh: u32) -> f32 {
    let mut sum = 0.0f64;
    for y in y0..(y0 + rh) {
        for x in x0..(x0 + rw) {
            let p = pixels[(y * w + x) as usize];
            sum += f64::from(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]);
        }
    }
    (sum / f64::from(rw * rh)) as f32
}

#[test]
fn opted_out_emissive_mesh_glows_but_lights_nothing() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_110_emits_light") else { return };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(1, 1, 0.0, 2.0, FLOOR_MAT, DARK_MAT, DARK_MAT, false, 0);
    let c0 = room.at(0, 0);
    let world = wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        fog_density: 0.0,
        ..LevelMeta::default()
    });
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.0));

    let mut reg = AssetRegistry::empty();
    reg.set_material_override(FLOOR_MAT, matte(188)).unwrap();
    reg.set_material_override(DARK_MAT, matte(5)).unwrap();
    reg.add_mesh(ceiling_panel("panel"), false).unwrap();

    let placement = |emits_light: bool| MeshPlacement {
        mesh_id: "panel",
        pose: Pose::new(c0, 0.5, 0.5, 0.0),
        z_offset: 1.55,
        emits_light,
        ..Default::default()
    };
    let frame_on = reg.build_gpu_frame(&world, &[placement(true)]);
    let frame_off = reg.build_gpu_frame(&world, &[placement(false)]);
    assert_eq!(frame_on.emissive_lights.len(), 1);
    assert!(frame_off.emissive_lights.is_empty());

    let floor_cam = Camera {
        cell: c0,
        pos: [0.5, 0.12, 0.72],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: -0.95,
        fov_y: 58.0_f32.to_radians(),
        ..Camera::default()
    };
    let panel_cam = Camera { pos: [0.5, 0.5, 0.6], pitch: 1.45, ..floor_cam };
    let ev100 = 9.0;

    let render = |quality: RayQuality, frame: &manifold_assets::MeshGpuFrame, cam: Camera, n_frames: u32| -> f32 {
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading: ShadingModel::Physical,
                quality,
                denoise: Denoise::Raw,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (96, 96),
                ..RenderConfig::default()
            },
        );
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.sync_material_overrides(&ctx.device, &ctx.queue, &reg);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let mut acc = 0.0f64;
        for f in 0..n_frames {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(frame),
                sky: SkySettings { enabled: false, ..SkySettings::default() },
                fog_density: 0.0,
                post: manual_exposure(ev100),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
            let lin = read_resolved_linear(&ctx, &r);
            acc += f64::from(mean_luma(&lin, 96, 36, 36, 24, 24));
        }
        (acc / f64::from(n_frames)) as f32
    };

    for (quality, frames) in [(RayQuality::High, 24), (RayQuality::Ultra, 40)] {
        let floor_on = render(quality, &frame_on, floor_cam, frames);
        let floor_off = render(quality, &frame_off, floor_cam, frames);
        eprintln!("issue 110 {quality:?}: floor lit by panel {floor_on:.5}, opted out {floor_off:.5}");
        assert!(floor_on > 0.02, "{quality:?}: the ordinary panel must light the floor ({floor_on})");
        assert!(
            floor_off < 0.03 * floor_on,
            "{quality:?}: an opted-out panel must add no light to the floor ({floor_off} vs {floor_on})"
        );
    }

    // The panel itself looks the same to the camera either way.
    let panel_on = render(RayQuality::High, &frame_on, panel_cam, 8);
    let panel_off = render(RayQuality::High, &frame_off, panel_cam, 8);
    eprintln!("issue 110: panel seen by the camera {panel_on:.4} (lit) / {panel_off:.4} (opted out)");
    assert!(panel_on > 0.1, "the panel must be visibly glowing ({panel_on})");
    assert!(
        (panel_off / panel_on - 1.0).abs() < 0.05,
        "an opted-out panel must still glow to the camera ({panel_off} vs {panel_on})"
    );
}
