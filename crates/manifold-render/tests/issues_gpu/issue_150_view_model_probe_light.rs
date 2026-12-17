//! Issue #150 (GPU, physical shading): a first-person view model takes indirect light from the
//! probes around the camera: diffuse that does not collapse when the model pokes through a
//! wall, and the indirect specular term it never had (it casts no reflection ray), so gloss and
//! grain read.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, MeshOrigin, NO_MESH_TEX,
    PartBuilder,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, read_light_targets, renderer_for};
use manifold_render::{Denoise, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

const SOUTH: f32 = -std::f32::consts::FRAC_PI_2;

/// A 3 x 3 open-sky room lit by the sky and a sun standing in the south.
fn level() -> World {
    let toml = "name = \"view model probes\"\ngeometry_mode = \"euclidean\"\nfog_density = 0.0\n\
         [sky]\nenabled = true\nzenith_color = [0.1, 0.24, 0.58]\nhorizon_color = [0.55, 0.7, 0.88]\n\
         sun_dir = [0.0, -0.5, 0.85]\nsun_color = [1.0, 0.96, 0.88]\nsun_intensity = 2.6\n\
         [spawn]\nroom = \"r\"\nx = 0.5\ny = 0.5\n\
         [[rooms]]\nid = \"r\"\nwidth = 3\ndepth = 3\nfloor_mat = \"white_tile\"\nwall_mat = \"plaster\"\n\
         open_sky = true\nlight_every = 0\n";
    LevelBlueprint::from_toml_str(toml).and_then(|b| b.compile()).expect("test world")
}

/// A semi-gloss grey 0.1-cell cube centred on its origin.
fn cube() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.set_metallic(0.0);
    pb.add_box([-0.05; 3], [0.05; 3], [0.6, 0.6, 0.6, 1.0], 0.4, 0.0);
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
fn view_models_take_probe_diffuse_and_specular_at_the_camera() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = physical_context_or_skip("issue_150_view_model_probes") else { return };
    let world = level();
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(cube(), false).unwrap();
    let spawn = world.meta.spawn.cell;
    let south_mid = world.cell(spawn).edges[0].to;
    let centre = world.cell(south_mid).edges[1].to;

    // The cube's near face is 0.30 cells ahead of a camera looking south: that face looks north,
    // away from the sun, so everything it shows is indirect light.
    let frame_for = |cam: &Camera, view_model: bool| -> MeshGpuFrame {
        let placement = MeshPlacement {
            mesh_id: "cube",
            pose: Pose::new(cam.cell, cam.pos[0], cam.pos[1] - 0.35, SOUTH),
            z_offset: cam.pos[2],
            absolute_z: true,
            view_model,
            ..Default::default()
        };
        reg.build_gpu_frame(&world, &[placement])
    };
    // (diffuse, specular) luminance of the 6 x 6 pixels at the centre of the view.
    let measure = |cam: Camera, view_model: bool| -> (f32, f32) {
        let frame = frame_for(&cam, view_model);
        let mut r = renderer_for(
            &ctx,
            RenderConfig {
                shading: ShadingModel::Physical,
                quality: RayQuality::High,
                denoise: Denoise::Raw,
                upscale_mode: UpscaleMode::Bilinear,
                output_size: (64, 64),
                ..RenderConfig::default()
            },
        );
        r.upload_cells(&ctx.device, &ctx.queue, &packed);
        r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        for f in 0..40 {
            let scene = FrameScene {
                world: Some(&world),
                camera: cam,
                meshes: Some(&frame),
                sky: world.meta.sky,
                fog_density: 0.0,
                post: manual_exposure(12.0),
                reset_history: f == 0,
                ..FrameScene::default()
            };
            let _ = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene);
        }
        let lt = read_light_targets(&ctx, &r);
        let luma = |p: [f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let (mut d, mut s) = (0.0f32, 0.0f32);
        for y in 29..35 {
            for x in 29..35 {
                let i = y * lt.width as usize + x;
                d += luma(lt.diff[i]);
                s += luma(lt.spec[i]);
            }
        }
        (d / 36.0, s / 36.0)
    };

    let fov_y = 40.0_f32.to_radians();
    let mid = Camera { cell: centre, pos: [0.5, 0.6, 0.8], yaw: SOUTH, pitch: 0.0, fov_y, ..Camera::default() };
    // 0.15 cells from the room's south wall: the cube is beyond the wall, outside the world.
    let at_wall = Camera { cell: south_mid, pos: [0.5, 0.21, 0.8], ..mid };

    let (vm_d, vm_s) = measure(mid, true);
    let (world_d, world_s) = measure(mid, false);
    let (wall_d, wall_s) = measure(at_wall, true);
    eprintln!(
        "issue 150: view model diff {vm_d:.4} spec {vm_s:.4}; same cube in the world diff {world_d:.4} spec \
         {world_s:.4}; view model through the wall diff {wall_d:.4} spec {wall_s:.4}"
    );
    assert!(vm_d > 0.01, "the view model must get indirect diffuse light ({vm_d})");
    assert!(vm_s > 0.02 * vm_d, "the view model must get indirect specular light ({vm_s} vs diffuse {vm_d})");
    assert!(
        (0.5..2.0).contains(&(vm_d / world_d)),
        "about the diffuse the same cube gets in the world: {vm_d} vs {world_d}"
    );
    assert!(wall_d > 0.5 * vm_d, "pushed through a wall, the view model keeps its light ({wall_d} vs {vm_d})");
    assert!(wall_s > 0.5 * vm_s, "and its specular ({wall_s} vs {vm_s})");
}
