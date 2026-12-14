//! R72a: GPU upload readback verification of physical coverage-preserving alpha mips.

mod foliage_scene;

use foliage_scene::{card_tree_mesh, leaf_blob_layer, open_yard, registry_with};
use manifold_assets::MESH_TEX_SIZE;
use manifold_assets::mesh_texture::{LARGE_MESH_TEX_SIZE, MeshTexClass, cutout_alpha_planes, layer_mip_chain};
use manifold_assets::starter::MeshPlacement;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::Pose;
use manifold_render::test_support::{manual_exposure, physical_context_or_skip, render_frames, renderer_for};
use manifold_render::{DebugView, EV100_UNITY, FrameScene, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

#[test]
fn uploaded_alpha_mips_match_planes_and_stylised() {
    let Some(ctx) = physical_context_or_skip("uploaded_alpha_mips_match_planes_and_stylised") else { return };

    let leaf_256 = leaf_blob_layer(MESH_TEX_SIZE, 0x72A0_F011);
    let phys_planes = cutout_alpha_planes(&leaf_256, MESH_TEX_SIZE);
    let styl_chain = layer_mip_chain(&leaf_256, MESH_TEX_SIZE, false);

    // Physical mode: levels 1..=4 alpha matches cutout_alpha_planes byte for byte.
    let cfg_phys = RenderConfig {
        shading: ShadingModel::Physical,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (128, 72),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r_phys = renderer_for(&ctx, cfg_phys);
    r_phys.upload_mesh_textures(&ctx.device, &ctx.queue, std::slice::from_ref(&leaf_256));
    for lvl in 1..=4u32 {
        let gpu = r_phys
            .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Standard.word(0), lvl)
            .expect("read physical mip level");
        let gpu_alpha: Vec<u8> = gpu.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        assert_eq!(
            gpu_alpha, phys_planes[lvl as usize],
            "physical uploaded mip {lvl} alpha differed from cutout_alpha_planes"
        );
    }

    // Stylised mode: levels 1..=4 alpha matches plain mip chain byte for byte.
    let cfg_styl = RenderConfig { shading: ShadingModel::Stylised, ..cfg_phys };
    let mut r_styl = renderer_for(&ctx, cfg_styl);
    r_styl.upload_mesh_textures(&ctx.device, &ctx.queue, std::slice::from_ref(&leaf_256));
    for lvl in 1..=4u32 {
        let gpu = r_styl
            .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Standard.word(0), lvl)
            .expect("read stylised mip level");
        let gpu_alpha: Vec<u8> = gpu.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        let styl_alpha: Vec<u8> = styl_chain[lvl as usize].as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        assert_eq!(gpu_alpha, styl_alpha, "stylised uploaded mip {lvl} alpha differed from plain chain");
    }

    // Also verify a 1024 large layer when the device stores full 1024 layers.
    if r_phys.large_mesh_texture_size() == LARGE_MESH_TEX_SIZE {
        let leaf_1024 = leaf_blob_layer(LARGE_MESH_TEX_SIZE, 0x72A0_1024);
        let phys_large = cutout_alpha_planes(&leaf_1024, LARGE_MESH_TEX_SIZE);
        r_phys.upload_large_mesh_textures(&ctx.device, &ctx.queue, &[leaf_1024]);
        for lvl in 1..=4u32 {
            let gpu = r_phys
                .read_mesh_layer_level(&ctx.device, &ctx.queue, MeshTexClass::Large.word(0), lvl)
                .expect("read physical large mip level");
            let gpu_alpha: Vec<u8> = gpu.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
            assert_eq!(
                gpu_alpha, phys_large[lvl as usize],
                "physical uploaded large mip {lvl} alpha differed from cutout_alpha_planes"
            );
        }
    }
}

#[test]
#[ignore = "R72a verification shot: physical DebugView::Albedo of distant card tree"]
fn r72a_distant_tree_albedo_shot() {
    let Some(ctx) = physical_context_or_skip("r72a_distant_tree_albedo_shot") else { return };
    let (world, patch) = open_yard(24, 12, 12.0);
    let reg = registry_with(vec![card_tree_mesh("tree", 8, 0x72A0_7EE5)]);
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "tree", pose: Pose::new(patch.at(16, 6), 0.5, 0.5, 0.0), ..Default::default() }],
    );
    let cam = Camera {
        cell: patch.at(2, 6),
        pos: [0.5, 0.5, 1.5],
        yaw: 0.0,
        pitch: 0.02,
        fov_y: 55.0_f32.to_radians(),
        ..Camera::default()
    };
    let (w, h) = (640u32, 360u32);
    let cfg = RenderConfig {
        shading: ShadingModel::Physical,
        debug_view: DebugView::Albedo,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: (w, h),
        quality: RayQuality::Low,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.5)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    let rgba = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
        world: Some(&world),
        camera: cam,
        meshes: Some(&frame),
        sky: world.meta.sky,
        fog_density: 0.0,
        post: manual_exposure(EV100_UNITY),
        reset_history: reset,
        ..FrameScene::default()
    });
    let out = std::env::var("R72A_SHOT_OUT").unwrap_or_else(|_| "r72a_distant_tree_albedo.png".into());
    let img = manifold_assets::AtlasImage { width: w, height: h, rgba };
    std::fs::write(&out, img.encode_png().unwrap()).unwrap();
    println!("wrote {out}");
}
