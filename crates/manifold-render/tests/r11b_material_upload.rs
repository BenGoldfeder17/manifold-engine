//! R11b: GPU mesh material table upload tests and stylised invariance check.

use bytemuck::Zeroable;
use manifold_assets::{
    AssetRegistry, CoordSpace, GpuMeshMaterial, MESH_MATERIAL_COUNT, MESH_TEX_BYTES, MeshAsset, MeshImportOptions,
    MeshMaterial, MeshNode, PartBuilder, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose};
use manifold_render::{
    DebugView, FrameScene, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode, test_support,
};

fn emissive_quad_mesh(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_box([-0.35, -0.05, 0.2], [0.35, 0.05, 1.1], [0.9, 0.7, 0.4, 1.0], 0.35, 1.5);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let tex = (0..MESH_TEX_BYTES / 4)
        .flat_map(|i| {
            let x = (i % 256) as u8;
            let y = (i / 256) as u8;
            [x.wrapping_add(80), y.wrapping_add(40), 180, 255]
        })
        .collect();
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "emissive quad",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![tex],
        MeshImportOptions::target_height(1.0),
    )
    .with_materials(vec![MeshMaterial {
        name: "glow".into(),
        base_layer: 0,
        emissive: [2.0, 1.0, 0.5],
        roughness: 0.35,
        // Non-authored: still gets a material-table entry (via emissive), while stylised mode
        // ignores non-authored material entries (R14).
        authored: false,
        metallic: 1.0,
        ..MeshMaterial::default()
    }])
}

#[test]
fn material_ids_do_not_change_the_stylised_image() {
    let Some(ctx) = test_support::gpu_context_or_skip("material_ids_do_not_change_the_stylised_image") else {
        return;
    };

    let mut wb = WorldBuilder::new();
    let room = wb.euclidean_room(3, 3, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let cam_cell = room.at(1, 0);
    let quad_cell = room.at(1, 1);
    let world = wb.finish(LevelMeta::default());
    let gpu_cells = pack_cells(&world, &LightBake::flat(world.len(), 0.2));

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(emissive_quad_mesh("quad"), false).unwrap();
    assert_eq!(reg.mesh_materials.len(), 2);

    let placements = [MeshPlacement {
        mesh_id: "quad",
        pose: Pose::new(quad_cell, 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        ..MeshPlacement::default()
    }];
    let frame_with_id = reg.build_gpu_frame(&world, &placements);
    assert!(
        frame_with_id.pool_tris().iter().any(|t| (t.material >> 16) & 0x3FF != 0),
        "expected assigned material id in frame triangles"
    );

    // Same frame with the material id (bits 16-25) cleared by hand on a flat copy.
    let mut frame_cleared = frame_with_id.to_flat();
    for t in &mut frame_cleared.tris {
        t.material &= 0xFC00_FFFF;
    }

    let cam = Camera {
        cell: cam_cell,
        pos: [0.5, 0.25, 0.65],
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        fov_y: 65.0_f32.to_radians(),
        ..Camera::default()
    };

    let render_once = |frame: &manifold_assets::MeshGpuFrame, upload_table: bool| -> Vec<u8> {
        let cfg = RenderConfig {
            quality: RayQuality::High,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (192, 128),
            debug_view: DebugView::None,
            shading: ShadingModel::Stylised,
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &gpu_cells);
        if upload_table {
            let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        } else {
            r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
        }
        let scene = FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(frame),
            sky: world.meta.sky,
            fog_color: [0.0; 3],
            fog_density: 0.0,
            light_color: [1.0; 3],
            ..FrameScene::default()
        };
        r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0
    };

    let img_with_id = render_once(&frame_with_id, true);
    let img_cleared = render_once(&frame_cleared, false);
    assert_eq!(img_with_id, img_cleared, "material ids must not alter stylised rendering");
}

#[test]
fn the_table_is_rewritten_on_a_new_registry() {
    let Some(ctx) = test_support::gpu_context_or_skip("the_table_is_rewritten_on_a_new_registry") else {
        return;
    };

    let mut reg_big = AssetRegistry::empty();
    for i in 0..3 {
        reg_big.add_mesh(emissive_quad_mesh(&format!("q_{i}")), false).unwrap();
    }
    assert_eq!(reg_big.mesh_materials.len(), 4); // 0 + 3 used

    let mut reg_small = AssetRegistry::empty();
    reg_small.add_mesh(emissive_quad_mesh("only_one"), false).unwrap();
    assert_eq!(reg_small.mesh_materials.len(), 2); // 0 + 1 used

    let cfg = RenderConfig { output_size: (64, 64), shading: ShadingModel::Stylised, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);

    let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg_big);
    assert_eq!(r.mesh_material_table().len(), MESH_MATERIAL_COUNT);
    assert_eq!(r.mesh_material_table()[3], reg_big.mesh_materials[3]);

    // Upload the smaller registry -> entry 1 matches reg_small, entries 2.. must be zeroed.
    let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg_small);
    let table = r.mesh_material_table();
    assert_eq!(table[0], GpuMeshMaterial::zeroed());
    assert_eq!(table[1], reg_small.mesh_materials[1]);
    assert!(table[2..].iter().all(|e| *e == GpuMeshMaterial::zeroed()), "stale entries were not zeroed");
}
