//! Issues #147 and #149 on the GPU: shared registry layers get the mips of their kind, and one
//! mesh draws a layer of its own next to a shared layer of the same size.

use manifold_assets::bvh::MeshGpuFrame;
use manifold_assets::mesh_texture::layer_levels;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshLayerKind, MeshNode, PartBuilder, shared_layer,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{LevelMeta, Pose};
use manifold_render::{
    DebugView, FrameScene, QualityPreset, RayQuality, RenderConfig, Renderer, ShadingModel, UpscaleMode, test_support,
};

fn striped_layer(side: u32, even: [u8; 4], odd: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for _y in 0..side {
        for x in 0..side {
            out.extend_from_slice(if x % 2 == 0 { &even } else { &odd });
        }
    }
    out
}

#[test]
fn shared_layers_are_uploaded_with_the_mips_of_their_kind() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = test_support::gpu_context_or_skip("shared_layers_are_uploaded_with_the_mips_of_their_kind") else {
        return;
    };
    let orm = striped_layer(MESH_TEX_SIZE, [255, 0, 255, 255], [255, 255, 255, 255]);
    let normal = striped_layer(MESH_TEX_SIZE, [204, 128, 230, 255], [51, 128, 230, 255]);

    let mut reg = AssetRegistry::empty();
    let as_colour = reg.add_texture_layer(orm.clone()).unwrap();
    let as_data = reg.add_texture_layer_of_kind(orm.clone(), MeshLayerKind::ORM).unwrap();
    let as_normal = reg.add_texture_layer_of_kind(normal.clone(), MeshLayerKind::Normal).unwrap();

    let cfg = RenderConfig { output_size: (64, 64), shading: ShadingModel::Stylised, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let mip1 = |r: &Renderer, word: u32| r.read_mesh_layer_level(&ctx.device, &ctx.queue, word, 1).unwrap();
    // The same bytes: averaged as stored when tagged ORM (g = 128), in linear light as colour (188).
    assert!(mip1(&r, as_data).as_chunks::<4>().0.iter().all(|&p| p == [255, 128, 255, 255]));
    assert!(mip1(&r, as_colour).as_chunks::<4>().0.iter().all(|&p| p == [255, 188, 255, 255]));
    // The normal layer's mip holds the mean direction and, in alpha, the mean length (< 255).
    let n1 = mip1(&r, as_normal);
    assert_eq!(n1, layer_levels(&normal, MESH_TEX_SIZE, MeshLayerKind::Normal, false)[1]);
    assert!(n1.as_chunks::<4>().0.iter().all(|p| p[3] < 240), "no mean length in the normal mip's alpha");

    // Layers added after the first upload go through the append path with their kind too.
    let later = reg.add_texture_layer_of_kind(orm, MeshLayerKind::Data).unwrap();
    let _ = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg);
    assert!(mip1(&r, later).as_chunks::<4>().0.iter().all(|&p| p == [255, 128, 255, 255]));
    assert!(mip1(&r, as_colour).as_chunks::<4>().0.iter().all(|&p| p == [255, 188, 255, 255]));
}

fn flat(c: [u8; 3]) -> Vec<u8> {
    striped_layer(MESH_TEX_SIZE, [c[0], c[1], c[2], 255], [c[0], c[1], c[2], 255])
}

/// Two upright half-cell quads side by side, facing -X: one on `word_a`, one on `word_b`.
fn two_quads(id: &str, word_a: u32, word_b: u32, own: Vec<Vec<u8>>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(word_a);
    pb.add_quad(
        [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.5, 1.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    pb.set_texture(word_b);
    pb.add_quad(
        [[0.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.0, 1.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], own, 1.0)
}

#[test]
fn one_mesh_draws_an_own_layer_and_a_shared_layer_of_the_same_size() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) =
        test_support::gpu_context_or_skip("one_mesh_draws_an_own_layer_and_a_shared_layer_of_the_same_size")
    else {
        return;
    };
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(7, 3, 0.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CONCRETE, true, 0);
    let world = b.finish(LevelMeta { name: "shared layers".into(), fog_density: 0.0, ..LevelMeta::default() });

    let mut reg = AssetRegistry::empty();
    // Layer 0 is blue, so a shared word mistaken for an own one (or the reverse) shows as blue.
    reg.add_texture_layer(flat([0, 0, 255])).unwrap();
    let green = reg.add_texture_layer(flat([0, 255, 0])).unwrap();
    assert_eq!(green, 1);
    // The mesh owns a red layer (its local layer 0) and shares the green one.
    reg.add_mesh(two_quads("mixed", 0, shared_layer(green), vec![flat([255, 0, 0])]), false).unwrap();
    assert_eq!(reg.mesh("mixed").unwrap().tex_base, 2);

    let size = (320u32, 180u32);
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.35)));
    let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let pl = MeshPlacement { mesh_id: "mixed", pose: Pose::new(patch.at(4, 1), 0.5, 0.5, 0.0), ..Default::default() };
    let frame: MeshGpuFrame = reg.build_gpu_frame(&world, &[pl]);
    let camera = Camera {
        cell: patch.at(1, 1),
        pos: [0.5, 0.5, 0.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    };
    let scene = FrameScene {
        world: Some(&world),
        camera,
        meshes: Some(&frame),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0;

    let (mut red, mut green_px, mut blue) = (0u32, 0u32, 0u32);
    for p in rgba.as_chunks::<4>().0 {
        if p[0] > 180 && p[1] < 70 && p[2] < 70 {
            red += 1;
        } else if p[1] > 180 && p[0] < 70 && p[2] < 70 {
            green_px += 1;
        } else if p[2] > 180 && p[0] < 70 && p[1] < 70 {
            blue += 1;
        }
    }
    eprintln!("issue 149: {red} red (own layer), {green_px} green (shared layer), {blue} blue px");
    assert!(red > 500, "the mesh's own layer is not drawn red ({red} px)");
    assert!(green_px > 500, "the shared layer is not drawn green ({green_px} px)");
    assert!(red.abs_diff(green_px) * 4 < red, "the two halves differ in size: {red} vs {green_px}");
    assert_eq!(blue, 0, "a triangle sampled registry layer 0");
}
