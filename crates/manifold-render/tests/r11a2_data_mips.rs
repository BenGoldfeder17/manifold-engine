//! R11a2: GPU readback tests proving normal and ORM layers receive data mips on upload, append,
//! and baseline-device reduction.

use std::time::Instant;

use manifold_assets::mesh_texture::{layer_levels, normal_mip_chain};
use manifold_assets::{
    AssetRegistry, CoordSpace, LARGE_MESH_TEX_SIZE, MESH_TEX_LARGE_BIT, MESH_TEX_SIZE, MeshAsset, MeshImportOptions,
    MeshLayerKind, MeshMaterial, MeshNode, PartBuilder, mip_level_count,
};
use manifold_render::{
    BackendPreference, RenderConfig, Renderer, ShadingModel, create_headless_context_with_texture_layers, test_support,
};

fn solid_layer(side: u32, px: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for _ in 0..(side * side) {
        out.extend_from_slice(&px);
    }
    out
}

fn striped_layer(side: u32, even: [u8; 4], odd: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for _y in 0..side {
        for x in 0..side {
            out.extend_from_slice(if x % 2 == 0 { &even } else { &odd });
        }
    }
    out
}

fn mapped_256_mesh(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.5, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let base = striped_layer(MESH_TEX_SIZE, [0, 0, 0, 255], [255, 255, 255, 255]);
    // Alternating (+0.6, 0, 0.8) and (-0.6, 0, 0.8) normals -> level 1 is (0, 0, 1) with alpha ~204.
    let normal = striped_layer(MESH_TEX_SIZE, [204, 128, 230, 255], [51, 128, 230, 255]);
    let orm = striped_layer(MESH_TEX_SIZE, [255, 0, 255, 255], [255, 255, 255, 255]);
    let emissive = solid_layer(MESH_TEX_SIZE, [20, 60, 180, 255]);
    let mat = MeshMaterial {
        name: "mapped".into(),
        base_layer: 0,
        normal_layer: 1,
        orm_layer: 2,
        emissive_layer: 3,
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "mapped mesh",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![base, normal, orm, emissive],
        MeshImportOptions::target_height(1.0),
    )
    .with_materials(vec![mat])
}

#[test]
fn uploaded_mips_follow_the_layer_kind() {
    let Some(ctx) = test_support::gpu_context_or_skip("uploaded_mips_follow_the_layer_kind") else {
        return;
    };
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mapped_256_mesh("mapped"), false).unwrap();

    let cfg = RenderConfig { output_size: (64, 64), shading: ShadingModel::Stylised, ..RenderConfig::default() };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let last_level = mip_level_count(MESH_TEX_SIZE) - 1;
    let expected_kinds = [
        MeshLayerKind::Colour,
        MeshLayerKind::Normal,
        MeshLayerKind::Data,
        MeshLayerKind::Colour,
    ];
    for (idx, &kind) in expected_kinds.iter().enumerate() {
        let cpu = layer_levels(&reg.mesh_textures[idx], MESH_TEX_SIZE, kind, false);
        let gpu_l1 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, idx as u32, 1).unwrap();
        let gpu_last = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, idx as u32, last_level).unwrap();
        assert_eq!(gpu_l1, cpu[1], "layer {idx} ({kind:?}) mip 1 mismatch");
        assert_eq!(gpu_last, cpu[last_level as usize], "layer {idx} ({kind:?}) last mip mismatch");
    }
    // Sanity: Data layer mip 1 has g = 128, differing from Colour mip 1's g = 188.
    let data_l1 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, 2, 1).unwrap();
    assert!(data_l1.as_chunks::<4>().0.iter().all(|&p| p == [255, 128, 255, 255]));
}

#[test]
fn append_uploads_new_layers_with_their_kind() {
    let Some(ctx) = test_support::gpu_context_or_skip("append_uploads_new_layers_with_their_kind") else {
        return;
    };
    let mut reg = AssetRegistry::empty();
    let colour0 = striped_layer(MESH_TEX_SIZE, [0, 0, 0, 255], [255, 255, 255, 255]);
    let colour1 = solid_layer(MESH_TEX_SIZE, [40, 120, 200, 255]);
    reg.add_texture_layer(colour0.clone()).unwrap();
    reg.add_texture_layer(colour1.clone()).unwrap();

    let cfg = RenderConfig { output_size: (64, 64), shading: ShadingModel::Stylised, ..RenderConfig::default() };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let before_0 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, 0, 1).unwrap();
    let before_1 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, 1, 1).unwrap();

    // Add mapped mesh (grows the GPU array and appends 4 layers of Colour/Normal/Data/Colour).
    reg.add_mesh(mapped_256_mesh("appended"), false).unwrap();
    let _ = renderer.append_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let after_0 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, 0, 1).unwrap();
    let after_1 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, 1, 1).unwrap();
    assert_eq!(after_0, before_0, "earlier colour layer 0 changed across GPU grow");
    assert_eq!(after_1, before_1, "earlier colour layer 1 changed across GPU grow");

    let base = reg.mesh("appended").unwrap().tex_base;
    let normal_word = base + 1;
    let gpu_norm_l1 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, normal_word, 1).unwrap();
    let cpu_norm_l1 = normal_mip_chain(&reg.mesh_textures[normal_word as usize], MESH_TEX_SIZE).swap_remove(0);
    assert_eq!(gpu_norm_l1, cpu_norm_l1, "appended normal layer did not receive normal mips");
}

#[test]
fn baseline_device_stores_large_data_layers_reduced_by_kind() {
    let Ok(ctx) = create_headless_context_with_texture_layers(BackendPreference::Auto, 256) else {
        return;
    };
    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MESH_TEX_LARGE_BIT);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.5, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let stripes_1024 = striped_layer(LARGE_MESH_TEX_SIZE, [0, 0, 0, 255], [255, 255, 255, 255]);
    let mat = MeshMaterial {
        name: "large_data".into(),
        base_layer: MESH_TEX_LARGE_BIT,
        orm_layer: MESH_TEX_LARGE_BIT | 1,
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    let mesh = MeshAsset::finish_full_with_options(
        "large_data_mesh",
        "test",
        "large data",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0).with_texture_size(1024),
    )
    .with_large_textures(vec![stripes_1024.clone(), stripes_1024])
    .with_materials(vec![mat]);
    reg.add_mesh(mesh, false).unwrap();

    let cfg = RenderConfig { output_size: (64, 64), shading: ShadingModel::Stylised, ..RenderConfig::default() };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    assert_eq!(renderer.large_mesh_texture_size(), MESH_TEX_SIZE, "baseline device should store large layers at 256");

    let data_l0 = renderer.read_mesh_layer_level(&ctx.device, &ctx.queue, MESH_TEX_LARGE_BIT | 1, 0).unwrap();
    assert_eq!(data_l0.len(), (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize);
    assert!(
        data_l0.as_chunks::<4>().0.iter().all(|&p| p == [128, 128, 128, 255]),
        "baseline Data layer should read back 128 (linear average), got {:?}",
        &data_l0[..8]
    );
}

#[test]
#[ignore]
fn upload_mesh_assets_1024_cost() {
    let Some(ctx) = test_support::gpu_context_or_skip("upload_mesh_assets_1024_cost") else {
        return;
    };
    let mut reg = AssetRegistry::empty();
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MESH_TEX_LARGE_BIT);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.5, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let col = striped_layer(LARGE_MESH_TEX_SIZE, [20, 40, 80, 255], [220, 200, 180, 255]);
    let nrm = striped_layer(LARGE_MESH_TEX_SIZE, [204, 128, 230, 255], [51, 128, 230, 255]);
    let orm = striped_layer(LARGE_MESH_TEX_SIZE, [200, 40, 20, 255], [255, 220, 180, 255]);
    let mat = MeshMaterial {
        name: "bench_1024".into(),
        base_layer: MESH_TEX_LARGE_BIT,
        normal_layer: MESH_TEX_LARGE_BIT | 1,
        orm_layer: MESH_TEX_LARGE_BIT | 2,
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    let mesh = MeshAsset::finish_full_with_options(
        "bench_1024",
        "test",
        "bench",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0).with_texture_size(1024),
    )
    .with_large_textures(vec![col, nrm, orm])
    .with_materials(vec![mat]);
    reg.add_mesh(mesh, false).unwrap();

    let cfg = RenderConfig { output_size: (64, 64), shading: ShadingModel::Stylised, ..RenderConfig::default() };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);

    let mut base_times = Vec::with_capacity(10);
    for _ in 0..10 {
        let t0 = Instant::now();
        let _ = renderer.upload_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        base_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    base_times.sort_by(|a, b| a.total_cmp(b));

    let mut head_times = Vec::with_capacity(10);
    for _ in 0..10 {
        let t0 = Instant::now();
        let _ = renderer.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        head_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    head_times.sort_by(|a, b| a.total_cmp(b));

    println!(
        "R11a2 bench [3 x 1024 layers: 1 Colour + 1 Normal + 1 Data]: \
         all-colour median={:.2} ms, by-kind median={:.2} ms (ratio={:.2}x)",
        base_times[5],
        head_times[5],
        head_times[5] / base_times[5]
    );
}
