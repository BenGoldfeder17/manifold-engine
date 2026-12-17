//! Issue #153 on the GPU: entries of the mesh material table that are freed and reused by
//! replaced meshes reach the renderer's table through the per-frame upload.

use bytemuck::Zeroable;
use manifold_assets::{
    AssetRegistry, CoordSpace, GpuMeshMaterial, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode, PartBuilder,
};
use manifold_render::{RenderConfig, Renderer, ShadingModel, test_support};

fn glowing(id: &str, glow: Option<f32>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 0.4], [1.0; 4], 0.5, 0.0);
    let mut part = pb.finish();
    part.surface.material = u16::from(glow.is_some());
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let materials = glow
        .map(|g| MeshMaterial { name: "glow".into(), emissive: [g, 0.5, 0.2], ..MeshMaterial::default() })
        .into_iter()
        .collect();
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
    .with_materials(materials)
}

#[test]
fn freed_and_reused_entries_reach_the_gpu_table() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = test_support::gpu_context_or_skip("freed_and_reused_entries_reach_the_gpu_table") else {
        return;
    };
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(glowing("a", Some(1.0)), false).unwrap();
    reg.add_mesh(glowing("b", Some(1.0)), false).unwrap();
    reg.add_mesh(glowing("c", Some(2.0)), false).unwrap();
    assert_eq!(reg.mesh_materials.len(), 3, "a and b share entry 1");

    let cfg = RenderConfig { output_size: (64, 64), shading: ShadingModel::Stylised, ..RenderConfig::default() };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    let _ = r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);
    assert_eq!(r.mesh_material_table()[1].emissive[0], 1.0);
    assert_eq!(r.mesh_material_table()[2].emissive[0], 2.0);

    // c loses its material: entry 2 is freed and must be zeroed on the GPU by the next frame.
    reg.add_mesh(glowing("c", None), true).unwrap();
    let _ = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg);
    assert_eq!(r.mesh_material_table()[2], GpuMeshMaterial::zeroed());
    assert_eq!(r.mesh_material_table()[1].emissive[0], 1.0);

    // A new material takes the freed entry.
    reg.add_mesh(glowing("d", Some(5.0)), false).unwrap();
    assert_eq!(reg.mesh("d").unwrap().material_ids, vec![2]);
    let _ = r.append_mesh_assets(&ctx.device, &ctx.queue, &reg);
    assert_eq!(r.mesh_material_table()[2].emissive[0], 5.0);
    assert_eq!(r.mesh_material_table()[..3], reg.mesh_materials[..3]);
}
