//! Issue #151: which materials reach the GPU material table (and so replace the per-triangle
//! roughness, metallic and emission). The shading side of the rule is tested on the GPU in
//! `manifold-render/tests/issues_gpu/issue_151_material_override.rs`.

use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshMaterial, MeshNode, PartBuilder, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT,
};

fn mesh_with(id: &str, mat: MeshMaterial) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_metallic(1.0);
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [0.8, 0.8, 0.8, 1.0], 0.2, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![part], None, 1.0).with_materials(vec![mat])
}

fn tri_material_id(reg: &AssetRegistry, id: &str) -> u32 {
    let mesh = reg.mesh(id).expect("mesh registered");
    (mesh.rest_bvh.tris[0].material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK
}

#[test]
fn a_material_that_differs_only_in_roughness_and_metallic_is_not_used() {
    let mat = MeshMaterial { name: "matte".into(), roughness: 0.9, metallic: 0.0, ..MeshMaterial::default() };
    assert!(!mat.needs_table_entry());
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("plain", mat), false).unwrap();
    assert_eq!(tri_material_id(&reg, "plain"), 0, "no table entry: the triangle values are drawn");
    // The triangle keeps what the builder wrote (metallic 1.0 in bits 0-7).
    assert_eq!(reg.mesh("plain").unwrap().rest_bvh.tris[0].material & 0xFF, 255);
}

#[test]
fn a_material_with_a_table_entry_is_named_by_its_triangles_and_carries_its_own_values() {
    let mat = MeshMaterial {
        name: "glow".into(),
        roughness: 0.9,
        metallic: 0.0,
        emissive: [0.5, 0.25, 0.0],
        ..MeshMaterial::default()
    };
    assert!(mat.needs_table_entry());
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("glow", mat), false).unwrap();
    let id = tri_material_id(&reg, "glow");
    assert_ne!(id, 0);
    let gpu = reg.mesh_materials[id as usize];
    assert_eq!((gpu.params[0], gpu.params[1]), (0.9, 0.0), "the table holds the material's own factors");
    assert_eq!(&gpu.emissive[..3], &[0.5, 0.25, 0.0]);
}
