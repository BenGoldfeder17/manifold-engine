//! Issue #153 after the per-material ray masks (#162) moved into `GpuMeshTri::material` bits 26
//! and 27: a material that lets shadow or secondary rays through still shares its table entry with
//! the same material that does not (the switches live in the triangles, not in the record), and
//! the triangles hold that entry's id in bits 16-25 with the flags above it.

use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode, PartBuilder,
    TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT,
};

fn glow(casts_shadow: bool, visible_to_secondary: bool) -> MeshMaterial {
    MeshMaterial {
        name: "glow".into(),
        emissive: [1.0, 0.5, 0.2],
        casts_shadow,
        visible_to_secondary,
        ..MeshMaterial::default()
    }
}

fn mesh_with(id: &str, material: MeshMaterial) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 0.4], [1.0; 4], 0.5, 0.0);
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
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
    .with_materials(vec![material])
}

/// Material id of every rest-pose triangle of mesh `id`, deduplicated.
fn packed_ids(reg: &AssetRegistry, id: &str) -> Vec<u32> {
    let mut v: Vec<u32> = reg
        .mesh(id)
        .unwrap()
        .rest_bvh
        .tris
        .iter()
        .map(|t| (t.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK)
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn materials_that_differ_only_in_their_ray_switches_share_one_entry() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("plain", glow(true, true)), false).unwrap();
    reg.add_mesh(mesh_with("no_shadow", glow(false, true)), false).unwrap();
    reg.add_mesh(mesh_with("no_secondary", glow(true, false)), false).unwrap();
    reg.add_mesh(mesh_with("neither", glow(false, false)), false).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1, "one record serves all four");

    let flags_of = |id: &str| -> Vec<u32> {
        let mut v: Vec<u32> = reg
            .mesh(id)
            .unwrap()
            .rest_bvh
            .tris
            .iter()
            .map(|t| t.material & (TRI_FLAG_NO_SHADOW | TRI_FLAG_NO_SECONDARY))
            .collect();
        v.dedup();
        v
    };
    for (id, flags) in [
        ("plain", 0),
        ("no_shadow", TRI_FLAG_NO_SHADOW),
        ("no_secondary", TRI_FLAG_NO_SECONDARY),
        ("neither", TRI_FLAG_NO_SHADOW | TRI_FLAG_NO_SECONDARY),
    ] {
        let entry = u32::from(reg.mesh(id).unwrap().material_ids[0]);
        assert_eq!(entry, 1, "{id}");
        assert_eq!(packed_ids(&reg, id), vec![entry], "{id}: the id field holds the table entry only");
        assert_eq!(flags_of(id), vec![flags], "{id}: the ray flags sit above the id");
    }
}

#[test]
fn replacing_a_flagged_mesh_gives_its_entry_back() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("leaf", glow(false, false)), false).unwrap();
    reg.add_mesh(mesh_with("other", MeshMaterial { emissive: [0.0, 2.0, 0.0], ..glow(false, true) }), false).unwrap();
    assert_eq!(packed_ids(&reg, "leaf"), vec![1]);
    assert_eq!(packed_ids(&reg, "other"), vec![2]);

    reg.add_mesh(mesh_with("leaf", MeshMaterial { emissive: [0.0; 3], ..glow(false, false) }), true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1, "the leaf's entry is free again");
    assert_eq!(packed_ids(&reg, "leaf"), vec![0], "a material without a table entry packs id 0");
    assert_ne!(
        reg.mesh("leaf").unwrap().rest_bvh.tris[0].material & (TRI_FLAG_NO_SHADOW | TRI_FLAG_NO_SECONDARY),
        0,
        "the switches stay on the triangles of a material without a table entry"
    );
}
