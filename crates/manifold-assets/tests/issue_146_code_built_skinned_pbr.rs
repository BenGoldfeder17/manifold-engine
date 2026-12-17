//! Issue 146: the worked example of AGENTS.md section 6, *Building meshes in code*: a skinned
//! strip with base colour, normal and ORM maps and one clip, built without writing a `.glb`.

use manifold_assets::math::{MAT4_IDENTITY, QUAT_IDENTITY, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, MESH_TEX_BYTES, MeshAsset, MeshImportOptions,
    MeshLayerKind, MeshMaterial, MeshNode, MeshSkin, PartBuilder, PartSkin, Skin,
};

/// The example, as AGENTS.md prints it.
fn bendy_strip() -> Result<MeshAsset, String> {
    let mut b = MeshAsset::builder("bendy_strip")
        .options(MeshImportOptions::scale(1.0).keep_origin()) // authored units are cells, origin kept
        .generate_tangents(true); // the normal map needs tangents

    // 1. Texture layers first: each call returns the layer word that parts and materials use.
    let albedo = b.add_large_texture(vec![180; 1024 * 1024 * 4])?; // 1024 class, sRGB colour
    let normal = b.add_texture([128, 128, 255, 255].repeat(256 * 256))?; // tangent-space normal map
    let orm = b.add_texture([255, 160, 0, 255].repeat(256 * 256))?; // r occlusion, g roughness, b metal
    let material = b.add_material(MeshMaterial {
        name: "hide".into(),
        base_layer: albedo,
        normal_layer: normal,
        orm_layer: orm,
        ..MeshMaterial::default()
    });

    // 2. Nodes: a root and two bones, the upper one 0.5 above the lower.
    let root = b.add_node(MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]));
    let lower = b.add_node(MeshNode::from_trs("lower", Some(root), [0.0; 3], QUAT_IDENTITY, [1.0; 3]));
    let upper = b.add_node(MeshNode::from_trs("upper", Some(lower), [0.0, 0.0, 0.5], QUAT_IDENTITY, [1.0; 3]));

    // 3. Geometry: two quads, 1.0 tall, textured with the albedo layer.
    let mut part = PartBuilder::new(root);
    part.set_texture(albedo);
    for (z0, z1) in [(0.0, 0.5), (0.5, 1.0)] {
        part.add_quad_uv(
            [[-0.2, 0.0, z0], [0.2, 0.0, z0], [0.2, 0.0, z1], [-0.2, 0.0, z1]],
            [[0.0, 1.0 - z0], [1.0, 1.0 - z0], [1.0, 1.0 - z1], [0.0, 1.0 - z1]],
            [0.0, -1.0, 0.0],
            [1.0; 4],
            0.6,
            0.0,
        );
    }
    let mut part = part.finish();
    part.surface.material = material; // 1-based

    // 4. Skin: one entry per vertex; joints index the skin's joint list, not the nodes.
    let weights: Vec<[f32; 4]> = part.vertices.iter().map(|v| [1.0 - v.pos[2], v.pos[2], 0.0, 0.0]).collect();
    let joints = vec![[0, 1, 0, 0]; part.vertices.len()];
    let mut upper_inverse_bind = MAT4_IDENTITY;
    upper_inverse_bind[3] = [0.0, 0.0, -0.5, 1.0]; // the inverse of the upper bone's rest transform
    let skin = MeshSkin {
        skins: vec![Skin {
            name: "strip".into(),
            joints: vec![lower, upper],
            inverse_bind: vec![MAT4_IDENTITY, upper_inverse_bind],
        }],
        parts: vec![Some(PartSkin { skin: 0, joints, weights })], // one entry per part, None = rigid
        notes: Vec::new(),
    };
    b.add_part(part);

    // 5. A clip: the upper bone bends 60 degrees and back in one second.
    b.add_animation(AnimationClip::named(
        "bend",
        1.0,
        vec![AnimChannel::linear(
            upper,
            vec![0.0, 0.5, 1.0],
            ChannelValues::Rotation(vec![QUAT_IDENTITY, quat_from_axis_angle([1.0, 0.0, 0.0], 1.05), QUAT_IDENTITY]),
        )],
    ));

    b.skin(skin).build()
}

#[test]
fn the_documented_example_builds_a_skinned_pbr_mesh() {
    let mesh = bendy_strip().unwrap();
    assert!(mesh.is_skinned() && mesh.is_animated());
    assert_eq!(mesh.clip_index("bend"), Some(0));
    assert_eq!(mesh.clip_duration(0), 1.0);
    assert_eq!((mesh.textures.len(), mesh.large_textures.len()), (2, 1));

    // The normal and ORM layers are found through the material (linear data, not sRGB colour).
    let (small, large, _) = mesh.texture_kinds();
    assert_eq!(small, vec![MeshLayerKind::Normal, MeshLayerKind::Data]);
    assert_eq!(large, vec![MeshLayerKind::Colour]);

    // Tangents were generated and reach every triangle.
    assert_eq!(mesh.parts[0].surface.tangents.len(), mesh.parts[0].vertices.len());
    let rest = mesh.posed_triangles(0, 0.0);
    assert_eq!(rest.len(), 4);
    assert!(rest.iter().all(|t| t.uv2[3].to_bits() != 0), "packed tangent word");

    // The clip moves the top of the strip (forward, towards -Y... or +Y) and leaves the bottom.
    let bent = mesh.posed_triangles(0, 0.5);
    let top_y = |tris: &[manifold_assets::GpuMeshTri]| {
        tris.iter().map(|t| (t.v0[1] + t.e2[1]).abs().max(t.v0[1].abs())).fold(0.0f32, f32::max)
    };
    assert!(top_y(&rest) < 1.0e-5);
    assert!(top_y(&bent) > 0.3, "the top swings out of the plane: {}", top_y(&bent));
    assert!(bent[0].v0 == rest[0].v0, "the bottom corner follows the lower bone only");

    // In a registry the material gets a table entry and the layers their places.
    let mut reg = AssetRegistry::empty();
    reg.add_texture_layer(vec![0u8; MESH_TEX_BYTES]).unwrap();
    reg.add_mesh(mesh, false).unwrap();
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    let stored = reg.mesh("bendy_strip").unwrap();
    assert_eq!(stored.tex_base, 1);
    assert_ne!(stored.material_ids[0], 0);
    assert_eq!(stored.part_material(0).0, stored.material_ids[0]);
    assert_eq!(reg.clip_duration("bendy_strip", Some("bend")), Some(1.0));
    let kinds = &reg.mesh_texture_kinds;
    assert_eq!(&kinds[1..3], &[MeshLayerKind::Normal, MeshLayerKind::Data]);
}

#[test]
fn the_older_with_chain_gives_the_same_mesh() {
    // finish -> with_large_textures -> with_materials -> with_skin (last) is the order without
    // the builder; tangents are then generated by hand.
    let built = bendy_strip().unwrap();
    let mut parts = built.parts.clone();
    parts[0].surface.tangents.clear();
    parts[0].surface.tangents = manifold_assets::generate_part_tangents(&parts[0]);
    let nodes: Vec<MeshNode> = built
        .nodes
        .iter()
        .map(|n| MeshNode::from_trs(n.name.clone(), n.parent, n.translation, n.rotation, n.scale))
        .collect();
    let chained = MeshAsset::finish_full_with_options(
        "bendy_strip",
        "general",
        "3D Mesh Asset",
        built.coord_space,
        nodes,
        parts,
        built.animations.clone(),
        built.textures.iter().map(|t| t.to_vec()).collect(),
        built.import,
    )
    .with_large_textures(built.large_textures.iter().map(|t| t.to_vec()).collect())
    .with_materials(built.materials.clone())
    .with_skin(built.skin.clone().unwrap())
    .unwrap();
    assert_eq!(chained.norm_scale.to_bits(), built.norm_scale.to_bits());
    assert_eq!(chained.norm_offset, built.norm_offset);
    assert_eq!(chained.target_height.to_bits(), built.target_height.to_bits());
    let bytes = |m: &MeshAsset| bytemuck::cast_slice::<_, u8>(&m.rest_bvh.tris).to_vec();
    assert_eq!(bytes(&chained), bytes(&built));
}
