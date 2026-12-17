//! R11a2: mesh layer kinds following materials into AssetRegistry and through large-layer demotion.

use manifold_assets::{
    AssetRegistry, CoordSpace, LARGE_MESH_TEX_SIZE, MESH_TEX_BYTES, MESH_TEX_LARGE_BIT, MESH_TEX_SIZE, MeshAsset,
    MeshImportOptions, MeshLayerKind, MeshMaterial, MeshNode, PartBuilder, is_large_layer,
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
fn kinds_follow_the_materials_into_the_registry() {
    let mut reg = AssetRegistry::empty();

    // Layer added before the mesh via add_texture_layer -> Colour.
    let pre = reg.add_texture_layer(vec![200u8; MESH_TEX_BYTES]).unwrap() as usize;
    assert_eq!(reg.mesh_layer_kind(false, pre), MeshLayerKind::Colour);

    // A game pushing directly to `mesh_textures` leaves `mesh_texture_kinds` short; next add_mesh pads it.
    let raw_idx = reg.mesh_textures.len();
    reg.mesh_textures.push(vec![100u8; MESH_TEX_BYTES].into());
    assert_eq!(reg.mesh_layer_kind(false, raw_idx), MeshLayerKind::Colour);

    let mesh = mapped_256_mesh("mapped_prop");
    assert_eq!(
        mesh.texture_kinds().0,
        vec![
            MeshLayerKind::Colour,
            MeshLayerKind::Normal,
            MeshLayerKind::Data,
            MeshLayerKind::Colour
        ]
    );
    reg.add_mesh(mesh, false).unwrap();

    let base = reg.mesh("mapped_prop").unwrap().tex_base as usize;
    assert_eq!(base, 2);
    assert_eq!(reg.mesh_layer_kind(false, pre), MeshLayerKind::Colour);
    assert_eq!(reg.mesh_layer_kind(false, raw_idx), MeshLayerKind::Colour);
    assert_eq!(reg.mesh_layer_kind(false, base), MeshLayerKind::Colour);
    assert_eq!(reg.mesh_layer_kind(false, base + 1), MeshLayerKind::Normal);
    assert_eq!(reg.mesh_layer_kind(false, base + 2), MeshLayerKind::Data);
    assert_eq!(reg.mesh_layer_kind(false, base + 3), MeshLayerKind::Colour);

    // Layer added afterwards via add_texture_layer -> Colour (missing entry defaults to Colour).
    let post = reg.add_texture_layer(vec![50u8; MESH_TEX_BYTES]).unwrap() as usize;
    assert_eq!(reg.mesh_layer_kind(false, post), MeshLayerKind::Colour);
}

#[test]
fn demoted_layers_keep_their_kind_and_their_materials_follow() {
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(0);

    let mut pb = PartBuilder::new(0);
    pb.set_texture(MESH_TEX_LARGE_BIT); // base colour in large slot 0
    pb.add_box([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], [1.0; 4], 0.5, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];

    // 1024 base, 1024 normal (alternating +x and +y columns), 1024 ORM (alternating g=0 / g=255).
    let base_1024 = striped_layer(LARGE_MESH_TEX_SIZE, [0, 0, 0, 255], [255, 255, 255, 255]);
    let normal_1024 = striped_layer(LARGE_MESH_TEX_SIZE, [255, 128, 128, 255], [128, 255, 128, 255]);
    let orm_1024 = striped_layer(LARGE_MESH_TEX_SIZE, [255, 0, 255, 255], [255, 255, 255, 255]);

    let mat = MeshMaterial {
        name: "demoted".into(),
        base_layer: MESH_TEX_LARGE_BIT,
        normal_layer: MESH_TEX_LARGE_BIT | 1,
        orm_layer: MESH_TEX_LARGE_BIT | 2,
        metallic: 1.0,
        ..MeshMaterial::default()
    };
    let mesh = MeshAsset::finish_full_with_options(
        "demoted_mesh",
        "test",
        "demoted",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0).with_texture_size(1024),
    )
    .with_large_textures(vec![base_1024, normal_1024, orm_1024])
    .with_materials(vec![mat]);

    reg.add_mesh(mesh, false).unwrap();

    assert!(reg.large_mesh_textures.is_empty());
    assert_eq!(reg.mesh_textures.len(), 3);
    assert_eq!(reg.mesh_layer_kind(false, 0), MeshLayerKind::Colour);
    assert_eq!(reg.mesh_layer_kind(false, 1), MeshLayerKind::Normal);
    assert_eq!(reg.mesh_layer_kind(false, 2), MeshLayerKind::Data);

    let stored = reg.mesh("demoted_mesh").unwrap();
    let sm = &stored.materials[0];
    assert!(!is_large_layer(sm.base_layer) && sm.base_layer == 0);
    assert!(!is_large_layer(sm.normal_layer) && sm.normal_layer == 1);
    assert!(!is_large_layer(sm.orm_layer) && sm.orm_layer == 2);
    assert!(stored.parts[0].tris.iter().all(|t| t.tex_layer == sm.base_layer));

    // Normal layer was reduced by normal resampling: unit vectors within 2/127, Toksvig alpha ~180.
    for &p in reg.mesh_textures[1].as_chunks::<4>().0 {
        let nx = 2.0 * (p[0] as f32 / 255.0) - 1.0;
        let ny = 2.0 * (p[1] as f32 / 255.0) - 1.0;
        let nz = 2.0 * (p[2] as f32 / 255.0) - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() <= 2.0 / 127.0, "non-unit demoted normal {p:?} len={len}");
        assert!(p[3].abs_diff(180) <= 2, "expected Toksvig alpha ~180, got {}", p[3]);
    }
    // ORM layer was reduced by linear data resampling: g = 128 (not sRGB 188).
    assert!(reg.mesh_textures[2].as_chunks::<4>().0.iter().all(|&p| p == [255, 128, 255, 255]));
    // Base colour layer was reduced in linear sRGB: 188.
    assert!(reg.mesh_textures[0].as_chunks::<4>().0.iter().all(|&p| p == [188, 188, 188, 255]));
}
