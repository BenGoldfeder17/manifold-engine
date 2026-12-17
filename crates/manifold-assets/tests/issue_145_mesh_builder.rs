//! Issue 145: `MeshBuilder` takes every input of a code-built mesh, including all three texture
//! classes, and gives the mesh the positional `finish_*` route gives.

mod meshfin_support;

use manifold_assets::{
    AssetRegistry, CoordSpace, HUGE_MESH_TEX_BYTES, LARGE_MESH_TEX_BYTES, MESH_TEX_BYTES, MESH_TEX_HUGE_BITS,
    MESH_TEX_LARGE_BIT, MeshAsset, MeshBuilder, MeshImportOptions, MeshMaterial, NO_MESH_TEX, PartBuilder,
};
use meshfin_support::{bend_clip, bone_nodes, box_part, finish_fingerprint, lift_clip, strip_part, strip_skin};

fn materials() -> Vec<MeshMaterial> {
    vec![MeshMaterial {
        name: "skin".into(),
        base_layer: MESH_TEX_LARGE_BIT,
        normal_layer: 0,
        orm_layer: 1,
        ..MeshMaterial::default()
    }]
}

#[test]
fn the_builder_gives_the_same_static_and_animated_meshes_as_finish() {
    for clips in [Vec::new(), vec![lift_clip("lift", 1, 0.7, 1.0), bend_clip("bend", 2, 0.9, 2.0)]] {
        for (space, options) in [
            (CoordSpace::ManifoldZUp, MeshImportOptions::target_height(1.7)),
            (CoordSpace::GltfYUp, MeshImportOptions::real_scale().keep_origin()),
        ] {
            let old = MeshAsset::finish_full_with_options(
                "prop",
                "props",
                "a prop",
                space,
                bone_nodes(),
                vec![box_part(), strip_part(0)],
                clips.clone(),
                vec![vec![90u8; MESH_TEX_BYTES]],
                options,
            );
            let new = MeshBuilder::new("prop")
                .category("props")
                .description("a prop")
                .coord_space(space)
                .options(options)
                .nodes(bone_nodes())
                .parts(vec![box_part(), strip_part(0)])
                .animations(clips.clone())
                .textures(vec![vec![90u8; MESH_TEX_BYTES]])
                .build()
                .unwrap();
            assert_eq!(finish_fingerprint(&new), finish_fingerprint(&old));
            assert_eq!((&new.id, &new.category, &new.description), (&old.id, &old.category, &old.description));
            assert_eq!(
                (new.roots.clone(), new.import, new.coord_space),
                (old.roots.clone(), old.import, old.coord_space)
            );
            assert_eq!(new.textures.len(), 1);
            assert_eq!(new.clip_count(), clips.len());
        }
    }
}

#[test]
fn the_builder_gives_the_same_skinned_textured_mesh_as_the_with_chain() {
    let part = || {
        let mut p = strip_part(MESH_TEX_LARGE_BIT);
        p.surface.material = 1;
        p
    };
    let small = || vec![vec![128u8; MESH_TEX_BYTES], vec![255u8; MESH_TEX_BYTES]];
    let large = || vec![vec![70u8; LARGE_MESH_TEX_BYTES]];
    let clips = || vec![bend_clip("bend", 2, 1.1, 1.0), lift_clip("lift", 1, 0.3, 0.5)];
    let options = MeshImportOptions::target_height(1.8);

    let old = MeshAsset::finish_full_with_options(
        "figure",
        "general",
        "3D Mesh Asset",
        CoordSpace::ManifoldZUp,
        bone_nodes(),
        vec![part(), box_part()],
        clips(),
        small(),
        options,
    )
    .with_large_textures(large())
    .with_materials(materials())
    .with_skin(strip_skin(&part(), 1))
    .unwrap();

    let mut b = MeshAsset::builder("figure").options(options).nodes(bone_nodes()).animations(clips());
    assert_eq!(b.add_texture(small().remove(0)).unwrap(), 0);
    assert_eq!(b.add_texture(small().remove(1)).unwrap(), 1);
    assert_eq!(b.add_large_texture(large().remove(0)).unwrap(), MESH_TEX_LARGE_BIT);
    assert_eq!(b.add_material(materials().remove(0)), 1);
    assert_eq!(b.add_part(part()), 0);
    assert_eq!(b.add_part(box_part()), 1);
    let new = b.skin(strip_skin(&part(), 1)).build().unwrap();

    assert_eq!(finish_fingerprint(&new), finish_fingerprint(&old));
    assert_eq!(new.materials, old.materials);
    assert_eq!(new.skin, old.skin);
    assert_eq!(new.large_textures.len(), 1);
    assert!(new.is_skinned() && new.is_animated() && !new.needs_refresh());
}

#[test]
fn one_layer_of_every_class_registers_with_the_right_bases() {
    let mut b = MeshAsset::builder("three_classes").target_height(1.0);
    let small = b.add_texture(vec![10u8; MESH_TEX_BYTES]).unwrap();
    let large = b.add_large_texture(vec![20u8; LARGE_MESH_TEX_BYTES]).unwrap();
    let huge = b.add_huge_texture(vec![30u8; HUGE_MESH_TEX_BYTES]).unwrap();
    assert_eq!((small, large, huge), (0, MESH_TEX_LARGE_BIT, MESH_TEX_HUGE_BITS));
    let node = b.add_node(bone_nodes().remove(0));
    for (i, word) in [small, large, huge].into_iter().enumerate() {
        let mut p = PartBuilder::new(node);
        p.set_texture(word);
        let x = i as f32;
        p.add_quad(
            [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x + 1.0, 0.0, 1.0], [x, 0.0, 1.0]],
            [0.0, -1.0, 0.0],
            [1.0; 4],
            0.5,
            0.0,
        );
        b.add_part(p.finish());
    }
    let mesh = b.build().unwrap();
    assert_eq!((mesh.textures.len(), mesh.large_textures.len(), mesh.huge_textures.len()), (1, 1, 1));

    let mut reg = AssetRegistry::empty();
    // A layer already in the registry, so the mesh's own 256 layer does not start at 0.
    reg.add_texture_layer(vec![1u8; MESH_TEX_BYTES]).unwrap();
    reg.add_mesh(mesh, false).unwrap();
    let stored = reg.mesh("three_classes").unwrap();
    assert_eq!(stored.tex_base as usize + stored.textures.len(), reg.mesh_textures.len());
    assert_eq!(stored.large_tex_base as usize + stored.large_textures.len(), reg.large_mesh_textures.len());
    assert_eq!(stored.huge_tex_base as usize + stored.huge_textures.len(), reg.huge_mesh_textures.len());
    let owned = stored.textures.len() + stored.large_textures.len() + stored.huge_textures.len();
    assert_eq!(owned, 3, "every layer is kept, in its own class or a smaller one: {:?}", reg.warnings);
    // The rest BVH carries the layers' places in the registry's arrays.
    let words: std::collections::BTreeSet<u32> = stored.rest_bvh.tris.iter().map(|t| t.tex_layer).collect();
    let expected: std::collections::BTreeSet<u32> =
        stored.parts.iter().flat_map(|p| p.tris.iter()).map(|t| stored.absolute_layer(t.tex_layer)).collect();
    assert_eq!(words, expected);
    assert!(words.iter().all(|w| *w != NO_MESH_TEX));
}

fn err_of(b: MeshBuilder) -> String {
    let e = b.build().expect_err("the builder must refuse this mesh");
    assert!(e.contains("mesh 'bad'"), "the error names the mesh: {e}");
    e
}

fn base() -> MeshBuilder {
    MeshAsset::builder("bad").nodes(bone_nodes()).parts(vec![strip_part(0)]).textures(vec![vec![0u8; MESH_TEX_BYTES]])
}

#[test]
fn bad_inputs_are_errors_that_name_the_place() {
    // Layer sizes.
    let mut b = base();
    assert!(b.add_texture(vec![0u8; 5]).unwrap_err().contains("256x256"));
    assert!(b.add_large_texture(vec![0u8; MESH_TEX_BYTES]).unwrap_err().contains("1024x1024"));
    assert!(b.add_huge_texture(vec![0u8; MESH_TEX_BYTES]).unwrap_err().contains("2048x2048"));
    assert!(err_of(base().large_textures(vec![vec![0u8; 16]])).contains("1024x1024 texture layer 0"));

    // Layer words that name nothing.
    assert!(err_of(base().parts(vec![strip_part(3)])).contains("part 0 triangle 0 names 256x256 layer 3"));
    let e = err_of(
        base().large_textures(vec![vec![0u8; LARGE_MESH_TEX_BYTES]]).parts(vec![strip_part(MESH_TEX_LARGE_BIT | 2)]),
    );
    assert!(e.contains("1024x1024 layer 2"), "{e}");
    let e = err_of(base().materials(vec![MeshMaterial { name: "m".into(), orm_layer: 7, ..MeshMaterial::default() }]));
    assert!(e.contains("material 1 ('m') orm_layer") && e.contains("layer 7"), "{e}");

    // Materials, tangents, indices.
    let mut p = strip_part(0);
    p.surface.material = 2;
    assert!(err_of(base().parts(vec![p])).contains("part 0 names material 2"));
    let mut p = strip_part(0);
    p.surface.tangents = vec![[1.0, 0.0, 0.0, 1.0]; 3];
    assert!(err_of(base().parts(vec![p])).contains("3 tangents for 12 vertices"));
    let mut p = strip_part(0);
    p.tris[1].indices[2] = 40;
    assert!(err_of(base().parts(vec![p])).contains("part 0 triangle 1 names vertex 40"));

    // Non-finite numbers.
    let mut p = strip_part(0);
    p.vertices[4].normal[1] = f32::NAN;
    assert!(err_of(base().parts(vec![p])).contains("part 0 vertex 4 has a non-finite normal"));
    let mut p = strip_part(0);
    p.vertices[7].uv[0] = f32::INFINITY;
    assert!(err_of(base().parts(vec![p])).contains("part 0 vertex 7 has a non-finite texture coordinate"));
    let mut p = strip_part(0);
    p.vertices[2].pos[2] = f32::NAN;
    assert!(err_of(base().parts(vec![p])).contains("part 0 vertex 2 has a non-finite position"));

    // Skins.
    let mut skin = strip_skin(&strip_part(0), 0);
    skin.skins[0].joints[1] = 9;
    assert!(err_of(base().skin(skin)).contains("joint 1 names node 9"));
    let skin = strip_skin(&strip_part(0), 1);
    assert!(err_of(base().skin(skin)).contains("skin.parts has 2 entries but mesh has 1 parts"));
}

#[test]
fn a_mesh_without_own_layers_may_name_registry_layers() {
    // No layers of its own: word 3 is a layer of the registry (`add_texture_layer`), which
    // `add_mesh` checks.
    let mesh = MeshAsset::builder("shared").parts(vec![strip_part(3)]).build().unwrap();
    let mut reg = AssetRegistry::empty();
    assert!(reg.add_mesh(mesh.clone(), false).is_err(), "the registry has no layer 3 yet");
    for _ in 0..4 {
        reg.add_texture_layer(vec![9u8; MESH_TEX_BYTES]).unwrap();
    }
    reg.add_mesh(mesh, false).unwrap();
}

#[test]
fn tangents_are_generated_only_where_a_normal_map_needs_them() {
    let with_material = |m: u16| {
        let mut p = strip_part(0);
        p.surface.material = m;
        p
    };
    let build = |generate: bool| {
        MeshAsset::builder("tangents")
            .nodes(bone_nodes())
            .textures(vec![vec![128u8; MESH_TEX_BYTES], vec![255u8; MESH_TEX_BYTES]])
            .materials(vec![
                MeshMaterial { name: "bumpy".into(), base_layer: 1, normal_layer: 0, ..MeshMaterial::default() },
                MeshMaterial { name: "flat".into(), base_layer: 1, ..MeshMaterial::default() },
            ])
            .parts(vec![with_material(1), with_material(2), with_material(0)])
            .generate_tangents(generate)
            .build()
            .unwrap()
    };
    let off = build(false);
    assert!(off.parts.iter().all(|p| p.surface.tangents.is_empty()));
    let on = build(true);
    assert_eq!(on.parts[0].surface.tangents.len(), on.parts[0].vertices.len());
    assert!(on.parts[1].surface.tangents.is_empty() && on.parts[2].surface.tangents.is_empty());
    // The packed tangent reaches the triangles of the normal-mapped part only.
    let tris = on.posed_triangles(0, 0.0);
    assert!(tris[..4].iter().all(|t| t.uv2[3].to_bits() != 0));
    assert!(tris[4..].iter().all(|t| t.uv2[3].to_bits() == 0));
}
