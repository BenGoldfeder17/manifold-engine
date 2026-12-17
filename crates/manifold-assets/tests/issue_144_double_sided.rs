//! Issue #144: procedural parts can be two-sided sheets, and the flags that used to be silent
//! no-ops are either honoured (double-sided) or warned about (subsurface).

use manifold_assets::gltf_import::load_gltf_bytes;
use manifold_assets::mesh_material::SubsurfaceClass;
use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshMaterial, MeshNode, MeshPartRecipe, MeshRecipe, PartBuilder,
    TRI_FLAG_DOUBLE_SIDED, TRI_FLAG_VERTEX_COLOR, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT,
};

fn sheet(double_sided: bool) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_double_sided(double_sided);
    pb.set_metallic(0.5);
    pb.set_alpha_cutoff(0.25);
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [0.7, 0.6, 0.5, 1.0],
        0.9,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish("sheet", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 1.0)
}

#[test]
fn a_part_builder_sheet_sets_the_triangle_bit_and_nothing_else() {
    let plain = sheet(false);
    let two = sheet(true);
    assert!(two.parts[0].surface.double_sided);
    assert_eq!(plain.rest_bvh.tris.len(), two.rest_bvh.tris.len());
    for (a, b) in plain.rest_bvh.tris.iter().zip(&two.rest_bvh.tris) {
        assert_eq!(a.material & TRI_FLAG_DOUBLE_SIDED, 0);
        assert_eq!(b.material, a.material | TRI_FLAG_DOUBLE_SIDED, "only bit 30 differs");
        assert_eq!(b.material & 0xFFFF, a.material & 0xFFFF, "metallic and cut-off bytes are untouched");
        assert_eq!((b.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK, 0, "no material is needed for it");
        assert_eq!(b.material & TRI_FLAG_VERTEX_COLOR, 0);
    }
}

#[test]
fn a_double_sided_material_sets_the_bit_even_before_the_mesh_is_registered() {
    let mut mesh = sheet(false);
    mesh.parts[0].surface.material = 1;
    let mesh =
        mesh.with_materials(vec![MeshMaterial { name: "cloth".into(), double_sided: true, ..Default::default() }]);
    assert!(mesh.material_ids.iter().all(|&id| id == 0), "not in a registry: no global material ids yet");
    assert!(mesh.posed_triangles(0, 0.0).iter().all(|t| t.material & TRI_FLAG_DOUBLE_SIDED != 0));
}

#[test]
fn the_recipe_key_round_trips_through_toml_and_glb() {
    let recipe = MeshRecipe {
        id: "tent_flap".into(),
        parts: vec![
            MeshPartRecipe { shape: "box".into(), size: [0.4, 0.4, 0.4], ..MeshPartRecipe::default() },
            MeshPartRecipe {
                shape: "box".into(),
                pos: [1.0, 0.0, 0.0],
                size: [0.4, 0.01, 0.4],
                double_sided: true,
                ..MeshPartRecipe::default()
            },
        ],
        ..MeshRecipe::default()
    };
    let text = toml::to_string(&recipe).unwrap();
    assert_eq!(text.matches("double_sided = true").count(), 1, "written only where set:\n{text}");
    let back: MeshRecipe = toml::from_str(&text).unwrap();
    assert!(!back.parts[0].double_sided && back.parts[1].double_sided);

    let mesh = back.compile().unwrap();
    assert_eq!(mesh.parts.len(), 2, "the sheet is a mesh part of its own");
    let flagged = |m: &MeshAsset| m.rest_bvh.tris.iter().filter(|t| t.material & TRI_FLAG_DOUBLE_SIDED != 0).count();
    assert_eq!(flagged(&mesh), 12, "the 12 triangles of the second box");
    assert_eq!(mesh.rest_bvh.tris.len(), 24);

    // The exported .glb marks the sheet's material doubleSided, so the import keeps the flag.
    let again = load_gltf_bytes("tent_flap", &mesh.export_glb_bytes(), 1.0).unwrap();
    assert_eq!(again.rest_bvh.tris.len(), 24);
    assert_eq!(flagged(&again), 12);
}

#[test]
fn an_old_recipe_without_the_keys_still_parses() {
    let recipe: MeshRecipe =
        toml::from_str("id = \"crate\"\n[[parts]]\nshape = \"box\"\nsize = [0.4, 0.4, 0.4]\ncolor = \"#808080\"\n")
            .unwrap();
    assert!(!recipe.parts[0].double_sided && recipe.parts[0].points.is_empty());
    assert!(recipe.compile().unwrap().rest_bvh.tris.iter().all(|t| t.material & TRI_FLAG_DOUBLE_SIDED == 0));
}

#[test]
fn a_subsurface_class_is_warned_about_instead_of_being_silently_ignored() {
    let mut reg = AssetRegistry::empty();
    let mut plain = sheet(false);
    plain.id = "plain".into();
    reg.add_mesh(plain, false).unwrap();
    assert!(reg.warnings.iter().all(|w| !w.contains("subsurface")), "{:?}", reg.warnings);

    let mut skin = sheet(false);
    skin.id = "face".into();
    skin.parts[0].surface.material = 1;
    let skin = skin.with_materials(vec![MeshMaterial {
        name: "skin".into(),
        subsurface: SubsurfaceClass::Skin,
        ..Default::default()
    }]);
    reg.add_mesh(skin, false).unwrap();
    let hits: Vec<&String> = reg.warnings.iter().filter(|w| w.contains("subsurface")).collect();
    assert_eq!(hits.len(), 1, "{:?}", reg.warnings);
    assert!(hits[0].contains("'face'") && hits[0].contains("'skin'") && hits[0].contains("not shaded"), "{}", hits[0]);
}
