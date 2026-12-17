//! Issue #144: procedural parts can be two-sided sheets, and the flags that used to be silent
//! no-ops are honoured: double-sided here, the subsurface class's response in
//! `issue_144_subsurface.rs` (and on the GPU in manifold-render's `issue_144_subsurface_gpu.rs`).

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

/// An emissive procedural sheet marked two-sided on the part (no material) is extracted as a
/// two-sided area light with twice the flux of the one-sided sheet, as the same sheet is after a
/// glTF round trip (where the flag becomes a `doubleSided` material).
#[test]
fn a_part_level_two_sided_emissive_sheet_is_a_two_sided_extracted_light() {
    use manifold_assets::starter::MeshPlacement;
    use manifold_core::WorldBuilder;
    use manifold_core::consts::{CEIL, mat};
    use manifold_core::world::{LevelMeta, Pose};

    fn glowing_sheet(id: &str, double_sided: bool) -> MeshAsset {
        let mut pb = PartBuilder::new(0);
        pb.set_double_sided(double_sided);
        pb.add_quad(
            [[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.0, 0.3], [-0.2, 0.0, 0.3]],
            [0.0, -1.0, 0.0],
            [1.0, 0.9, 0.8, 1.0],
            0.9,
            2.0,
        );
        let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
        MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 1.0)
    }

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(2, 2, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let c0 = room.at(0, 0);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(glowing_sheet("one_sided", false), false).unwrap();
    reg.add_mesh(glowing_sheet("two_sided", true), false).unwrap();
    let round_trip = load_gltf_bytes("round_trip", &glowing_sheet("rt", true).export_glb_bytes(), 1.0).unwrap();
    reg.add_mesh(round_trip, false).unwrap();

    let lights_of = |id: &str| {
        let placements = [MeshPlacement { mesh_id: id, pose: Pose::new(c0, 0.5, 0.5, 0.0), ..Default::default() }];
        let frame = reg.build_gpu_frame(&world, &placements);
        assert!(!frame.emissive_lights.is_empty(), "{id}: an extracted light");
        frame.emissive_lights
    };
    let emits_both_ways = |lights: &[manifold_assets::EmissiveMeshLight]| {
        lights.iter().all(|l| l.two_sided)
            || lights
                .iter()
                .any(|a| lights.iter().any(|b| a.normal.iter().zip(&b.normal).map(|(x, y)| x * y).sum::<f32>() < -0.99))
    };
    let flux = |lights: &[manifold_assets::EmissiveMeshLight]| lights.iter().map(|l| l.lumens).sum::<f32>();
    let one = lights_of("one_sided");
    let two = lights_of("two_sided");
    let rt = lights_of("round_trip");
    assert!(one.len() == 1 && !one[0].two_sided, "a plain sheet emits from its front only: {one:?}");
    assert!(emits_both_ways(&two), "the part flag makes the extracted light two-sided: {two:?}");
    assert!(emits_both_ways(&rt), "and so does the doubleSided material after a glTF round trip: {rt:?}");
    let ratio = flux(&two) / flux(&one);
    assert!((ratio - 2.0).abs() < 1.0e-3, "a two-sided sheet emits twice the flux: {ratio}");
}

/// The subsurface class is shaded now, so it is no longer warned about; only a class that is
/// ignored (set together with translucency or transmission) is.
#[test]
fn a_subsurface_class_is_warned_about_only_where_it_is_ignored() {
    let mut reg = AssetRegistry::empty();
    let mut plain = sheet(false);
    plain.id = "plain".into();
    reg.add_mesh(plain, false).unwrap();
    assert!(reg.warnings.iter().all(|w| !w.contains("subsurface")), "{:?}", reg.warnings);

    let with_material = |id: &str, material: MeshMaterial| {
        let mut mesh = sheet(false);
        mesh.id = id.into();
        mesh.parts[0].surface.material = 1;
        mesh.with_materials(vec![material])
    };
    let skin = MeshMaterial { name: "skin".into(), subsurface: SubsurfaceClass::Skin, ..Default::default() };
    reg.add_mesh(with_material("face", skin.clone()), false).unwrap();
    assert!(reg.warnings.iter().all(|w| !w.contains("subsurface")), "{:?}", reg.warnings);

    let leaf = MeshMaterial { name: "leaf".into(), translucency: 0.4, ..skin };
    reg.add_mesh(with_material("hedge", leaf), false).unwrap();
    let hits: Vec<&String> = reg.warnings.iter().filter(|w| w.contains("subsurface")).collect();
    assert_eq!(hits.len(), 1, "{:?}", reg.warnings);
    assert!(hits[0].contains("'hedge'") && hits[0].contains("'leaf'") && hits[0].contains("ignored"), "{}", hits[0]);
}
