//! Issue 163: LOD chains per mesh, secondary-ray proxies, `assets.toml` keys for both (and for
//! shadow proxies), and a foliage translucency key.

use manifold_assets::bvh::{INST_RAY_MASK_BITS, RayMask};
use manifold_assets::inst_tint::pack_inst_tint;
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::starter::{MeshManifestEntry, MeshMaterialKeys, MeshPlacement, apply_material_keys};
use manifold_assets::{
    AssetRegistry, CoordSpace, MAX_MESH_LODS, MESH_MAT_TRANSLUCENCY_SHIFT, MESH_MAT_TRANSLUCENT_FOLIAGE, MeshAsset,
    MeshImportOptions, MeshLod, MeshMaterial, MeshNode, PartBuilder, load_gltf_bytes_with_options,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use std::fs;

fn box_mesh(id: &str, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, height], [0.6, 0.4, 0.3, 1.0], 0.7, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], height)
}

fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    for (id, h) in [("pine", 1.0), ("pine_far", 0.9), ("pine_card", 0.8), ("pine_blob", 0.7)] {
        reg.add_mesh(box_mesh(id, h), false).unwrap();
    }
    reg
}

fn room() -> (World, CellId) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(3, 1, 0.0, CEIL, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    (b.finish(LevelMeta::default()), patch.at(1, 0))
}

fn chain() -> Vec<MeshLod> {
    vec![MeshLod::new("pine_far", 14.0), MeshLod::new("pine_card", 40.0)]
}

#[test]
fn lod_chain_picks_the_level_for_the_distance() {
    let mut reg = registry();
    let pine = reg.mesh("pine").unwrap().clone();
    assert!(!reg.has_mesh_lods(&pine));
    assert_eq!(reg.max_lod_distance(), 0.0);
    assert_eq!(reg.lod_mesh(&pine, Some(100.0)).id, "pine", "no chain: the mesh itself");

    reg.set_mesh_lods("pine", &chain()).unwrap();
    assert_eq!(reg.mesh_lods("pine"), chain());
    assert!(reg.has_mesh_lods(&pine));
    assert_eq!(reg.max_lod_distance(), 40.0);
    let at = |d: Option<f32>| reg.lod_mesh(&pine, d).id.clone();
    assert_eq!(at(Some(0.0)), "pine");
    assert_eq!(at(Some(13.99)), "pine");
    assert_eq!(at(Some(14.0)), "pine_far");
    assert_eq!(at(Some(39.9)), "pine_far");
    assert_eq!(at(Some(40.0)), "pine_card");
    assert_eq!(at(Some(4000.0)), "pine_card");
    assert_eq!(at(None), "pine_card", "beyond anything measured: the last level");
    // A level's own chain is not followed, and the levels themselves have none.
    let far = reg.mesh("pine_far").unwrap();
    assert_eq!(reg.lod_mesh(far, Some(100.0)).id, "pine_far");

    reg.set_mesh_lods("pine", &[]).unwrap();
    assert!(reg.mesh_lods("pine").is_empty());
    assert_eq!(reg.lod_mesh(&pine, Some(100.0)).id, "pine");
}

#[test]
fn bad_lod_chains_are_refused_and_change_nothing() {
    let mut reg = registry();
    reg.set_mesh_lods("pine", &chain()).unwrap();
    let bad: Vec<(&str, Vec<MeshLod>)> = vec![
        ("unknown LOD mesh", vec![MeshLod::new("nope", 10.0)]),
        ("own LOD", vec![MeshLod::new("pine", 10.0)]),
        ("not a positive number", vec![MeshLod::new("pine_far", 0.0)]),
        ("not a positive number", vec![MeshLod::new("pine_far", f32::NAN)]),
        ("not a positive number", vec![MeshLod::new("pine_far", f32::INFINITY)]),
        ("not above the previous", vec![MeshLod::new("pine_far", 20.0), MeshLod::new("pine_card", 20.0)]),
        ("not above the previous", vec![MeshLod::new("pine_far", 20.0), MeshLod::new("pine_card", 5.0)]),
        ("at most", (0..=MAX_MESH_LODS).map(|i| MeshLod::new("pine_far", 1.0 + i as f32)).collect()),
    ];
    for (want, lods) in bad {
        let err = reg.set_mesh_lods("pine", &lods).expect_err(want);
        assert!(err.contains(want), "{err:?} should mention {want:?}");
        assert_eq!(reg.mesh_lods("pine"), chain(), "a refused chain leaves the old one");
    }
    assert!(reg.set_mesh_lods("nope", &chain()).unwrap_err().contains("unknown mesh"));
}

#[test]
fn secondary_proxy_takes_over_secondary_rays() {
    let (world, cell) = room();
    let mut reg = registry();
    assert!(reg.set_secondary_proxy("nope", Some("pine_blob")).is_err());
    assert!(reg.set_secondary_proxy("pine", Some("nope")).is_err());
    assert!(reg.set_secondary_proxy("pine", Some("pine")).is_err());
    let placement = MeshPlacement {
        mesh_id: "pine",
        pose: Pose::new(cell, 0.5, 0.5, 0.3),
        tint: [1.0, 0.5, 0.5],
        ..Default::default()
    };
    let plain = reg.build_gpu_frame(&world, std::slice::from_ref(&placement));
    assert_eq!(plain.instances.len(), 1);

    reg.set_secondary_proxy("pine", Some("pine_blob")).unwrap();
    assert_eq!(reg.secondary_proxy("pine"), Some("pine_blob"));
    let (pine, blob) = (reg.mesh_index("pine").unwrap() as u32, reg.mesh_index("pine_blob").unwrap() as u32);
    let mask = |i: &manifold_assets::GpuMeshInst| i.meta[2] & INST_RAY_MASK_BITS;
    let frame = reg.build_gpu_frame(&world, std::slice::from_ref(&placement));
    assert_eq!(frame.instances.len(), 2, "the mesh and its stand-in");
    let (orig, proxy) = (frame.instances[0], frame.instances[1]);
    assert_eq!((orig.meta[0], proxy.meta[0]), (pine, blob));
    assert_eq!(mask(&orig), RayMask::NO_SECONDARY.inst_flags());
    assert_eq!(mask(&proxy), RayMask::SECONDARY_ONLY.inst_flags());
    assert_eq!((proxy.c2l_row0, proxy.c2l_row1, proxy.c2l_row2), (orig.c2l_row0, orig.c2l_row1, orig.c2l_row2));
    assert_eq!(proxy.extra[0], pack_inst_tint([1.0, 0.5, 0.5], 1.0), "reflections show the placement's tint");

    // A placement secondary rays do not see anyway gets no stand-in.
    let hidden = MeshPlacement { ray_mask: RayMask::NO_SECONDARY, ..placement.clone() };
    assert_eq!(reg.build_gpu_frame(&world, &[hidden]).instances.len(), 1);

    // With a different shadow proxy: three placements, each seen by its own rays.
    reg.set_shadow_proxy("pine", Some("pine_card")).unwrap();
    let frame = reg.build_gpu_frame(&world, std::slice::from_ref(&placement));
    let masks: Vec<u32> = frame.instances.iter().map(mask).collect();
    assert_eq!(
        masks,
        vec![
            RayMask::PRIMARY_ONLY.inst_flags(),
            RayMask::SHADOW_ONLY.inst_flags(),
            RayMask::SECONDARY_ONLY.inst_flags()
        ]
    );
    assert_eq!(frame.instances[1].extra[0], 0, "a shadow proxy is not tinted");

    // The same mesh as both proxies: one stand-in, hidden from the camera only.
    reg.set_shadow_proxy("pine", Some("pine_blob")).unwrap();
    let frame = reg.build_gpu_frame(&world, std::slice::from_ref(&placement));
    let masks: Vec<u32> = frame.instances.iter().map(mask).collect();
    assert_eq!(masks, vec![RayMask::PRIMARY_ONLY.inst_flags(), RayMask::NO_PRIMARY.inst_flags()]);
    assert_eq!(frame.instances[1].meta[0], blob);

    // Removing both restores the plain frame.
    reg.set_shadow_proxy("pine", None).unwrap();
    reg.set_secondary_proxy("pine", None).unwrap();
    assert_eq!(reg.secondary_proxy("pine"), None);
    assert_eq!(reg.build_gpu_frame(&world, &[placement]).instances, plain.instances);
}

#[test]
fn manifest_keys_round_trip_and_stay_out_when_unset() {
    let plain = toml::to_string(&MeshManifestEntry { id: "pine".into(), ..Default::default() }).unwrap();
    for key in ["lods", "shadow_proxy", "secondary_proxy"] {
        assert!(!plain.contains(key), "an entry without `{key}` does not write it: {plain}");
    }
    let entry: MeshManifestEntry = toml::from_str(
        r#"
id = "pine"
lods = [{ mesh = "pine_far", distance = 14.0 }, { mesh = "pine_card", distance = 40.0 }]
shadow_proxy = "pine_blob"
secondary_proxy = "pine_card"
"#,
    )
    .unwrap();
    assert_eq!(entry.lods, chain());
    assert_eq!(entry.shadow_proxy.as_deref(), Some("pine_blob"));
    assert_eq!(entry.secondary_proxy.as_deref(), Some("pine_card"));
    let again: MeshManifestEntry = toml::from_str(&toml::to_string(&entry).unwrap()).unwrap();
    assert_eq!(again, entry);
}

/// `assets.toml` wires chains and proxies when the directory is loaded; a key naming a mesh that
/// is not there is ignored with a warning.
#[test]
fn load_from_dir_applies_manifest_lods_and_proxies() {
    let dir = std::env::temp_dir().join(format!("manifold_issue_163_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("meshes")).unwrap();
    for (id, h) in [
        ("pine", 1.0),
        ("pine_far", 0.9),
        ("pine_card", 0.8),
        ("pine_blob", 0.7),
        ("oak", 1.0),
    ] {
        fs::write(dir.join(format!("meshes/{id}.glb")), box_mesh(id, h).export_glb_bytes()).unwrap();
    }
    fs::write(
        dir.join("assets.toml"),
        r#"
[[meshes]]
id = "pine"
target_height = 1.0
lods = [{ mesh = "pine_far", distance = 14.0 }, { mesh = "pine_card", distance = 40.0 }]
shadow_proxy = "pine_blob"
secondary_proxy = "pine_blob"

[[meshes]]
id = "oak"
target_height = 1.0
lods = [{ mesh = "oak_far", distance = 10.0 }]
secondary_proxy = "oak"
"#,
    )
    .unwrap();
    let reg = AssetRegistry::load_from_dir(&dir);
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(reg.mesh_lods("pine"), chain());
    assert_eq!(reg.shadow_proxy("pine"), Some("pine_blob"));
    assert_eq!(reg.secondary_proxy("pine"), Some("pine_blob"));
    assert!(reg.mesh_lods("oak").is_empty());
    assert_eq!(reg.secondary_proxy("oak"), None);
    let warned = |needle: &str| reg.warnings.iter().any(|w| w.contains("mesh 'oak'") && w.contains(needle));
    assert!(warned("unknown LOD mesh 'oak_far'"), "{:?}", reg.warnings);
    assert!(warned("cannot be its own secondary proxy"), "{:?}", reg.warnings);
    assert!(!reg.warnings.iter().any(|w| w.contains("mesh 'pine'")), "{:?}", reg.warnings);
}

#[test]
fn translucency_key_reaches_the_gpu_material() {
    let keys: MeshMaterialKeys = toml::from_str("name = \"leaves\"\ntranslucency = 0.35\n").unwrap();
    assert_eq!(keys.translucency, Some(0.35));
    assert!(keys.unknown.is_empty(), "`translucency` is a known key: {:?}", keys.unknown);
    let unset = toml::to_string(&MeshMaterialKeys { name: "x".into(), ..Default::default() }).unwrap();
    assert!(!unset.contains("translucency"));

    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 1.0], [0.2, 0.6, 0.2, 1.0], 0.7, 0.0);
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mut mesh =
        MeshAsset::finish_full("bush", "test", "bush", CoordSpace::ManifoldZUp, nodes, vec![part], vec![], vec![], 1.0)
            .with_materials(vec![MeshMaterial { name: "leaves".into(), ..MeshMaterial::default() }]);
    assert!(apply_material_keys(&mut mesh, &[keys]).is_empty());
    assert_eq!(mesh.materials[0].translucency, 0.35);

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    let id = reg.mesh("bush").unwrap().material_ids[0] as usize;
    assert_ne!(id, 0, "a translucent material gets a table entry");
    let gpu = reg.mesh_materials[id];
    assert_ne!(gpu.flags[0] & MESH_MAT_TRANSLUCENT_FOLIAGE, 0);
    assert_eq!((gpu.flags[1] >> MESH_MAT_TRANSLUCENCY_SHIFT) & 0xFF, (0.35f32 * 255.0).round() as u32);

    // Out-of-range and non-finite values are clamped like `transmission`.
    for (given, want) in [(7.0, 1.0), (-1.0, 0.0), (f32::NAN, 0.0)] {
        let mut m = box_mesh("m", 1.0).with_materials(vec![MeshMaterial { name: "a".into(), ..Default::default() }]);
        let k = MeshMaterialKeys { name: "*".into(), translucency: Some(given), ..Default::default() };
        apply_material_keys(&mut m, &[k]);
        assert_eq!(m.materials[0].translucency, want, "translucency = {given}");
    }
}

/// The realism kit's tree files now say their leaves are translucent, and the importer reads it.
#[test]
fn kit_tree_leaves_import_as_translucent() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Trees] };
    let manifest = generate_into(&opts, &mut sink).expect("generate trees");
    let entry = manifest.meshes.iter().find(|m| m.name == "kit_tree_00").expect("kit_tree_00");
    let bytes = sink.files.get(&entry.file).expect("tree glb");
    let (mesh, report) = manifold_assets::load_gltf_bytes_with_report(
        "kit_tree_00",
        bytes,
        &MeshImportOptions::real_scale().keep_origin(),
    )
    .expect("import");
    assert!(
        !report.dropped.iter().any(|d| d.contains("diffuse_transmission")),
        "the extension is read, not dropped: {:?}",
        report.dropped
    );
    let leaves = mesh.materials.iter().find(|m| m.name == "leaves").expect("leaves material");
    assert!((leaves.translucency - 0.35).abs() < 1.0e-6, "leaves translucency {}", leaves.translucency);
    let bark = mesh.materials.iter().find(|m| m.name == "bark").expect("bark material");
    assert_eq!(bark.translucency, 0.0);
    let _ = load_gltf_bytes_with_options("again", bytes, &MeshImportOptions::real_scale().keep_origin()).unwrap();
}
