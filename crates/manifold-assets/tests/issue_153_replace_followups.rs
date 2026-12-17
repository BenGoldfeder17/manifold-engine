//! Issue #153 follow-ups: replacing a mesh while its material table entries are shared or kept
//! must still refresh everything derived from the old mesh (its fitted emissive lights), a split
//! group that replaces a single mesh gives that mesh's entries back, and a replace at a full table
//! can use the entries the replaced mesh frees.

use manifold_assets::starter::MeshPlacement;
use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_MATERIAL_COUNT, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode, PartBuilder,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Pose, World};

fn glow(name: &str, e: f32) -> MeshMaterial {
    MeshMaterial { name: name.into(), emissive: [e, e, e], ..MeshMaterial::default() }
}

/// A box `2 * half_x` cells long; one part per material (part `i` uses material `i + 1`), or one
/// part with per-triangle emission `emit` and no material when `materials` is empty.
fn lamp(id: &str, half_x: f32, materials: Vec<MeshMaterial>, emit: f32) -> MeshAsset {
    let mut parts = Vec::new();
    for i in 0..materials.len().max(1) {
        let mut pb = PartBuilder::new(0);
        let y = i as f32;
        pb.add_box([-half_x, y - 0.2, 0.0], [half_x, y + 0.2, 0.4], [1.0; 4], 0.5, emit);
        let mut part = pb.finish();
        part.surface.material = if materials.is_empty() { 0 } else { (i + 1) as u16 };
        parts.push(part);
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        parts,
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
    .with_materials(materials)
}

fn room() -> (World, Pose) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(7, 3, 0.0, 2.0, mat::CONCRETE, mat::CONCRETE, mat::CONCRETE, true, 0);
    let world = b.finish(LevelMeta { name: "lamps".into(), fog_density: 0.0, ..LevelMeta::default() });
    (world, Pose::new(patch.at(4, 1), 0.5, 0.5, 0.0))
}

/// The fitted emissive lights of one placement of `id`, as `{:?}` text (compared whole).
fn lights(reg: &AssetRegistry, world: &World, pose: Pose, id: &str) -> (usize, String) {
    let frame = reg.build_gpu_frame(world, &[MeshPlacement { mesh_id: id, pose, ..Default::default() }]);
    (frame.emissive_lights.len(), format!("{:?}", frame.emissive_lights))
}

#[test]
fn a_mesh_replaced_with_the_same_material_gets_the_lights_of_its_new_shape() {
    let (world, pose) = room();
    let mut fresh = AssetRegistry::empty();
    fresh.add_mesh(lamp("lamp", 1.0, vec![glow("glow", 8.0)], 0.0), false).unwrap();
    let want = lights(&fresh, &world, pose, "lamp");

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(lamp("lamp", 0.2, vec![glow("glow", 8.0)], 0.0), false).unwrap();
    let before = lights(&reg, &world, pose, "lamp");
    let rev = reg.mesh_materials_revision();
    reg.add_mesh(lamp("lamp", 1.0, vec![glow("glow", 8.0)], 0.0), true).unwrap();
    assert_eq!(reg.mesh_materials_revision(), rev, "the replace keeps the entry: the table did not change");
    let after = lights(&reg, &world, pose, "lamp");

    assert!(want.0 > 0, "the reference lamp emits");
    assert_ne!(before, want, "the short and the long lamp fit different lights");
    assert_eq!(after, want, "the replaced lamp must not keep the lights of the old shape");
}

#[test]
fn a_lamp_replaced_by_a_dark_variant_sharing_live_entries_stops_emitting() {
    // Every entry involved stays in use (the glow by another lamp, the dark record by another
    // mesh), so the replace changes nothing in the table.
    let (world, pose) = room();
    let build = |reg: &mut AssetRegistry| {
        reg.add_mesh(lamp("other_lamp", 0.2, vec![glow("glow", 8.0)], 0.0), false).unwrap();
        reg.add_mesh(lamp("dim", 0.2, vec![glow("dark", 0.0001)], 0.0), false).unwrap();
    };
    let mut fresh = AssetRegistry::empty();
    build(&mut fresh);
    fresh.add_mesh(lamp("lamp", 0.2, vec![glow("dark", 0.0001)], 0.0), false).unwrap();
    let want = lights(&fresh, &world, pose, "lamp");

    let mut reg = AssetRegistry::empty();
    build(&mut reg);
    reg.add_mesh(lamp("lamp", 0.2, vec![glow("glow", 8.0)], 0.0), false).unwrap();
    let before = lights(&reg, &world, pose, "lamp");
    let rev = reg.mesh_materials_revision();
    reg.add_mesh(lamp("lamp", 0.2, vec![glow("dark", 0.0001)], 0.0), true).unwrap();
    assert_eq!(reg.mesh_materials_revision(), rev, "only use counts changed");
    let after = lights(&reg, &world, pose, "lamp");

    assert!(before.0 > 0, "the lit lamp emits");
    assert_ne!(before, want);
    assert_eq!(after, want, "a lamp switched off must not keep its light");
}

#[test]
fn a_mesh_with_per_triangle_emission_gets_the_lights_of_its_new_shape() {
    // No material at all: the table never changes, so only the replace itself can refresh it.
    let (world, pose) = room();
    let mut fresh = AssetRegistry::empty();
    fresh.add_mesh(lamp("lamp", 1.0, vec![], 6.0), false).unwrap();
    let want = lights(&fresh, &world, pose, "lamp");

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(lamp("lamp", 0.2, vec![], 6.0), false).unwrap();
    let before = lights(&reg, &world, pose, "lamp");
    reg.add_mesh(lamp("lamp", 1.0, vec![], 6.0), true).unwrap();
    let after = lights(&reg, &world, pose, "lamp");

    assert!(want.0 > 0, "the reference lamp emits");
    assert_ne!(before, want);
    assert_eq!(after, want);
}

#[test]
fn a_split_group_replacing_a_single_mesh_gives_its_entries_back() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(lamp("big", 0.2, vec![glow("old", 1.0)], 0.0), false).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1);
    let old_id = reg.mesh("big").unwrap().material_ids[0];

    let chunks = vec![
        lamp("big__0", 0.2, vec![glow("new", 2.0)], 0.0),
        lamp("big__1", 0.2, vec![glow("new", 2.0)], 0.0),
    ];
    reg.add_mesh_group("big", chunks, true).unwrap();
    assert!(reg.mesh("big").is_none(), "the single mesh left the lookup");
    assert_eq!(reg.mesh_material_slots_used(), 1, "only the group's shared entry is in use");
    assert_eq!(reg.mesh_materials[old_id as usize], Default::default(), "the freed entry is zeroed");

    // The freed entry is the next one handed out, and the group's entry survives.
    let group_id = reg.mesh("big__0").unwrap().material_ids[0];
    reg.add_mesh(lamp("next", 0.2, vec![glow("next", 3.0)], 0.0), false).unwrap();
    assert_eq!(reg.mesh("next").unwrap().material_ids, vec![old_id]);
    assert_eq!(reg.mesh("big__1").unwrap().material_ids, vec![group_id]);
    assert_eq!(reg.mesh_materials[group_id as usize].emissive[0], 2.0);
    assert_eq!(reg.mesh_material_slots_used(), 2);
}

/// A registry whose table is full: mesh `pair` holds the records of `pair` (fractional emission),
/// and `m<i>` the record of emission `1 + i`.
fn full_table(pair: Vec<MeshMaterial>) -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    let pair_len = pair.len();
    reg.add_mesh(lamp("pair", 0.2, pair, 0.0), false).unwrap();
    for i in 0..(MESH_MATERIAL_COUNT - 1 - pair_len) {
        reg.add_mesh(lamp(&format!("m{i}"), 0.2, vec![glow("g", 1.0 + i as f32)], 0.0), false).unwrap();
    }
    assert_eq!(reg.mesh_material_slots_used(), MESH_MATERIAL_COUNT - 1, "the table is full");
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    reg
}

#[test]
fn a_replace_at_a_full_table_takes_the_entry_its_old_mesh_frees() {
    let mut reg = full_table(vec![]);
    let old = reg.mesh("m0").unwrap().material_ids.clone();
    let rev = reg.mesh_materials_revision();
    reg.add_mesh(lamp("m0", 0.2, vec![glow("new", 0.5)], 0.0), true).unwrap();
    assert!(reg.warnings.is_empty(), "the new material fits: {:?}", reg.warnings);
    assert_eq!(reg.mesh("m0").unwrap().material_ids, old, "it took the entry the old mesh gave back");
    assert_eq!(reg.mesh_materials[old[0] as usize].emissive[0], 0.5);
    assert_eq!(reg.mesh_material_slots_used(), MESH_MATERIAL_COUNT - 1);
    assert!(reg.mesh_materials_revision() > rev, "the record changed");
}

#[test]
fn a_replace_at_a_full_table_keeps_the_materials_it_still_uses() {
    // `pair` holds A and B; its replacement holds A (kept where it is) and C (takes B's entry).
    let mut reg = full_table(vec![glow("a", 0.25), glow("b", 0.75)]);
    let old = reg.mesh("pair").unwrap().material_ids.clone();
    reg.add_mesh(lamp("pair", 0.2, vec![glow("c", 0.125), glow("a", 0.25)], 0.0), true).unwrap();
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    let new = reg.mesh("pair").unwrap().material_ids.clone();
    assert_eq!(new, vec![old[1], old[0]], "C took B's entry and A kept its own");
    assert_eq!(reg.mesh_materials[old[0] as usize].emissive[0], 0.25);
    assert_eq!(reg.mesh_materials[old[1] as usize].emissive[0], 0.125);
    assert_eq!(reg.mesh_material_slots_used(), MESH_MATERIAL_COUNT - 1);
}

#[test]
fn a_replace_at_a_full_table_whose_old_entry_is_shared_still_overflows() {
    // `m0`'s record is also used by `twin`, so replacing `m0` frees nothing.
    let mut reg = full_table(vec![]);
    reg.add_mesh(lamp("twin", 0.2, vec![glow("g", 1.0)], 0.0), false).unwrap();
    let kept = reg.mesh("m0").unwrap().material_ids.clone();
    reg.add_mesh(lamp("m0", 0.2, vec![glow("new", 0.5)], 0.0), true).unwrap();
    assert_eq!(reg.mesh("m0").unwrap().material_ids, vec![0], "no entry was free");
    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
    assert!(reg.warnings[0].contains("did not fit the mesh material table"), "{}", reg.warnings[0]);
    assert_eq!(reg.mesh("twin").unwrap().material_ids, kept, "the shared entry stays with the other user");
    assert_eq!(reg.mesh_materials[kept[0] as usize].emissive[0], 1.0);
}
