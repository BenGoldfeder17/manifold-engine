//! Issue #153: identical mesh materials share one entry of the registry's material table, and a
//! replaced mesh gives its entries back.

use manifold_assets::{
    AssetRegistry, CoordSpace, GpuMeshMaterial, MESH_MATERIAL_COUNT, MESH_TEX_BYTES, MeshAsset, MeshImportOptions,
    MeshMaterial, MeshNode, PartBuilder, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT, shared_layer,
};

fn emissive(name: &str, e: f32) -> MeshMaterial {
    MeshMaterial { name: name.into(), emissive: [e, 0.5, 0.2], ..MeshMaterial::default() }
}

fn mesh_with(id: &str, materials: Vec<MeshMaterial>) -> MeshAsset {
    let mut parts = Vec::new();
    for i in 0..materials.len().max(1) {
        let mut pb = PartBuilder::new(0);
        let x = i as f32;
        pb.add_box([x - 0.2, -0.2, 0.0], [x + 0.2, 0.2, 0.4], [1.0; 4], 0.5, 0.0);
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

fn ids(reg: &AssetRegistry, id: &str) -> Vec<u16> {
    reg.mesh(id).unwrap().material_ids.clone()
}

/// Material id packed into the rest-pose triangles (bits 16-25 of `material`; bits 26 and 27 are
/// the material's shadow and secondary ray flags).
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
fn two_thousand_meshes_with_one_material_use_one_entry() {
    let mut reg = AssetRegistry::empty();
    for i in 0..2000 {
        reg.add_mesh(mesh_with(&format!("m{i}"), vec![emissive("glow", 1.0)]), false).unwrap();
    }
    assert_eq!(reg.mesh_materials.len(), 2, "entry 0 plus one shared record");
    assert_eq!(reg.mesh_material_slots_used(), 1);
    assert_eq!(reg.mesh_materials_revision(), 1, "only the first mesh changed the table");
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    for i in [0, 1, 1023, 1999] {
        assert_eq!(ids(&reg, &format!("m{i}")), vec![1]);
        assert_eq!(packed_ids(&reg, &format!("m{i}")), vec![1]);
    }
}

#[test]
fn different_materials_get_different_entries() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("a", vec![emissive("x", 1.0), emissive("y", 2.0), emissive("x again", 1.0)]), false)
        .unwrap();
    // The name is not part of the record: the first and third material are the same record.
    assert_eq!(ids(&reg, "a"), vec![1, 2, 1]);
    reg.add_mesh(mesh_with("b", vec![emissive("y", 2.0), emissive("z", 3.0)]), false).unwrap();
    assert_eq!(ids(&reg, "b"), vec![2, 3]);
    assert_eq!(reg.mesh_material_slots_used(), 3);
    assert_eq!(reg.mesh_materials[2].emissive[0], 2.0);
}

#[test]
fn a_replaced_mesh_gives_its_entries_back_lowest_first() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("a", vec![emissive("a", 1.0)]), false).unwrap();
    reg.add_mesh(mesh_with("b", vec![emissive("b", 2.0)]), false).unwrap();
    reg.add_mesh(mesh_with("c", vec![emissive("c", 3.0)]), false).unwrap();
    assert_eq!((ids(&reg, "a"), ids(&reg, "b"), ids(&reg, "c")), (vec![1], vec![2], vec![3]));

    // Replace a and b with meshes without materials: entries 1 and 2 are free and zeroed.
    let rev = reg.mesh_materials_revision();
    reg.add_mesh(mesh_with("b", vec![]), true).unwrap();
    reg.add_mesh(mesh_with("a", vec![]), true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1);
    assert_eq!(reg.mesh_materials.len(), 4, "the table does not shrink");
    assert_eq!(reg.mesh_materials[1], GpuMeshMaterial::default());
    assert_eq!(reg.mesh_materials[2], GpuMeshMaterial::default());
    assert!(reg.mesh_materials_revision() > rev, "a renderer must upload the zeroed entries");
    assert_eq!(packed_ids(&reg, "a"), vec![0]);

    // New materials take the freed entries, lowest id first, before the table grows.
    reg.add_mesh(mesh_with("d", vec![emissive("d", 4.0), emissive("e", 5.0), emissive("f", 6.0)]), false).unwrap();
    assert_eq!(ids(&reg, "d"), vec![1, 2, 4]);
    assert_eq!(reg.mesh_materials[1].emissive[0], 4.0);
    assert_eq!(reg.mesh_materials.len(), 5);
    assert_eq!(ids(&reg, "c"), vec![3], "other meshes keep their entries");
    assert_eq!(reg.mesh_materials[3].emissive[0], 3.0);
}

#[test]
fn replacing_a_mesh_in_a_loop_never_fills_the_table() {
    // Before the fix every replace took a new entry, so 1,023 replaces filled the table for good.
    let mut reg = AssetRegistry::empty();
    for i in 0..5000 {
        reg.add_mesh(mesh_with("lamp", vec![emissive("glow", 1.0 + i as f32)]), true).unwrap();
    }
    assert_eq!(reg.mesh_material_slots_used(), 1);
    assert!(reg.mesh_materials.len() <= 3, "table grew to {}", reg.mesh_materials.len());
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    let id = ids(&reg, "lamp")[0] as usize;
    assert_eq!(reg.mesh_materials[id].emissive[0], 5000.0);
    assert_eq!(packed_ids(&reg, "lamp"), vec![id as u32]);
}

#[test]
fn replacing_a_mesh_with_the_same_material_keeps_its_entry() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("a", vec![emissive("a", 1.0)]), false).unwrap();
    let rev = reg.mesh_materials_revision();
    reg.add_mesh(mesh_with("a", vec![emissive("a", 1.0)]), true).unwrap();
    assert_eq!(ids(&reg, "a"), vec![1]);
    assert_eq!(reg.mesh_materials_revision(), rev, "the table did not change");
    assert_eq!(reg.mesh_materials.len(), 2);
}

#[test]
fn an_entry_shared_by_two_meshes_survives_replacing_one() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("a", vec![emissive("m", 1.0)]), false).unwrap();
    reg.add_mesh(mesh_with("b", vec![emissive("m", 1.0)]), false).unwrap();
    assert_eq!((ids(&reg, "a"), ids(&reg, "b")), (vec![1], vec![1]));

    reg.add_mesh(mesh_with("a", vec![emissive("other", 9.0)]), true).unwrap();
    assert_eq!(ids(&reg, "a"), vec![2]);
    assert_eq!(reg.mesh_materials[1].emissive[0], 1.0, "b still uses entry 1");
    reg.add_mesh(mesh_with("b", vec![emissive("other", 9.0)]), true).unwrap();
    assert_eq!(ids(&reg, "b"), vec![2]);
    assert_eq!(reg.mesh_materials[1], GpuMeshMaterial::default(), "the last user is gone");
    assert_eq!(reg.mesh_material_slots_used(), 1);
}

#[test]
fn materials_on_shared_layers_share_an_entry_and_own_layers_do_not() {
    let mut reg = AssetRegistry::empty();
    let bark = reg.add_texture_layer(vec![90u8; MESH_TEX_BYTES]).unwrap();
    let shared_mat = || MeshMaterial { name: "bark".into(), base_layer: shared_layer(bark), ..emissive("bark", 0.5) };
    reg.add_mesh(mesh_with("t0", vec![shared_mat()]), false).unwrap();
    reg.add_mesh(mesh_with("t1", vec![shared_mat()]), false).unwrap();
    assert_eq!(ids(&reg, "t0"), ids(&reg, "t1"));

    // Two meshes that each own their map have different absolute layer words: two entries.
    let own = |id: &str| {
        let mut m = mesh_with(id, vec![MeshMaterial { base_layer: 0, ..emissive("own", 0.5) }]);
        m.textures = vec![vec![7u8; MESH_TEX_BYTES].into()];
        m
    };
    reg.add_mesh(own("o0"), false).unwrap();
    reg.add_mesh(own("o1"), false).unwrap();
    assert_ne!(ids(&reg, "o0"), ids(&reg, "o1"));
    assert_eq!(reg.mesh_material_slots_used(), 3);
}

#[test]
fn the_table_still_overflows_with_a_warning_when_every_entry_is_distinct() {
    let mut reg = AssetRegistry::empty();
    for i in 0..(MESH_MATERIAL_COUNT - 1) {
        reg.add_mesh(mesh_with(&format!("m{i}"), vec![emissive("glow", 1.0 + i as f32)]), false).unwrap();
    }
    assert_eq!(reg.mesh_material_slots_used(), MESH_MATERIAL_COUNT - 1);
    reg.add_mesh(mesh_with("late", vec![emissive("late_mat", 0.25)]), false).unwrap();
    assert_eq!(ids(&reg, "late"), vec![0]);
    assert!(reg.warnings.last().unwrap().contains("late_mat"));
    // A material already in the table still fits.
    reg.add_mesh(mesh_with("dup", vec![emissive("glow", 1.0)]), false).unwrap();
    assert_eq!(ids(&reg, "dup"), vec![1]);
    // Replacing one mesh frees its entry for the material that did not fit.
    reg.add_mesh(mesh_with("m5", vec![]), true).unwrap();
    reg.add_mesh(mesh_with("late", vec![emissive("late_mat", 0.25)]), true).unwrap();
    assert_eq!(ids(&reg, "late"), vec![6]);
}

#[test]
fn a_cloned_registry_keeps_its_own_consistent_counts() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh_with("a", vec![emissive("m", 1.0)]), false).unwrap();
    let mut copy = reg.clone();
    // Dropping the material in the copy frees the entry there only.
    copy.add_mesh(mesh_with("a", vec![]), true).unwrap();
    assert_eq!(copy.mesh_material_slots_used(), 0);
    assert_eq!(reg.mesh_material_slots_used(), 1);
    assert_eq!(reg.mesh_materials[1].emissive[0], 1.0);
    copy.add_mesh(mesh_with("b", vec![emissive("n", 2.0)]), false).unwrap();
    assert_eq!(ids(&copy, "b"), vec![1]);
    reg.add_mesh(mesh_with("b", vec![emissive("n", 2.0)]), false).unwrap();
    assert_eq!(ids(&reg, "b"), vec![2]);
}

#[test]
fn records_the_game_pushed_are_never_shared_or_freed_and_edited_ones_are_not_shared() {
    let mut reg = AssetRegistry::empty();
    // A record the game pushed itself, equal to a material a mesh will ask for.
    let record = emissive("m", 1.0).to_gpu(|w| w);
    reg.mesh_materials.push(record);
    reg.add_mesh(mesh_with("a", vec![emissive("m", 1.0)]), false).unwrap();
    assert_eq!(ids(&reg, "a"), vec![2], "the game's entry 1 is not handed out");
    reg.add_mesh(mesh_with("a", vec![]), true).unwrap();
    assert_eq!(reg.mesh_materials[1], record, "the game's entry is not freed");
    assert_eq!(reg.mesh_materials[2], GpuMeshMaterial::default());

    // A record edited in place stops being shared (the next identical material gets its own), but
    // it is still freed when its last user goes (below).
    reg.add_mesh(mesh_with("b", vec![emissive("m", 1.0)]), false).unwrap();
    assert_eq!(ids(&reg, "b"), vec![2]);
    reg.mesh_materials[2].emissive[0] = 7.0;
    reg.add_mesh(mesh_with("c", vec![emissive("m", 1.0)]), false).unwrap();
    assert_eq!(ids(&reg, "c"), vec![3]);
    assert_eq!(reg.mesh_materials[2].emissive[0], 7.0);
    // Both are released cleanly.
    reg.add_mesh(mesh_with("b", vec![]), true).unwrap();
    reg.add_mesh(mesh_with("c", vec![]), true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1, "only the game's pinned entry is left");
    reg.add_mesh(mesh_with("d", vec![emissive("m", 1.0)]), false).unwrap();
    assert_eq!(ids(&reg, "d"), vec![2]);
}

#[test]
fn chunks_of_a_group_keep_their_entries_when_one_chunk_is_replaced() {
    let mut reg = AssetRegistry::empty();
    let chunk = |id: &str| mesh_with(id, vec![emissive("m", 1.0)]);
    reg.add_mesh_group("big", vec![chunk("big__0"), chunk("big__1"), chunk("big__2")], false).unwrap();
    assert_eq!(ids(&reg, "big__0"), vec![1]);
    assert_eq!(ids(&reg, "big__1"), vec![1]);
    assert_eq!(reg.mesh_material_slots_used(), 1);

    // Chunk 0 alone is replaced by a mesh with another material: the others still use entry 1.
    reg.add_mesh(mesh_with("big__0", vec![emissive("n", 2.0)]), true).unwrap();
    assert_eq!(reg.mesh_materials[1].emissive[0], 1.0);
    assert_eq!(ids(&reg, "big__1"), vec![1]);
    assert_eq!(reg.mesh_material_slots_used(), 2);

    // Replacing the whole group with another material frees the old entry once nobody uses it.
    let chunk2 = |id: &str| mesh_with(id, vec![emissive("o", 3.0)]);
    reg.add_mesh_group("big", vec![chunk2("big__0"), chunk2("big__1"), chunk2("big__2")], true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1);
    let id = ids(&reg, "big__2")[0] as usize;
    assert_eq!(reg.mesh_materials[id].emissive[0], 3.0);
    assert_eq!(ids(&reg, "big__0"), ids(&reg, "big__1"));
}

/// A split group replaced by fewer chunks, or by one mesh under the group's id, gives back the
/// table entries of the chunks that are gone.
#[test]
fn a_group_replaced_by_fewer_chunks_or_one_mesh_frees_the_leftover_chunks() {
    let chunk = |id: &str, e: f32| mesh_with(id, vec![emissive(id, e)]);
    let four = || (0..4).map(|i| chunk(&format!("big__{i}"), 1.0 + i as f32)).collect::<Vec<_>>();
    let two = || (0..2).map(|i| chunk(&format!("big__{i}"), 1.0 + i as f32)).collect::<Vec<_>>();

    let mut fresh = AssetRegistry::empty();
    fresh.add_mesh_group("big", two(), false).unwrap();
    let two_used = fresh.mesh_material_slots_used();
    assert_eq!(two_used, 2);

    // Four chunks become two: the table holds what a registry that only ever had two holds.
    let mut reg = AssetRegistry::empty();
    reg.add_mesh_group("big", four(), false).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 4);
    reg.add_mesh_group("big", two(), true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), two_used, "the entries of chunks 2 and 3 are free");
    assert_eq!(reg.mesh_group("big"), ["big__0", "big__1"]);
    assert!(reg.mesh("big__2").is_none() && reg.mesh("big__3").is_none(), "the old chunks left the registry");
    // The freed entries are reused, lowest first, and a reload that is the same again changes nothing.
    reg.add_mesh_group("big", two(), true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), two_used);
    reg.add_mesh(mesh_with("later", vec![emissive("later", 9.0)]), false).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), two_used + 1);
    assert!(ids(&reg, "later")[0] <= 4, "a freed entry was handed out again: {:?}", ids(&reg, "later"));

    // The group is replaced by one mesh with the group's id.
    let mut reg = AssetRegistry::empty();
    reg.add_mesh_group("big", four(), false).unwrap();
    reg.add_mesh_group("big", vec![mesh_with("big", vec![emissive("whole", 7.0)])], true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1, "only the single mesh's entry is left");
    assert!(reg.mesh("big").is_some() && reg.mesh("big__0").is_none());
    assert!(reg.mesh_group("big").is_empty());

    // The same through `add_mesh`.
    let mut reg = AssetRegistry::empty();
    reg.add_mesh_group("big", four(), false).unwrap();
    reg.add_mesh(mesh_with("big", vec![emissive("whole", 7.0)]), true).unwrap();
    assert_eq!(reg.mesh_material_slots_used(), 1);
    assert!(reg.mesh("big__1").is_none());
}

/// A hot reload that alternates between four chunks, two chunks and one mesh does not grow the
/// mesh list: a chunk id that comes back takes the slot it left.
#[test]
fn reloading_a_group_with_another_number_of_chunks_reuses_the_slots_of_its_old_chunks() {
    let chunk = |id: &str, e: f32| mesh_with(id, vec![emissive(id, e)]);
    let group = |n: usize| (0..n).map(|i| chunk(&format!("big__{i}"), 1.0 + i as f32)).collect::<Vec<_>>();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh_group("big", group(4), false).unwrap();
    let len = reg.meshes().len();
    let slot = |reg: &AssetRegistry, id: &str| reg.mesh_group("big").iter().position(|c| c == id);
    for round in 0..10 {
        reg.add_mesh_group("big", group(2), true).unwrap();
        assert_eq!(reg.mesh_material_slots_used(), 2, "round {round}");
        reg.add_mesh_group("big", group(4), true).unwrap();
        assert_eq!(reg.mesh_material_slots_used(), 4, "round {round}");
        reg.add_mesh_group("big", vec![mesh_with("big", vec![emissive("whole", 7.0)])], true).unwrap();
        assert_eq!(reg.mesh_material_slots_used(), 1, "round {round}");
        reg.add_mesh_group("big", group(4), true).unwrap();
        assert_eq!(reg.meshes().len(), len + 1, "round {round}: only the single mesh `big` adds a slot, once");
    }
    assert_eq!(slot(&reg, "big__3"), Some(3));
    // The reloaded chunks are the new ones, found by id.
    assert_eq!(reg.mesh("big__3").unwrap().id, "big__3");
    assert_eq!(ids(&reg, "big__2").len(), 1);
}
