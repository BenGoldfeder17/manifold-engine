//! Material overrides set from game code (`AssetRegistry::set_material_override`): any slot
//! `0..=254` (built-in or game ids from `GAME_MATERIAL_FIRST`), in one registry only, layers
//! reused when a slot is set again or cleared, every change stamped with a revision, bad input
//! refused, and the same layers as an override loaded from `textures/custom/`.

use manifold_assets::{AssetRegistry, AtlasImage, GAME_MATERIAL_FIRST, MAX_CUSTOM_PBR_LAYERS, MaterialOverride};
use std::fs;

const LAYER_BYTES: usize = 256 * 256 * 4;

fn solid(n: u32, c: [u8; 4]) -> AtlasImage {
    AtlasImage { width: n, height: n, rgba: (0..n * n).flat_map(|_| c).collect() }
}

/// An `n x n` image with a different colour in every texel (so resizing shows).
fn gradient(n: u32) -> AtlasImage {
    let rgba = (0..n * n)
        .flat_map(|i| {
            let (x, y) = (i % n, i / n);
            [
                (x * 255 / n.max(2)) as u8,
                (y * 255 / n.max(2)) as u8,
                ((x * 7 + y * 3) % 256) as u8,
                255,
            ]
        })
        .collect();
    AtlasImage { width: n, height: n, rgba }
}

fn slot_of(reg: &AssetRegistry, slug: &str) -> u8 {
    reg.materials.iter().find(|m| m.slug == slug).expect("built-in material").id
}

/// Revision, layer stamps, layers, slots, emission and scales of a registry's overrides.
type OverridesState = (u64, Vec<u64>, Vec<Vec<u8>>, Vec<u32>, Vec<[f32; 4]>, Vec<f32>);

/// Everything about the registry's overrides, for "unchanged" checks.
fn overrides_state(reg: &AssetRegistry) -> OverridesState {
    (
        reg.custom_pbr_revision(),
        reg.custom_pbr_layer_revisions().to_vec(),
        reg.custom_pbr_layers.clone(),
        reg.custom_pbr_slots.to_vec(),
        reg.custom_pbr_emissive.to_vec(),
        reg.custom_pbr_scale.to_vec(),
    )
}

#[test]
fn set_and_clear_override() {
    assert_eq!(GAME_MATERIAL_FIRST, 128);
    let mut reg = AssetRegistry::builtin_starter();
    assert_eq!(reg.custom_pbr_slots.len(), 256);
    let rev0 = reg.custom_pbr_revision();

    // A game material (slot 200) from a 64x64 image: three 256x256 layers.
    reg.set_material_override(200, MaterialOverride::new(solid(64, [200, 30, 30, 255]))).unwrap();
    let base = reg.custom_pbr_slots[200];
    assert_ne!(base, u32::MAX);
    assert_eq!(reg.custom_pbr_layers.len(), 3);
    assert!(reg.custom_pbr_layers.iter().all(|l| l.len() == LAYER_BYTES));
    assert_eq!(&reg.custom_pbr_layers[base as usize][..4], &[200, 30, 30, 255]);
    assert_eq!(reg.custom_pbr_emissive[200], [0.0, 0.0, 0.0, 1.0], "overridden, no emission");
    assert_eq!(reg.custom_pbr_scale[200], 1.0);
    let rev1 = reg.custom_pbr_revision();
    assert_ne!(rev1, rev0);
    assert_eq!(reg.custom_pbr_layer_revisions().len(), 3);
    assert!(reg.custom_pbr_layer_revisions().iter().all(|&r| r == rev1));

    // A second slot, then slot 200 again: same base layer, no new layers, only its three
    // layers re-stamped.
    reg.set_material_override(0, MaterialOverride::new(solid(16, [1, 2, 3, 255]))).unwrap();
    assert_eq!(reg.custom_pbr_layers.len(), 6);
    let stamps = reg.custom_pbr_layer_revisions().to_vec();
    let mut blue = MaterialOverride::new(solid(256, [10, 20, 240, 255]));
    blue.emissive = [0.5, 0.25, 0.0];
    blue.emissive_strength = 2.0;
    blue.scale = 0.5;
    reg.set_material_override(200, blue).unwrap();
    assert_eq!(reg.custom_pbr_slots[200], base, "re-setting a slot reuses its layers");
    assert_eq!(reg.custom_pbr_layers.len(), 6);
    assert_eq!(&reg.custom_pbr_layers[base as usize][..4], &[10, 20, 240, 255]);
    assert_eq!(reg.custom_pbr_emissive[200], [1.0, 0.5, 0.0, 1.0]);
    assert_eq!(reg.custom_pbr_scale[200], 0.5);
    let after = reg.custom_pbr_layer_revisions().to_vec();
    for (i, (b, a)) in stamps.iter().zip(&after).enumerate() {
        let own = (base as usize..base as usize + 3).contains(&i);
        assert_eq!(a != b, own, "layer {i}: stamp {b} -> {a}");
    }

    // Clear: back to the procedural material, layers kept; a second clear is a no-op.
    let rev2 = reg.custom_pbr_revision();
    assert!(reg.clear_material_override(200));
    assert_eq!(reg.custom_pbr_slots[200], u32::MAX);
    assert_eq!(reg.custom_pbr_emissive[200], [0.0; 4]);
    assert_eq!(reg.custom_pbr_scale[200], 1.0);
    assert_eq!(reg.custom_pbr_layers.len(), 6);
    assert_ne!(reg.custom_pbr_revision(), rev2);
    assert!(!reg.clear_material_override(200));
    assert!(!reg.clear_material_override(255));
    // Set again after the clear: the same layers.
    reg.set_material_override(200, MaterialOverride::new(solid(8, [9, 9, 9, 255]))).unwrap();
    assert_eq!(reg.custom_pbr_slots[200], base);
    assert_eq!(reg.custom_pbr_layers.len(), 6);

    // 128 distinct slots (game ids 128..=254 and slot 0) fill every layer; a 129th is refused,
    // and succeeds once one of them is cleared (its triple is reused).
    let mut reg = AssetRegistry::builtin_starter();
    let img = solid(4, [50, 60, 70, 255]);
    for slot in (128..=254u8).chain([0]) {
        reg.set_material_override(slot, MaterialOverride::new(img.clone())).unwrap();
    }
    assert_eq!(reg.custom_pbr_layers.len(), MAX_CUSTOM_PBR_LAYERS);
    let full = overrides_state(&reg);
    let err = reg.set_material_override(1, MaterialOverride::new(img.clone())).unwrap_err();
    assert!(err.contains("128"), "{err}");
    assert!(overrides_state(&reg) == full, "a refused override changed the registry");
    let freed = reg.custom_pbr_slots[130];
    assert!(reg.clear_material_override(130));
    reg.set_material_override(1, MaterialOverride::new(img.clone())).unwrap();
    assert_eq!(reg.custom_pbr_slots[1], freed, "slot 1 takes the cleared slot's layers");
    assert_eq!(reg.custom_pbr_layers.len(), MAX_CUSTOM_PBR_LAYERS);
    // Slot 130's old layers now belong to slot 1: setting 130 again needs other layers.
    assert!(reg.set_material_override(130, MaterialOverride::new(img.clone())).is_err());

    // A game that emptied the public layer list: the next set does not index past the end,
    // and allocations made before the list was emptied are not handed out again.
    reg.custom_pbr_layers.clear();
    reg.set_material_override(5, MaterialOverride::new(img.clone())).unwrap();
    reg.set_material_override(6, MaterialOverride::new(img.clone())).unwrap();
    reg.set_material_override(128, MaterialOverride::new(img.clone())).unwrap();
    assert_eq!(reg.custom_pbr_layers.len(), 9);
    assert_eq!(reg.custom_pbr_layer_revisions().len(), 9);
    let bases = [reg.custom_pbr_slots[5], reg.custom_pbr_slots[6], reg.custom_pbr_slots[128]];
    assert_eq!(bases, [0, 3, 6], "every slot got its own layers");
    // Slots overridden before the list was emptied (129..=254, 0, 1) do not alias the new layers.
    for k in (0..255usize).filter(|k| ![5, 6, 128].contains(k)) {
        assert_eq!(reg.custom_pbr_slots[k], u32::MAX, "slot {k} still names a layer");
    }
}

#[test]
fn slots_set_before_the_layer_list_was_emptied_are_disabled() {
    let mut reg = AssetRegistry::builtin_starter();
    let mut red = MaterialOverride::new(solid(4, [255, 0, 0, 255]));
    red.emissive = [1.0, 0.0, 0.0];
    red.scale = 0.5;
    reg.set_material_override(200, red).unwrap();
    assert_eq!(reg.custom_pbr_slots[200], 0);
    // A game drops every override layer ...
    reg.custom_pbr_layers.clear();
    // ... and then sets an unrelated slot from code, which takes layers 0..3.
    reg.set_material_override(5, MaterialOverride::new(solid(4, [0, 0, 255, 255]))).unwrap();
    assert_eq!(reg.custom_pbr_slots[5], 0);
    assert_eq!(reg.custom_pbr_slots[200], u32::MAX, "slot 200 (never set again) would render slot 5's image");
    assert_eq!(reg.custom_pbr_emissive[200], [0.0; 4]);
    assert_eq!(reg.custom_pbr_scale[200], 1.0);
    assert!(!reg.clear_material_override(200), "slot 200 has no override any more");
}

/// What a game does that fills the layer list itself: empty it, push one layer per byte value
/// (a solid 256x256 layer of that value) and point its own slots at the bases given.
fn game_refill(reg: &mut AssetRegistry, layer_bytes: &[u8], slots: &[(usize, u32)]) {
    reg.custom_pbr_layers.clear();
    for &v in layer_bytes {
        reg.custom_pbr_layers.push(vec![v; LAYER_BYTES]);
    }
    for &(slot, base) in slots {
        reg.custom_pbr_slots[slot] = base;
    }
}

/// First byte of every layer (each test layer is solid).
fn layer_bytes(reg: &AssetRegistry) -> Vec<u8> {
    reg.custom_pbr_layers.iter().map(|l| l[0]).collect()
}

#[test]
fn layers_a_game_slot_points_at_are_not_handed_out() {
    let red = || MaterialOverride::new(solid(4, [255, 0, 0, 255]));
    let blue = || MaterialOverride::new(solid(4, [0, 0, 255, 255]));

    // A cleared slot keeps its layers for the next set, but the game refilled the list (same
    // length, so nothing else tells) and its slot 10 now draws those layers.
    let mut reg = AssetRegistry::builtin_starter();
    reg.set_material_override(200, red()).unwrap();
    assert!(reg.clear_material_override(200));
    game_refill(&mut reg, &[10, 11, 12], &[(10, 0)]);
    reg.set_material_override(7, blue()).unwrap();
    assert_eq!(reg.custom_pbr_slots[10], 0);
    assert_eq!(reg.custom_pbr_slots[7], 3, "slot 7 takes new layers");
    assert_eq!(&layer_bytes(&reg)[..3], &[10, 11, 12], "the game's slot-10 layers were overwritten");
    assert_eq!(reg.custom_pbr_layer_revisions().len(), 6);

    // The slot set again itself: its old layers belong to the game's slot 10 now, whether the
    // slot was cleared through the API or its entry was reset by the game.
    for cleared_by_api in [true, false] {
        let mut reg = AssetRegistry::builtin_starter();
        reg.set_material_override(200, red()).unwrap();
        if cleared_by_api {
            assert!(reg.clear_material_override(200));
        }
        game_refill(&mut reg, &[10, 11, 12], &[(10, 0), (200, u32::MAX)]);
        reg.set_material_override(200, blue()).unwrap();
        assert_eq!(reg.custom_pbr_slots[200], 3, "cleared by the API: {cleared_by_api}");
        assert_eq!(reg.custom_pbr_slots[10], 0);
        assert_eq!(&layer_bytes(&reg)[..3], &[10, 11, 12], "cleared by the API: {cleared_by_api}");
        assert_eq!(&reg.custom_pbr_layers[3][..4], &[0, 0, 255, 255]);
    }

    // Through the API alone nothing changes: a cleared slot's layers go to the next slot.
    let mut reg = AssetRegistry::builtin_starter();
    reg.set_material_override(200, red()).unwrap();
    reg.set_material_override(201, red()).unwrap();
    assert!(reg.clear_material_override(200));
    reg.set_material_override(7, blue()).unwrap();
    assert_eq!(reg.custom_pbr_slots[7], 0);
    assert_eq!(reg.custom_pbr_layers.len(), 6);
}

/// A game that refills the list itself and resets the entries of the slots it set from code
/// before (as the docs ask) keeps every layer it pushed when it later sets a slot from code.
#[test]
fn a_game_that_refills_the_list_keeps_its_layers() {
    let mut reg = AssetRegistry::builtin_starter();
    reg.set_material_override(200, MaterialOverride::new(solid(4, [255, 0, 0, 255]))).unwrap();
    assert_eq!(reg.custom_pbr_slots[200], 0);
    game_refill(&mut reg, &[10, 11, 12, 20, 21, 22], &[(10, 0), (11, 3), (200, u32::MAX)]);
    reg.set_material_override(5, MaterialOverride::new(solid(4, [0, 0, 255, 255]))).unwrap();
    assert_eq!(reg.custom_pbr_slots[5], 6, "slot 5 takes new layers");
    assert_eq!((reg.custom_pbr_slots[10], reg.custom_pbr_slots[11]), (0, 3));
    assert_eq!(reg.custom_pbr_slots[200], u32::MAX);
    assert_eq!(&layer_bytes(&reg)[..6], &[10, 11, 12, 20, 21, 22], "the game's layers were overwritten");
    assert_eq!(reg.custom_pbr_layers.len(), 9);
    assert_eq!(reg.custom_pbr_layer_revisions().len(), 9);
}

#[test]
fn bad_input_is_an_error() {
    let mut reg = AssetRegistry::builtin_starter();
    reg.set_material_override(3, MaterialOverride::new(solid(4, [1, 1, 1, 255]))).unwrap();
    let before = overrides_state(&reg);
    let ok = || MaterialOverride::new(solid(4, [9, 9, 9, 255]));
    let mut cases: Vec<(&str, u8, MaterialOverride)> = vec![("slot 255", 255, ok())];
    cases.push(("0x0 albedo", 200, MaterialOverride::new(AtlasImage { width: 0, height: 0, rgba: Vec::new() })));
    cases.push(("short albedo", 200, MaterialOverride::new(AtlasImage { width: 4, height: 4, rgba: vec![0; 60] })));
    let mut o = ok();
    o.normal = Some(AtlasImage { width: 4, height: 4, rgba: vec![0; 65] });
    cases.push(("long normal", 200, o));
    let mut o = ok();
    o.orm = Some(AtlasImage { width: 0, height: 4, rgba: Vec::new() });
    cases.push(("0-wide orm", 200, o));
    let mut o = ok();
    o.emissive = [0.0, f32::NAN, 0.0];
    cases.push(("NaN emissive", 200, o));
    let mut o = ok();
    o.emissive = [f32::INFINITY, 0.0, 0.0];
    cases.push(("infinite emissive", 200, o));
    let mut o = ok();
    o.emissive_strength = -1.0;
    cases.push(("strength -1", 200, o));
    let mut o = ok();
    o.emissive_strength = f32::NAN;
    cases.push(("NaN strength", 200, o));
    for scale in [0.0, 1.5, -0.5, f32::NAN, 0.0005] {
        let mut o = ok();
        o.scale = scale;
        cases.push(("bad scale", 200, o));
    }
    for (name, slot, o) in cases {
        let r = reg.set_material_override(slot, o);
        assert!(r.is_err(), "{name}: accepted");
        eprintln!("{name}: {}", r.unwrap_err());
        assert!(overrides_state(&reg) == before, "{name}: the registry changed");
    }
    // Within range and a non-square image are fine.
    let mut o = MaterialOverride::new(AtlasImage { width: 3, height: 5, rgba: vec![7; 60] });
    o.scale = 1.0;
    reg.set_material_override(254, o).unwrap();
}

#[test]
fn default_orm_follows_the_slot() {
    let mut reg = AssetRegistry::builtin_starter();
    let concrete = slot_of(&reg, "concrete");
    let def = reg.materials.iter().find(|m| m.id == concrete).unwrap().clone();
    reg.set_material_override(concrete, MaterialOverride::new(solid(4, [90, 90, 90, 255]))).unwrap();
    reg.set_material_override(200, MaterialOverride::new(solid(4, [90, 90, 90, 255]))).unwrap();
    // A given ORM image is used as is.
    let mut o = MaterialOverride::new(solid(4, [90, 90, 90, 255]));
    o.orm = Some(solid(2, [100, 50, 25, 0]));
    reg.set_material_override(201, o).unwrap();
    let orm = |slot: u8| &reg.custom_pbr_layers[reg.custom_pbr_slots[slot as usize] as usize + 2][..4];
    let normal = |slot: u8| &reg.custom_pbr_layers[reg.custom_pbr_slots[slot as usize] as usize + 1][..4];
    let rough = (def.roughness.clamp(0.02, 1.0) * 255.0).round() as u8;
    let metal = (def.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
    assert_eq!(orm(concrete), &[255, rough, metal, 255], "built-in slot: the material's own roughness and metallic");
    assert_eq!(orm(200), &[255, (0.8f32 * 255.0).round() as u8, 0, 255], "game id: roughness 0.8, metallic 0");
    assert_eq!(normal(200), &[128, 128, 255, 255], "no normal map: flat");
    assert_eq!(orm(201), &[100, 50, 25, 0]);
}

#[test]
fn built_in_slot_override_is_per_registry() {
    let mut a = AssetRegistry::builtin_starter();
    let b = AssetRegistry::builtin_starter();
    a.set_material_override(0, MaterialOverride::new(solid(4, [255, 0, 0, 255]))).unwrap();
    assert_ne!(a.custom_pbr_slots[0], u32::MAX);
    assert_eq!(b.custom_pbr_slots[0], u32::MAX, "the other registry keeps the built-in material");
    assert!(b.custom_pbr_layers.is_empty());
    assert_ne!(a.custom_pbr_revision(), b.custom_pbr_revision());
    // Two registries changed the same way still report different revisions.
    let mut c = AssetRegistry::builtin_starter();
    c.set_material_override(0, MaterialOverride::new(solid(4, [255, 0, 0, 255]))).unwrap();
    assert_ne!(a.custom_pbr_revision(), c.custom_pbr_revision());
}

#[test]
fn file_overrides_unchanged() {
    let d = std::env::temp_dir().join(format!("manifold-issue56-file-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("textures/custom")).unwrap();
    let img = gradient(64);
    fs::write(d.join("textures/custom/concrete_albedo.png"), img.encode_png().unwrap()).unwrap();
    let from_file = AssetRegistry::load_from_dir(&d);
    let _ = fs::remove_dir_all(&d);
    let concrete = slot_of(&from_file, "concrete");
    assert_ne!(from_file.custom_pbr_slots[concrete as usize], u32::MAX, "the file override is loaded");
    assert_eq!(from_file.custom_pbr_layers.len(), 3);
    assert_ne!(from_file.custom_pbr_revision(), 0, "a loaded override takes a revision");
    assert_eq!(from_file.custom_pbr_layer_revisions().len(), 3);

    let mut from_code = AssetRegistry::builtin_starter();
    from_code.set_material_override(concrete, MaterialOverride::new(img)).unwrap();
    for (i, (f, c)) in from_file.custom_pbr_layers.iter().zip(&from_code.custom_pbr_layers).enumerate() {
        assert!(f == c, "layer {i} differs between the file and the code override");
    }
    let k = concrete as usize;
    assert_eq!(from_file.custom_pbr_slots[k], from_code.custom_pbr_slots[k]);
    assert_eq!(from_file.custom_pbr_emissive[k], from_code.custom_pbr_emissive[k]);
    assert_eq!(from_file.custom_pbr_scale[k], from_code.custom_pbr_scale[k]);
}
