//! Issue #110: glowing meshes become area lights in physical shading; a placement
//! (`MeshPlacement::emits_light`) or a material (`MeshMaterial::emits_light`, manifest key
//! `emits_light`) can opt out. An opted-out emitter still carries `INST_FLAG_SAMPLED_EMITTER`,
//! which is what drops its emission on bounce hits, so it lights nothing.

use manifold_assets::starter::{MeshMaterialKeys, MeshPlacement, apply_material_keys};
use manifold_assets::{
    AssetRegistry, CoordSpace, EmissiveLightShape, INST_FLAG_SAMPLED_EMITTER, MESH_MAT_NO_LIGHT, MeshAsset,
    MeshImportOptions, MeshMaterial, MeshNode, MeshOrigin, NO_MESH_TEX, PartBuilder, extract_emissive_lights_for_frame,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{GeometryMode, LevelMeta, Pose, SkySettings, World};

fn test_world() -> World {
    let mut wb = WorldBuilder::new();
    wb.euclidean_room(1, 1, 0.0, 2.5, mat::PLASTER, mat::PLASTER, mat::CEIL_TILE, false, 0);
    wb.finish(LevelMeta {
        geometry_mode: GeometryMode::Euclidean,
        sky: SkySettings { enabled: false, ..SkySettings::default() },
        ..LevelMeta::default()
    })
}

/// A lamp with two glowing downward panels side by side: material 1 `"bulb"` (0.4 x 0.4 cells at
/// x < 0) and material 2 `"dial"` (0.1 x 0.1 cells at x > 0).
fn two_material_lamp(id: &str) -> MeshAsset {
    let quad = |x0: f32, x1: f32, hy: f32, material: u16| {
        let mut pb = PartBuilder::new(0);
        pb.set_texture(NO_MESH_TEX);
        pb.set_metallic(0.0);
        pb.add_quad(
            [[x0, -hy, 0.0], [x0, hy, 0.0], [x1, hy, 0.0], [x1, -hy, 0.0]],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0, 1.0],
            0.9,
            0.0,
        );
        let mut part = pb.finish();
        part.surface.material = material;
        part
    };
    let glow = |name: &str| MeshMaterial {
        name: name.into(),
        emissive: [2.0, 2.0, 2.0],
        roughness: 0.9,
        metallic: 0.0,
        ..MeshMaterial::default()
    };
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![quad(-0.45, -0.05, 0.2, 1), quad(0.3, 0.4, 0.05, 2)],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    )
    .with_materials(vec![glow("bulb"), glow("dial")])
}

fn place(id: &str, emits_light: bool) -> MeshPlacement<'_> {
    MeshPlacement { mesh_id: id, pose: Pose::new(0, 0.5, 0.5, 0.0), z_offset: 2.0, emits_light, ..Default::default() }
}

fn all_flagged(frame: &manifold_assets::MeshGpuFrame) -> bool {
    !frame.instances.is_empty() && frame.instances.iter().all(|i| (i.meta[2] & INST_FLAG_SAMPLED_EMITTER) != 0)
}

#[test]
fn placement_opt_out_fits_no_light_and_keeps_the_emitter_flag() {
    let world = test_world();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(two_material_lamp("lamp"), false).unwrap();

    assert!(MeshPlacement::default().emits_light, "placements light the scene by default");
    // Twice each way: a fresh placement and the instance cache's reuse of it.
    for _ in 0..2 {
        let on = reg.build_gpu_frame(&world, &[place("lamp", true)]);
        assert_eq!(on.emissive_lights.len(), 1);
        assert!(all_flagged(&on));

        let off = reg.build_gpu_frame(&world, &[place("lamp", false)]);
        assert!(off.emissive_lights.is_empty(), "an opted-out placement must fit no area light");
        assert!(all_flagged(&off), "an opted-out emitter keeps INST_FLAG_SAMPLED_EMITTER (no bounce light)");
    }

    // One opted-out copy beside an ordinary one: only the ordinary one lights.
    let other = MeshPlacement { pose: Pose::new(0, 0.2, 0.2, 0.0), ..place("lamp", true) };
    let both = reg.build_gpu_frame(&world, &[place("lamp", false), other]);
    assert_eq!(both.emissive_lights.len(), 1);
    // The lit copy stands 0.3 cells west of the opted-out one.
    assert!(both.emissive_lights[0].pos[0] < 0.3, "{:?}", both.emissive_lights[0].pos);
}

#[test]
fn material_opt_out_leaves_the_other_material_lit() {
    let world = test_world();

    let full = {
        let mut reg = AssetRegistry::empty();
        reg.add_mesh(two_material_lamp("lamp"), false).unwrap();
        reg.build_gpu_frame(&world, &[place("lamp", true)])
    };
    assert_eq!(full.emissive_lights.len(), 1);

    let mut lamp = two_material_lamp("lamp");
    let warns = apply_material_keys(
        &mut lamp,
        &[MeshMaterialKeys { name: "dial".into(), emits_light: Some(false), ..Default::default() }],
    );
    assert!(warns.is_empty(), "{warns:?}");
    assert!(!lamp.materials[1].emits_light && lamp.materials[0].emits_light);
    assert_ne!(lamp.materials[1].to_gpu(|w| w).flags[0] & MESH_MAT_NO_LIGHT, 0);
    assert_eq!(lamp.materials[0].to_gpu(|w| w).flags[0] & MESH_MAT_NO_LIGHT, 0);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(lamp, false).unwrap();
    let frame = reg.build_gpu_frame(&world, &[place("lamp", true)]);
    assert_eq!(frame.emissive_lights.len(), 1);
    let l = &frame.emissive_lights[0];
    // Only the 0.4 x 0.4 bulb remains: 0.16 of the 0.17 cells^2 that glowed before.
    assert_eq!(l.shape, EmissiveLightShape::Rect);
    assert!((l.half_size[0] - 0.2).abs() < 1.0e-3 && (l.half_size[1] - 0.2).abs() < 1.0e-3, "{:?}", l.half_size);
    let ratio = l.lumens / full.emissive_lights[0].lumens;
    assert!((ratio - 0.16 / 0.17).abs() < 1.0e-3, "lumens ratio {ratio}");
    assert!(all_flagged(&frame));

    // The hand-built-frame path honours the material switch too.
    let mut hand = frame.clone();
    extract_emissive_lights_for_frame(&mut hand, &reg.mesh_materials);
    assert_eq!(hand.emissive_lights.len(), 1);
    assert!((hand.emissive_lights[0].lumens / l.lumens - 1.0).abs() < 1.0e-3);
}

#[test]
fn a_mesh_whose_only_glow_is_opted_out_gives_no_light_but_is_flagged() {
    let world = test_world();
    let mut lamp = two_material_lamp("lamp");
    // "*" reaches every material of the mesh.
    apply_material_keys(
        &mut lamp,
        &[MeshMaterialKeys { name: "*".into(), emits_light: Some(false), ..Default::default() }],
    );
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(lamp, false).unwrap();
    let frame = reg.build_gpu_frame(&world, &[place("lamp", true)]);
    assert!(frame.emissive_lights.is_empty());
    assert!(all_flagged(&frame), "its emission must still be dropped on bounce hits");
}

#[test]
fn non_glowing_meshes_are_untouched_by_the_switch() {
    let world = test_world();
    let mut pb = PartBuilder::new(0);
    pb.set_texture(NO_MESH_TEX);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.5, 0.5, 0.5, 1.0], 0.9, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let plain = MeshAsset::finish_full_with_options(
        "plain",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions { origin: MeshOrigin::Authored, ..MeshImportOptions::scale(1.0) },
    );
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(plain, false).unwrap();
    let frame = reg.build_gpu_frame(&world, &[place("plain", false)]);
    assert!(frame.emissive_lights.is_empty());
    assert!(frame.instances.iter().all(|i| (i.meta[2] & INST_FLAG_SAMPLED_EMITTER) == 0));
}

#[test]
fn material_switch_defaults_and_table_entry() {
    let m = MeshMaterial::default();
    assert!(m.emits_light);
    assert!(!m.needs_table_entry());
    let off = MeshMaterial { emits_light: false, ..MeshMaterial::default() };
    assert!(off.needs_table_entry(), "the switch must reach the GPU material table");
    assert_eq!(MESH_MAT_NO_LIGHT, 1 << 12);

    // Manifest key: optional, parsed, and not written when unset.
    let keys: MeshMaterialKeys = toml::from_str("name = \"Flame\"\nemits_light = false\n").unwrap();
    assert_eq!(keys.emits_light, Some(false));
    assert!(keys.unknown.is_empty());
    let unset: MeshMaterialKeys = toml::from_str("name = \"Flame\"\n").unwrap();
    assert_eq!(unset.emits_light, None);
    assert!(!toml::to_string(&unset).unwrap().contains("emits_light"));
}
