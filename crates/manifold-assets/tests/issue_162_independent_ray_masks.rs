//! Issue 162: primary / shadow / secondary ray-mask bits are independent, per placement and per
//! material.

use manifold_assets::bvh::{
    INST_FLAG_NO_PRIMARY, INST_FLAG_NO_SECONDARY, INST_FLAG_NO_SHADOW, INST_FLAG_SHADOW_ONLY, INST_RAY_MASK_BITS,
    RayKind, RayMask, TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW, cpu_ray_mesh_in_cell_kind, inst_passes_filter,
    tri_passes_filter,
};
use manifold_assets::starter::{MeshMaterialKeys, MeshPlacement, apply_material_keys};
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshMaterial, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{CellId, LevelMeta, Pose, World};

const KINDS: [RayKind; 3] = [RayKind::Primary, RayKind::Shadow, RayKind::Secondary];

fn box_mesh(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 1.0], [0.6, 0.4, 0.3, 1.0], 0.7, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 1.0)
}

fn room() -> (World, CellId) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(2, 1, 0.0, CEIL, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    (b.finish(LevelMeta::default()), patch.at(0, 0))
}

fn all_masks() -> Vec<RayMask> {
    (0u32..8).map(|b| RayMask { primary: b & 1 != 0, shadow: b & 2 != 0, secondary: b & 4 != 0 }).collect()
}

/// Every one of the eight masks lets through exactly the ray kinds it names.
#[test]
fn every_mask_passes_exactly_its_own_rays() {
    for mask in all_masks() {
        let flags = mask.inst_flags();
        assert_eq!(flags & !INST_RAY_MASK_BITS, 0, "{mask:?} sets a bit outside INST_RAY_MASK_BITS");
        if !mask.any() {
            continue;
        }
        assert_eq!(inst_passes_filter(flags, RayKind::Primary), mask.primary, "{mask:?} primary");
        assert_eq!(inst_passes_filter(flags, RayKind::Shadow), mask.shadow, "{mask:?} shadow");
        assert_eq!(inst_passes_filter(flags, RayKind::Secondary), mask.secondary, "{mask:?} secondary");
    }
    assert!(RayMask::SECONDARY_ONLY.any(), "a secondary-only mask sees a ray");
    assert!(!RayMask { primary: false, shadow: false, secondary: false }.any());
}

/// The masks that existed before keep their exact bits.
#[test]
fn older_masks_keep_their_bits() {
    assert_eq!(RayMask::ALL.inst_flags(), 0);
    assert_eq!(RayMask::NO_SHADOW.inst_flags(), INST_FLAG_NO_SHADOW);
    assert_eq!(RayMask::NO_SECONDARY.inst_flags(), INST_FLAG_NO_SECONDARY);
    assert_eq!(RayMask::SHADOW_ONLY.inst_flags(), INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_SECONDARY);
    assert_eq!(RayMask::NO_PRIMARY.inst_flags(), INST_FLAG_NO_PRIMARY);
    assert_eq!(RayMask::SECONDARY_ONLY.inst_flags(), INST_FLAG_NO_PRIMARY | INST_FLAG_NO_SHADOW);
    assert_eq!(RayMask::PRIMARY_ONLY.inst_flags(), INST_FLAG_NO_SHADOW | INST_FLAG_NO_SECONDARY);
}

/// A placement of every non-empty mask is placed, flagged, and hit by exactly its rays.
#[test]
fn placements_are_hit_by_exactly_their_rays() {
    let (world, cell) = room();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_mesh("stand_in"), false).unwrap();
    let empty: &[&[u8]] = &[];
    for mask in all_masks() {
        let frame = reg.build_gpu_frame(
            &world,
            &[MeshPlacement {
                mesh_id: "stand_in",
                pose: Pose::new(cell, 0.5, 0.5, 0.0),
                ray_mask: mask,
                ..Default::default()
            }],
        );
        if !mask.any() {
            assert!(frame.instances.is_empty(), "{mask:?} places nothing");
            continue;
        }
        assert_eq!(frame.instances.len(), 1, "{mask:?} must be placed");
        assert_eq!(frame.instances[0].meta[2] & INST_RAY_MASK_BITS, mask.inst_flags());
        for kind in KINDS {
            let hit =
                cpu_ray_mesh_in_cell_kind(&frame, empty, empty, cell, [0.05, 0.5, 0.5], [1.0, 0.0, 0.0], 2.0, kind);
            let want = match kind {
                RayKind::Primary => mask.primary,
                RayKind::Shadow => mask.shadow,
                RayKind::Secondary => mask.secondary,
            };
            assert_eq!(hit.is_some(), want, "{mask:?} vs {kind:?}");
        }
    }
}

fn two_material_mesh(id: &str, leaves: MeshMaterial) -> MeshAsset {
    // Part 0 "trunk" (material 1) at x 0.3..0.4, part 1 "leaves" (material 2) at x 0.6..0.7.
    let mut trunk = PartBuilder::new(0);
    trunk.add_box([-0.2, -0.25, 0.0], [-0.1, 0.25, 1.0], [0.4, 0.3, 0.2, 1.0], 0.8, 0.0);
    let mut trunk = trunk.finish();
    trunk.surface.material = 1;
    let mut crown = PartBuilder::new(0);
    crown.add_box([0.1, -0.25, 0.0], [0.2, 0.25, 1.0], [0.2, 0.6, 0.2, 1.0], 0.8, 0.0);
    let mut crown = crown.finish();
    crown.surface.material = 2;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![trunk, crown], vec![], vec![], 1.0)
        .with_materials(vec![MeshMaterial { name: "trunk".into(), ..MeshMaterial::default() }, leaves])
}

/// Which part a ray along +x from the east or west side reaches first, per ray kind.
fn first_hit_x(reg: &AssetRegistry, world: &World, cell: CellId, from_east: bool, kind: RayKind) -> Option<f32> {
    let frame = reg.build_gpu_frame(
        world,
        &[MeshPlacement { mesh_id: "tree", pose: Pose::new(cell, 0.5, 0.5, 0.0), ..Default::default() }],
    );
    let empty: &[&[u8]] = &[];
    let (o, d) = if from_east { ([0.95, 0.5, 0.5], [-1.0, 0.0, 0.0]) } else { ([0.05, 0.5, 0.5], [1.0, 0.0, 0.0]) };
    cpu_ray_mesh_in_cell_kind(&frame, empty, empty, cell, o, d, 2.0, kind).map(|h| o[0] + d[0] * h.t)
}

/// A material with `casts_shadow: false` is passed by shadow rays only, one with
/// `visible_to_secondary: false` by secondary rays only; the other material of the same mesh
/// still stops every ray.
#[test]
fn material_masks_filter_per_triangle() {
    let (world, cell) = room();
    for (shadow, secondary) in [(false, true), (true, false), (false, false)] {
        let leaves = MeshMaterial {
            name: "leaves".into(),
            casts_shadow: shadow,
            visible_to_secondary: secondary,
            ..MeshMaterial::default()
        };
        let mut reg = AssetRegistry::empty();
        reg.add_mesh(two_material_mesh("tree", leaves), false).unwrap();
        for kind in KINDS {
            // From the east the leaf slab (x 0.6..0.7) comes first, then the trunk (x 0.3..0.4).
            let x = first_hit_x(&reg, &world, cell, true, kind).expect("the trunk always stops the ray");
            let passes_leaves = match kind {
                RayKind::Primary => false,
                RayKind::Shadow => !shadow,
                RayKind::Secondary => !secondary,
            };
            let want = if passes_leaves { 0.4 } else { 0.7 };
            // (mesh x -0.2..-0.1 and 0.1..0.2 around the pose at 0.5)
            assert!((x - want).abs() < 1.0e-3, "{kind:?} shadow={shadow} secondary={secondary}: hit at x={x}");
            // From the west the trunk comes first for every ray.
            let x = first_hit_x(&reg, &world, cell, false, kind).unwrap();
            assert!((x - 0.3).abs() < 1.0e-3, "{kind:?}: trunk hit at x={x}");
        }
    }
}

#[test]
fn tri_filter_table() {
    for material in [
        0,
        TRI_FLAG_NO_SHADOW,
        TRI_FLAG_NO_SECONDARY,
        TRI_FLAG_NO_SHADOW | TRI_FLAG_NO_SECONDARY,
    ] {
        assert!(tri_passes_filter(material, RayKind::Primary));
        assert_eq!(tri_passes_filter(material, RayKind::Shadow), material & TRI_FLAG_NO_SHADOW == 0);
        assert_eq!(tri_passes_filter(material, RayKind::Secondary), material & TRI_FLAG_NO_SECONDARY == 0);
    }
}

/// The `assets.toml` keys `casts_shadow` and `secondary` reach the material and its triangles,
/// and are not written back when unset.
#[test]
fn manifest_keys_set_material_masks() {
    let keys: MeshMaterialKeys =
        toml::from_str("name = \"leaves\"\ncasts_shadow = false\nsecondary = false\n").unwrap();
    assert_eq!(keys.casts_shadow, Some(false));
    assert_eq!(keys.secondary, Some(false));
    assert!(keys.unknown.is_empty(), "the keys are known: {:?}", keys.unknown);
    let plain = toml::to_string(&MeshMaterialKeys { name: "x".into(), ..Default::default() }).unwrap();
    assert!(!plain.contains("casts_shadow") && !plain.contains("secondary"), "unset keys stay out: {plain}");

    let mut mesh = two_material_mesh("tree", MeshMaterial { name: "leaves".into(), ..MeshMaterial::default() });
    assert!(apply_material_keys(&mut mesh, &[keys]).is_empty());
    assert!(mesh.materials[0].casts_shadow && mesh.materials[0].visible_to_secondary);
    assert!(!mesh.materials[1].casts_shadow && !mesh.materials[1].visible_to_secondary);

    let (world, cell) = room();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement { mesh_id: "tree", pose: Pose::new(cell, 0.5, 0.5, 0.0), ..Default::default() }],
    );
    let both = TRI_FLAG_NO_SHADOW | TRI_FLAG_NO_SECONDARY;
    let masked = (0..frame.tri_count() as u32).filter(|&i| frame.tri(i).unwrap().material & both == both).count();
    let plain = (0..frame.tri_count() as u32).filter(|&i| frame.tri(i).unwrap().material & both == 0).count();
    assert_eq!(masked, 12, "the leaf box's 12 triangles carry both bits");
    assert_eq!(plain, 12, "the trunk's 12 triangles carry neither");
}
