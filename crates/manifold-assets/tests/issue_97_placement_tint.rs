//! Issue 97: a mesh placement carries a tint and an opacity (`MeshPlacement::tint` / `opacity`),
//! stamped on every instance of the placement as `GpuMeshInst::extra[0]`.

use manifold_assets::bvh::{GpuMeshInst, RayKind, RayMask, cpu_ray_mesh_in_cell_kind};
use manifold_assets::inst_tint::{inst_opacity, inst_tint, pack_inst_tint};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{CellId, LevelMeta, Pose, World};

fn box_mesh(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 1.0], [0.8, 0.8, 0.8, 1.0], 0.7, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 1.0)
}

fn setup() -> (World, CellId, AssetRegistry) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(2, 1, 0.0, CEIL, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_mesh("crate"), false).unwrap();
    reg.add_mesh(box_mesh("blob"), false).unwrap();
    (world, patch.at(0, 0), reg)
}

fn placed(cell: CellId) -> MeshPlacement<'static> {
    // On the portal edge, so the placement has a copy in the next cell too.
    MeshPlacement { mesh_id: "crate", pose: Pose::new(cell, 0.92, 0.5, 0.0), ..Default::default() }
}

fn ray_albedo(reg: &AssetRegistry, world: &World, cell: CellId, p: MeshPlacement<'_>) -> Option<[f32; 3]> {
    let frame = reg.build_gpu_frame(world, &[p]);
    let empty: &[&[u8]] = &[];
    cpu_ray_mesh_in_cell_kind(&frame, empty, empty, cell, [0.05, 0.5, 0.5], [1.0, 0.0, 0.0], 2.0, RayKind::Primary)
        .map(|h| h.albedo)
}

#[test]
fn layout_is_112_bytes_and_neutral_by_default() {
    assert_eq!(std::mem::size_of::<GpuMeshInst>(), 112);
    let (world, cell, reg) = setup();
    let plain = reg.build_gpu_frame(&world, &[placed(cell)]);
    assert!(plain.instances.len() >= 2, "a copy across the portal edge");
    assert!(plain.instances.iter().all(|i| i.extra == [0; 4]), "a default placement leaves `extra` zero");
    // A white tint at full opacity is the same frame, bit for bit.
    let white = reg.build_gpu_frame(&world, &[MeshPlacement { tint: [1.0; 3], opacity: 1.0, ..placed(cell) }]);
    assert_eq!(white.instances, plain.instances);
}

#[test]
fn tint_reaches_every_copy_and_only_the_tint_word_changes() {
    let (world, cell, reg) = setup();
    let plain = reg.build_gpu_frame(&world, &[placed(cell)]);
    let tinted =
        reg.build_gpu_frame(&world, &[MeshPlacement { tint: [1.0, 0.25, 0.25], opacity: 0.75, ..placed(cell) }]);
    assert_eq!(tinted.instances.len(), plain.instances.len());
    for (t, p) in tinted.instances.iter().zip(&plain.instances) {
        assert_eq!(t.extra[0], pack_inst_tint([1.0, 0.25, 0.25], 0.75));
        assert_eq!(t.extra[1..], [0; 3]);
        assert_eq!(GpuMeshInst { extra: [0; 4], ..*t }, *p, "everything but the tint word is unchanged");
        let tint = inst_tint(t);
        assert!(tint[0] == 1.0 && (tint[1] - 0.25).abs() < 0.005 && (tint[2] - 0.25).abs() < 0.005, "{tint:?}");
        assert!((inst_opacity(t) - 0.75).abs() < 0.003);
    }
}

/// A tint that changes every frame (a hit flash) still reuses the cached unfolded instances,
/// and an untinted frame after a tinted one is clean again.
#[test]
fn animated_tint_keeps_the_instance_cache() {
    let (world, cell, reg) = setup();
    let plain = reg.build_gpu_frame(&world, &[placed(cell)]);
    for k in 1..=4 {
        let tint = [1.0, 1.0 - 0.2 * k as f32, 1.0];
        let f = reg.build_gpu_frame(&world, &[MeshPlacement { tint, ..placed(cell) }]);
        let stats = reg.frame_build_stats();
        assert_eq!((stats.instances_reused, stats.instances_rebuilt), (1, 0), "frame {k}: {stats:?}");
        assert!(f.instances.iter().all(|i| i.extra[0] == pack_inst_tint(tint, 1.0)));
    }
    let again = reg.build_gpu_frame(&world, &[placed(cell)]);
    assert_eq!(again.instances, plain.instances, "the cache never holds a tint");
}

#[test]
fn cpu_hits_carry_the_tinted_colour() {
    let (world, cell, reg) = setup();
    let base = ray_albedo(&reg, &world, cell, placed(cell)).unwrap();
    let red = ray_albedo(&reg, &world, cell, MeshPlacement { tint: [1.0, 0.5, 0.0], ..placed(cell) }).unwrap();
    assert!((red[0] - base[0]).abs() < 1.0e-6);
    assert!((red[1] - base[1] * 64.0 / 127.0).abs() < 1.0e-6, "{red:?} vs {base:?}");
    assert_eq!(red[2], 0.0);
    // Above 1 brightens, clamped to white.
    let bright = ray_albedo(&reg, &world, cell, MeshPlacement { tint: [2.0; 3], ..placed(cell) }).unwrap();
    assert_eq!(bright, [1.0; 3]);
    // Bad values are neutral.
    let bad = MeshPlacement { tint: [f32::NAN, -3.0, f32::INFINITY], opacity: f32::NAN, ..placed(cell) };
    assert_eq!(ray_albedo(&reg, &world, cell, bad).unwrap(), base);
}

#[test]
fn opacity_rules_for_non_dithered_rays() {
    let (world, cell, reg) = setup();
    // Solid from 0.5 up, absent below, for the CPU tracer (and the GPU's lighting rays).
    assert!(ray_albedo(&reg, &world, cell, MeshPlacement { opacity: 0.5, ..placed(cell) }).is_some());
    assert!(ray_albedo(&reg, &world, cell, MeshPlacement { opacity: 0.45, ..placed(cell) }).is_none());
    // The instances are still placed below 0.5 (the camera dithers them); at 0 nothing is.
    let faint = reg.build_gpu_frame(&world, &[MeshPlacement { opacity: 0.2, ..placed(cell) }]);
    assert!(faint.instances.len() >= 2);
    let none = reg.build_gpu_frame(&world, &[MeshPlacement { opacity: 0.0, ..placed(cell) }]);
    assert!(none.instances.is_empty(), "opacity 0 places nothing");
}

/// A shadow proxy takes its placement's opacity (so a faint ghost casts no proxy shadow either)
/// but not its tint.
#[test]
fn shadow_proxy_inherits_opacity_not_tint() {
    let (world, cell, mut reg) = setup();
    reg.set_shadow_proxy("crate", Some("blob")).unwrap();
    let blob = reg.mesh_index("blob").unwrap() as u32;
    let frame = reg.build_gpu_frame(&world, &[MeshPlacement { tint: [0.2, 1.0, 0.2], opacity: 0.3, ..placed(cell) }]);
    let (proxies, originals): (Vec<&GpuMeshInst>, Vec<&GpuMeshInst>) =
        frame.instances.iter().partition(|i| i.meta[0] == blob);
    assert!(!proxies.is_empty() && proxies.len() == originals.len());
    for p in &proxies {
        assert_eq!(p.extra[0], pack_inst_tint([1.0; 3], 0.3));
        assert_eq!(p.meta[2] & RayMask::SHADOW_ONLY.inst_flags(), RayMask::SHADOW_ONLY.inst_flags());
    }
    for o in &originals {
        assert_eq!(o.extra[0], pack_inst_tint([0.2, 1.0, 0.2], 0.3));
    }
}
