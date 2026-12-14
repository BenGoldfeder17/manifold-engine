//! R38: CPU tests for ray masks, shadow proxies, and CPU ray filter parity.

use manifold_assets::bvh::{
    INST_FLAG_NO_SECONDARY, INST_FLAG_NO_SHADOW, INST_FLAG_SHADOW_ONLY, INST_FLAG_VIEWMODEL, INST_RAY_MASK_BITS,
    RayKind, RayMask, cpu_ray_mesh_in_cell_kind, cpu_ray_mesh_in_cell_layers, inst_passes_filter,
};
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{LevelMeta, Pose, World};
use std::time::Instant;

fn box_mesh(id: &str, half: f32, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half, -half, 0.0], [half, half, height], [0.6, 0.4, 0.3, 1.0], 0.7, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], height)
}

fn two_cell_world() -> (World, manifold_core::builder::Patch) {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(2, 1, 0.0, CEIL, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());
    (world, patch)
}

#[test]
fn mask_flags_on_every_copy() {
    let (world, patch) = two_cell_world();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_mesh("crate", 0.25, 0.5), false).unwrap();

    // Placed across the shared portal edge between cell (0,0) and cell (1,0) so it is copied.
    let base_placement = MeshPlacement {
        mesh_id: "crate",
        pose: Pose::new(patch.at(0, 0), 0.92, 0.5, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        ..Default::default()
    };

    let all_frame = reg.build_gpu_frame(&world, std::slice::from_ref(&base_placement));
    assert!(all_frame.instances.len() >= 2, "expected portal copy across edge, got {}", all_frame.instances.len());
    for inst in &all_frame.instances {
        assert_eq!(inst.meta[2] & INST_RAY_MASK_BITS, 0, "ALL must leave mask bits clear");
    }

    for mask in [RayMask::ALL, RayMask::NO_SHADOW, RayMask::NO_SECONDARY, RayMask::SHADOW_ONLY] {
        let p = MeshPlacement { ray_mask: mask, ..base_placement.clone() };
        let frame = reg.build_gpu_frame(&world, &[p]);
        assert_eq!(frame.instances.len(), all_frame.instances.len(), "mask {mask:?} must produce same instance count");
        for (inst, base) in frame.instances.iter().zip(&all_frame.instances) {
            assert_eq!(
                inst.meta[2] & INST_RAY_MASK_BITS,
                mask.inst_flags(),
                "mask {mask:?} must set exact mask bits on every copy"
            );
            assert_eq!(
                inst.meta[2] & !INST_RAY_MASK_BITS,
                base.meta[2] & !INST_RAY_MASK_BITS,
                "mask {mask:?} must leave non-mask bits identical to ALL"
            );
        }
    }

    // `casts_shadow: false` with `RayMask::ALL` still sets `INST_FLAG_NO_SHADOW`.
    let no_shadow_flag = MeshPlacement { casts_shadow: false, ray_mask: RayMask::ALL, ..base_placement.clone() };
    let ns_frame = reg.build_gpu_frame(&world, &[no_shadow_flag]);
    assert_eq!(ns_frame.instances.len(), all_frame.instances.len());
    for inst in &ns_frame.instances {
        assert_eq!(inst.meta[2] & INST_RAY_MASK_BITS, INST_FLAG_NO_SHADOW);
    }

    // Empty mask places nothing.
    let empty_mask =
        MeshPlacement { ray_mask: RayMask { primary: false, shadow: false, secondary: false }, ..base_placement };
    let empty_frame = reg.build_gpu_frame(&world, &[empty_mask]);
    assert!(empty_frame.instances.is_empty(), "empty ray mask must place nothing");
}

#[test]
fn proxy_replaces_the_shadow() {
    let (world, patch) = two_cell_world();
    let mut reg = AssetRegistry::empty();
    let tree_id = reg.add_mesh(box_mesh("tree", 0.25, 2.0), false).unwrap();
    let blob_id = reg.add_mesh(box_mesh("blob", 0.25, 2.0), false).unwrap();
    let crate_id = reg.add_mesh(box_mesh("crate", 0.2, 0.6), false).unwrap();

    // Error cases: unknown mesh, unknown proxy, self-proxy.
    assert!(reg.set_shadow_proxy("missing", Some("blob")).is_err());
    assert!(reg.set_shadow_proxy("tree", Some("missing")).is_err());
    assert!(reg.set_shadow_proxy("tree", Some("tree")).is_err());
    assert!(reg.set_shadow_proxy("missing", None).is_err());

    let placements = vec![
        MeshPlacement {
            mesh_id: "tree",
            pose: Pose::new(patch.at(0, 0), 0.90, 0.5, 0.3),
            z_offset: 0.1,
            scale: 1.1,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "crate",
            pose: Pose::new(patch.at(1, 0), 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            ..Default::default()
        },
    ];
    let plain = reg.build_gpu_frame(&world, &placements);

    reg.set_shadow_proxy("tree", Some("blob")).unwrap();
    assert_eq!(reg.shadow_proxy("tree"), Some("blob"));
    assert_eq!(reg.shadow_proxy("blob"), None);

    let proxied = reg.build_gpu_frame(&world, &placements);
    let tree_insts: Vec<_> =
        proxied.instances.iter().enumerate().filter(|(_, i)| i.meta[0] == tree_id as u32).collect();
    let crate_insts: Vec<_> =
        proxied.instances.iter().enumerate().filter(|(_, i)| i.meta[0] == crate_id as u32).collect();
    let blob_insts: Vec<_> =
        proxied.instances.iter().enumerate().filter(|(_, i)| i.meta[0] == blob_id as u32).collect();

    assert!(tree_insts.len() >= 2, "tree should still have portal copies");
    assert_eq!(blob_insts.len(), tree_insts.len(), "blob proxy should match tree instance count");
    assert_eq!(crate_insts.len(), 1);

    let last_real_idx = tree_insts.iter().chain(&crate_insts).map(|(idx, _)| *idx).max().unwrap();
    let first_proxy_idx = blob_insts.iter().map(|(idx, _)| *idx).min().unwrap();
    assert!(first_proxy_idx > last_real_idx, "proxies must be appended after every real placement");

    for ((_, t), (_, b)) in tree_insts.iter().zip(&blob_insts) {
        assert_eq!(t.meta[2] & INST_RAY_MASK_BITS, INST_FLAG_NO_SHADOW);
        assert_eq!(b.meta[2] & INST_RAY_MASK_BITS, INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_SECONDARY);
        assert_eq!(t.cell, b.cell);
        assert_eq!(t.c2l_row0, b.c2l_row0);
        assert_eq!(t.c2l_row1, b.c2l_row1);
        assert_eq!(t.c2l_row2, b.c2l_row2);
    }

    // A tree placed with `casts_shadow: false` gets no proxy.
    let no_shadow_tree = vec![MeshPlacement { casts_shadow: false, ..placements[0].clone() }];
    let ns_frame = reg.build_gpu_frame(&world, &no_shadow_tree);
    assert!(
        ns_frame.instances.iter().all(|i| i.meta[0] == tree_id as u32),
        "casts_shadow=false tree must get no proxy"
    );

    // Removing the proxy restores the plain frame byte for byte (instances).
    reg.set_shadow_proxy("tree", None).unwrap();
    assert_eq!(reg.shadow_proxy("tree"), None);
    let restored = reg.build_gpu_frame(&world, &placements);
    assert_eq!(restored.instances, plain.instances, "removing shadow proxy must restore exact plain instances");
}

#[test]
fn cpu_filter_matches_the_rule() {
    for bits in 0u32..16 {
        let vm = (bits & 1) != 0;
        let ns = (bits & 2) != 0;
        let so = (bits & 4) != 0;
        let nsec = (bits & 8) != 0;
        let mut flags = 0u32;
        if vm {
            flags |= INST_FLAG_VIEWMODEL;
        }
        if ns {
            flags |= INST_FLAG_NO_SHADOW;
        }
        if so {
            flags |= INST_FLAG_SHADOW_ONLY;
        }
        if nsec {
            flags |= INST_FLAG_NO_SECONDARY;
        }

        assert_eq!(inst_passes_filter(flags, RayKind::Primary), !so, "Primary mismatch for bits={bits:04b}");
        assert_eq!(inst_passes_filter(flags, RayKind::Shadow), !vm && !ns, "Shadow mismatch for bits={bits:04b}");
        assert_eq!(
            inst_passes_filter(flags, RayKind::Secondary),
            !vm && !nsec && !so,
            "Secondary mismatch for bits={bits:04b}"
        );
    }

    assert_eq!(RayKind::Primary.job_kind(), 0);
    assert_eq!(RayKind::Shadow.job_kind(), 1);
    assert_eq!(RayKind::Secondary.job_kind(), 2);

    // `cpu_ray_mesh_in_cell_layers` skips a SHADOW_ONLY box; `cpu_ray_mesh_in_cell_kind(.., Shadow)` hits it.
    let (world, patch) = two_cell_world();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_mesh("proxy_box", 0.25, 1.0), false).unwrap();
    let frame = reg.build_gpu_frame(
        &world,
        &[MeshPlacement {
            mesh_id: "proxy_box",
            pose: Pose::new(patch.at(0, 0), 0.5, 0.5, 0.0),
            ray_mask: RayMask::SHADOW_ONLY,
            ..Default::default()
        }],
    );
    let empty: &[&[u8]] = &[];
    let cell = patch.at(0, 0);
    let ray_o = [0.05, 0.5, 0.5];
    let ray_d = [1.0, 0.0, 0.0];

    assert!(cpu_ray_mesh_in_cell_layers(&frame, empty, empty, cell, ray_o, ray_d, 2.0).is_none());
    assert!(cpu_ray_mesh_in_cell_kind(&frame, empty, empty, cell, ray_o, ray_d, 2.0, RayKind::Primary).is_none());
    assert!(cpu_ray_mesh_in_cell_kind(&frame, empty, empty, cell, ray_o, ray_d, 2.0, RayKind::Secondary).is_none());
    assert!(cpu_ray_mesh_in_cell_kind(&frame, empty, empty, cell, ray_o, ray_d, 2.0, RayKind::Shadow).is_some());
}

#[test]
fn two_thousand_placements_proxy_counted_work() {
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(10, 10, 0.0, CEIL, mat::CONCRETE, mat::CONCRETE, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta::default());

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(box_mesh("tree", 0.12, 1.8), false).unwrap();
    reg.add_mesh(box_mesh("blob", 0.12, 1.8), false).unwrap();
    reg.add_mesh(box_mesh("rock", 0.12, 0.5), false).unwrap();

    let mut placements = Vec::with_capacity(2000);
    for i in 0..2000usize {
        let cell = patch.at((i % 10) as u32, ((i / 10) % 10) as u32);
        let mesh_id = if i.is_multiple_of(4) { "tree" } else { "rock" };
        placements.push(MeshPlacement { mesh_id, pose: Pose::new(cell, 0.5, 0.5, 0.0), ..Default::default() });
    }

    let _warm = reg.build_gpu_frame(&world, &placements);
    let t0 = Instant::now();
    let f_plain = reg.build_gpu_frame(&world, &placements);
    let dt_plain = t0.elapsed();
    let stats_plain = reg.frame_build_stats();
    assert_eq!(stats_plain.placements, 2000);
    assert_eq!(f_plain.instances.len(), 2000);

    reg.set_shadow_proxy("tree", Some("blob")).unwrap();
    let _warm_p = reg.build_gpu_frame(&world, &placements);
    let t1 = Instant::now();
    let f_proxy = reg.build_gpu_frame(&world, &placements);
    let dt_proxy = t1.elapsed();
    let stats_proxy = reg.frame_build_stats();
    assert_eq!(stats_proxy.placements, 2500);
    assert_eq!(f_proxy.instances.len(), 2500);
    println!(
        "R38 2000 placements build_gpu_frame_with_clips: plain={:.3} ms (placements={}), proxied={:.3} ms (placements={})",
        dt_plain.as_secs_f64() * 1000.0,
        stats_plain.placements,
        dt_proxy.as_secs_f64() * 1000.0,
        stats_proxy.placements,
    );
}
