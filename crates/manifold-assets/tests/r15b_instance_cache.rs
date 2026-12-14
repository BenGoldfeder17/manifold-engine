//! R15b: static-placement instance cache and mesh-pool triangle budget eviction tests.

use std::time::Instant;

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, CACHE_KEEP_BUILDS, ChannelValues, CoordSpace,
    DEFAULT_MESH_POOL_BUDGET_TRIS, INST_FLAG_NO_SHADOW, MeshAsset, MeshImportOptions, MeshNode, PartBuilder,
    cpu_ray_mesh_in_cell, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::rng::Rng;
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Plane, Pose, World};

fn open_grid(w: u32, h: u32) -> (World, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(w, h, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let cells = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| room.at(x, y)).collect();
    (b.finish(LevelMeta::default()), cells)
}

fn static_box(id: &str, half: f32, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-half, -half, 0.0], [half, half, 1.0], [0.4, 0.65, 0.85, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, height)
}

fn flat_grid_mesh(id: &str, nx: usize, ny: usize, z_height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    let dx = 0.6 / nx as f32;
    let dy = 0.6 / ny as f32;
    for iy in 0..ny {
        let y0 = -0.3 + iy as f32 * dy;
        let y1 = y0 + dy;
        for ix in 0..nx {
            let x0 = -0.3 + ix as f32 * dx;
            let x1 = x0 + dx;
            let p00 = [x0, y0, z_height];
            let p10 = [x1, y0, z_height];
            let p11 = [x1, y1, z_height];
            let p01 = [x0, y1, z_height];
            pb.add_tri([p00, p10, p11], [0.0, 0.0, 1.0], [0.7, 0.5, 0.3, 1.0], 0.5, 0.0);
            pb.add_tri([p00, p11, p01], [0.0, 0.0, 1.0], [0.7, 0.5, 0.3, 1.0], 0.5, 0.0);
        }
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::scale(1.0).keep_origin(),
    )
}

fn animated_box(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 0.5], [0.9, 0.5, 0.2, 1.0], 0.5, 0.0);
    let rot = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], rot, [1.0; 3]),
        MeshNode::from_trs("lift", Some(0), [0.0; 3], rot, [1.0; 3]),
    ];
    let clip = AnimationClip::named(
        "bob",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 1.0],
            ChannelValues::Translation(vec![[0.0, 0.0, 0.1], [0.0, 0.0, 0.4]]),
        )],
    );
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![clip],
        vec![],
        0.6,
    )
}

fn five_mesh_registry() -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    for k in 0..5 {
        let id = format!("prop_{k}");
        reg.add_mesh(static_box(&id, 0.14 + 0.03 * k as f32, 0.4 + 0.1 * k as f32), false).unwrap();
    }
    reg
}

fn make_20k_placements<'a>(cells: &[CellId], ids: &'a [String]) -> Vec<MeshPlacement<'a>> {
    let mut rng = Rng::new(0x15B0_2000_CACE);
    let mut out = Vec::with_capacity(20_000);
    for (ci, &cell) in cells.iter().take(10_000).enumerate() {
        for slot in 0..2 {
            let x = 0.2 + 0.6 * rng.f32();
            let y = 0.2 + 0.6 * rng.f32();
            let yaw = rng.f32() * std::f32::consts::TAU;
            let scale = 0.6 + 0.8 * rng.f32();
            out.push(MeshPlacement {
                mesh_id: &ids[(ci * 2 + slot) % ids.len()],
                pose: Pose::new(cell, x, y, yaw),
                scale,
                ..Default::default()
            });
        }
    }
    out
}

#[test]
fn unchanged_placements_reuse_their_instances() {
    let (world, cells) = open_grid(100, 100);
    let ids: Vec<String> = (0..5).map(|k| format!("prop_{k}")).collect();
    let placements = make_20k_placements(&cells, &ids);
    assert_eq!(placements.len(), 20_000);

    let reg = five_mesh_registry();
    assert_eq!(reg.mesh_pool_budget(), DEFAULT_MESH_POOL_BUDGET_TRIS);
    let f1 = reg.build_gpu_frame(&world, &placements);
    let s1 = reg.frame_build_stats();
    assert_eq!(s1.instances_rebuilt, 20_000);
    assert_eq!(s1.instances_reused, 0);

    let f2 = reg.build_gpu_frame(&world, &placements);
    let s2 = reg.frame_build_stats();
    assert_eq!(s2.instances_reused, 20_000);
    assert_eq!(s2.instances_rebuilt, 0);

    let fresh_reg = five_mesh_registry();
    let fresh = fresh_reg.build_gpu_frame(&world, &placements);

    assert_eq!(bytemuck::cast_slice::<_, u8>(&f2.instances), bytemuck::cast_slice::<_, u8>(&f1.instances));
    assert_eq!(bytemuck::cast_slice::<_, u8>(&f2.instances), bytemuck::cast_slice::<_, u8>(&fresh.instances));
}

#[test]
fn moved_placements_are_rebuilt() {
    let (world, cells) = open_grid(100, 100);
    let ids: Vec<String> = (0..5).map(|k| format!("prop_{k}")).collect();
    let mut placements = make_20k_placements(&cells, &ids);

    let reg = five_mesh_registry();
    let _ = reg.build_gpu_frame(&world, &placements);

    for p in placements.iter_mut().take(10) {
        p.pose.x += 0.01;
    }
    placements[10].pose.yaw += 0.1;

    let f2 = reg.build_gpu_frame(&world, &placements);
    let s2 = reg.frame_build_stats();
    assert_eq!(s2.instances_rebuilt, 11);
    assert_eq!(s2.instances_reused, 19_989);

    let fresh = five_mesh_registry().build_gpu_frame(&world, &placements);
    assert_eq!(bytemuck::cast_slice::<_, u8>(&f2.instances), bytemuck::cast_slice::<_, u8>(&fresh.instances));
}

#[test]
fn world_edits_are_seen_without_being_announced() {
    let mut b = WorldBuilder::new();
    let left = b.euclidean_room(12, 1, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let right = b.euclidean_room(2, 1, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, true, 0);
    // Doorway between left.at(11, 0) east (0) and right.at(0, 0) west (2).
    b.link(left.at(11, 0), 0, right.at(0, 0), 2, EdgeKind::Door);
    let mut world = b.finish(LevelMeta::default());

    let make_reg = || {
        let mut r = AssetRegistry::empty();
        r.add_mesh(static_box("crate", 0.25, 0.6), false).unwrap();
        r
    };
    let near_cell = left.at(11, 0);
    let far_cell = left.at(0, 0);
    let next_cell = right.at(0, 0);
    let placements = [
        MeshPlacement { mesh_id: "crate", pose: Pose::new(near_cell, 0.9, 0.5, 0.0), ..Default::default() },
        MeshPlacement { mesh_id: "crate", pose: Pose::new(far_cell, 0.5, 0.5, 0.0), ..Default::default() },
    ];

    let reg = make_reg();
    let f1 = reg.build_gpu_frame(&world, &placements);
    assert!(f1.instances.iter().any(|i| i.cell == next_cell), "mesh 0.1 from doorway must copy into next room");
    drop(f1);

    // Wall off both sides of the doorway directly through world.cell_mut (no refresh call).
    world.cell_mut(near_cell).edges[0].kind = EdgeKind::Wall;
    world.cell_mut(next_cell).edges[2].kind = EdgeKind::Wall;

    let f2 = reg.build_gpu_frame(&world, &placements);
    let s2 = reg.frame_build_stats();
    assert_eq!(s2.instances_rebuilt, 1, "only near placement must rebuild");
    assert_eq!(s2.instances_reused, 1, "far placement 10+ cells away must be reused");
    assert!(!f2.instances.iter().any(|i| i.cell == next_cell), "copy behind walled doorway must disappear");
    let fresh2 = make_reg().build_gpu_frame(&world, &placements);
    assert_eq!(bytemuck::cast_slice::<_, u8>(&f2.instances), bytemuck::cast_slice::<_, u8>(&fresh2.instances));
    drop(f2);

    // Change pivot cell's floor plane to a sloped plane: near placement must rebuild and z must follow.
    world.cell_mut(near_cell).floor = Plane::sloped(0.35, 0.2, 0.0);
    let f3 = reg.build_gpu_frame(&world, &placements);
    let s3 = reg.frame_build_stats();
    assert_eq!(s3.instances_rebuilt, 1);
    assert_eq!(s3.instances_reused, 1);
    let fresh3 = make_reg().build_gpu_frame(&world, &placements);
    assert_eq!(bytemuck::cast_slice::<_, u8>(&f3.instances), bytemuck::cast_slice::<_, u8>(&fresh3.instances));
    drop(f3);

    // Change a far cell's decal (not read by unfold or floor height): nothing rebuilds.
    world.cell_mut(left.at(5, 0)).decal = 3;
    let f4 = reg.build_gpu_frame(&world, &placements);
    let s4 = reg.frame_build_stats();
    assert_eq!(s4.instances_rebuilt, 0);
    assert_eq!(s4.instances_reused, 2);
    assert_eq!(bytemuck::cast_slice::<_, u8>(&f4.instances), bytemuck::cast_slice::<_, u8>(&fresh3.instances));
}

#[test]
fn portals_mirrors_and_dz() {
    let mut b = WorldBuilder::new();
    let r0 = b.euclidean_room(8, 2, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let r1 = b.euclidean_room(2, 2, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, true, 0);
    let r2 = b.euclidean_room(2, 2, 0.0, CEIL, mat::BRICK, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let r3 = b.euclidean_room(2, 2, 0.0, CEIL, mat::WHITE_TILE, mat::BRICK, mat::CEIL_TILE, true, 0);
    // Rotated doorway (E -> S), mirrored portal (N -> N flip), and portal with dz = 0.5 at far east end.
    b.link_ex(r0.at(0, 0), 3, r1.at(0, 0), 0, EdgeKind::Door, false, 0.0);
    b.link_ex(r0.at(0, 1), 1, r2.at(0, 1), 1, EdgeKind::Door, true, 0.0);
    b.link_ex(r0.at(7, 0), 0, r3.at(0, 0), 2, EdgeKind::Door, false, 0.5);
    let mut world = b.finish(LevelMeta::default());

    let make_reg = || {
        let mut r = AssetRegistry::empty();
        r.add_mesh(static_box("p_box", 0.2, 0.5), false).unwrap();
        r
    };
    let placements = [
        MeshPlacement { mesh_id: "p_box", pose: Pose::new(r0.at(0, 0), 0.5, 0.12, 0.3), ..Default::default() },
        MeshPlacement { mesh_id: "p_box", pose: Pose::new(r0.at(0, 1), 0.5, 0.88, 0.7), ..Default::default() },
        MeshPlacement { mesh_id: "p_box", pose: Pose::new(r0.at(7, 0), 0.88, 0.5, 1.1), ..Default::default() },
    ];

    let reg = make_reg();
    let _ = reg.build_gpu_frame(&world, &placements);
    let cached = reg.build_gpu_frame(&world, &placements);
    let fresh = make_reg().build_gpu_frame(&world, &placements);
    assert_eq!(reg.frame_build_stats().instances_reused, 3);
    assert_eq!(bytemuck::cast_slice::<_, u8>(&cached.instances), bytemuck::cast_slice::<_, u8>(&fresh.instances));
    drop(cached);

    // Edit dz on the east portal only: only placement 2 (at r0.at(7, 0)) visited those cells.
    world.cell_mut(r0.at(7, 0)).edges[0].dz = 0.9;
    world.cell_mut(r3.at(0, 0)).edges[2].dz = -0.9;
    let after = reg.build_gpu_frame(&world, &placements);
    let st = reg.frame_build_stats();
    assert_eq!(st.instances_rebuilt, 1, "only placement visiting the edited dz portal rebuilds");
    assert_eq!(st.instances_reused, 2);
    let fresh_after = make_reg().build_gpu_frame(&world, &placements);
    assert_eq!(bytemuck::cast_slice::<_, u8>(&after.instances), bytemuck::cast_slice::<_, u8>(&fresh_after.instances));
}

#[test]
fn flags_apply_to_cached_instances() {
    let (world, cells) = open_grid(3, 3);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("f_box", 0.25, 0.5), false).unwrap();

    let mut p = [MeshPlacement {
        mesh_id: "f_box",
        pose: Pose::new(cells[4], 0.92, 0.5, 0.2),
        casts_shadow: false,
        ..Default::default()
    }];
    let f1 = reg.build_gpu_frame(&world, &p);
    assert!(f1.instances.len() >= 2, "must have portal copies");
    assert!(f1.instances.iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW != 0));
    drop(f1);

    let f2 = reg.build_gpu_frame(&world, &p);
    assert_eq!(reg.frame_build_stats().instances_reused, 1);
    assert_eq!(reg.frame_build_stats().instances_rebuilt, 0);
    assert!(f2.instances.iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW != 0));
    drop(f2);

    p[0].casts_shadow = true;
    let f3 = reg.build_gpu_frame(&world, &p);
    assert_eq!(reg.frame_build_stats().instances_reused, 1);
    assert_eq!(reg.frame_build_stats().instances_rebuilt, 0);
    assert!(f3.instances.iter().all(|i| i.meta[2] & INST_FLAG_NO_SHADOW == 0));
}

#[test]
fn view_models_and_posed_meshes_bypass_the_cache() {
    let (world, cells) = open_grid(3, 3);
    let make_reg = || {
        let mut r = AssetRegistry::empty();
        r.add_mesh(static_box("vm_box", 0.2, 0.4), false).unwrap();
        r.add_mesh(animated_box("anim_box"), false).unwrap();
        r
    };
    let placements = [
        MeshPlacement {
            mesh_id: "vm_box",
            pose: Pose::new(cells[0], 0.5, 0.5, 0.0),
            view_model: true,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "anim_box",
            pose: Pose::new(cells[4], 0.5, 0.5, 0.3),
            anim_time: 0.4,
            ..Default::default()
        },
    ];
    let reg = make_reg();
    for _ in 0..2 {
        let f = reg.build_gpu_frame(&world, &placements);
        let st = reg.frame_build_stats();
        assert_eq!(st.instances_reused, 0);
        assert_eq!(st.instances_rebuilt, 0);
        let fresh = make_reg().build_gpu_frame(&world, &placements);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&f.instances), bytemuck::cast_slice::<_, u8>(&fresh.instances));
    }
}

#[test]
fn entries_expire_after_eight_builds() {
    let (world, cells) = open_grid(2, 2);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("exp_box", 0.2, 0.5), false).unwrap();
    let p = [MeshPlacement { mesh_id: "exp_box", pose: Pose::new(cells[0], 0.5, 0.5, 0.0), ..Default::default() }];

    // Build 1: insert P.
    let _ = reg.build_gpu_frame(&world, &p);
    assert_eq!(reg.frame_build_stats().instances_rebuilt, 1);

    // Builds 2..=9 without P: evicted at the end of build 9 (9 - 1 == CACHE_KEEP_BUILDS == 8).
    for _ in 2..=9 {
        let _ = reg.build_gpu_frame(&world, &[]);
    }

    // Build 10 with P: must be rebuilt.
    let _ = reg.build_gpu_frame(&world, &p);
    assert_eq!(reg.frame_build_stats().instances_rebuilt, 1);
    assert_eq!(reg.frame_build_stats().instances_reused, 0);

    // Build 11 with P: reused.
    let _ = reg.build_gpu_frame(&world, &p);
    assert_eq!(reg.frame_build_stats().instances_reused, 1);
    assert_eq!(reg.frame_build_stats().instances_rebuilt, 0);
}

#[test]
fn two_worlds_one_registry() {
    let (world_a, cells_a) = open_grid(3, 1);
    let mut world_b = world_a.clone();
    world_b.cell_mut(cells_a[0]).edges[0].kind = EdgeKind::Wall;
    world_b.cell_mut(cells_a[1]).edges[2].kind = EdgeKind::Wall;

    let make_reg = || {
        let mut r = AssetRegistry::empty();
        r.add_mesh(static_box("tw_box", 0.25, 0.5), false).unwrap();
        r
    };
    let placements =
        [MeshPlacement { mesh_id: "tw_box", pose: Pose::new(cells_a[0], 0.9, 0.5, 0.0), ..Default::default() }];
    let fresh_a = make_reg().build_gpu_frame(&world_a, &placements);
    let fresh_b = make_reg().build_gpu_frame(&world_b, &placements);
    assert_ne!(fresh_a.instances.len(), fresh_b.instances.len());

    let reg = make_reg();
    for step in 0..6 {
        let (w, expected) = if step % 2 == 0 { (&world_a, &fresh_a) } else { (&world_b, &fresh_b) };
        let f = reg.build_gpu_frame(w, &placements);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&f.instances), bytemuck::cast_slice::<_, u8>(&expected.instances));
    }
}

#[test]
fn pool_budget_evicts_only_unused_meshes() {
    const { assert!(CACHE_KEEP_BUILDS == 8) };
    let (world, cells) = open_grid(2, 2);
    let mut reg = AssetRegistry::empty();
    let mesh_a = flat_grid_mesh("big_a", 150, 100, 0.30);
    let mesh_b = flat_grid_mesh("big_b", 150, 100, 0.70);
    assert_eq!((mesh_a.rest_bvh.tris.len(), mesh_b.rest_bvh.tris.len()), (30_000, 30_000));
    reg.add_mesh(mesh_a, false).unwrap();
    reg.add_mesh(mesh_b, false).unwrap();
    reg.set_mesh_pool_budget(50_000);
    assert_eq!(reg.mesh_pool_budget(), 50_000);

    let pa = [MeshPlacement { mesh_id: "big_a", pose: Pose::new(cells[0], 0.5, 0.5, 0.0), ..Default::default() }];
    let pb = [MeshPlacement { mesh_id: "big_b", pose: Pose::new(cells[0], 0.5, 0.5, 0.0), ..Default::default() }];

    // Build 1: place A (30k <= 50k).
    let f1 = reg.build_gpu_frame(&world, &pa);
    assert_eq!(f1.pool_tris().len(), 30_000);
    assert_eq!(reg.frame_build_stats().pool_evictions, 0);
    let gen1 = f1.pool_key().unwrap().generation;
    drop(f1);

    // Builds 2..=12: place B only.
    for build in 2..=12u64 {
        let f = reg.build_gpu_frame(&world, &pb);
        let st = reg.frame_build_stats();
        let hit = cpu_ray_mesh_in_cell(&f, cells[0], [0.5013, 0.5017, 1.5], [0.0, 0.0, -1.0], 3.0)
            .expect("CPU ray must hit B on every build");
        assert!((1.5 - hit.t - 0.70).abs() < 1.0e-3, "build {build}: wrong hit z {}", 1.5 - hit.t);
        if build < 9 {
            assert_eq!(f.pool_tris().len(), 60_000, "build {build}: A not yet old enough to evict");
            assert_eq!(st.pool_evictions, 0);
            assert_eq!(f.pool_key().unwrap().generation, gen1);
        } else if build == 9 {
            assert_eq!(st.pool_evictions, 1, "build 9 (9 - 1 >= 8) must evict A");
            assert_eq!(st.pool_compactions, 1);
            assert_eq!(f.pool_key().unwrap().generation, gen1 + 1);
            assert_eq!(f.pool_tris().len(), 30_000);
        } else {
            assert_eq!(st.pool_evictions, 0);
            assert_eq!(f.pool_tris().len(), 30_000);
        }
    }

    // Build 13: placing A again appends it back into the pool.
    let f13 = reg.build_gpu_frame(&world, &pa);
    assert_eq!(reg.frame_build_stats().pool_appends, 1);
    assert_eq!(f13.pool_tris().len(), 60_000);
    let hit_a = cpu_ray_mesh_in_cell(&f13, cells[0], [0.5013, 0.5017, 1.5], [0.0, 0.0, -1.0], 3.0)
        .expect("CPU ray must hit re-appended A");
    assert!((1.5 - hit_a.t - 0.30).abs() < 1.0e-3);
}

#[test]
#[ignore = "timing benchmark; run with --release -- --ignored --nocapture"]
fn twenty_thousand_placements_build_time() {
    let (world, cells) = open_grid(100, 100);
    let ids: Vec<String> = (0..5).map(|k| format!("prop_{k}")).collect();
    let placements = make_20k_placements(&cells, &ids);
    let reg = five_mesh_registry();

    let t0 = Instant::now();
    let f1 = reg.build_gpu_frame(&world, &placements);
    let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
    let s1 = reg.frame_build_stats();
    let inst_count = f1.instances.len();
    drop(f1);

    let mut ms = Vec::with_capacity(19);
    let mut last_stats = s1;
    for _ in 2..=20 {
        let t = Instant::now();
        let f = reg.build_gpu_frame(&world, &placements);
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
        last_stats = reg.frame_build_stats();
        std::hint::black_box(&f);
    }
    ms.sort_by(f64::total_cmp);
    let median_ms = ms[ms.len() / 2];

    eprintln!(
        "R15b twenty_thousand_placements_build_time (20,000 placements, {} instances on 100x100 grid):",
        inst_count
    );
    eprintln!("  build 1   : {:.2} ms (rebuilt={}, reused={})", ms1, s1.instances_rebuilt, s1.instances_reused);
    eprintln!(
        "  builds 2-20: median {:.2} ms (min {:.2}, max {:.2}; rebuilt={}, reused={})",
        median_ms,
        ms[0],
        ms[ms.len() - 1],
        last_stats.instances_rebuilt,
        last_stats.instances_reused
    );
    assert_eq!(last_stats.instances_reused, 20_000);
    assert_eq!(last_stats.instances_rebuilt, 0);
}
