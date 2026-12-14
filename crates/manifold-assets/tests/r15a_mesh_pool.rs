//! R15a: persistent per-registry static-mesh geometry pool tests.

use std::sync::Arc;
use std::time::Instant;

use manifold_assets::bvh::make_gpu_mesh_inst;
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, GpuBvhNode, GpuMeshTri, MeshAsset,
    MeshGpuFrame, MeshImportOptions, MeshNode, POOL_COMPACT_MIN_DEAD_TRIS, PartBuilder, append_bvh_to_frame,
    cpu_ray_mesh_in_cell, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::rng::Rng;
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Pose, World};

/// An open `w x h` room and its cell ids.
fn open_grid(w: u32, h: u32) -> (World, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(w, h, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let cells = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| room.at(x, y)).collect();
    (b.finish(LevelMeta::default()), cells)
}

/// Static box mesh (12 triangles) of given side and height.
fn static_box(id: &str, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 1.0], [0.4, 0.7, 0.9, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, height)
}

/// Static UV sphere of `2 * rings * sectors` triangles.
fn static_sphere(id: &str, rings: usize, sectors: usize, height: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_uv_sphere([0.0, 0.0, 0.5], 0.5, rings, sectors, [0.8, 0.4, 0.2, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish(id, CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, height)
}

/// Static flat slab of exactly `2 * nx * ny` triangles sitting at local `z = z_height` (`scale(1.0)`).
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

/// Animated mesh copied from gameplay `tests/anim_clips.rs` (`two_clip_mesh`).
fn two_clip_mesh(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.5, 0.0);
    let rot = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], rot, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], rot, [1.0; 3]),
    ];
    let hold = |name: &str, t: [f32; 3]| {
        AnimationClip::named(
            name,
            1.0,
            vec![AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![t, t]))],
        )
    };
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![hold("lift", [0.0, 0.0, 0.5]), hold("slide", [0.5, 0.0, 0.0])],
        vec![],
        1.0,
    )
}

/// Animated sphere of `2 * rings * sectors` triangles on a moving child node.
fn animated_sphere(id: &str, rings: usize, sectors: usize) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_uv_sphere([0.0, 0.0, 0.5], 0.5, rings, sectors, [0.2, 0.8, 0.5, 1.0], 0.4, 0.0);
    let rot = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], rot, [1.0; 3]),
        MeshNode::from_trs("mover", Some(0), [0.0; 3], rot, [1.0; 3]),
    ];
    let clip = AnimationClip::named(
        "bob",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 0.5, 1.0],
            ChannelValues::Translation(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.25], [0.0, 0.0, 0.0]]),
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
        0.7,
    )
}

#[test]
fn static_meshes_enter_the_pool_once() {
    let mut reg = AssetRegistry::empty();
    let box_mesh = static_box("pool_box", 0.6);
    let sphere_mesh = static_sphere("pool_sphere", 16, 24, 0.7);
    let expected_tris = box_mesh.rest_bvh.tris.len() + sphere_mesh.rest_bvh.tris.len();
    reg.add_mesh(box_mesh, false).unwrap();
    reg.add_mesh(sphere_mesh, false).unwrap();

    let (world, cells) = open_grid(8, 8);
    let placements: Vec<MeshPlacement<'_>> = (0..30)
        .map(|k| MeshPlacement {
            mesh_id: if k % 2 == 0 { "pool_box" } else { "pool_sphere" },
            pose: Pose::new(cells[k * 2], 0.5, 0.5, 0.25 * k as f32),
            ..Default::default()
        })
        .collect();

    let frame1 = reg.build_gpu_frame(&world, &placements);
    let stats1 = reg.frame_build_stats();
    assert!(frame1.tris.is_empty(), "static-only frame must have empty dynamic tri tail");
    assert!(frame1.nodes.is_empty(), "static-only frame must have empty dynamic node tail");
    assert_eq!(frame1.pool_tris().len(), expected_tris);
    assert_eq!(stats1.pool_appends, 2);
    assert_eq!(stats1.tail_bvhs, 0);
    assert_eq!(stats1.tail_tris, 0);
    let key1 = frame1.pool_key().expect("pooled frame has PoolKey");
    let (base_n, base_t) = frame1.dynamic_base();
    for inst in &frame1.instances {
        assert!(inst.bvh_root < base_n, "instance root {} must lie in pool < {base_n}", inst.bvh_root);
        assert!(inst.meta[3] < base_t, "instance first_tri {} must lie in pool < {base_t}", inst.meta[3]);
    }
    drop(frame1);

    for _ in 0..2 {
        let f = reg.build_gpu_frame(&world, &placements);
        let st = reg.frame_build_stats();
        assert_eq!(st.pool_appends, 0);
        assert_eq!(f.pool_key(), Some(key1));
        assert!(f.tris.is_empty() && f.nodes.is_empty());
        let (bn, bt) = f.dynamic_base();
        for inst in &f.instances {
            assert!(inst.bvh_root < bn);
            assert!(inst.meta[3] < bt);
        }
    }
}

#[test]
fn animated_meshes_go_to_the_tail() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("st_box", 0.5), false).unwrap();
    reg.add_mesh(two_clip_mesh("anim_two"), false).unwrap();
    let anim_idx = reg.mesh_index("anim_two").unwrap() as u32;
    let static_idx = reg.mesh_index("st_box").unwrap() as u32;

    let (world, cells) = open_grid(4, 2);
    let placements = [
        MeshPlacement { mesh_id: "st_box", pose: Pose::new(cells[0], 0.5, 0.5, 0.0), ..Default::default() },
        MeshPlacement {
            mesh_id: "anim_two",
            pose: Pose::new(cells[2], 0.5, 0.5, 0.0),
            anim_time: 0.35,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "anim_two",
            pose: Pose::new(cells[5], 0.5, 0.5, 0.0),
            anim_time: 0.35,
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame_with_clips(&world, &placements, &[0, 1, 0]);
    let (base_n, base_t) = frame.dynamic_base();
    assert!(base_n > 0 && base_t > 0, "static mesh must populate the pool");

    let anim = reg.mesh("anim_two").unwrap();
    let expected_clip1 = anim.pose_bvh_clip(1, 0.35).tris;
    let expected_clip0 = anim.pose_bvh_clip(0, 0.35).tris;
    assert_ne!(expected_clip0, expected_clip1);

    let mut saw_clip1 = false;
    let mut saw_clip0 = false;
    for inst in &frame.instances {
        if inst.meta[0] == static_idx {
            assert!(inst.bvh_root < base_n && inst.meta[3] < base_t);
        } else {
            assert_eq!(inst.meta[0], anim_idx);
            assert!(inst.bvh_root >= base_n, "animated root {} must be >= {base_n}", inst.bvh_root);
            assert!(inst.meta[3] >= base_t, "animated first_tri {} must be >= {base_t}", inst.meta[3]);
            let slice = frame
                .tri_slice(inst.meta[3], expected_clip0.len() as u32)
                .expect("animated instance triangles lie in dynamic tail");
            if slice == expected_clip1.as_slice() {
                saw_clip1 = true;
            } else if slice == expected_clip0.as_slice() {
                saw_clip0 = true;
            } else {
                panic!("animated instance triangles matched neither clip 0 nor clip 1");
            }
        }
    }
    assert!(saw_clip0 && saw_clip1);
}

#[test]
fn pooled_frames_trace_like_flat_frames() {
    let mut b = WorldBuilder::new();
    let r0 = b.euclidean_room(2, 2, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let r1 = b.euclidean_room(2, 2, 0.0, CEIL, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, true, 0);
    let r2 = b.euclidean_room(2, 2, 0.0, CEIL, mat::BRICK, mat::PLASTER, mat::CEIL_TILE, true, 0);
    // Edges: 0 = East (+X), 1 = North (+Y), 2 = West (-X), 3 = South (-Y).
    // Rotated doorway (E -> S) and mirrored doorway (N -> N with flip).
    b.link_ex(r0.at(1, 0), 0, r1.at(0, 0), 3, EdgeKind::Door, false, 0.0);
    b.link_ex(r0.at(0, 1), 1, r2.at(0, 1), 1, EdgeKind::Door, true, 0.0);
    let world = b.finish(LevelMeta::default());

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_sphere("p_sphere", 8, 12, 0.7), false).unwrap();
    reg.add_mesh(static_box("p_box", 0.6), false).unwrap();
    reg.add_mesh(two_clip_mesh("p_anim"), false).unwrap();

    // Place meshes close to both portals so portal copies are generated across rotated and flipped links.
    let placements = [
        MeshPlacement { mesh_id: "p_sphere", pose: Pose::new(r0.at(1, 0), 0.88, 0.5, 0.2), ..Default::default() },
        MeshPlacement { mesh_id: "p_box", pose: Pose::new(r0.at(0, 1), 0.5, 0.88, 0.7), ..Default::default() },
        MeshPlacement {
            mesh_id: "p_anim",
            pose: Pose::new(r0.at(1, 0), 0.85, 0.35, 1.1),
            anim_time: 0.25,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "p_anim",
            pose: Pose::new(r0.at(0, 1), 0.45, 0.85, 0.4),
            anim_time: 0.5,
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame_with_clips(&world, &placements, &[0, 0, 0, 1]);
    let flat = frame.to_flat();
    assert!(flat.pool.is_none());
    assert!(frame.pool.is_some());
    assert!(frame.instances.len() > placements.len(), "portal copies must be created across links");

    let mut rng = Rng::new(0x515A_F1A7_C0DE);
    let mut hits = 0usize;
    for _ in 0..2_000 {
        let cell = (rng.next_u32() as usize % world.len()) as CellId;
        let o = [rng.f32(), rng.f32(), 0.05 + 1.8 * rng.f32()];
        let mut d = [rng.f32() * 2.0 - 1.0, rng.f32() * 2.0 - 1.0, rng.f32() * 2.0 - 1.0];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1.0e-6);
        d = [d[0] / len, d[1] / len, d[2] / len];
        let a = cpu_ray_mesh_in_cell(&frame, cell, o, d, 5.0);
        let b = cpu_ray_mesh_in_cell(&flat, cell, o, d, 5.0);
        assert_eq!(a, b);
        if a.is_some() {
            hits += 1;
        }
    }
    assert!(hits > 50, "seeded rays should exercise mesh hits, got {hits}");
}

#[test]
fn replaced_mesh_is_appended_again_and_compacted() {
    let mut reg = AssetRegistry::empty();
    let a1 = flat_grid_mesh("swap_a", 200, 100, 0.25);
    assert_eq!(a1.rest_bvh.tris.len(), 40_000);
    reg.add_mesh(a1, false).unwrap();

    let (world, cells) = open_grid(2, 2);
    let p = [MeshPlacement { mesh_id: "swap_a", pose: Pose::new(cells[0], 0.5, 0.5, 0.0), ..Default::default() }];

    let f1 = reg.build_gpu_frame(&world, &p);
    let k1 = f1.pool_key().unwrap();
    assert_eq!(f1.pool_tris().len(), 40_000);
    let hit1 = cpu_ray_mesh_in_cell(&f1, cells[0], [0.5013, 0.5017, 1.5], [0.0, 0.0, -1.0], 3.0).expect("hit v1");
    assert!((1.5 - hit1.t - 0.25).abs() < 1.0e-3);
    drop(f1);

    // Replace once: old 40,000 tris become dead (not > live 40,000 and < 65,536 -> no compaction yet).
    let a2 = flat_grid_mesh("swap_a", 200, 100, 0.55);
    assert_eq!(a2.rest_bvh.tris.len(), 40_000);
    reg.add_mesh(a2, true).unwrap();
    let f2 = reg.build_gpu_frame(&world, &p);
    let k2 = f2.pool_key().unwrap();
    assert_eq!(f2.pool_tris().len(), 80_000);
    assert_eq!(f2.pool.as_ref().unwrap().dead_tris(), 40_000);
    assert_eq!(f2.pool.as_ref().unwrap().live_tris(), 40_000);
    assert_eq!(k2.generation, k1.generation, "generation must stay unchanged before compaction");
    assert_eq!(reg.frame_build_stats().pool_compactions, 0);
    let hit2 = cpu_ray_mesh_in_cell(&f2, cells[0], [0.5013, 0.5017, 1.5], [0.0, 0.0, -1.0], 3.0).expect("hit v2");
    assert!((1.5 - hit2.t - 0.55).abs() < 1.0e-3, "must hit replacement geometry at z=0.55");
    drop(f2);

    // Replace again: dead becomes 80,000 (> live 0, >= POOL_COMPACT_MIN_DEAD_TRIS = 65,536) -> compacts!
    const { assert!(80_000 >= POOL_COMPACT_MIN_DEAD_TRIS) };
    let a3 = flat_grid_mesh("swap_a", 200, 100, 0.85);
    assert_eq!(a3.rest_bvh.tris.len(), 40_000);
    reg.add_mesh(a3, true).unwrap();
    let f3 = reg.build_gpu_frame(&world, &p);
    let k3 = f3.pool_key().unwrap();
    assert_eq!(reg.frame_build_stats().pool_compactions, 1);
    assert_eq!(k3.generation, k2.generation + 1);
    assert_eq!(f3.pool_tris().len(), 40_000);
    assert_eq!(f3.pool.as_ref().unwrap().dead_tris(), 0);
    assert_eq!(f3.pool.as_ref().unwrap().live_tris(), 40_000);
    let hit3 = cpu_ray_mesh_in_cell(&f3, cells[0], [0.5013, 0.5017, 1.5], [0.0, 0.0, -1.0], 3.0).expect("hit v3");
    assert!((1.5 - hit3.t - 0.85).abs() < 1.0e-3, "must hit compacted replacement geometry at z=0.85");
}

#[test]
fn hand_built_frames_are_unchanged() {
    let mesh = static_box("hand_box", 0.6);
    let mut frame = MeshGpuFrame::new();
    let first_tri = frame.tri_count() as u32;
    let (root, count) = append_bvh_to_frame(&mut frame, &mesh.rest_bvh);
    frame.instances.push(make_gpu_mesh_inst(
        0,
        [0.5, 0.5, 0.0],
        0.0,
        1.0,
        false,
        root,
        count,
        first_tri,
        mesh.rest_bvh.aabb_min,
        mesh.rest_bvh.aabb_max,
        0,
        0,
    ));

    assert!(frame.pool.is_none());
    assert_eq!(frame.dynamic_base(), (0, 0));
    assert_eq!(frame.tri_count(), frame.tris.len());
    assert_eq!(frame.node_count(), frame.nodes.len());
    for i in 0..frame.nodes.len() as u32 {
        assert_eq!(frame.node(i), frame.nodes.get(i as usize));
    }
    for i in 0..frame.tris.len() as u32 {
        assert_eq!(frame.tri(i), frame.tris.get(i as usize));
    }
    assert_eq!(frame.to_flat(), frame);
}

#[test]
fn truncate_counts_the_pool() {
    let mut reg = AssetRegistry::empty();
    let m1 = static_sphere("t100", 5, 10, 0.5);
    let m2 = static_sphere("t200", 10, 10, 0.5);
    let m3 = static_sphere("t300", 15, 10, 0.5);
    assert_eq!((m1.rest_bvh.tris.len(), m2.rest_bvh.tris.len(), m3.rest_bvh.tris.len()), (100, 200, 300));
    let i1 = reg.add_mesh(m1, false).unwrap() as u32;
    let i2 = reg.add_mesh(m2, false).unwrap() as u32;
    let i3 = reg.add_mesh(m3, false).unwrap() as u32;
    let ia = reg.add_mesh(two_clip_mesh("t_anim"), false).unwrap() as u32;

    let (world, cells) = open_grid(4, 2);
    let placements = [
        MeshPlacement { mesh_id: "t100", pose: Pose::new(cells[0], 0.5, 0.5, 0.0), ..Default::default() },
        MeshPlacement { mesh_id: "t200", pose: Pose::new(cells[1], 0.5, 0.5, 0.0), ..Default::default() },
        MeshPlacement { mesh_id: "t300", pose: Pose::new(cells[2], 0.5, 0.5, 0.0), ..Default::default() },
        MeshPlacement {
            mesh_id: "t_anim",
            pose: Pose::new(cells[3], 0.5, 0.5, 0.0),
            anim_time: 0.2,
            ..Default::default()
        },
    ];
    let mut frame = reg.build_gpu_frame(&world, &placements);
    let pool_before = Arc::clone(frame.pool.as_ref().expect("pool attached"));
    assert!(!frame.tris.is_empty(), "animated tail present before truncate");
    assert_eq!(frame.pool_tris().len(), 600);

    let dropped = frame.truncate_to_fit(usize::MAX, 300, usize::MAX);
    assert!(dropped >= 2, "must drop third static mesh and animated tail");
    assert!(frame.tris.is_empty(), "triangle tail must be emptied");
    assert!(
        Arc::ptr_eq(&pool_before, frame.pool.as_ref().expect("pool kept")),
        "pool Arc must not be mutated or dropped"
    );
    assert!(frame.instances.iter().any(|inst| inst.meta[0] == i1));
    assert!(frame.instances.iter().any(|inst| inst.meta[0] == i2));
    assert!(!frame.instances.iter().any(|inst| inst.meta[0] == i3));
    assert!(!frame.instances.iter().any(|inst| inst.meta[0] == ia));
}

#[test]
fn cloned_registry_has_its_own_pool() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(static_box("c_box", 0.5), false).unwrap();
    reg.add_mesh(static_sphere("c_sphere", 8, 12, 0.6), false).unwrap();
    let (world, cells) = open_grid(3, 3);
    let placements = [
        MeshPlacement { mesh_id: "c_box", pose: Pose::new(cells[0], 0.5, 0.5, 0.0), ..Default::default() },
        MeshPlacement { mesh_id: "c_sphere", pose: Pose::new(cells[4], 0.5, 0.5, 0.0), ..Default::default() },
    ];

    let f_orig = reg.build_gpu_frame(&world, &placements);
    let clone_reg = reg.clone();
    let f_clone = clone_reg.build_gpu_frame(&world, &placements);

    assert_ne!(f_orig.pool_key().unwrap().uid, f_clone.pool_key().unwrap().uid, "clone must get a fresh pool uid");
    assert_eq!(f_orig, f_clone, "pool content and instances must match once the clone places the same meshes");
}

#[test]
fn frames_are_deterministic() {
    let make_reg = || {
        let mut r = AssetRegistry::empty();
        r.add_mesh(static_box("d_box", 0.5), false).unwrap();
        r.add_mesh(static_sphere("d_sphere", 10, 14, 0.7), false).unwrap();
        r.add_mesh(two_clip_mesh("d_anim"), false).unwrap();
        r
    };
    let (world, cells) = open_grid(6, 4);
    let placements: Vec<MeshPlacement<'_>> = (0..18)
        .map(|k| MeshPlacement {
            mesh_id: match k % 3 {
                0 => "d_box",
                1 => "d_sphere",
                _ => "d_anim",
            },
            pose: Pose::new(cells[k], 0.4 + 0.01 * k as f32, 0.5, 0.2 * k as f32),
            anim_time: 0.1 * (k % 4) as f32,
            ..Default::default()
        })
        .collect();

    let r1 = make_reg();
    let r2 = make_reg();
    for _ in 0..3 {
        let f1 = r1.build_gpu_frame(&world, &placements);
        let f2 = r2.build_gpu_frame(&world, &placements);
        assert_eq!(f1, f2);
        let flat1 = f1.to_flat();
        let flat2 = f2.to_flat();
        assert_eq!(bytemuck::cast_slice::<_, u8>(&flat1.nodes), bytemuck::cast_slice::<_, u8>(&flat2.nodes));
        assert_eq!(bytemuck::cast_slice::<_, u8>(&flat1.tris), bytemuck::cast_slice::<_, u8>(&flat2.tris));
        assert_eq!(bytemuck::cast_slice::<_, u8>(&flat1.instances), bytemuck::cast_slice::<_, u8>(&flat2.instances));
    }
}

#[test]
#[ignore = "timing benchmark; run with --release -- --ignored --nocapture"]
fn pool_build_and_copy_cost() {
    let mut reg = AssetRegistry::empty();
    let static_ids: Vec<String> = (0..20).map(|k| format!("static_{k:02}")).collect();
    for id in &static_ids {
        // 2 * 100 * 125 = 25,000 triangles per mesh.
        reg.add_mesh(static_sphere(id, 100, 125, 0.7), false).unwrap();
    }
    let anim_ids: Vec<String> = (0..4).map(|k| format!("anim_{k:02}")).collect();
    for id in &anim_ids {
        reg.add_mesh(animated_sphere(id, 100, 125), false).unwrap();
    }

    let (world, cells) = open_grid(48, 48);
    let mut placements = Vec::with_capacity(2_004);
    for k in 0..2_000 {
        placements.push(MeshPlacement {
            mesh_id: &static_ids[k % static_ids.len()],
            pose: Pose::new(cells[k], 0.5, 0.5, 0.13 * k as f32),
            ..Default::default()
        });
    }
    for (k, id) in anim_ids.iter().enumerate() {
        placements.push(MeshPlacement {
            mesh_id: id,
            pose: Pose::new(cells[2_000 + k], 0.5, 0.5, 0.0),
            anim_time: 0.15 * (k + 1) as f32,
            ..Default::default()
        });
    }

    let node_sz = std::mem::size_of::<GpuBvhNode>();
    let tri_sz = std::mem::size_of::<GpuMeshTri>();

    // Frame 1: cold pool.
    let t0 = Instant::now();
    let f1 = reg.build_gpu_frame(&world, &placements);
    let ms1 = t0.elapsed().as_secs_f64() * 1000.0;
    let pool_bytes_1 = std::mem::size_of_val(f1.pool_nodes()) + std::mem::size_of_val(f1.pool_tris());
    let tail_bytes_1 = std::mem::size_of_val(f1.nodes.as_slice()) + std::mem::size_of_val(f1.tris.as_slice());
    let flat_bytes = f1.node_count() * node_sz + f1.tri_count() * tri_sz;
    let total_insts = f1.instances.len();
    let total_tris = f1.tri_count();
    let pool_tris = f1.pool_tris().len();
    let tail_tris = f1.tris.len();
    drop(f1);

    // Frames 2..=50: warm pool.
    let mut ms = Vec::with_capacity(49);
    let mut warm_tail_bytes = 0usize;
    let mut warm_pool_appends = 0usize;
    for step in 1..50 {
        for (k, p) in placements[2_000..].iter_mut().enumerate() {
            p.anim_time = ((step as f32 * 0.017) + 0.15 * (k + 1) as f32) % 1.0;
        }
        let t = Instant::now();
        let f = reg.build_gpu_frame(&world, &placements);
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
        warm_tail_bytes = f.nodes.len() * node_sz + f.tris.len() * tri_sz;
        warm_pool_appends += reg.frame_build_stats().pool_appends;
        std::hint::black_box(&f);
    }
    ms.sort_by(f64::total_cmp);
    let median_ms = ms[ms.len() / 2];

    eprintln!(
        "R15a pool_build_and_copy_cost (2,000 static x 20 meshes x 25k tris + 4 animated x 25k tris; {} insts, {} total tris = {} pool + {} tail):",
        total_insts, total_tris, pool_tris, tail_tris
    );
    eprintln!(
        "  frame 1  : {:.2} ms, appended {:.2} MB (pool {:.2} MB + tail {:.2} MB; full-frame baseline {:.2} MB)",
        ms1,
        (pool_bytes_1 + tail_bytes_1) as f64 / (1024.0 * 1024.0),
        pool_bytes_1 as f64 / (1024.0 * 1024.0),
        tail_bytes_1 as f64 / (1024.0 * 1024.0),
        flat_bytes as f64 / (1024.0 * 1024.0),
    );
    eprintln!(
        "  frames 2-50: median {:.2} ms, appended {:.2} MB/frame (pool appends={}, tail {:.2} MB)",
        median_ms,
        warm_tail_bytes as f64 / (1024.0 * 1024.0),
        warm_pool_appends,
        warm_tail_bytes as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(warm_pool_appends, 0);
}
