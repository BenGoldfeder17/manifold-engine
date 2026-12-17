//! Issue 96: frame posing runs on a persistent worker pool, reuses its buffers and keeps the posed
//! geometry of an unchanged pose from one build to the next.

use std::time::Instant;

use manifold_assets::gltf_mesh::{MeshPart, MeshVertex, PartSurface, StaticTri};
use manifold_assets::math::{MAT4_IDENTITY, pack_rgba_f32, pack_rough_emit, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, MAX_SKIN_INFLUENCES, MeshAsset, MeshGpuFrame,
    MeshImportOptions, MeshNode, MeshSkin, NO_MESH_TEX, POSE_KEEP_BUILDS, POSE_PARALLEL_MIN_TRIS, PartBuilder,
    PartSkin, Skin, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};

fn open_grid_world(nx: usize, ny: usize) -> World {
    let mut wb = WorldBuilder::new();
    let mut cells = vec![vec![0u32; nx]; ny];
    for row in &mut cells {
        for slot in row.iter_mut() {
            *slot = wb.add_cell();
        }
    }
    for y in 0..ny {
        for x in 0..nx {
            if x + 1 < nx {
                wb.link(cells[y][x], 0, cells[y][x + 1], 2, EdgeKind::Open);
            }
            if y + 1 < ny {
                wb.link(cells[y][x], 1, cells[y + 1][x], 3, EdgeKind::Open);
            }
        }
    }
    wb.finish(LevelMeta::default())
}

/// Skinned tube with a `curl` clip (2 s); `(rings - 1) * sectors * 2` triangles.
fn skinned_tube(id: &str, rings: usize, sectors: usize, n_joints: usize, tangents: bool) -> MeshAsset {
    let (length, radius) = (4.0f32, 0.2f32);
    let color = [0.6, 0.7, 0.85, 1.0];
    let mut vertices = Vec::new();
    let mut tans = Vec::new();
    let mut joints_attr: Vec<[u16; MAX_SKIN_INFLUENCES]> = Vec::new();
    let mut weights_attr: Vec<[f32; MAX_SKIN_INFLUENCES]> = Vec::new();
    for r in 0..rings {
        let frac = r as f32 / (rings - 1) as f32;
        let jf = frac * (n_joints - 1) as f32;
        let j0 = (jf.floor() as usize).min(n_joints - 1);
        let j1 = (j0 + 1).min(n_joints - 1);
        let w1 = jf - j0 as f32;
        for s in 0..sectors {
            let ang = (s as f32 / sectors as f32) * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            vertices.push(MeshVertex {
                pos: [radius * ca, radius * sa, frac * length],
                normal: [ca, sa, 0.0],
                uv: [s as f32 / sectors as f32, frac],
                color,
            });
            tans.push([-sa, ca, 0.0, 1.0]);
            joints_attr.push([j0 as u16, j1 as u16, 0, 0]);
            weights_attr.push([1.0 - w1, w1, 0.0, 0.0]);
        }
    }
    let mut tris = Vec::new();
    for r in 0..(rings - 1) {
        for s in 0..sectors {
            let s1 = (s + 1) % sectors;
            let a = (r * sectors + s) as u32;
            let b = (r * sectors + s1) as u32;
            let c = ((r + 1) * sectors + s1) as u32;
            let d = ((r + 1) * sectors + s) as u32;
            for indices in [[a, b, c], [a, c, d]] {
                tris.push(StaticTri {
                    indices,
                    tex_layer: NO_MESH_TEX,
                    rgba: pack_rgba_f32(color),
                    rough_emit: pack_rough_emit(0.45, 0.0),
                    metallic: 0.0,
                    alpha_cutoff: 0.0,
                });
            }
        }
    }
    let surface = PartSurface { tangents: if tangents { tans } else { Vec::new() }, ..PartSurface::default() };
    let part = MeshPart { node_idx: 0, vertices, tris, surface };

    let dz = length / (n_joints - 1) as f32;
    let q_id = [0.0, 0.0, 0.0, 1.0];
    let q_step = quat_from_axis_angle([1.0, 0.0, 0.0], (90.0_f32 / n_joints as f32).to_radians());
    let mut nodes = Vec::new();
    let mut ibms = Vec::new();
    let mut channels = Vec::new();
    for j in 0..n_joints {
        let parent = if j == 0 { None } else { Some(j - 1) };
        let tr = if j == 0 { [0.0; 3] } else { [0.0, 0.0, dz] };
        nodes.push(MeshNode::from_trs(format!("j{j}"), parent, tr, q_id, [1.0; 3]));
        let mut ibm = MAT4_IDENTITY;
        ibm[3][2] = -(j as f32 * dz);
        ibms.push(ibm);
        channels.push(AnimChannel::linear(j, vec![0.0, 1.0, 2.0], ChannelValues::Rotation(vec![q_id, q_step, q_id])));
    }
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![AnimationClip::named("curl", 2.0, channels)],
        vec![],
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_skin(MeshSkin {
        skins: vec![Skin { name: format!("{id}_skin"), joints: (0..n_joints).collect(), inverse_bind: ibms }],
        parts: vec![Some(PartSkin { skin: 0, joints: joints_attr, weights: weights_attr })],
        notes: vec![],
    })
    .expect("attach tube skin")
}

/// Rigid node-animated box with a `lift` clip (2 s).
fn rigid_lift(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.5, 0.0);
    let q_id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], q_id, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], q_id, [1.0; 3]),
    ];
    let lift = AnimationClip::named(
        "lift",
        2.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 1.0, 2.0],
            ChannelValues::Translation(vec![[0.0; 3], [0.0, 0.0, 0.8], [0.0; 3]]),
        )],
    );
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![lift],
        vec![],
        1.0,
    )
}

fn place<'a>(mesh_id: &'a str, cell: u32, anim_time: f32) -> MeshPlacement<'a> {
    MeshPlacement {
        mesh_id,
        pose: Pose::new(cell, 0.5, 0.5, 0.3 * cell as f32),
        z_offset: 0.0,
        scale: 0.25,
        anim_time,
        ..MeshPlacement::default()
    }
}

fn frame_bytes(frame: &MeshGpuFrame) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let flat = frame.to_flat();
    (
        bytemuck::cast_slice(&flat.nodes).to_vec(),
        bytemuck::cast_slice(&flat.tris).to_vec(),
        bytemuck::cast_slice(&flat.instances).to_vec(),
    )
}

/// A registry with `tubes` 4,000-triangle skinned tubes (`tube_0`, ...) and one rigid animated box.
fn crowd_registry(tubes: usize) -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    for i in 0..tubes {
        reg.add_mesh(skinned_tube(&format!("tube_{i}"), 51, 40, 8, i % 2 == 0), false).unwrap();
    }
    reg.add_mesh(rigid_lift("lift"), false).unwrap();
    reg
}

/// One placement per tube at `times[i]`, then the rigid box at `lift_time`.
fn crowd<'a>(ids: &'a [String], times: &[f32], lift_time: f32) -> Vec<MeshPlacement<'a>> {
    let mut out: Vec<MeshPlacement<'a>> =
        ids.iter().zip(times).enumerate().map(|(i, (id, &t))| place(id, (i % 16) as u32, t)).collect();
    out.push(place("lift", 3, lift_time));
    out
}

fn tube_ids(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("tube_{i}")).collect()
}

#[test]
fn an_unchanged_pose_is_not_posed_again() {
    let world = open_grid_world(4, 4);
    let reg = crowd_registry(4);
    let ids = tube_ids(4);
    let times = [0.10f32, 0.25, 0.40, 0.55];

    let first = reg.build_gpu_frame(&world, &crowd(&ids, &times, 0.3));
    let s1 = reg.frame_build_stats();
    assert_eq!((s1.poses, s1.poses_reused), (5, 0));
    assert_eq!(s1.poses_refit + s1.poses_rebuilt + s1.poses_rigid, 5);

    // The same placements again: nothing is posed, and the frame is the same.
    let second = reg.build_gpu_frame(&world, &crowd(&ids, &times, 0.3));
    let s2 = reg.frame_build_stats();
    assert_eq!((s2.poses, s2.poses_reused), (5, 5));
    assert_eq!((s2.poses_refit, s2.poses_rebuilt, s2.poses_rigid), (0, 0, 0));
    assert_eq!((s2.tail_bvhs, s2.tail_tris), (s1.tail_bvhs, s1.tail_tris));
    assert_eq!(frame_bytes(&second), frame_bytes(&first));

    // One actor moves on: only its pose is evaluated, and everything before it in the frame is
    // untouched.
    let mut moved = times;
    moved[3] = 0.60;
    let third = reg.build_gpu_frame(&world, &crowd(&ids, &moved, 0.3));
    let s3 = reg.frame_build_stats();
    assert_eq!((s3.poses, s3.poses_reused), (5, 4));
    assert_eq!(s3.poses_refit + s3.poses_rebuilt + s3.poses_rigid, 1);
    let unchanged = 3 * 4_000;
    assert_eq!(third.tris[..unchanged], first.tris[..unchanged]);
    assert_ne!(third.tris[unchanged..unchanged + 4_000], first.tris[unchanged..unchanged + 4_000]);
    // The rigid box after it kept its pose too.
    assert_eq!(third.tris[unchanged + 4_000..], first.tris[unchanged + 4_000..]);

    // Two views built in turn (each with its own time for one actor) both find their poses.
    for round in 0..3 {
        for view_time in [0.60f32, 0.90] {
            moved[3] = view_time;
            let _ = reg.build_gpu_frame(&world, &crowd(&ids, &moved, 0.3));
            let s = reg.frame_build_stats();
            let expect = if round == 0 && view_time == 0.90 { 4 } else { 5 };
            assert_eq!(s.poses_reused, expect, "round {round}, view time {view_time}");
        }
    }
}

#[test]
fn a_reused_pose_is_what_posing_again_gives() {
    // Poses refit against the rest BVH (no topology is adopted for a second pose of a clip in
    // its first build), so the frame of a registry that has posed them before must equal the
    // frame of one that poses them now.
    let world = open_grid_world(4, 4);
    let ids = tube_ids(3);
    let times = [0.2f32, 0.2, 0.2];
    let seasoned = crowd_registry(3);
    let a1 = seasoned.build_gpu_frame(&world, &crowd(&ids, &times, 0.5));
    let a2 = seasoned.build_gpu_frame(&world, &crowd(&ids, &times, 0.5));
    assert_eq!(seasoned.frame_build_stats().poses_reused, 4);
    let fresh = crowd_registry(3);
    let b = fresh.build_gpu_frame(&world, &crowd(&ids, &times, 0.5));
    assert_eq!(fresh.frame_build_stats().poses_reused, 0);
    assert_eq!(frame_bytes(&a1), frame_bytes(&b));
    assert_eq!(frame_bytes(&a2), frame_bytes(&b));
}

#[test]
fn frames_are_identical_for_any_thread_count_with_reuse_and_recycling() {
    let world = open_grid_world(4, 4);
    let ids = tube_ids(8);
    // Tubes 0..5 move every build, 5..8 stand still (reused); the box moves every other build.
    let placements_of = |b: usize| -> (Vec<f32>, f32) {
        let times = (0..8).map(|i| if i < 5 { 0.05 * b as f32 + 0.11 * i as f32 } else { 0.3 }).collect();
        (times, 0.2 * (b / 2) as f32)
    };
    let mut baseline: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
    for (threads, recycle) in [(1usize, false), (2, true), (3, false), (8, true), (0, true)] {
        let mut reg = crowd_registry(8);
        reg.set_pose_threads(threads);
        for b in 0..8usize {
            let (times, lift) = placements_of(b);
            // Every third build shows fewer actors, so a recycled frame shrinks and grows again.
            let shown = if b % 3 == 2 { 3 } else { 8 };
            let frame = reg.build_gpu_frame(&world, &crowd(&ids[..shown], &times[..shown], lift));
            let stats = reg.frame_build_stats();
            if b > 0 && shown == 8 {
                assert!(stats.poses_reused >= 3, "build {b}: {stats:?}");
            }
            if shown == 8 {
                // The moving tubes alone are enough to pose in parallel.
                assert!(stats.tail_tris - 3 * 4_000 >= POSE_PARALLEL_MIN_TRIS);
            }
            if threads > 1 && shown == 8 && b > 0 {
                assert_eq!(stats.pose_threads, threads.min(stats.poses - stats.poses_reused), "build {b}");
            }
            let bytes = frame_bytes(&frame);
            if threads == 1 {
                baseline.push(bytes);
            } else {
                assert!(bytes == baseline[b], "build {b} differs with {threads} threads (recycle={recycle})");
            }
            if recycle {
                reg.recycle_gpu_frame(frame);
            }
        }
    }
}

#[test]
fn replacing_a_mesh_drops_its_cached_poses() {
    let world = open_grid_world(4, 4);
    let ids = tube_ids(1);
    let shot = |reg: &AssetRegistry| reg.build_gpu_frame(&world, &crowd(&ids, &[0.4], 0.1));

    for (rings, sectors) in [(31usize, 20usize), (51, 40)] {
        // A different triangle count, then the same count with other geometry (more joints).
        let replacement = skinned_tube("tube_0", rings, sectors, 12, false);
        let mut reg = crowd_registry(1);
        let before = shot(&reg);
        assert_eq!(shot(&reg), before);
        assert_eq!(reg.frame_build_stats().poses_reused, 2);

        reg.add_mesh(replacement.clone(), true).unwrap();
        let after = shot(&reg);
        let stats = reg.frame_build_stats();
        assert_eq!(stats.poses_reused, 1, "only the untouched box is reused");
        assert_ne!(frame_bytes(&after).1, frame_bytes(&before).1);

        let mut fresh = AssetRegistry::empty();
        fresh.add_mesh(replacement, false).unwrap();
        fresh.add_mesh(rigid_lift("lift"), false).unwrap();
        assert_eq!(frame_bytes(&after), frame_bytes(&shot(&fresh)), "{rings}x{sectors}");
    }
}

#[test]
fn cached_poses_expire_and_stay_inside_the_budget() {
    let world = open_grid_world(4, 4);
    let ids = tube_ids(4);
    let mut reg = crowd_registry(4);
    let frame_tris = 4 * 4_000 + 12;
    assert_eq!(reg.pose_cache_tris(), 0);

    // Everything moving: the cache settles at the poses of the last POSE_KEEP_BUILDS + 1 builds
    // and stops allocating.
    let mut settled = 0;
    for b in 0..12usize {
        let times: Vec<f32> = (0..4).map(|i| 0.01 * b as f32 + 0.1 * i as f32).collect();
        let _ = reg.build_gpu_frame(&world, &crowd(&ids, &times, 0.01 * b as f32));
        assert_eq!(reg.frame_build_stats().poses_reused, 0);
        let held = reg.pose_cache_tris();
        assert!(held >= frame_tris && held <= (POSE_KEEP_BUILDS as usize + 2) * frame_tris, "build {b}: {held}");
        if b >= 6 {
            assert!(settled == 0 || held == settled, "build {b}: {held} after {settled}");
            settled = held;
        }
    }

    // A pose last used POSE_KEEP_BUILDS builds ago is still there; one build later it is not.
    let still = |reg: &AssetRegistry| {
        let _ = reg.build_gpu_frame(&world, &crowd(&ids, &[0.5; 4], 0.5));
        reg.frame_build_stats().poses_reused
    };
    for gap in [POSE_KEEP_BUILDS - 1, POSE_KEEP_BUILDS] {
        still(&reg);
        for _ in 0..gap {
            let _ = reg.build_gpu_frame(&world, &[]);
        }
        assert_eq!(still(&reg), if gap < POSE_KEEP_BUILDS { 5 } else { 0 }, "gap {gap}");
    }
    assert!(reg.pose_cache_tris() <= (POSE_KEEP_BUILDS as usize + 2) * frame_tris);

    // A budget smaller than one frame's poses: nothing is kept, and frames are still right.
    let reference = crowd_registry(4).build_gpu_frame(&world, &crowd(&ids, &[0.5; 4], 0.5));
    reg.set_mesh_pool_budget(10_000);
    for _ in 0..3 {
        let frame = reg.build_gpu_frame(&world, &crowd(&ids, &[0.5; 4], 0.5));
        assert_eq!(frame.tris.len(), reference.tris.len());
        assert!(reg.pose_cache_tris() <= 10_000, "{}", reg.pose_cache_tris());
    }
    // A budget of two frames keeps this build's poses and drops the spare buffers first.
    reg.set_mesh_pool_budget(2 * frame_tris);
    let times_of = |b: usize| -> Vec<f32> { (0..4).map(|i| 0.02 * b as f32 + 0.1 * i as f32).collect() };
    for b in 0..6usize {
        let _ = reg.build_gpu_frame(&world, &crowd(&ids, &times_of(b), 0.3));
        assert!(reg.pose_cache_tris() <= 2 * frame_tris, "build {b}: {}", reg.pose_cache_tris());
    }
    let _ = reg.build_gpu_frame(&world, &crowd(&ids, &times_of(5), 0.3));
    assert_eq!(reg.frame_build_stats().poses_reused, 5);
}

#[test]
fn a_recycled_frame_leaves_nothing_behind() {
    let world = open_grid_world(4, 4);
    let ids = tube_ids(6);
    let recycling = crowd_registry(6);
    let plain = crowd_registry(6);
    for b in 0..7usize {
        // 6 actors, then 1, then none, then all again.
        let shown = [6usize, 1, 0, 6, 2, 6, 0][b];
        let times: Vec<f32> = (0..6).map(|i| 0.03 * b as f32 + 0.1 * i as f32).collect();
        let mut placements = crowd(&ids[..shown], &times[..shown], 0.1 * b as f32);
        if shown == 0 {
            placements.clear();
        }
        // A tracked placement, so the frame carries motion keys and triangle orders as well.
        if let Some(p) = placements.first_mut() {
            p.motion_key = 77;
        }
        let a = recycling.build_gpu_frame(&world, &placements);
        let b_frame = plain.build_gpu_frame(&world, &placements);
        assert_eq!(a.nodes, b_frame.nodes, "build {b}");
        assert_eq!(a.tris, b_frame.tris, "build {b}");
        assert_eq!(a.instances, b_frame.instances, "build {b}");
        assert_eq!(a.instance_motion_keys, b_frame.instance_motion_keys, "build {b}");
        assert_eq!(a.deform_bvhs, b_frame.deform_bvhs, "build {b}");
        assert_eq!(a.emissive_lights, b_frame.emissive_lights, "build {b}");
        recycling.recycle_gpu_frame(a);
    }
    // A frame from elsewhere (hand-built, with a pool of its own or none) is accepted too.
    recycling.recycle_gpu_frame(MeshGpuFrame::new());
    recycling.recycle_gpu_frame(plain.build_gpu_frame(&world, &crowd(&ids, &[0.1; 6], 0.0)));
    let a = recycling.build_gpu_frame(&world, &crowd(&ids, &[0.7; 6], 0.2));
    let b = plain.build_gpu_frame(&world, &crowd(&ids, &[0.7; 6], 0.2));
    assert_eq!(frame_bytes(&a), frame_bytes(&b));
}

#[test]
fn the_pose_cache_holds_two_builds_of_poses_and_shrinks_with_the_scene() {
    let world = open_grid_world(4, 4);
    let ids = tube_ids(6);
    let reg = crowd_registry(6);
    let frame_tris = |tubes: usize| tubes * 4_000 + 12;
    // Everything moving: the poses of this build and the one before (which the next build poses
    // over), nothing more.
    for b in 0..8usize {
        let times: Vec<f32> = (0..6).map(|i| 0.01 * b as f32 + 0.1 * i as f32).collect();
        let _ = reg.build_gpu_frame(&world, &crowd(&ids, &times, 0.01 * b as f32));
        assert_eq!(reg.frame_build_stats().poses_reused, 0);
        let held = reg.pose_cache_tris();
        assert!(held <= 2 * frame_tris(6), "build {b}: {held}");
        if b > 0 {
            assert_eq!(held, 2 * frame_tris(6), "build {b}");
        }
    }
    // One actor left: a few builds later the cache holds two of its poses, not the crowd's.
    for b in 8..20usize {
        let _ = reg.build_gpu_frame(&world, &crowd(&ids[..1], &[0.01 * b as f32], 0.01 * b as f32));
    }
    assert_eq!(reg.pose_cache_tris(), 2 * frame_tris(1));
}

#[test]
fn building_frames_from_a_worker_of_another_rayon_pool_does_not_deadlock() {
    // A game that builds frames on its own rayon pool. While one build waits for its posing
    // threads it holds the registry's frame lock, so its thread must not start the build queued
    // behind it on the same registry.
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let world = open_grid_world(4, 4);
        let ids = tube_ids(8);
        let mut reg = crowd_registry(8);
        reg.set_pose_threads(4);
        let game_pool = rayon_core::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        game_pool.install(|| {
            rayon_core::scope(|s| {
                s.spawn(|_| {
                    let _ = reg.build_gpu_frame(&world, &crowd(&ids, &[0.9; 8], 0.4));
                });
                let times: Vec<f32> = (0..8).map(|i| 0.1 * i as f32).collect();
                let _ = reg.build_gpu_frame(&world, &crowd(&ids, &times, 0.2));
                assert!(reg.frame_build_stats().pose_threads > 1, "the first build poses in parallel");
            });
        });
        let _ = done.send(());
    });
    assert!(finished.recv_timeout(std::time::Duration::from_secs(120)).is_ok(), "the frame builds deadlocked");
}

/// `cargo test -p manifold-assets --release --test issues -- --ignored --nocapture issue_96_pose_pool::`
///
/// The case from the issue: 16 distinct poses of a 4,800-triangle skinned mesh per build, with
/// the frame dropped after each build (as before the change) and handed back for reuse.
#[test]
#[ignore]
fn sixteen_skinned_characters_build_time() {
    let world = open_grid_world(4, 4);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    for tangents in [false, true] {
        let chars: Vec<MeshAsset> = (0..16).map(|i| skinned_tube(&format!("char_{i}"), 41, 60, 24, tangents)).collect();
        assert_eq!(chars[0].rest_bvh.tris.len(), 4_800);
        for (label, threads, moving, recycle) in [
            ("1 thread", 1usize, true, false),
            ("2 threads", 2, true, false),
            ("4 threads", 4, true, false),
            ("8 threads", 8, true, false),
            ("auto", 0, true, false),
            ("1 thread, frame recycled", 1, true, true),
            ("4 threads, frame recycled", 4, true, true),
            ("8 threads, frame recycled", 8, true, true),
            ("auto, frame recycled", 0, true, true),
            ("auto, nobody moving", 0, false, false),
            ("auto, nobody moving, frame recycled", 0, false, true),
        ] {
            let mut reg = AssetRegistry::empty();
            for c in &chars {
                reg.add_mesh(c.clone(), false).unwrap();
            }
            reg.set_pose_threads(threads);
            let mut times_ms = Vec::new();
            let mut used = 0;
            for b in 0..400usize {
                let placements: Vec<MeshPlacement<'_>> = chars
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let t = if moving { b as f32 / 60.0 } else { 0.0 };
                        place(&c.id, (i % world.len()) as u32, t + i as f32 * 0.07)
                    })
                    .collect();
                let t0 = Instant::now();
                let frame = reg.build_gpu_frame(&world, &placements);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                std::hint::black_box(frame.instances.len());
                if recycle {
                    reg.recycle_gpu_frame(frame);
                } else {
                    drop(frame);
                }
                if b >= 40 {
                    times_ms.push(ms);
                }
                used = reg.frame_build_stats().pose_threads;
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            println!(
                "issue 96 bench, 16 x 4,800 triangles, tangents={tangents}, {label} (cores={cores}, used={used}): \
                 best {:.3} ms, median {:.3} ms per build",
                times_ms[0],
                times_ms[times_ms.len() / 2],
            );
        }
    }
}
