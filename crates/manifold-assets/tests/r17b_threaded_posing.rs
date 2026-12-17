//! R17b: threaded animated/skinned posing and per-clip skinned BVH topology refresh tests.

use std::time::Instant;

use manifold_assets::gltf_mesh::{MeshPart, MeshVertex, PartSurface, StaticTri};
use manifold_assets::math::{MAT4_IDENTITY, pack_rgba_f32, pack_rough_emit, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, CACHE_KEEP_BUILDS, ChannelValues, CoordSpace, MAX_SKIN_INFLUENCES,
    MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, MeshSkin, NO_MESH_TEX, POSE_PARALLEL_MIN_TRIS, PartBuilder,
    PartSkin, REFIT_MAX_AREA_GROWTH, Skin, TOPOLOGY_MAX_AGE_BUILDS, append_bvh_to_frame, build_bvh,
    load_gltf_bytes_with_options, refit_bvh_from, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::rng::Rng;
use manifold_core::world::{EdgeKind, LevelMeta, Pose, World};
use serde_json::{Value, json};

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

fn glb(json: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(json).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::new();
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    out
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Skinned tube with `curl` clip (90 deg total bend at t=1, duration 2.0).
fn skinned_tube(id: &str, rings: usize, sectors: usize, n_joints: usize) -> MeshAsset {
    let length = 4.0f32;
    let radius = 0.2f32;
    let mut vertices = Vec::with_capacity(rings * sectors);
    let mut tris = Vec::with_capacity((rings - 1) * sectors * 2);
    let mut joints_attr: Vec<[u16; MAX_SKIN_INFLUENCES]> = Vec::with_capacity(rings * sectors);
    let mut weights_attr: Vec<[f32; MAX_SKIN_INFLUENCES]> = Vec::with_capacity(rings * sectors);
    let color = [0.6, 0.7, 0.85, 1.0];
    let rgba = pack_rgba_f32(color);
    let rough_emit = pack_rough_emit(0.45, 0.0);

    for r in 0..rings {
        let frac = r as f32 / (rings - 1) as f32;
        let z = frac * length;
        let jf = frac * (n_joints - 1) as f32;
        let j0 = (jf.floor() as usize).min(n_joints - 1);
        let j1 = (j0 + 1).min(n_joints - 1);
        let w1 = jf - j0 as f32;
        let w0 = 1.0 - w1;
        for s in 0..sectors {
            let ang = (s as f32 / sectors as f32) * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            vertices.push(MeshVertex {
                pos: [radius * ca, radius * sa, z],
                normal: [ca, sa, 0.0],
                uv: [s as f32 / sectors as f32, frac],
                color,
            });
            joints_attr.push([j0 as u16, j1 as u16, 0, 0]);
            weights_attr.push([w0, w1, 0.0, 0.0]);
        }
    }
    for r in 0..(rings - 1) {
        for s in 0..sectors {
            let s1 = (s + 1) % sectors;
            let a = (r * sectors + s) as u32;
            let b = (r * sectors + s1) as u32;
            let c = ((r + 1) * sectors + s1) as u32;
            let d = ((r + 1) * sectors + s) as u32;
            tris.push(StaticTri {
                indices: [a, b, c],
                tex_layer: NO_MESH_TEX,
                rgba,
                rough_emit,
                metallic: 0.0,
                alpha_cutoff: 0.0,
            });
            tris.push(StaticTri {
                indices: [a, c, d],
                tex_layer: NO_MESH_TEX,
                rgba,
                rough_emit,
                metallic: 0.0,
                alpha_cutoff: 0.0,
            });
        }
    }
    let part = MeshPart { node_idx: 0, vertices, tris, surface: PartSurface::default() };

    let dz = length / (n_joints - 1) as f32;
    let q_step = quat_from_axis_angle([1.0, 0.0, 0.0], (90.0_f32 / n_joints as f32).to_radians());
    let mut nodes = Vec::with_capacity(n_joints);
    let mut ibms = Vec::with_capacity(n_joints);
    let mut channels = Vec::with_capacity(n_joints);
    for j in 0..n_joints {
        let parent = if j == 0 { None } else { Some(j - 1) };
        let tr = if j == 0 { [0.0; 3] } else { [0.0, 0.0, dz] };
        nodes.push(MeshNode::from_trs(format!("j{j}"), parent, tr, [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
        let mut ibm = MAT4_IDENTITY;
        ibm[3][2] = -(j as f32 * dz);
        ibms.push(ibm);
        channels.push(AnimChannel::linear(
            j,
            vec![0.0, 1.0, 2.0],
            ChannelValues::Rotation(vec![[0.0, 0.0, 0.0, 1.0], q_step, [0.0, 0.0, 0.0, 1.0]]),
        ));
    }
    let clip = AnimationClip::named("curl", 2.0, channels);
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![clip],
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

/// 4,000-triangle, 8-joint skinned tube.
fn small_tube(id: &str) -> MeshAsset {
    let mesh = skinned_tube(id, 51, 40, 8);
    assert_eq!(mesh.rest_bvh.tris.len(), 4_000);
    mesh
}

/// Two-bone arm fixture (flat strip, clip `bend` +90 deg about +x at t=1, duration 2.0).
fn two_bone_arm(id: &str) -> MeshAsset {
    let positions = floats(&[
        -0.1, 0.0, 0.0, 0.1, 0.0, 0.0, -0.1, 1.0, 0.0, 0.1, 1.0, 0.0, -0.1, 2.0, 0.0, 0.1, 2.0, 0.0,
    ]);
    let normals = floats(&[
        0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ]);
    let indices = u16s(&[0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]);
    let joints = u16s(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    let weights = floats(&[
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 0.0,
    ]);
    let ibm0 = MAT4_IDENTITY;
    let ibm1 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 1.0],
    ];
    let ibms = floats(&ibm0.iter().flatten().chain(ibm1.iter().flatten()).copied().collect::<Vec<_>>());
    let times = floats(&[0.0, 1.0, 2.0]);
    let q90 = quat_from_axis_angle([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2);
    let rots = floats(&[0.0, 0.0, 0.0, 1.0, q90[0], q90[1], q90[2], q90[3], 0.0, 0.0, 0.0, 1.0]);

    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut push_view = |data: &[u8]| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(data);
        let idx = views.len();
        views.push(json!({ "buffer": 0, "byteOffset": off, "byteLength": data.len() }));
        idx
    };
    let bv_pos = push_view(&positions);
    let bv_nrm = push_view(&normals);
    let bv_idx = push_view(&indices);
    let bv_j = push_view(&joints);
    let bv_w = push_view(&weights);
    let bv_ibm = push_view(&ibms);
    let bv_time = push_view(&times);
    let bv_rot = push_view(&rots);

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 2] }],
        "nodes": [
            { "name": "j0", "children": [1] },
            { "name": "j1", "translation": [0.0, 1.0, 0.0] },
            { "name": "arm_node", "mesh": 0, "skin": 0 }
        ],
        "meshes": [{
            "name": "arm",
            "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 4 }, "indices": 2 }]
        }],
        "skins": [{ "name": "arm_skin", "joints": [0, 1], "inverseBindMatrices": 5 }],
        "animations": [{
            "name": "bend",
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }],
            "samplers": [{ "input": 6, "output": 7, "interpolation": "LINEAR" }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": views,
        "accessors": [
            { "bufferView": bv_pos, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-0.1, 0.0, 0.0], "max": [0.1, 2.0, 0.0] },
            { "bufferView": bv_nrm, "componentType": 5126, "count": 6, "type": "VEC3" },
            { "bufferView": bv_idx, "componentType": 5123, "count": 12, "type": "SCALAR" },
            { "bufferView": bv_j, "componentType": 5123, "count": 6, "type": "VEC4" },
            { "bufferView": bv_w, "componentType": 5126, "count": 6, "type": "VEC4" },
            { "bufferView": bv_ibm, "componentType": 5126, "count": 2, "type": "MAT4" },
            { "bufferView": bv_time, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [2.0] },
            { "bufferView": bv_rot, "componentType": 5126, "count": 3, "type": "VEC4" }
        ]
    });
    load_gltf_bytes_with_options(id, &glb(&doc, &bin), &MeshImportOptions::real_scale().keep_origin()).unwrap()
}

/// Rigid two-clip node-animated box.
fn two_clip_rigid(id: &str) -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.5, 0.0);
    let id_q = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id_q, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], id_q, [1.0; 3]),
    ];
    let slide = |name: &str, p0: [f32; 3], p1: [f32; 3]| {
        AnimationClip::named(
            name,
            2.0,
            vec![AnimChannel::linear(
                1,
                vec![0.0, 1.0, 2.0],
                ChannelValues::Translation(vec![p0, p1, p0]),
            )],
        )
    };
    MeshAsset::finish_full(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![
            slide("lift", [0.0, 0.0, 0.0], [0.0, 0.0, 0.8]),
            slide("slide", [0.0, 0.0, 0.0], [0.8, 0.0, 0.0]),
        ],
        vec![],
        1.0,
    )
}

fn static_prop(id: &str, seed: u32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    let h = 0.4 + (seed % 5) as f32 * 0.1;
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, h], [0.8, 0.7, 0.6, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], vec![], 1.0)
}

fn flat_frame_bytes(frame: &MeshGpuFrame) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let flat = frame.to_flat();
    (
        bytemuck::cast_slice(&flat.nodes).to_vec(),
        bytemuck::cast_slice(&flat.tris).to_vec(),
        bytemuck::cast_slice(&flat.instances).to_vec(),
    )
}

#[test]
fn frames_are_identical_for_any_thread_count() {
    let world = open_grid_world(4, 4);
    let tube_ids: Vec<String> = (0..6).map(|i| format!("tube_{i}")).collect();
    let rigid_ids = ["rigid_0", "rigid_1"];
    let static_ids = ["prop_0", "prop_1"];

    // Build shared mesh templates once so every thread count receives the exact same assets.
    let tubes: Vec<MeshAsset> = tube_ids.iter().map(|id| small_tube(id)).collect();
    let rigids: Vec<MeshAsset> = rigid_ids.iter().map(|id| two_clip_rigid(id)).collect();
    let statics: Vec<MeshAsset> = static_ids.iter().enumerate().map(|(i, id)| static_prop(id, i as u32)).collect();

    // Seed 40 placements across the 10 meshes with varied clips and times.
    let mut rng = Rng::new(0x17B0_0001);
    struct Spec {
        mesh_id: String,
        cell: u32,
        x: f32,
        y: f32,
        yaw: f32,
        clip: usize,
        base_time: f32,
    }
    let mut specs = Vec::with_capacity(40);
    for i in 0..40usize {
        let (mesh_id, clip) = if i < 24 {
            (tube_ids[i % tube_ids.len()].clone(), 0)
        } else if i < 32 {
            (rigid_ids[i % rigid_ids.len()].to_string(), (rng.next_u64() % 2) as usize)
        } else {
            (static_ids[i % static_ids.len()].to_string(), 0)
        };
        let cell = (i % world.len()) as u32;
        let x = 0.25 + rng.f32() * 0.5;
        let y = 0.25 + rng.f32() * 0.5;
        let yaw = rng.f32() * std::f32::consts::TAU;
        // Distinct times on tubes so there are plenty of distinct poses (> 8) and >= POSE_PARALLEL_MIN_TRIS.
        let base_time = (i as f32) * 0.037 + rng.f32() * 0.01;
        specs.push(Spec { mesh_id, cell, x, y, yaw, clip, base_time });
    }
    let clips: Vec<usize> = specs.iter().map(|s| s.clip).collect();

    let mut baseline: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
    for &n_threads in &[1usize, 2, 3, 8] {
        let mut reg = AssetRegistry::empty();
        for m in &tubes {
            reg.add_mesh(m.clone(), false).unwrap();
        }
        for m in &rigids {
            reg.add_mesh(m.clone(), false).unwrap();
        }
        for m in &statics {
            reg.add_mesh(m.clone(), false).unwrap();
        }
        assert_eq!(reg.pose_threads(), 0);
        reg.set_pose_threads(n_threads);
        assert_eq!(reg.pose_threads(), n_threads);

        for b in 0..5usize {
            let dt = b as f32 * 0.05;
            let placements: Vec<MeshPlacement<'_>> = specs
                .iter()
                .map(|s| MeshPlacement {
                    mesh_id: &s.mesh_id,
                    pose: Pose::new(s.cell, s.x, s.y, s.yaw),
                    z_offset: 0.0,
                    scale: 0.25,
                    anim_time: s.base_time + dt,
                    ..MeshPlacement::default()
                })
                .collect();
            let frame = reg.build_gpu_frame_with_clips(&world, &placements, &clips);
            let stats = reg.frame_build_stats();
            assert!(stats.poses >= 8, "expected >= 8 distinct poses, got {}", stats.poses);
            assert!(stats.tail_tris >= POSE_PARALLEL_MIN_TRIS);
            if n_threads > 1 {
                assert_eq!(
                    stats.pose_threads,
                    n_threads.min(stats.poses),
                    "build {b} with n_threads={n_threads}: expected {} threads, got {}",
                    n_threads.min(stats.poses),
                    stats.pose_threads
                );
            } else {
                assert_eq!(stats.pose_threads, 1);
            }
            let bytes = flat_frame_bytes(&frame);
            if n_threads == 1 {
                baseline.push(bytes);
            } else {
                assert_eq!(
                    bytes.0, baseline[b].0,
                    "BVH node bytes differed on build {b} between 1 and {n_threads} threads"
                );
                assert_eq!(
                    bytes.1, baseline[b].1,
                    "triangle bytes differed on build {b} between 1 and {n_threads} threads"
                );
                assert_eq!(
                    bytes.2, baseline[b].2,
                    "instance bytes differed on build {b} between 1 and {n_threads} threads"
                );
            }
        }
    }
}

#[test]
fn topology_is_refreshed_every_30_builds() {
    assert_eq!(TOPOLOGY_MAX_AGE_BUILDS, 30);
    let world = open_grid_world(2, 2);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(small_tube("tube"), false).unwrap();

    for build in 1..=32u64 {
        let t = (build - 1) as f32 * 0.001;
        let placements = [MeshPlacement {
            mesh_id: "tube",
            pose: Pose::new(0, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 0.25,
            anim_time: t,
            ..MeshPlacement::default()
        }];
        let _frame = reg.build_gpu_frame(&world, &placements);
        let stats = reg.frame_build_stats();
        assert_eq!(stats.poses, 1);
        assert_eq!(stats.poses_rigid, 0);
        if build == 1 || build == 31 {
            assert_eq!(stats.poses_rebuilt, 1, "build {build} should rebuild topology");
            assert_eq!(stats.poses_refit, 0, "build {build} should not refit");
        } else {
            assert_eq!(stats.poses_refit, 1, "build {build} should refit");
            assert_eq!(stats.poses_rebuilt, 0, "build {build} should not rebuild");
        }
    }
}

#[test]
fn area_doubling_rebuilds_and_adopts() {
    let world = open_grid_world(2, 2);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(two_bone_arm("arm"), false).unwrap();

    let run = |reg: &AssetRegistry, t: f32| {
        let placements = [MeshPlacement {
            mesh_id: "arm",
            pose: Pose::new(0, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 1.0,
            anim_time: t,
            ..MeshPlacement::default()
        }];
        let _frame = reg.build_gpu_frame(&world, &placements);
        reg.frame_build_stats()
    };

    // Build 1 at t = 0: no topology yet -> rebuilt and adopted (flat strip half-area).
    let s1 = run(&reg, 0.0);
    assert_eq!(s1.poses_rebuilt, 1, "build 1 should rebuild and adopt flat topology");
    assert_eq!(s1.poses_refit, 0);

    // Build 2 at t = 0.5: 45-degree bend has ~4x half-area against build 1's flat topology -> rebuilt and adopted.
    let s2 = run(&reg, 0.5);
    assert_eq!(s2.poses_rebuilt, 1, "build 2 area growth > 2x should rebuild and adopt bent topology");
    assert_eq!(s2.poses_refit, 0);

    // Build 3 at t = 0.52: area ratio ~1 against build 2's adopted bent topology -> refit.
    let s3 = run(&reg, 0.52);
    assert_eq!(s3.poses_refit, 1, "build 3 should refit build 2's adopted topology");
    assert_eq!(s3.poses_rebuilt, 0);
}

#[test]
fn one_job_per_distinct_pose() {
    let world = open_grid_world(4, 4);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(small_tube("tube"), false).unwrap();

    let same_time: Vec<MeshPlacement<'_>> = (0..50usize)
        .map(|i| MeshPlacement {
            mesh_id: "tube",
            pose: Pose::new((i % world.len()) as u32, 0.5, 0.5, (i as f32) * 0.1),
            z_offset: 0.0,
            scale: 0.25,
            anim_time: 0.25,
            ..MeshPlacement::default()
        })
        .collect();
    let frame = reg.build_gpu_frame(&world, &same_time);
    let stats = reg.frame_build_stats();
    assert_eq!(stats.poses, 1);
    assert_eq!(stats.tail_bvhs, 1);
    assert!(frame.instances.len() >= 50);
    let first_root = frame.instances[0].meta[0];
    assert!(frame.instances.iter().all(|inst| inst.meta[0] == first_root), "all instances should share one bvh_root");

    // 3 distinct times -> 3 jobs.
    let times = [0.1f32, 0.2, 0.3];
    let three_times: Vec<MeshPlacement<'_>> = (0..30usize)
        .map(|i| MeshPlacement {
            mesh_id: "tube",
            pose: Pose::new((i % world.len()) as u32, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 0.25,
            anim_time: times[i % 3],
            ..MeshPlacement::default()
        })
        .collect();
    let _frame3 = reg.build_gpu_frame(&world, &three_times);
    let stats3 = reg.frame_build_stats();
    assert_eq!(stats3.poses, 3);
    assert_eq!(stats3.tail_bvhs, 3);
}

#[test]
fn first_job_of_a_clip_adopts() {
    let world = open_grid_world(2, 2);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(small_tube("tube"), false).unwrap();

    let placements = [
        MeshPlacement {
            mesh_id: "tube",
            pose: Pose::new(0, 0.4, 0.5, 0.0),
            z_offset: 0.0,
            scale: 0.25,
            anim_time: 0.05,
            ..MeshPlacement::default()
        },
        MeshPlacement {
            mesh_id: "tube",
            pose: Pose::new(1, 0.6, 0.5, 0.0),
            z_offset: 0.0,
            scale: 0.25,
            anim_time: 0.10,
            ..MeshPlacement::default()
        },
    ];

    // Build 1 (no topology yet): first job rebuilds and adopts; second refits from rest BVH.
    let _f1 = reg.build_gpu_frame(&world, &placements);
    let s1 = reg.frame_build_stats();
    assert_eq!(s1.poses, 2);
    assert_eq!(s1.poses_rebuilt, 1);
    assert_eq!(s1.poses_refit, 1);

    // Build 2 (later in the clip, so neither pose is taken from the pose cache): both refit the
    // topology adopted in build 1.
    let later = placements.clone().map(|p| MeshPlacement { anim_time: p.anim_time + 0.01, ..p });
    let _f2 = reg.build_gpu_frame(&world, &later);
    let s2 = reg.frame_build_stats();
    assert_eq!(s2.poses, 2);
    assert_eq!(s2.poses_rebuilt, 0);
    assert_eq!(s2.poses_refit, 2);
}

#[test]
fn unused_topologies_expire() {
    assert_eq!(CACHE_KEEP_BUILDS, 8);
    let world = open_grid_world(2, 2);
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(small_tube("tube"), false).unwrap();

    let placed = [MeshPlacement {
        mesh_id: "tube",
        pose: Pose::new(0, 0.5, 0.5, 0.0),
        z_offset: 0.0,
        scale: 0.25,
        anim_time: 0.05,
        ..MeshPlacement::default()
    }];

    // Build 1: placed (rebuilt, last_used = 1).
    let _ = reg.build_gpu_frame(&world, &placed);
    assert_eq!(reg.frame_build_stats().poses_rebuilt, 1);

    // Builds 2..=9: absent (dropped at the end of build 9 since 9 - 1 == CACHE_KEEP_BUILDS).
    for _ in 2..=9 {
        let _ = reg.build_gpu_frame(&world, &[]);
        assert_eq!(reg.frame_build_stats().poses, 0);
    }

    // Build 10: placed again -> missing topology, so rebuilt.
    let _ = reg.build_gpu_frame(&world, &placed);
    let s10 = reg.frame_build_stats();
    assert_eq!(s10.poses_rebuilt, 1);
    assert_eq!(s10.poses_refit, 0);
}

#[test]
fn rigid_animation_is_refit_like_skinned() {
    let world = open_grid_world(2, 2);
    let rigid = two_clip_rigid("rigid");
    let query = [(0usize, 0.1f32), (1, 0.35), (0, 0.7), (1, 0.9)];

    // Build the expected frame tail in placement order: the first pose of each clip is built with
    // the SAH (and becomes the clip's topology for later builds), the others refit the rest BVH.
    let mut expected = MeshGpuFrame::new();
    let mut expected_slices = Vec::with_capacity(query.len());
    for (i, &(clip, t)) in query.iter().enumerate() {
        let posed = rigid.posed_triangles(clip, t);
        let bvh = if query[..i].iter().any(|&(c, _)| c == clip) {
            refit_bvh_from(&rigid.rest_bvh, &posed, REFIT_MAX_AREA_GROWTH).expect("a slide keeps the root area")
        } else {
            build_bvh(&posed)
        };
        let first_tri = expected.tri_count() as u32;
        let tri_count = bvh.tris.len() as u32;
        let (root, node_count) = append_bvh_to_frame(&mut expected, &bvh);
        expected_slices.push((root, node_count, first_tri, tri_count));
    }

    let placements: Vec<MeshPlacement<'_>> = query
        .iter()
        .enumerate()
        .map(|(i, &(_, t))| MeshPlacement {
            mesh_id: "rigid",
            pose: Pose::new((i % world.len()) as u32, 0.5, 0.5, 0.0),
            z_offset: 0.0,
            scale: 0.5,
            anim_time: t,
            ..MeshPlacement::default()
        })
        .collect();
    let clips: Vec<usize> = query.iter().map(|&(c, _)| c).collect();

    for &n_threads in &[1usize, 8] {
        let mut reg = AssetRegistry::empty();
        reg.add_mesh(rigid.clone(), false).unwrap();
        reg.set_pose_threads(n_threads);
        let frame = reg.build_gpu_frame_with_clips(&world, &placements, &clips);
        let stats = reg.frame_build_stats();
        assert_eq!(stats.poses, query.len());
        assert_eq!(stats.poses_rigid, 0);
        assert_eq!(stats.poses_refit, 2);
        assert_eq!(stats.poses_rebuilt, 2);
        assert_eq!(frame.nodes, expected.nodes);
        assert_eq!(frame.tris, expected.tris);

        for (i, &(exp_root, exp_nodes, exp_tri, exp_tris)) in expected_slices.iter().enumerate() {
            let (node_base, tri_base) = frame.dynamic_base();
            let got_nodes = frame.node_slice(node_base + exp_root, exp_nodes).unwrap();
            let got_tris = frame.tri_slice(tri_base + exp_tri, exp_tris).unwrap();
            assert_eq!(got_nodes, expected.node_slice(exp_root, exp_nodes).unwrap(), "pose {i} nodes");
            assert_eq!(got_tris, expected.tri_slice(exp_tri, exp_tris).unwrap(), "pose {i} tris");
        }
    }
}

#[test]
#[ignore]
fn ten_skinned_characters_build_time() {
    let world = open_grid_world(4, 4);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let tubes: Vec<MeshAsset> = (0..10).map(|i| skinned_tube(&format!("char_{i}"), 101, 150, 24)).collect();
    let props: Vec<MeshAsset> = (0..20).map(|i| static_prop(&format!("prop_{i}"), i)).collect();
    assert_eq!(tubes[0].rest_bvh.tris.len(), 30_000);

    for &(label, threads_cfg) in &[("1 thread", 1usize), ("auto (0)", 0usize)] {
        let mut reg = AssetRegistry::empty();
        for t in &tubes {
            reg.add_mesh(t.clone(), false).unwrap();
        }
        for p in &props {
            reg.add_mesh(p.clone(), false).unwrap();
        }
        reg.set_pose_threads(threads_cfg);

        let mut times_ms = Vec::with_capacity(60);
        let mut total_refit = 0usize;
        let mut total_rebuilt = 0usize;
        let mut last_threads = 0usize;

        for b in 0..60usize {
            let mut placements = Vec::with_capacity(30);
            for (i, tube) in tubes.iter().enumerate() {
                placements.push(MeshPlacement {
                    mesh_id: &tube.id,
                    pose: Pose::new((i % world.len()) as u32, 0.5, 0.5, i as f32 * 0.3),
                    z_offset: 0.0,
                    scale: 0.25,
                    anim_time: (b as f32) * (1.0 / 60.0) + (i as f32) * 0.07,
                    ..MeshPlacement::default()
                });
            }
            for (i, prop) in props.iter().enumerate() {
                placements.push(MeshPlacement {
                    mesh_id: &prop.id,
                    pose: Pose::new(((i + 2) % world.len()) as u32, 0.3, 0.7, i as f32 * 0.2),
                    z_offset: 0.0,
                    scale: 1.0,
                    ..MeshPlacement::default()
                });
            }
            let t0 = Instant::now();
            let frame = reg.build_gpu_frame(&world, &placements);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            std::hint::black_box(frame.instances.len());
            times_ms.push(ms);
            let st = reg.frame_build_stats();
            total_refit += st.poses_refit;
            total_rebuilt += st.poses_rebuilt;
            last_threads = st.pose_threads;
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let median = times_ms[times_ms.len() / 2];
        let p95 = times_ms[(times_ms.len() * 95) / 100];
        let min = times_ms[0];
        let max = times_ms[times_ms.len() - 1];
        println!(
            "R17b bench [{label}] (available_parallelism={cores}, pose_threads={last_threads}): \
             median={median:.3} ms, p95={p95:.3} ms, min={min:.3} ms, max={max:.3} ms \
             (60 builds: poses_refit={total_refit}, poses_rebuilt={total_rebuilt})"
        );
    }
}
