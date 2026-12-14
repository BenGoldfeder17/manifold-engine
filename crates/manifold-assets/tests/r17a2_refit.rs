//! R17a2: BVH triangle-order tracking, fast bottom-up refit, area-growth fallback, and cost tests.

use std::time::Instant;

use bytemuck::Zeroable;
use manifold_assets::bvh::make_gpu_mesh_inst;
use manifold_assets::gltf_mesh::{MeshPart, MeshVertex, PartSurface, StaticTri};
use manifold_assets::math::{MAT4_IDENTITY, pack_rgba_f32, pack_rough_emit, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, BuiltBvh, ChannelValues, CoordSpace, GpuMeshTri, MAX_SKIN_INFLUENCES, MeshAsset,
    MeshGpuFrame, MeshImportOptions, MeshNode, MeshSkin, NO_MESH_TEX, PartBuilder, PartSkin, REFIT_MAX_AREA_GROWTH,
    Skin, append_bvh_to_frame, build_bvh, cpu_ray_mesh_in_cell, load_gltf_bytes_with_options, refit_bvh,
    refit_bvh_from,
};
use manifold_core::rng::Rng;
use serde_json::{Value, json};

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

fn random_tris(n: usize, seed: u64) -> Vec<GpuMeshTri> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let v0 = [rng.f32() * 4.0 - 2.0, rng.f32() * 4.0 - 2.0, rng.f32() * 4.0 - 2.0];
        let e1 = [rng.f32() * 0.4 - 0.2, rng.f32() * 0.4 - 0.2, rng.f32() * 0.4 - 0.2];
        let e2 = [rng.f32() * 0.4 - 0.2, rng.f32() * 0.4 - 0.2, rng.f32() * 0.4 - 0.2];
        out.push(GpuMeshTri {
            v0,
            tex_layer: NO_MESH_TEX,
            e1,
            rgba: 0xFF00_0000 | (k as u32 & 0x00FF_FFFF),
            e2,
            ..GpuMeshTri::zeroed()
        });
    }
    out
}

fn jitter_tris(src: &[GpuMeshTri], max_delta: f32, seed: u64) -> Vec<GpuMeshTri> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(src.len());
    for t in src {
        let mut dj = || (rng.f32() * 2.0 - 1.0) * max_delta;
        let v0 = [t.v0[0] + dj(), t.v0[1] + dj(), t.v0[2] + dj()];
        let v1 = [t.v0[0] + t.e1[0] + dj(), t.v0[1] + t.e1[1] + dj(), t.v0[2] + t.e1[2] + dj()];
        let v2 = [t.v0[0] + t.e2[0] + dj(), t.v0[1] + t.e2[1] + dj(), t.v0[2] + t.e2[2] + dj()];
        out.push(GpuMeshTri {
            v0,
            e1: [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]],
            e2: [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]],
            ..*t
        });
    }
    out
}

fn aabb_contains(outer_lo: [f32; 3], outer_hi: [f32; 3], inner_lo: [f32; 3], inner_hi: [f32; 3]) -> bool {
    (0..3).all(|k| outer_lo[k] <= inner_lo[k] + 1.0e-6 && outer_hi[k] + 1.0e-6 >= inner_hi[k])
}

/// Two-bone arm fixture (flat strip, clip `bend` +90 deg about +x at t=1, duration 2.0).
fn two_bone_arm() -> MeshAsset {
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
    load_gltf_bytes_with_options("arm", &glb(&doc, &bin), &MeshImportOptions::real_scale().keep_origin()).unwrap()
}

/// Two-clip rigid node-animated mesh (from `anim_clips.rs`).
fn two_clip_rigid() -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.5, 0.0);
    let id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], id, [1.0; 3]),
    ];
    let hold = |name: &str, t: [f32; 3]| {
        AnimationClip::named(
            name,
            1.0,
            vec![AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![t, t]))],
        )
    };
    MeshAsset::finish_full(
        "two_clip",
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

/// 15,000-vertex, ~30,000-triangle skinned tube with 24 joints and `curl` clip (3.75 deg/joint = 90 deg at t=1).
fn skinned_tube() -> MeshAsset {
    let rings = 100usize;
    let sectors = 150usize;
    let n_joints = 24usize;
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
    let q_step = quat_from_axis_angle([1.0, 0.0, 0.0], 3.75_f32.to_radians());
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
        "curl_tube",
        "bench",
        "bench",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![clip],
        vec![],
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_skin(MeshSkin {
        skins: vec![Skin { name: "tube_skin".into(), joints: (0..n_joints).collect(), inverse_bind: ibms }],
        parts: vec![Some(PartSkin { skin: 0, joints: joints_attr, weights: weights_attr })],
        notes: vec![],
    })
    .expect("attach tube skin")
}

#[test]
fn build_reports_its_triangle_order() {
    let empty = build_bvh(&[]);
    assert!(empty.order.is_empty());
    assert_eq!(empty.root_half_area(), 0.0);

    let input = random_tris(1_000, 0x17A2_0001);
    let b = build_bvh(&input);
    assert_eq!(b.order.len(), 1_000);
    assert_eq!(b.tris.len(), 1_000);
    let mut seen = vec![false; 1_000];
    for (k, &orig) in b.order.iter().enumerate() {
        let i = orig as usize;
        assert!(i < 1_000 && !seen[i], "order must be a permutation of 0..1000");
        seen[i] = true;
        assert_eq!(b.tris[k], input[i]);
    }
}

#[test]
fn refit_of_the_build_pose_is_the_build() {
    let input = random_tris(1_000, 0x17A2_0002);
    let b = build_bvh(&input);
    let refit = refit_bvh_from(&b, &input, 2.0).expect("refit of build pose succeeds");
    assert_eq!(refit.nodes, b.nodes);
    assert_eq!(refit.tris, b.tris);
    assert_eq!(refit.order, b.order);
    assert_eq!(refit.aabb_min, b.aabb_min);
    assert_eq!(refit.aabb_max, b.aabb_max);
}

#[test]
fn refit_bounds_every_triangle() {
    let input = random_tris(1_000, 0x17A2_0003);
    let orig = build_bvh(&input);
    let posed = jitter_tris(&input, 0.3, 0x17A2_0004);
    let mut b = orig.clone();
    assert!(refit_bvh(&mut b, &posed));

    assert_eq!(b.aabb_min, b.nodes[0].aabb_min);
    assert_eq!(b.aabb_max, b.nodes[0].aabb_max);
    for (i, (n, o)) in b.nodes.iter().zip(&orig.nodes).enumerate() {
        assert_eq!(n.leaf_info, o.leaf_info);
        assert_eq!(n.miss_skip, o.miss_skip);
        let count = n.leaf_info >> 24;
        if count > 0 {
            let first = (n.leaf_info & 0x00FF_FFFF) as usize;
            for t in &b.tris[first..first + count as usize] {
                let (tlo, thi) = t.aabb();
                assert!(aabb_contains(n.aabb_min, n.aabb_max, tlo, thi), "leaf {i} box misses triangle");
            }
        } else {
            let left = i + 1;
            let right = b.nodes[left].miss_skip as usize;
            assert!(aabb_contains(n.aabb_min, n.aabb_max, b.nodes[left].aabb_min, b.nodes[left].aabb_max));
            assert!(aabb_contains(n.aabb_min, n.aabb_max, b.nodes[right].aabb_min, b.nodes[right].aabb_max));
        }
    }
}

#[test]
fn refit_and_rebuild_hit_the_same_surfaces() {
    let input = random_tris(1_000, 0x17A2_0005);
    let orig = build_bvh(&input);
    let posed = jitter_tris(&input, 0.3, 0x17A2_0006);
    let refit = refit_bvh_from(&orig, &posed, f32::INFINITY).expect("refit");
    let rebuilt = build_bvh(&posed);

    let make_frame = |bvh: &BuiltBvh| -> MeshGpuFrame {
        let mut f = MeshGpuFrame::new();
        let ft = f.tri_count() as u32;
        let (root, count) = append_bvh_to_frame(&mut f, bvh);
        f.instances.push(make_gpu_mesh_inst(
            0,
            [0.5, 0.5, 0.5],
            0.0,
            0.2,
            false,
            root,
            count,
            ft,
            bvh.aabb_min,
            bvh.aabb_max,
            0,
            0,
        ));
        f
    };
    let f_refit = make_frame(&refit);
    let f_rebuilt = make_frame(&rebuilt);

    let mut rng = Rng::new(0x17A2_0007);
    let mut hits = 0usize;
    for _ in 0..5_000 {
        let o = [rng.f32(), rng.f32(), rng.f32()];
        let mut d = [rng.f32() * 2.0 - 1.0, rng.f32() * 2.0 - 1.0, rng.f32() * 2.0 - 1.0];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1.0e-6);
        d = [d[0] / len, d[1] / len, d[2] / len];
        let a = cpu_ray_mesh_in_cell(&f_refit, 0, o, d, 10.0);
        let b = cpu_ray_mesh_in_cell(&f_rebuilt, 0, o, d, 10.0);
        match (a, b) {
            (None, None) => {}
            (Some(ha), Some(hb)) => {
                hits += 1;
                assert!((ha.t - hb.t).abs() < 1.0e-6, "t mismatch: {} vs {}", ha.t, hb.t);
                let ta = f_refit.tri(ha.tri_idx).unwrap();
                let tb = f_rebuilt.tri(hb.tri_idx).unwrap();
                if ta.v0 != tb.v0 || ta.e1 != tb.e1 || ta.e2 != tb.e2 {
                    // Only accept a different triangle on an exact distance tie.
                    assert_eq!(ha.t, hb.t, "different triangles without exact tie");
                }
            }
            _ => panic!("hit/miss mismatch: refit={a:?} vs rebuilt={b:?}"),
        }
    }
    assert!(hits > 500, "expected plenty of ray hits, got {hits}");
}

#[test]
fn refit_refuses_what_it_cannot_do() {
    let input = random_tris(64, 0x17A2_0008);
    let orig = build_bvh(&input);

    // Wrong triangle count -> false, unchanged.
    let mut copy = orig.clone();
    assert!(!refit_bvh(&mut copy, &input[..63]));
    assert_eq!(copy.nodes, orig.nodes);
    assert_eq!(copy.tris, orig.tris);

    // Empty BVH -> false.
    let mut empty = BuiltBvh::empty();
    assert!(!refit_bvh(&mut empty, &[]));
    assert!(refit_bvh_from(&empty, &[], 2.0).is_none());

    // Uniform scale k scales root surface area by k^2.
    let scaled = |factor: f32| -> Vec<GpuMeshTri> {
        input
            .iter()
            .map(|t| GpuMeshTri {
                v0: [t.v0[0] * factor, t.v0[1] * factor, t.v0[2] * factor],
                e1: [t.e1[0] * factor, t.e1[1] * factor, t.e1[2] * factor],
                e2: [t.e2[0] * factor, t.e2[1] * factor, t.e2[2] * factor],
                ..*t
            })
            .collect()
    };
    // sqrt(2.5) -> area ~2.5x > 2.0 -> None.
    let big = scaled(2.5_f32.sqrt());
    assert!(refit_bvh_from(&orig, &big, REFIT_MAX_AREA_GROWTH).is_none());
    // sqrt(1.5) -> area ~1.5x <= 2.0 -> Some.
    let ok = scaled(1.5_f32.sqrt());
    assert!(refit_bvh_from(&orig, &ok, REFIT_MAX_AREA_GROWTH).is_some());
}

#[test]
fn skinned_poses_refit_and_extreme_poses_rebuild() {
    let arm = two_bone_arm();
    let bend = arm.clip_index("bend").expect("bend clip");
    let rest_area = arm.rest_bvh.root_half_area();
    assert!(rest_area > 0.0);

    // Small bend t = 0.05 (4.5 deg): area ratio < 2.0 -> refits rest_bvh.
    let posed_small = arm.posed_triangles(bend, 0.05);
    let probe_small = refit_bvh_from(&arm.rest_bvh, &posed_small, f32::INFINITY).unwrap();
    let ratio_small = probe_small.root_half_area() / rest_area;
    assert!(
        ratio_small > 1.0 && ratio_small < REFIT_MAX_AREA_GROWTH,
        "expected small bend area ratio in (1, 2), got {ratio_small}"
    );
    let bvh_small = arm.pose_bvh_clip(bend, 0.05);
    let leaf_skip = |b: &BuiltBvh| -> Vec<(u32, u32)> { b.nodes.iter().map(|n| (n.leaf_info, n.miss_skip)).collect() };
    assert_eq!(leaf_skip(&bvh_small), leaf_skip(&arm.rest_bvh), "small bend must refit rest_bvh");
    for (k, &orig) in arm.rest_bvh.order.iter().enumerate() {
        assert_eq!(bvh_small.tris[k], posed_small[orig as usize]);
    }

    // Large bend t = 0.5 (45 deg): area ratio > 2.0 -> rebuilds with SAH.
    let posed_big = arm.posed_triangles(bend, 0.5);
    let probe_big = refit_bvh_from(&arm.rest_bvh, &posed_big, f32::INFINITY).unwrap();
    let ratio_big = probe_big.root_half_area() / rest_area;
    assert!(ratio_big > REFIT_MAX_AREA_GROWTH, "expected 45-deg bend area ratio > 2, got {ratio_big}");
    let bvh_big = arm.pose_bvh_clip(bend, 0.5);
    let rebuilt_big = build_bvh(&posed_big);
    assert_eq!(bvh_big.nodes, rebuilt_big.nodes, "extreme bend must rebuild with SAH");
    assert_eq!(bvh_big.tris, rebuilt_big.tris);
}

#[test]
fn rigid_animation_is_still_rebuilt() {
    let m = two_clip_rigid();
    assert!(!m.is_skinned());
    let rest_expected = build_bvh(&m.posed_triangles(0, 0.0));
    assert_eq!(m.rest_bvh.nodes, rest_expected.nodes);
    assert_eq!(m.rest_bvh.tris, rest_expected.tris);
    for (c, t) in [(0, 0.1), (0, 0.7), (1, 0.25), (1, 0.9)] {
        let got = m.pose_bvh_clip(c, t);
        let want = build_bvh(&m.posed_triangles(c, t));
        assert_eq!(got.nodes, want.nodes);
        assert_eq!(got.tris, want.tris);
    }
}

#[test]
#[ignore = "timing benchmark; run with --release -- --ignored --nocapture"]
fn refit_vs_rebuild_cost() {
    let tube = skinned_tube();
    let mut ms_rebuild = Vec::with_capacity(20);
    let mut ms_refit = Vec::with_capacity(20);
    let mut default_rebuilds = 0usize;

    for k in 0..20 {
        let t = (k as f32 + 1.0) / 20.0; // 0.05..=1.0
        let t0 = Instant::now();
        let posed = tube.posed_triangles(0, t);
        let built = build_bvh(&posed);
        ms_rebuild.push(t0.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(&built);

        let t1 = Instant::now();
        let posed2 = tube.posed_triangles(0, t);
        let refit = refit_bvh_from(&tube.rest_bvh, &posed2, f32::INFINITY).unwrap();
        ms_refit.push(t1.elapsed().as_secs_f64() * 1000.0);
        if refit.root_half_area() > REFIT_MAX_AREA_GROWTH * tube.rest_bvh.root_half_area() {
            default_rebuilds += 1;
        }
        std::hint::black_box(&refit);
    }
    ms_rebuild.sort_by(f64::total_cmp);
    ms_refit.sort_by(f64::total_cmp);
    eprintln!(
        "R17a2 refit_vs_rebuild_cost (15,000 verts, {} tris, 24 joints, 20 poses of curl):",
        tube.rest_bvh.tris.len()
    );
    eprintln!("  posed_triangles + build_bvh     : median {:.3} ms", ms_rebuild[10]);
    eprintln!("  posed_triangles + refit_bvh_from: median {:.3} ms", ms_refit[10]);
    eprintln!("  default area-growth rule (2.0x) would rebuild {default_rebuilds}/20 poses");
}
