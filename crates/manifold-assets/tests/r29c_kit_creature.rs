//! CPU tests for glTF skin/animation writing and the realism kit `creature` group (R29c).

use manifold_assets::math::{MAT4_IDENTITY, add3, mat4_mul, mat4_transform_point};
use manifold_assets::realism_kit::creature::{
    CREATURE_JOINTS, CreatureParams, build_creature, creature_scene, joint_world_matrices, pose_creature,
};
use manifold_assets::realism_kit::gltf_writer::{
    KitAnimation, KitChannel, KitMaterial, KitMesh, KitNode, KitPath, KitPrimitive, KitScene, KitSkin, write_glb,
};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into, group_rng};
use manifold_assets::{MeshImportOptions, load_gltf_bytes_with_options};
use manifold_core::Rng;
use std::collections::BTreeMap;
use std::time::Instant;

fn yup_to_kit(v: [f32; 3]) -> [f32; 3] {
    [v[2], v[0], v[1]]
}

fn kit_mat4_to_yup(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    const PERM: [usize; 4] = [1, 2, 0, 3];
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = m[PERM[c]][PERM[r]];
        }
    }
    out
}

fn pos_key(p: [f32; 3]) -> [u32; 3] {
    let norm = |v: f32| if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() };
    [norm(p[0]), norm(p[1]), norm(p[2])]
}

fn minimal_skinned_scene() -> KitScene {
    let mut scene = KitScene::new("tiny_skin");

    // 3-joint chain: 0 -> 1 -> 2 at (0,0,0), (0,0,1), (0,0,2).
    let mut n0 = KitNode::new("j0");
    n0.children.push(1);
    let mut n1 = KitNode::new("j1");
    n1.translation = [0.0, 0.0, 1.0];
    n1.children.push(2);
    let mut n2 = KitNode::new("j2");
    n2.translation = [0.0, 0.0, 1.0];
    let mut n_mesh = KitNode::new("mesh_node");
    n_mesh.mesh = Some(0);
    n_mesh.skin = Some(0);

    // 2-ring tube (triangle prism: 3 sides x 2 rings = 6 verts, 6 side tris).
    let mut prim = KitPrimitive::new(0);
    let pts = [
        [1.0, 0.0, 0.0],
        [-0.5, 0.866_025_4, 0.0],
        [-0.5, -0.866_025_4, 0.0],
        [1.0, 0.0, 2.0],
        [-0.5, 0.866_025_4, 2.0],
        [-0.5, -0.866_025_4, 2.0],
    ];
    for (i, &p) in pts.iter().enumerate() {
        prim.positions.push(p);
        let len = (p[0] * p[0] + p[1] * p[1]).sqrt();
        prim.normals.push([p[0] / len, p[1] / len, 0.0]);
        prim.uvs.push([(i % 3) as f32 / 3.0, if i < 3 { 0.0 } else { 1.0 }]);
    }
    prim.indices = vec![0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 2, 0, 3, 2, 3, 5];
    prim.joints = Some(vec![
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [1, 2, 0, 0],
        [1, 2, 0, 0],
        [1, 2, 0, 0],
    ]);
    prim.weights = Some(vec![
        [0.75, 0.25, 0.0, 0.0],
        [0.75, 0.25, 0.0, 0.0],
        [0.75, 0.25, 0.0, 0.0],
        [0.3, 0.7, 0.0, 0.0],
        [0.3, 0.7, 0.0, 0.0],
        [0.3, 0.7, 0.0, 0.0],
    ]);

    let t_mat = |tx: f32, ty: f32, tz: f32| {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [tx, ty, tz, 1.0],
        ]
    };
    scene.nodes = vec![n0, n1, n2, n_mesh];
    scene.roots = vec![0, 3];
    scene.meshes.push(KitMesh { name: "tube".to_string(), primitives: vec![prim] });
    scene.materials.push(KitMaterial::new("mat"));
    scene.skins.push(KitSkin {
        name: "skin0".to_string(),
        joints: vec![0, 1, 2],
        inverse_bind: vec![t_mat(0.0, 0.0, 0.0), t_mat(0.0, 0.0, -1.0), t_mat(0.0, 0.0, -2.0)],
        skeleton: Some(0),
    });
    let (s, c) = (0.25_f32).sin_cos();
    scene.animations.push(KitAnimation {
        name: "bend".to_string(),
        channels: vec![KitChannel {
            node: 1,
            path: KitPath::Rotation,
            times: vec![0.0, 0.5, 1.0],
            values: vec![[0.0, 0.0, 0.0, 1.0], [0.0, s, 0.0, c], [0.0, 0.0, 0.0, 1.0]],
        }],
    });
    scene
}

#[test]
fn writer_writes_valid_skins_and_animations() {
    let scene = minimal_skinned_scene();
    let glb = write_glb(&scene).expect("write_glb");
    gltf::Gltf::from_slice(&glb).expect("valid glTF");

    let (doc, buffers, _) = gltf::import_slice(&glb).expect("import_slice");
    let prim = doc.meshes().next().unwrap().primitives().next().unwrap();
    let reader = prim.reader(|b| Some(&buffers[b.index()]));
    let joints: Vec<[u16; 4]> = reader.read_joints(0).unwrap().into_u16().collect();
    let weights: Vec<[f32; 4]> = reader.read_weights(0).unwrap().into_f32().collect();
    assert_eq!(joints, *scene.meshes[0].primitives[0].joints.as_ref().unwrap());
    assert_eq!(weights, *scene.meshes[0].primitives[0].weights.as_ref().unwrap());

    let skin = doc.skins().next().unwrap();
    let sreader = skin.reader(|b| Some(&buffers[b.index()]));
    let ibms: Vec<[[f32; 4]; 4]> = sreader.read_inverse_bind_matrices().unwrap().collect();
    assert_eq!(ibms.len(), 3);
    for (got, &kit_m) in ibms.iter().zip(&scene.skins[0].inverse_bind) {
        let expected = kit_mat4_to_yup(kit_m);
        for c in 0..4 {
            for r in 0..4 {
                assert!((got[c][r] - expected[c][r]).abs() < 1.0e-6);
            }
        }
    }

    let anim = doc.animations().next().unwrap();
    let ch = anim.channels().next().unwrap();
    let creader = ch.reader(|b| Some(&buffers[b.index()]));
    let times: Vec<f32> = creader.read_inputs().unwrap().collect();
    assert_eq!(times, scene.animations[0].channels[0].times);
    let rots: Vec<[f32; 4]> = match creader.read_outputs().unwrap() {
        gltf::animation::util::ReadOutputs::Rotations(r) => r.into_f32().collect(),
        _ => panic!("expected rotation outputs"),
    };
    for (got, &kq) in rots.iter().zip(&scene.animations[0].channels[0].values) {
        let expected = [kq[1], kq[2], kq[0], kq[3]];
        for k in 0..4 {
            assert!((got[k] - expected[k]).abs() < 1.0e-6);
        }
    }
}

#[test]
fn writer_rejects_bad_skin_data() {
    // 1. Weight sum 0.5
    let mut s = minimal_skinned_scene();
    s.meshes[0].primitives[0].weights.as_mut().unwrap()[0] = [0.25, 0.25, 0.0, 0.0];
    assert!(write_glb(&s).is_err());

    // 2. Joint index >= joints.len()
    let mut s = minimal_skinned_scene();
    s.meshes[0].primitives[0].joints.as_mut().unwrap()[0] = [3, 0, 0, 0];
    assert!(write_glb(&s).is_err());

    // 3. Joints without weights
    let mut s = minimal_skinned_scene();
    s.meshes[0].primitives[0].weights = None;
    assert!(write_glb(&s).is_err());

    // 4. inverse_bind count mismatch
    let mut s = minimal_skinned_scene();
    s.skins[0].inverse_bind.pop();
    assert!(write_glb(&s).is_err());

    // 5. Repeated skin joint
    let mut s = minimal_skinned_scene();
    s.skins[0].joints[2] = 1;
    assert!(write_glb(&s).is_err());

    // 6. Non-increasing times
    let mut s = minimal_skinned_scene();
    s.animations[0].channels[0].times = vec![0.0, 0.5, 0.5];
    assert!(write_glb(&s).is_err());

    // 7. Rotation of length 0.5
    let mut s = minimal_skinned_scene();
    s.animations[0].channels[0].values[0] = [0.0, 0.0, 0.0, 0.5];
    assert!(write_glb(&s).is_err());

    // 8. Channel node out of range
    let mut s = minimal_skinned_scene();
    s.animations[0].channels[0].node = 99;
    assert!(write_glb(&s).is_err());

    // 9. Skinned mesh node with a translation
    let mut s = minimal_skinned_scene();
    s.nodes[3].translation = [1.0, 0.0, 0.0];
    assert!(write_glb(&s).is_err());
}

#[test]
fn creature_counts_and_closure() {
    let mut rng = group_rng(1, KitGroup::Creature);
    let params = CreatureParams::variant(KitProfile::Full, 0, &mut rng);
    let creature = build_creature(&params).expect("build Full creature 0");
    assert_eq!(creature.prim.indices.len() / 3, 30_720);
    assert_eq!(creature.bind_pos.len(), CREATURE_JOINTS);

    for tube in 0..5u8 {
        let mut edges: BTreeMap<([u32; 3], [u32; 3]), u32> = BTreeMap::new();
        for tri in creature.prim.indices.as_chunks::<3>().0 {
            let t0 = creature.tube_of_vertex[tri[0] as usize];
            if t0 != tube {
                continue;
            }
            assert_eq!(creature.tube_of_vertex[tri[1] as usize], tube);
            assert_eq!(creature.tube_of_vertex[tri[2] as usize], tube);
            let k = [
                pos_key(creature.prim.positions[tri[0] as usize]),
                pos_key(creature.prim.positions[tri[1] as usize]),
                pos_key(creature.prim.positions[tri[2] as usize]),
            ];
            for (a, b) in [(k[0], k[1]), (k[1], k[2]), (k[2], k[0])] {
                let e = if a <= b { (a, b) } else { (b, a) };
                *edges.entry(e).or_insert(0) += 1;
            }
        }
        assert!(!edges.is_empty(), "tube {tube} empty");
        assert!(edges.values().all(|&c| c == 2), "tube {tube} is not edge-manifold");
    }
}

#[test]
fn weights_are_normalised_and_local() {
    let mut rng = group_rng(1, KitGroup::Creature);
    let params = CreatureParams::variant(KitProfile::Quick, 0, &mut rng);
    let c = build_creature(&params).expect("build quick creature");
    let joints = c.prim.joints.as_ref().unwrap();
    let weights = c.prim.weights.as_ref().unwrap();

    let allowed = |tube: u8, j: u16| -> bool {
        match tube {
            0 => j <= 9,
            1 => matches!(j, 4 | 10 | 11 | 12),
            2 => matches!(j, 4 | 13 | 14 | 15),
            3 => matches!(j, 1 | 16 | 17 | 18),
            4 => matches!(j, 1 | 19 | 20 | 21),
            _ => false,
        }
    };

    for i in 0..c.prim.positions.len() {
        let js = joints[i];
        let ws = weights[i];
        let tube = c.tube_of_vertex[i];
        let mut nz = 0usize;
        let mut sum = 0.0f32;
        for k in 0..4 {
            sum += ws[k];
            if ws[k] > 0.0 {
                nz += 1;
                assert!(ws[k] >= 0.01, "vertex {i} weight {k} = {} < 0.01", ws[k]);
                assert!(allowed(tube, js[k]), "tube {tube} vertex {i} uses disallowed joint {}", js[k]);
            }
        }
        assert!((1..=4).contains(&nz));
        assert!((sum - 1.0).abs() < 1.0e-6, "vertex {i} weight sum {sum} != 1");
    }

    // All vertices of each body/leg ring share joints and weights.
    let stride_b = params.segments[0] as usize + 1;
    let body_rings = params.rings[0] as usize;
    for r in 0..body_rings {
        let base = r * stride_b;
        for k in 1..stride_b {
            assert_eq!(joints[base + k], joints[base]);
            assert_eq!(weights[base + k], weights[base]);
        }
    }
    let leg_stride = params.segments[1] as usize + 1;
    let leg_rings = params.rings[1] as usize;
    let mut off = body_rings * stride_b + 2;
    for _ in 0..4 {
        for r in 0..leg_rings {
            let base = off + r * leg_stride;
            for k in 1..leg_stride {
                assert_eq!(joints[base + k], joints[base]);
                assert_eq!(weights[base + k], weights[base]);
            }
        }
        off += leg_rings * leg_stride + 2;
    }
}

#[test]
fn bind_pose_is_the_rest_pose() {
    let mut rng = group_rng(1, KitGroup::Creature);
    let params = CreatureParams::variant(KitProfile::Quick, 0, &mut rng);
    let c = build_creature(&params).expect("build quick creature");
    let world = joint_world_matrices(&c, None);
    for (j, &w) in world.iter().enumerate() {
        let bp = c.bind_pos[j];
        let ibm = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-bp[0], -bp[1], -bp[2], 1.0],
        ];
        let prod = mat4_mul(&ibm, &w);
        for col in 0..4 {
            for row in 0..4 {
                assert!(
                    (prod[col][row] - MAT4_IDENTITY[col][row]).abs() < 1.0e-5,
                    "joint {j} ibm*world[{col}][{row}] = {}",
                    prod[col][row]
                );
            }
        }
    }
    let posed = pose_creature(&c, None);
    assert_eq!(posed.len(), c.prim.positions.len());
    for (p, &rest) in posed.iter().zip(&c.prim.positions) {
        for k in 0..3 {
            assert!((p[k] - rest[k]).abs() < 1.0e-5);
        }
    }
}

#[test]
fn walk_loops_and_lifts_each_foot_in_order() {
    let mut rng = group_rng(1, KitGroup::Creature);
    let params = CreatureParams::variant(KitProfile::Quick, 0, &mut rng);
    let c = build_creature(&params).expect("build quick creature");

    let p0 = pose_creature(&c, Some(0.0));
    let p_end = pose_creature(&c, Some(0.999_999));
    for (a, b) in p0.iter().zip(&p_end) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1.0e-3, "walk loop mismatch: {} vs {}", a[k], b[k]);
        }
    }

    // Legs in walk order: hl (foot 18), fl (foot 12), hr (foot 21), fr (foot 15).
    let foot_joints = [18usize, 12, 21, 15];
    let mut max_t = [0.0f32; 4];
    for (li, &fj) in foot_joints.iter().enumerate() {
        let foot_bind = c.bind_pos[fj];
        let toe_local = [0.08 * c.params.scale, 0.0, 0.035 * c.params.scale - foot_bind[2]];
        let mut lo_z = f32::INFINITY;
        let mut hi_z = f32::NEG_INFINITY;
        let mut best_t = 0.0f32;
        for s in 0..48u32 {
            let t = s as f32 / 48.0;
            let world = joint_world_matrices(&c, Some(t));
            let toe_world = mat4_transform_point(&world[fj], toe_local);
            lo_z = lo_z.min(toe_world[2]);
            if toe_world[2] > hi_z {
                hi_z = toe_world[2];
                best_t = t;
            }
        }
        assert!(hi_z - lo_z >= 0.04, "leg {li} toe lift {:.4} m < 0.04 m", hi_z - lo_z);
        max_t[li] = best_t;
    }

    for li in 0..4 {
        let next = (li + 1) % 4;
        let diff = (max_t[next] - max_t[li]).rem_euclid(1.0);
        assert!(
            (diff - 0.25).abs() <= 0.06,
            "leg {li} -> {next} lift spacing {diff:.3} not within 0.06 of 0.25 (max_t={max_t:?})"
        );
    }
}

#[test]
fn creature_files_import_and_carry_skin_data() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Creature] };
    let manifest = generate_into(&opts, &mut sink).expect("generate creatures");
    assert_eq!(manifest.meshes.len(), 2);

    let mut rng = group_rng(1, KitGroup::Creature);
    let import_opts = MeshImportOptions::real_scale().keep_origin();

    for (idx, entry) in manifest.meshes.iter().enumerate() {
        let params = CreatureParams::variant(KitProfile::Quick, idx as u32, &mut rng);
        let creature = build_creature(&params).expect("rebuild creature");

        let bytes = sink.files.get(&entry.file).expect("creature glb");
        gltf::Gltf::from_slice(bytes).expect("valid glTF");

        let (doc, buffers, _) = gltf::import_slice(bytes).expect("import_slice");
        assert_eq!(doc.skins().count(), 1);
        let skin = doc.skins().next().unwrap();
        assert_eq!(skin.joints().count(), CREATURE_JOINTS);
        let ibms: Vec<_> = skin.reader(|b| Some(&buffers[b.index()])).read_inverse_bind_matrices().unwrap().collect();
        assert_eq!(ibms.len(), CREATURE_JOINTS);

        assert_eq!(doc.animations().count(), 1);
        let anim = doc.animations().next().unwrap();
        assert_eq!(anim.name(), Some("walk"));
        let max_input = anim
            .channels()
            .filter_map(|c| c.reader(|b| Some(&buffers[b.index()])).read_inputs())
            .flatten()
            .fold(0.0_f32, f32::max);
        assert!((max_input - 1.0).abs() < 1.0e-6);

        let prim = doc.meshes().next().unwrap().primitives().next().unwrap();
        let reader = prim.reader(|b| Some(&buffers[b.index()]));
        let got_j: Vec<[u16; 4]> = reader.read_joints(0).unwrap().into_u16().collect();
        let got_w: Vec<[f32; 4]> = reader.read_weights(0).unwrap().into_f32().collect();
        assert_eq!(got_j, *creature.prim.joints.as_ref().unwrap());
        assert_eq!(got_w, *creature.prim.weights.as_ref().unwrap());

        // Import through today's importer.
        let asset = load_gltf_bytes_with_options(&entry.name, bytes, &import_opts).expect("import creature");
        assert_eq!(asset.rest_bvh.tris.len() as u64, entry.triangles);
        let walk = asset.animations.iter().find(|a| a.name == "walk").expect("walk clip");
        assert!((walk.duration - 1.0).abs() < 1.0e-5);
        assert_eq!(asset.parts.len(), 1);
        assert_eq!(asset.parts[0].vertices.len(), creature.prim.positions.len());
        for (v, &kp) in asset.parts[0].vertices.iter().zip(&creature.prim.positions) {
            let kit_v = yup_to_kit(v.pos);
            for k in 0..3 {
                assert!((kit_v[k] - kp[k]).abs() < 1.0e-6);
            }
        }
    }
}

#[test]
fn variants_differ_and_scale() {
    let mut rng = group_rng(1, KitGroup::Creature);
    let params: Vec<_> = (0..10u32).map(|i| CreatureParams::variant(KitProfile::Full, i, &mut rng)).collect();
    for i in 0..params.len() {
        for j in (i + 1)..params.len() {
            assert_ne!(params[i], params[j]);
        }
    }
    assert_eq!(params[0].scale, 1.0);
    assert_eq!(params[0].leg_length, 1.0);
    assert_eq!(params[0].girth, 1.0);
    assert_eq!(params[0].tail_length, 1.0);

    for (idx, p) in params.iter().enumerate() {
        let mut quick_p = p.clone();
        quick_p.rings = [24, 8];
        quick_p.segments = [12, 8];
        let c = build_creature(&quick_p).expect("build variant");
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        for pos in &c.prim.positions {
            min_x = min_x.min(pos[0]);
            max_x = max_x.max(pos[0]);
            min_z = min_z.min(pos[2]);
        }
        let norm_len = (max_x - min_x) / p.scale;
        if idx == 0 {
            assert!((norm_len - 2.10).abs() < 0.02, "variant 0 length {norm_len:.4} != 2.10");
        }
        assert!((1.85..=2.40).contains(&norm_len), "variant {idx} length/scale {norm_len:.4} out of [1.85, 2.40]");
        assert!(min_z.abs() <= 0.01, "variant {idx} lowest point {min_z:.4} not within 1 cm of z = 0");
    }
}

#[test]
fn creature_group_is_deterministic_and_seeded() {
    let opts = |seed| KitOptions { seed, profile: KitProfile::Quick, groups: vec![KitGroup::Creature] };
    let mut s1a = MemorySink::default();
    let _ = generate_into(&opts(7), &mut s1a).expect("seed 7a");
    let mut s1b = MemorySink::default();
    let _ = generate_into(&opts(7), &mut s1b).expect("seed 7b");
    assert_eq!(s1a.files, s1b.files);

    let mut s2 = MemorySink::default();
    let _ = generate_into(&opts(8), &mut s2).expect("seed 8");
    assert_ne!(s1a.files.get("meshes/kit_creature_00.glb"), s2.files.get("meshes/kit_creature_00.glb"));
    assert_ne!(s1a.files.get("meshes/kit_creature_01.glb"), s2.files.get("meshes/kit_creature_01.glb"));

    // Variant 0's geometry is unchanged across seeds (only texture changes).
    let mut r7 = group_rng(7, KitGroup::Creature);
    let mut r8 = group_rng(8, KitGroup::Creature);
    let c7 = build_creature(&CreatureParams::variant(KitProfile::Quick, 0, &mut r7)).unwrap();
    let c8 = build_creature(&CreatureParams::variant(KitProfile::Quick, 0, &mut r8)).unwrap();
    assert_eq!(c7.prim.positions, c8.prim.positions);
    assert_eq!(c7.prim.indices, c8.prim.indices);
}

#[test]
#[ignore]
fn pair_with_skin_import() {
    let mut sink = MemorySink::default();
    let opts = KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Creature] };
    let _ = generate_into(&opts, &mut sink).expect("generate quick creature");
    let bytes = sink.files.get("meshes/kit_creature_00.glb").expect("kit_creature_00.glb");
    let asset = load_gltf_bytes_with_options("kit_creature_00", bytes, &MeshImportOptions::real_scale().keep_origin())
        .expect("import creature");

    let mut rng = group_rng(1, KitGroup::Creature);
    let params = CreatureParams::variant(KitProfile::Quick, 0, &mut rng);
    let creature = build_creature(&params).expect("build creature 0");

    assert_eq!(asset.parts.len(), 1);
    for t in [0.25_f32, 0.6_f32] {
        let posed = asset.posed_triangles(0, t);
        assert_eq!(posed.len(), asset.parts[0].tris.len());
        let kit = pose_creature(&creature, Some(t));
        let mut max_err = 0.0_f32;
        for (k, tri) in asset.parts[0].tris.iter().enumerate() {
            let [i0, i1, i2] = tri.indices;
            let got = [posed[k].v0, add3(posed[k].v0, posed[k].e1), add3(posed[k].v0, posed[k].e2)];
            let exp = [kit[i0 as usize], kit[i1 as usize], kit[i2 as usize]];
            for v in 0..3 {
                for c in 0..3 {
                    let err = (got[v][c] - exp[v][c] * 0.5).abs();
                    max_err = max_err.max(err);
                }
            }
        }
        assert!(max_err <= 1.0e-3, "skin import mismatch at t={t}: max_err={max_err:.6} cells (> 1e-3)");
    }
}

#[test]
#[ignore]
fn full_pose_time() {
    let mut rng = Rng::new(1);
    let params = CreatureParams::variant(KitProfile::Full, 0, &mut rng);
    let c = build_creature(&params).expect("build full creature");
    let t0 = Instant::now();
    let iters = 20u32;
    let mut acc = 0.0f32;
    for i in 0..iters {
        let pts = pose_creature(&c, Some(i as f32 / iters as f32));
        acc += pts[0][0];
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    let scene = creature_scene(&c).expect("scene");
    let glb = write_glb(&scene).expect("glb");
    println!(
        "full_pose_time: {} tris, {:.2} MB glb, avg pose_creature = {:.3} ms (checksum {acc:.3})",
        c.prim.indices.len() / 3,
        glb.len() as f64 / 1_048_576.0,
        avg_ms
    );

    if let Ok(out_dir) = std::env::var("MANIFOLD_R29C_OUT") {
        let dir = std::path::PathBuf::from(out_dir);
        std::fs::create_dir_all(&dir).expect("mkdir out");
        // Write 8 orthographic x-z side views (256x128 each) plus a 4x2 contact sheet.
        let fw = 256usize;
        let fh = 128usize;
        let mut sheet = vec![24u8; (fw * 4) * (fh * 2) * 4];
        for px in sheet.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        for frame in 0..8usize {
            let t = frame as f32 / 8.0;
            let pts = pose_creature(&c, Some(t));
            let mut img = vec![24u8; fw * fh * 4];
            for px in img.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            // Ground line at z = 0.
            let gz = ((1.0 - (0.0 - (-0.15)) / 1.55) * (fh as f32 - 1.0)).round() as usize;
            if gz < fh {
                for x in 0..fw {
                    let o = (gz * fw + x) * 4;
                    img[o..o + 4].copy_from_slice(&[70, 70, 80, 255]);
                }
            }
            for (vi, &p) in pts.iter().enumerate() {
                let ux = ((p[0] + 1.4) / 2.8 * (fw as f32 - 1.0)).round() as isize;
                let uy = ((1.0 - (p[2] + 0.15) / 1.55) * (fh as f32 - 1.0)).round() as isize;
                if ux >= 0 && ux < fw as isize && uy >= 0 && uy < fh as isize {
                    let col: [u8; 4] = match c.tube_of_vertex[vi] {
                        0 => [215, 195, 165, 255], // body
                        1 => [100, 220, 120, 255], // fl green
                        2 => [235, 120, 100, 255], // fr red
                        3 => [100, 180, 240, 255], // hl blue
                        _ => [240, 210, 90, 255],  // hr yellow
                    };
                    let o = (uy as usize * fw + ux as usize) * 4;
                    img[o..o + 4].copy_from_slice(&col);
                }
            }
            let png = manifold_assets::realism_kit::maps::encode_png_rgba8(fw as u32, fh as u32, &img).unwrap();
            std::fs::write(dir.join(format!("walk_{frame:02}.png")), png).unwrap();

            let col_idx = frame % 4;
            let row_idx = frame / 4;
            for y in 0..fh {
                let src = &img[y * fw * 4..(y + 1) * fw * 4];
                let dst_y = row_idx * fh + y;
                let dst_x = col_idx * fw;
                let dst = &mut sheet[(dst_y * fw * 4 + dst_x) * 4..(dst_y * fw * 4 + dst_x + fw) * 4];
                dst.copy_from_slice(src);
            }
        }
        let sheet_png =
            manifold_assets::realism_kit::maps::encode_png_rgba8((fw * 4) as u32, (fh * 2) as u32, &sheet).unwrap();
        std::fs::write(dir.join("walk_sheet.png"), sheet_png).unwrap();
    }
}
