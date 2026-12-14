//! R17a1: glTF skin import and linear-blend skinning tests.

use std::time::Instant;

use manifold_assets::gltf_mesh::{MeshPart, MeshVertex, PartSurface, StaticTri};
use manifold_assets::math::{MAT4_IDENTITY, Mat4, pack_rgba_f32, pack_rough_emit, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, ImportLimits, MAX_SKIN_INFLUENCES, MeshAsset,
    MeshImportOptions, MeshNode, MeshSkin, NO_MESH_TEX, PartBuilder, PartSkin, Skin, cpu_ray_mesh_in_cell,
    load_gltf_bytes_with_options, load_gltf_bytes_with_options_and_limits, starter::MeshPlacement,
};
use manifold_core::WorldBuilder;
use manifold_core::consts::{CEIL, mat};
use manifold_core::world::{LevelMeta, Pose};
use serde_json::{Value, json};

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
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

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Options for customising the two-bone arm GLB fixture across tests.
#[derive(Clone)]
struct ArmSpec {
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    mesh_node_translation: Option<[f32; 3]>,
    mesh_node_scale: Option<[f32; 3]>,
    attach_skin: bool,
    include_joints_1: bool,
    include_stretch_clip: bool,
    ibms: Vec<Mat4>,
    joints_component_type: u32,
    weights_component_type: u32,
    weights_normalized: Option<bool>,
    joints_count_override: Option<usize>,
}

impl Default for ArmSpec {
    fn default() -> Self {
        let ibm0 = MAT4_IDENTITY;
        let ibm1 = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 1.0],
        ];
        Self {
            joints: vec![
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
            ],
            weights: vec![
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
            mesh_node_translation: None,
            mesh_node_scale: None,
            attach_skin: true,
            include_joints_1: false,
            include_stretch_clip: false,
            ibms: vec![ibm0, ibm1],
            joints_component_type: 5123,  // UNSIGNED_SHORT
            weights_component_type: 5126, // FLOAT
            weights_normalized: None,
            joints_count_override: None,
        }
    }
}

fn build_arm_glb(spec: &ArmSpec) -> Vec<u8> {
    let positions = floats(&[
        -0.1, 0.0, 0.0, // v0
        0.1, 0.0, 0.0, // v1
        -0.1, 1.0, 0.0, // v2
        0.1, 1.0, 0.0, // v3
        -0.1, 2.0, 0.0, // v4
        0.1, 2.0, 0.0, // v5
    ]);
    let normals = floats(&[
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0,
    ]);
    let indices = u16s(&[0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]);
    let joints_bytes = if spec.joints_component_type == 5126 {
        floats(&spec.joints.iter().flat_map(|j| j.map(|v| v as f32)).collect::<Vec<_>>())
    } else {
        u16s(&spec.joints.iter().flat_map(|j| *j).collect::<Vec<_>>())
    };
    let weights_bytes = if spec.weights_component_type == 5121 {
        spec.weights.iter().flat_map(|w| w.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)).collect::<Vec<_>>()
    } else {
        floats(&spec.weights.iter().flat_map(|w| *w).collect::<Vec<_>>())
    };
    let ibm_floats: Vec<f32> = spec.ibms.iter().flat_map(|m| m.iter().flatten().copied()).collect();
    let ibm_bytes = floats(&ibm_floats);
    let times = floats(&[0.0, 1.0, 2.0]);
    let q90 = quat_from_axis_angle([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2);
    let rots = floats(&[0.0, 0.0, 0.0, 1.0, q90[0], q90[1], q90[2], q90[3], 0.0, 0.0, 0.0, 1.0]);
    let stretch_t = floats(&[0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.0]);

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
    let bv_j = push_view(&joints_bytes);
    let bv_w = push_view(&weights_bytes);
    let bv_ibm = push_view(&ibm_bytes);
    let bv_time = push_view(&times);
    let bv_rot = push_view(&rots);
    let bv_stretch = push_view(&stretch_t);

    let mut w_acc = json!({
        "bufferView": bv_w,
        "componentType": spec.weights_component_type,
        "count": spec.weights.len(),
        "type": "VEC4"
    });
    if let Some(norm) = spec.weights_normalized {
        w_acc["normalized"] = json!(norm);
    }

    let accessors = vec![
        json!({ "bufferView": bv_pos, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-0.1, 0.0, 0.0], "max": [0.1, 2.0, 0.0] }),
        json!({ "bufferView": bv_nrm, "componentType": 5126, "count": 6, "type": "VEC3" }),
        json!({ "bufferView": bv_idx, "componentType": 5123, "count": 12, "type": "SCALAR" }),
        json!({ "bufferView": bv_j, "componentType": spec.joints_component_type, "count": spec.joints_count_override.unwrap_or(spec.joints.len()), "type": "VEC4" }),
        w_acc,
        json!({ "bufferView": bv_ibm, "componentType": 5126, "count": spec.ibms.len(), "type": "MAT4" }),
        json!({ "bufferView": bv_time, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [2.0] }),
        json!({ "bufferView": bv_rot, "componentType": 5126, "count": 3, "type": "VEC4" }),
        json!({ "bufferView": bv_stretch, "componentType": 5126, "count": 3, "type": "VEC3" }),
    ];

    let mut attrs = json!({ "POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 4 });
    if spec.include_joints_1 {
        attrs["JOINTS_1"] = json!(3);
        attrs["WEIGHTS_1"] = json!(4);
    }

    let mut mesh_node = json!({ "name": "arm_mesh_node", "mesh": 0 });
    if spec.attach_skin {
        mesh_node["skin"] = json!(0);
    }
    if let Some(t) = spec.mesh_node_translation {
        mesh_node["translation"] = json!(t);
    }
    if let Some(s) = spec.mesh_node_scale {
        mesh_node["scale"] = json!(s);
    }

    let mut anims = vec![json!({
        "name": "bend",
        "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }],
        "samplers": [{ "input": 6, "output": 7, "interpolation": "LINEAR" }]
    })];
    if spec.include_stretch_clip {
        anims.push(json!({
            "name": "stretch",
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "translation" } }],
            "samplers": [{ "input": 6, "output": 8, "interpolation": "LINEAR" }]
        }));
    }

    let mut doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 2] }],
        "nodes": [
            { "name": "j0", "children": [1] },
            { "name": "j1", "translation": [0.0, 1.0, 0.0] },
            mesh_node
        ],
        "meshes": [{
            "name": "arm_strip",
            "primitives": [{ "attributes": attrs, "indices": 2 }]
        }],
        "animations": anims,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": views,
        "accessors": accessors
    });
    if spec.attach_skin {
        doc["skins"] = json!([{
            "name": "arm_skin",
            "joints": [0, 1],
            "inverseBindMatrices": 5
        }]);
    }
    glb(&doc, &bin)
}

#[test]
fn two_bone_arm_bends_with_its_joints() {
    let bytes = build_arm_glb(&ArmSpec::default());
    let opts = MeshImportOptions::real_scale().keep_origin();
    let asset = load_gltf_bytes_with_options("arm", &bytes, &opts).expect("import arm");
    assert!(asset.is_skinned());
    assert!(asset.skin.as_ref().unwrap().notes.is_empty());

    // Bind positions of triangle 3 = (v2, v5, v4) and triangle 0 = (v0, v1, v3).
    // At t = 0: every posed vertex equals authored_to_local(bind).
    let tris0 = asset.posed_triangles(0, 0.0);
    assert_eq!(tris0.len(), 4);
    let t0_v0 = tris0[0].v0;
    let t0_v1 = [
        tris0[0].v0[0] + tris0[0].e1[0],
        tris0[0].v0[1] + tris0[0].e1[1],
        tris0[0].v0[2] + tris0[0].e1[2],
    ];
    let t0_v3 = [
        tris0[0].v0[0] + tris0[0].e2[0],
        tris0[0].v0[1] + tris0[0].e2[1],
        tris0[0].v0[2] + tris0[0].e2[2],
    ];
    assert!(dist3(t0_v0, asset.authored_to_local([-0.1, 0.0, 0.0])) < 1.0e-5);
    assert!(dist3(t0_v1, asset.authored_to_local([0.1, 0.0, 0.0])) < 1.0e-5);
    assert!(dist3(t0_v3, asset.authored_to_local([0.1, 1.0, 0.0])) < 1.0e-5);

    let t3_v4 = [
        tris0[3].v0[0] + tris0[3].e2[0],
        tris0[3].v0[1] + tris0[3].e2[1],
        tris0[3].v0[2] + tris0[3].e2[2],
    ];
    let t3_v5 = [
        tris0[3].v0[0] + tris0[3].e1[0],
        tris0[3].v0[1] + tris0[3].e1[1],
        tris0[3].v0[2] + tris0[3].e1[2],
    ];
    assert!(dist3(t3_v4, asset.authored_to_local([-0.1, 2.0, 0.0])) < 1.0e-5);
    assert!(dist3(t3_v5, asset.authored_to_local([0.1, 2.0, 0.0])) < 1.0e-5);

    // At t = 1: j1 rotated +90 deg about +x around (0, 1, 0).
    let tris1 = asset.posed_triangles(0, 1.0);
    // Row y=0 unmoved.
    assert!(dist3(tris1[0].v0, asset.authored_to_local([-0.1, 0.0, 0.0])) < 1.0e-5);
    // Row y=1 unmoved (offset from j1 lies on rotation axis).
    assert!(dist3(tris1[3].v0, asset.authored_to_local([-0.1, 1.0, 0.0])) < 1.0e-5);
    // Row y=2 moves to (x, 1, 1).
    let b_v5 = [
        tris1[3].v0[0] + tris1[3].e1[0],
        tris1[3].v0[1] + tris1[3].e1[1],
        tris1[3].v0[2] + tris1[3].e1[2],
    ];
    let b_v4 = [
        tris1[3].v0[0] + tris1[3].e2[0],
        tris1[3].v0[1] + tris1[3].e2[1],
        tris1[3].v0[2] + tris1[3].e2[2],
    ];
    assert!(dist3(b_v5, asset.authored_to_local([0.1, 1.0, 1.0])) < 1.0e-5);
    assert!(dist3(b_v4, asset.authored_to_local([-0.1, 1.0, 1.0])) < 1.0e-5);

    // Top-row normals rotated from (0, 0, 1) to (0, -1, 0) authored.
    let expected_n = asset.authored_dir_to_local([0.0, -1.0, 0.0]);
    // Vertex 1 (bary u=1, v=0) of tri 3 is v5; vertex 2 (u=0, v=1) is v4.
    let n_v5 = tris1[3].normal_at(1.0, 0.0);
    let n_v4 = tris1[3].normal_at(0.0, 1.0);
    assert!(dist3(n_v5, expected_n) < 2.0e-3, "v5 normal {n_v5:?} vs {expected_n:?}");
    assert!(dist3(n_v4, expected_n) < 2.0e-3, "v4 normal {n_v4:?} vs {expected_n:?}");

    // At t = 0.5: +45 deg about +x -> top row at (x, 1 + cos 45, sin 45).
    let tris_half = asset.posed_triangles(0, 0.5);
    let h_v4 = [
        tris_half[3].v0[0] + tris_half[3].e2[0],
        tris_half[3].v0[1] + tris_half[3].e2[1],
        tris_half[3].v0[2] + tris_half[3].e2[2],
    ];
    let c45 = std::f32::consts::FRAC_PI_4.cos();
    let s45 = std::f32::consts::FRAC_PI_4.sin();
    assert!(dist3(h_v4, asset.authored_to_local([-0.1, 1.0 + c45, s45])) < 1.0e-5);
}

#[test]
fn blend_is_linear() {
    let mut spec = ArmSpec::default();
    // Give top-row vertex v4 weights 0.25 on j0, 0.75 on j1.
    spec.joints[4] = [0, 1, 0, 0];
    spec.weights[4] = [0.25, 0.75, 0.0, 0.0];
    let bytes = build_arm_glb(&spec);
    let asset = load_gltf_bytes_with_options("arm_blend", &bytes, &MeshImportOptions::real_scale().keep_origin())
        .expect("import blended arm");

    let tris1 = asset.posed_triangles(0, 1.0);
    let v4 = [
        tris1[3].v0[0] + tris1[3].e2[0],
        tris1[3].v0[1] + tris1[3].e2[1],
        tris1[3].v0[2] + tris1[3].e2[2],
    ];
    let p0 = [-0.1f32, 2.0, 0.0];
    let p1 = [-0.1f32, 1.0, 1.0];
    let expected_authored = [
        0.25 * p0[0] + 0.75 * p1[0],
        0.25 * p0[1] + 0.75 * p1[1],
        0.25 * p0[2] + 0.75 * p1[2],
    ];
    let expected = asset.authored_to_local(expected_authored);
    assert!(dist3(v4, expected) < 1.0e-5, "blended v4 {v4:?} vs {expected:?}");
}

#[test]
fn skinned_node_transform_is_ignored() {
    let opts = MeshImportOptions::real_scale().keep_origin();
    let a = load_gltf_bytes_with_options("arm_plain", &build_arm_glb(&ArmSpec::default()), &opts).unwrap();
    let spec = ArmSpec {
        mesh_node_translation: Some([5.0, 0.0, 0.0]),
        mesh_node_scale: Some([3.0, 3.0, 3.0]),
        ..Default::default()
    };
    let b = load_gltf_bytes_with_options("arm_xform", &build_arm_glb(&spec), &opts).unwrap();

    for t in [0.0, 0.5, 1.0] {
        assert_eq!(a.posed_triangles(0, t), b.posed_triangles(0, t), "t = {t}: mesh node transform must be ignored");
    }
}

#[test]
fn weights_are_repaired_and_noted() {
    let mut spec = ArmSpec::default();
    spec.joints[0] = [0, 1, 0, 0];
    spec.weights[0] = [2.0, 2.0, 0.0, 0.0]; // renormalised -> [0.5, 0.5, 0, 0]
    spec.joints[1] = [1, 0, 0, 0];
    spec.weights[1] = [0.0, 0.0, 0.0, 0.0]; // zero sum -> [1, 0, 0, 0] (follows joint 1)
    spec.joints[2] = [0, 1, 0, 0];
    spec.weights[2] = [f32::NAN, 1.0, 0.0, 0.0]; // NaN becomes 0 -> [0, 1, 0, 0]
    let bytes = build_arm_glb(&spec);
    let asset = load_gltf_bytes_with_options("arm_repair", &bytes, &MeshImportOptions::real_scale().keep_origin())
        .expect("repaired arm imports cleanly");

    let skin = asset.skin.as_ref().expect("skin present");
    let ps = skin.parts[0].as_ref().expect("part 0 skinned");
    assert_eq!(ps.weights[0], [0.5, 0.5, 0.0, 0.0]);
    assert_eq!(ps.weights[1], [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(ps.weights[2], [0.0, 1.0, 0.0, 0.0]);
    assert_eq!(ps.joints[2][0], 0, "zero-weight joint slot cleared to 0");
    assert!(
        skin.notes.iter().any(|n| n.contains("arm_strip") && n.contains("primitive 0") && n.contains("summing to 0")),
        "missing zero-sum note: {:?}",
        skin.notes
    );
    assert!(
        skin.notes.iter().any(|n| n.contains("arm_strip") && n.contains("primitive 0") && n.contains("renormalised")),
        "missing renormalised note: {:?}",
        skin.notes
    );
}

#[test]
fn bad_skins_are_errors_not_panics() {
    let opts = MeshImportOptions::real_scale().keep_origin();
    let check_err = |spec: &ArmSpec, limits: &ImportLimits, must_contain: &str, label: &str| {
        let bytes = build_arm_glb(spec);
        let res = load_gltf_bytes_with_options_and_limits("bad", &bytes, &opts, limits);
        let err = res.expect_err(&format!("{label} must error"));
        assert!(err.contains(must_contain), "{label}: error '{err}' did not mention '{must_contain}'");
    };

    // 1. Joint index 2 with weight 0.5 on a 2-joint skin.
    let mut s1 = ArmSpec::default();
    s1.joints[0] = [0, 2, 0, 0];
    s1.weights[0] = [0.5, 0.5, 0.0, 0.0];
    check_err(&s1, &ImportLimits::default(), "JOINTS_0", "out-of-range joint");

    // 2. JOINTS_0 as FLOAT.
    let s2 = ArmSpec { joints_component_type: 5126, ..Default::default() };
    check_err(&s2, &ImportLimits::default(), "JOINTS_0", "float JOINTS_0");

    // 3. WEIGHTS_0 as unnormalised UNSIGNED_BYTE.
    let s3 = ArmSpec { weights_component_type: 5121, weights_normalized: Some(false), ..Default::default() };
    check_err(&s3, &ImportLimits::default(), "WEIGHTS_0", "unnormalised u8 WEIGHTS_0");

    // 4. JOINTS_0 accessor one element short.
    let s4 = ArmSpec { joints_count_override: Some(5), ..Default::default() };
    check_err(&s4, &ImportLimits::default(), "JOINTS_0", "short JOINTS_0");

    // 5. 1 inverse bind matrix for 2 joints.
    let mut s5 = ArmSpec::default();
    s5.ibms.truncate(1);
    check_err(&s5, &ImportLimits::default(), "arm_skin", "short inverseBindMatrices");

    // 6. NaN in an inverse bind matrix.
    let mut s6 = ArmSpec::default();
    s6.ibms[1][0][0] = f32::NAN;
    check_err(&s6, &ImportLimits::default(), "arm_skin", "NaN inverseBindMatrices");

    // 7. ImportLimits { max_joints: 1 } on 2-joint skin.
    let limits = ImportLimits { max_joints: 1, ..Default::default() };
    check_err(&ArmSpec::default(), &limits, "arm_skin", "max_joints limit");
}

#[test]
fn extra_influence_sets_are_noted() {
    let spec = ArmSpec { include_joints_1: true, ..Default::default() };
    let bytes = build_arm_glb(&spec);
    let asset = load_gltf_bytes_with_options("arm_extra", &bytes, &MeshImportOptions::real_scale().keep_origin())
        .expect("import with JOINTS_1");
    assert!(asset.is_skinned());
    let notes = &asset.skin.as_ref().unwrap().notes;
    assert!(
        notes.iter().any(|n| n.contains("JOINTS_1/WEIGHTS_1")),
        "expected note for JOINTS_1/WEIGHTS_1, got {notes:?}"
    );
}

#[test]
fn joints_without_a_skin_are_rigid() {
    let opts = MeshImportOptions::real_scale().keep_origin();
    let with_j = ArmSpec { attach_skin: false, ..Default::default() };
    let asset_j =
        load_gltf_bytes_with_options("rigid_j", &build_arm_glb(&with_j), &opts).expect("import rigid with JOINTS_0");
    assert!(!asset_j.is_skinned());
    let notes = &asset_j.skin.as_ref().expect("notes recorded in MeshSkin").notes;
    assert!(notes.iter().any(|n| n.contains("without a skin")), "expected note for node without skin, got {notes:?}");

    // Compare against the exact same GLB without JOINTS_0 / WEIGHTS_0.
    let positions = floats(&[
        -0.1, 0.0, 0.0, 0.1, 0.0, 0.0, -0.1, 1.0, 0.0, 0.1, 1.0, 0.0, -0.1, 2.0, 0.0, 0.1, 2.0, 0.0,
    ]);
    let normals = floats(&[
        0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ]);
    let indices = u16s(&[0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]);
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
    let bv_time = push_view(&times);
    let bv_rot = push_view(&rots);
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 2] }],
        "nodes": [
            { "name": "j0", "children": [1] },
            { "name": "j1", "translation": [0.0, 1.0, 0.0] },
            { "name": "arm_mesh_node", "mesh": 0 }
        ],
        "meshes": [{ "name": "arm_strip", "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 }, "indices": 2 }] }],
        "animations": [{
            "name": "bend",
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }],
            "samplers": [{ "input": 3, "output": 4, "interpolation": "LINEAR" }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": views,
        "accessors": [
            { "bufferView": bv_pos, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-0.1, 0.0, 0.0], "max": [0.1, 2.0, 0.0] },
            { "bufferView": bv_nrm, "componentType": 5126, "count": 6, "type": "VEC3" },
            { "bufferView": bv_idx, "componentType": 5123, "count": 12, "type": "SCALAR" },
            { "bufferView": bv_time, "componentType": 5126, "count": 3, "type": "SCALAR", "min": [0.0], "max": [2.0] },
            { "bufferView": bv_rot, "componentType": 5126, "count": 3, "type": "VEC4" }
        ]
    });
    let plain = load_gltf_bytes_with_options("plain", &glb(&doc, &bin), &opts).unwrap();
    assert!(plain.skin.is_none());
    assert_eq!(asset_j.posed_triangles(0, 1.0), plain.posed_triangles(0, 1.0));
}

#[test]
fn sizing_covers_the_skinned_animation() {
    let spec = ArmSpec { include_stretch_clip: true, ..Default::default() };
    let bytes = build_arm_glb(&spec);
    let asset = load_gltf_bytes_with_options("arm_stretch", &bytes, &MeshImportOptions::target_height(1.0))
        .expect("import stretched arm");
    let stretch = asset.clip_index("stretch").expect("stretch clip");

    let max_z = |tris: &[manifold_assets::GpuMeshTri]| -> f32 {
        tris.iter().flat_map(|t| [t.v0[2], t.v0[2] + t.e1[2], t.v0[2] + t.e2[2]]).fold(f32::NEG_INFINITY, f32::max)
    };
    let z_stretched = max_z(&asset.posed_triangles(stretch, 1.0));
    let z_rest = max_z(&asset.posed_triangles(stretch, 0.0));
    assert!((z_stretched - 1.0).abs() < 1.0e-4, "stretched top z = {z_stretched}, expected 1.0");
    assert!((z_rest - 0.5).abs() < 1.0e-4, "rest top z = {z_rest}, expected 0.5");
}

#[test]
fn with_skin_checks_its_input() {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 1.0], [0.5, 0.7, 0.9, 1.0], 0.5, 0.0);
    let part = pb.finish();
    let vcount = part.vertices.len();
    let nodes = vec![
        MeshNode::from_trs("j0", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
        MeshNode::from_trs("j1", Some(0), [0.0, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0], [1.0; 3]),
    ];
    let clip = AnimationClip::named(
        "shift",
        2.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 1.0, 2.0],
            ChannelValues::Translation(vec![[0.0, 0.0, 0.5], [0.5, 0.0, 0.5], [0.0, 0.0, 0.5]]),
        )],
    );
    let base = MeshAsset::finish_full_with_options(
        "hand_skinned",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![clip],
        vec![],
        MeshImportOptions::scale(1.0).keep_origin(),
    );

    let ibm1 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, -0.5, 1.0],
    ];
    let good_skin = || MeshSkin {
        skins: vec![Skin { name: "s".into(), joints: vec![0, 1], inverse_bind: vec![MAT4_IDENTITY, ibm1] }],
        parts: vec![Some(PartSkin {
            skin: 0,
            joints: vec![[1, 0, 0, 0]; vcount],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; vcount],
        })],
        notes: vec![],
    };

    // Wrong parts length.
    let mut bad_parts = good_skin();
    bad_parts.parts.clear();
    assert!(base.clone().with_skin(bad_parts).is_err());

    // Weights vector one short.
    let mut bad_weights = good_skin();
    bad_weights.parts[0].as_mut().unwrap().weights.pop();
    assert!(base.clone().with_skin(bad_weights).is_err());

    // Joint node 99 out of range.
    let mut bad_node = good_skin();
    bad_node.skins[0].joints[1] = 99;
    assert!(base.clone().with_skin(bad_node).is_err());

    // Infinite matrix.
    let mut bad_mat = good_skin();
    bad_mat.skins[0].inverse_bind[0][0][0] = f32::INFINITY;
    assert!(base.clone().with_skin(bad_mat).is_err());

    // Valid skin succeeds and moves with joint 1.
    let ok = base.with_skin(good_skin()).expect("valid skin");
    assert!(ok.is_skinned());
    let t0 = ok.posed_triangles(0, 0.0);
    let t1 = ok.posed_triangles(0, 1.0);
    assert!((t1[0].v0[0] - (t0[0].v0[0] + 0.5)).abs() < 1.0e-5);
}

#[test]
fn skinned_mesh_animates_in_frames() {
    let bytes = build_arm_glb(&ArmSpec::default());
    let arm = load_gltf_bytes_with_options("two_bone_arm", &bytes, &MeshImportOptions::real_scale().keep_origin())
        .expect("import arm");

    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(arm, false).unwrap();

    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(4, 2, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, true, 0);
    let world = b.finish(LevelMeta::default());
    let c0 = room.at(0, 0);
    let c1 = room.at(2, 0);

    let placements = [
        MeshPlacement {
            mesh_id: "two_bone_arm",
            pose: Pose::new(c0, 0.4, 0.5, 0.0),
            anim_time: 0.0,
            ..Default::default()
        },
        MeshPlacement {
            mesh_id: "two_bone_arm",
            pose: Pose::new(c1, 0.4, 0.5, 0.0),
            anim_time: 1.0,
            ..Default::default()
        },
    ];
    let frame = reg.build_gpu_frame(&world, &placements);
    let (base_n, base_t) = frame.dynamic_base();
    assert!(!frame.tris.is_empty(), "skinned animated mesh must go to the dynamic tail");
    for inst in &frame.instances {
        assert!(inst.bvh_root >= base_n && inst.meta[3] >= base_t);
    }

    // At t = 1, the arm bends along local +x (authored +z) from x=0 to x=0.5 at z=0.5.
    // Aim a downward ray at x = 0.4 + 0.35 = 0.75, y = 0.5: misses straight arm (c0), hits bent arm (c1).
    let hit0 = cpu_ray_mesh_in_cell(&frame, c0, [0.75, 0.5, 1.2], [0.0, 0.0, -1.0], 2.0);
    let hit1 = cpu_ray_mesh_in_cell(&frame, c1, [0.75, 0.5, 1.2], [0.0, 0.0, -1.0], 2.0);
    assert!(hit0.is_none(), "straight arm at t=0 must not sit at bent-tip ray");
    let hit1 = hit1.expect("bent arm at t=1 must be hit at bent-tip ray");
    assert!((1.2 - hit1.t - 0.5).abs() < 1.0e-2, "bent tip z = {}, expected 0.5", 1.2 - hit1.t);
}

fn rigid_static_mesh() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_uv_sphere([0.0, 0.0, 0.5], 0.45, 6, 8, [0.7, 0.4, 0.2, 1.0], 0.5, 0.0);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 0.3], [0.3, 0.6, 0.8, 1.0], 0.4, 0.1);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish("rigid_static", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.8)
}

fn rigid_two_part_animated_mesh() -> MeshAsset {
    let mut base = PartBuilder::new(0);
    base.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.3], [0.5, 0.5, 0.6, 1.0], 0.6, 0.0);
    let mut arm = PartBuilder::new(1);
    arm.add_box([-0.15, -0.15, 0.3], [0.15, 0.15, 0.8], [0.9, 0.4, 0.2, 1.0], 0.3, 0.2);
    let id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id, [1.0; 3]),
        MeshNode::from_trs("arm", Some(0), [0.0, 0.0, 0.1], id, [1.0; 3]),
    ];
    let c0 = AnimationClip::named(
        "lift",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 0.5, 1.0],
            ChannelValues::Translation(vec![[0.0, 0.0, 0.1], [0.0, 0.0, 0.45], [0.0, 0.0, 0.1]]),
        )],
    );
    let c1 = AnimationClip::named(
        "spin",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 0.5, 1.0],
            ChannelValues::Rotation(vec![
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2],
                [0.0, 0.0, 0.0, 1.0],
            ]),
        )],
    );
    MeshAsset::finish_full(
        "rigid_two_part",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![base.finish(), arm.finish()],
        vec![c0, c1],
        vec![],
        1.1,
    )
}

fn rigid_hierarchy_gltf() -> MeshAsset {
    let pos = floats(&[
        -0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.6, 0.1, // tri 0
        -0.1, 0.6, 0.0, 0.1, 0.6, 0.0, 0.0, 1.0, -0.1, // tri 1
    ]);
    let nrm = floats(&[
        0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, //
        0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ]);
    let times = floats(&[0.0, 1.0]);
    let rots = floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.8660254]);
    let mut bin = Vec::new();
    let pos_off = bin.len();
    bin.extend_from_slice(&pos);
    let nrm_off = bin.len();
    bin.extend_from_slice(&nrm);
    let time_off = bin.len();
    bin.extend_from_slice(&times);
    let rot_off = bin.len();
    bin.extend_from_slice(&rots);

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "parent", "translation": [0.1, 0.2, -0.05], "children": [1] },
            { "name": "child", "translation": [0.0, 0.5, 0.0], "mesh": 0 }
        ],
        "meshes": [{
            "name": "rigid_blade",
            "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 } }]
        }],
        "animations": [{
            "name": "twist",
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }],
            "samplers": [{ "input": 2, "output": 3, "interpolation": "LINEAR" }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos.len() },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm.len() },
            { "buffer": 0, "byteOffset": time_off, "byteLength": times.len() },
            { "buffer": 0, "byteOffset": rot_off, "byteLength": rots.len() }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-0.2, 0.0, -0.1], "max": [0.2, 1.0, 0.1] },
            { "bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
            { "bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC4" }
        ]
    });
    let bytes = glb(&doc, &bin);
    load_gltf_bytes_with_options("rigid_gltf", &bytes, &MeshImportOptions::target_height(1.0)).unwrap()
}

#[test]
fn rigid_meshes_pose_exactly_as_before() {
    // Baseline FNV-1a 64 hashes recorded on commit 02396ab before editing gltf_mesh.rs / gltf_import.rs.
    let static_m = rigid_static_mesh();
    assert_eq!(fnv1a64(bytemuck::cast_slice(&static_m.rest_bvh.tris)), 0xaa10_9108_a664_8be9);
    for t in [0.0f32, 0.37, 1.3] {
        assert_eq!(fnv1a64(bytemuck::cast_slice(&static_m.posed_triangles(0, t))), 0x8034_88f7_63a9_7ef5);
    }

    let two_m = rigid_two_part_animated_mesh();
    assert_eq!(fnv1a64(bytemuck::cast_slice(&two_m.rest_bvh.tris)), 0x2b27_9f76_6c56_1409);
    let expected_two = [
        (0, 0.0f32, 0xa2b7_be3f_26ae_b1a1u64),
        (0, 0.37, 0x7ec8_5aec_c091_7e9d),
        (0, 1.3, 0x6f43_77eb_e56d_10ad),
        (1, 0.0, 0xa2b7_be3f_26ae_b1a1),
        (1, 0.37, 0xce87_4a07_ce2d_580d),
        (1, 1.3, 0x513a_f0e1_af31_3759),
    ];
    for (c, t, h) in expected_two {
        assert_eq!(fnv1a64(bytemuck::cast_slice(&two_m.posed_triangles(c, t))), h, "two_part c={c} t={t}");
    }

    let gltf_m = rigid_hierarchy_gltf();
    assert_eq!(fnv1a64(bytemuck::cast_slice(&gltf_m.rest_bvh.tris)), 0xe212_1b4b_f81d_b584);
    let expected_gltf = [
        (0, 0.0f32, 0xe212_1b4b_f81d_b584u64),
        (0, 0.37, 0xe5fd_d1fb_6af4_643d),
        (0, 1.3, 0xda19_391e_f1c3_8438),
    ];
    for (c, t, h) in expected_gltf {
        assert_eq!(fnv1a64(bytemuck::cast_slice(&gltf_m.posed_triangles(c, t))), h, "rigid_gltf c={c} t={t}");
    }
}

#[test]
#[ignore = "timing benchmark; run with --release -- --ignored --nocapture"]
fn skinned_pose_cost() {
    // Build a 15,000-vertex, 30,000-triangle tube (rings=625, sectors=24 -> 626*24=15,024 verts, 625*24*2=30,000 tris)
    // with 24 joints in a chain.
    let rings = 625usize;
    let sectors = 24usize;
    let n_joints = 24usize;
    let mut vertices: Vec<MeshVertex> = Vec::with_capacity((rings + 1) * sectors);
    let mut tris: Vec<StaticTri> = Vec::with_capacity(rings * sectors * 2);
    let height = 2.0f32;
    let radius = 0.25f32;
    let mut ring_verts: Vec<Vec<u32>> = Vec::with_capacity(rings + 1);
    let mut joints_attr: Vec<[u16; MAX_SKIN_INFLUENCES]> = Vec::with_capacity((rings + 1) * sectors);
    let mut weights_attr: Vec<[f32; MAX_SKIN_INFLUENCES]> = Vec::with_capacity((rings + 1) * sectors);
    let color = [0.7, 0.5, 0.4, 1.0];
    let rgba = pack_rgba_f32(color);
    let rough_emit = pack_rough_emit(0.5, 0.0);

    for r in 0..=rings {
        let frac = r as f32 / rings as f32;
        let z = frac * height;
        let jf = frac * (n_joints - 1) as f32;
        let j0 = (jf.floor() as usize).min(n_joints - 1);
        let j1 = (j0 + 1).min(n_joints - 1);
        let w1 = jf - j0 as f32;
        let w0 = 1.0 - w1;
        let mut row = Vec::with_capacity(sectors);
        for s in 0..sectors {
            let ang = (s as f32 / sectors as f32) * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            let vi = vertices.len() as u32;
            vertices.push(MeshVertex {
                pos: [radius * ca, radius * sa, z],
                normal: [ca, sa, 0.0],
                uv: [s as f32 / sectors as f32, frac],
                color,
            });
            row.push(vi);
            joints_attr.push([j0 as u16, j1 as u16, 0, 0]);
            weights_attr.push([w0, w1, 0.0, 0.0]);
        }
        ring_verts.push(row);
    }
    for r in 0..rings {
        for s in 0..sectors {
            let s1 = (s + 1) % sectors;
            let a = ring_verts[r][s];
            let b = ring_verts[r][s1];
            let c = ring_verts[r + 1][s1];
            let d = ring_verts[r + 1][s];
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
    assert_eq!(part.tris.len(), 30_000);
    let vcount = part.vertices.len();

    let dz = height / (n_joints - 1) as f32;
    let mut nodes = Vec::with_capacity(n_joints);
    let mut ibms = Vec::with_capacity(n_joints);
    let mut channels = Vec::with_capacity(n_joints);
    for j in 0..n_joints {
        let parent = if j == 0 { None } else { Some(j - 1) };
        let tr = if j == 0 { [0.0, 0.0, 0.0] } else { [0.0, 0.0, dz] };
        nodes.push(MeshNode::from_trs(format!("j{j}"), parent, tr, [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
        let mut ibm = MAT4_IDENTITY;
        ibm[3][2] = -(j as f32 * dz);
        ibms.push(ibm);
        let q = quat_from_axis_angle([1.0, 0.0, 0.0], 0.04 * (j as f32 / n_joints as f32));
        channels.push(AnimChannel::linear(
            j,
            vec![0.0, 0.5, 1.0],
            ChannelValues::Rotation(vec![[0.0, 0.0, 0.0, 1.0], q, [0.0, 0.0, 0.0, 1.0]]),
        ));
    }
    let clip = AnimationClip::named("sway", 1.0, channels);
    let rigid = MeshAsset::finish_full_with_options(
        "tube_rigid",
        "bench",
        "bench",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![clip],
        vec![],
        MeshImportOptions::scale(1.0).keep_origin(),
    );
    let skinned = rigid
        .clone()
        .with_skin(MeshSkin {
            skins: vec![Skin { name: "chain".into(), joints: (0..n_joints).collect(), inverse_bind: ibms }],
            parts: vec![Some(PartSkin { skin: 0, joints: joints_attr, weights: weights_attr })],
            notes: vec![],
        })
        .expect("attach skin");

    let bench = |m: &MeshAsset| -> (f64, f64) {
        let mut t_tri = Vec::with_capacity(50);
        let mut t_bvh = Vec::with_capacity(50);
        for k in 0..50 {
            let t = (k as f32 + 0.5) / 50.0;
            let s0 = Instant::now();
            let tris = m.posed_triangles(0, t);
            t_tri.push(s0.elapsed().as_secs_f64() * 1000.0);
            std::hint::black_box(&tris);

            let s1 = Instant::now();
            let bvh = m.pose_bvh_clip(0, t);
            t_bvh.push(s1.elapsed().as_secs_f64() * 1000.0);
            std::hint::black_box(&bvh);
        }
        t_tri.sort_by(f64::total_cmp);
        t_bvh.sort_by(f64::total_cmp);
        (t_tri[t_tri.len() / 2], t_bvh[t_bvh.len() / 2])
    };

    let (sk_tri, sk_bvh) = bench(&skinned);
    let (rg_tri, rg_bvh) = bench(&rigid);
    let skin_mem = vcount * (std::mem::size_of::<[u16; 4]>() + std::mem::size_of::<[f32; 4]>())
        + n_joints * (std::mem::size_of::<usize>() + std::mem::size_of::<Mat4>());
    eprintln!(
        "R17a1 skinned_pose_cost ({vcount} verts, 30,000 tris, {n_joints} joints, skin mem = {skin_mem} B = {:.1} KB):",
        skin_mem as f64 / 1024.0
    );
    eprintln!("  skinned: posed_triangles median {sk_tri:.3} ms, pose_bvh_clip median {sk_bvh:.3} ms");
    eprintln!("  rigid  : posed_triangles median {rg_tri:.3} ms, pose_bvh_clip median {rg_bvh:.3} ms");
}
