//! R17a2: glTF skin export and round-trip tests.

use std::fs;
use std::path::PathBuf;

use manifold_assets::math::{MAT4_IDENTITY, oct_decode_snorm16, quat_from_axis_angle};
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, GpuMeshTri, MESH_TEX_BYTES, MeshAsset, MeshImportOptions,
    MeshNode, PartBuilder, export_glb, import_mesh_file_with_options, load_gltf_bytes_with_options,
    load_gltf_path_with_options,
};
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

fn arm_glb() -> Vec<u8> {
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
    glb(&doc, &bin)
}

fn assert_same_pose(a: &MeshAsset, b: &MeshAsset, clip: usize, t: f32) {
    let ta: Vec<GpuMeshTri> = a.posed_triangles(clip, t);
    let tb: Vec<GpuMeshTri> = b.posed_triangles(clip, t);
    assert_eq!(ta.len(), tb.len(), "{}: triangle count", a.id);
    let pos_tol = 2.0e-4;
    let nrm_tol = 2.0e-3;
    let close = |x: [f32; 3], y: [f32; 3], tol: f32| (0..3).all(|i| (x[i] - y[i]).abs() <= tol);
    for (i, (x, y)) in ta.iter().zip(&tb).enumerate() {
        assert!(
            close(x.v0, y.v0, pos_tol) && close(x.e1, y.e1, pos_tol) && close(x.e2, y.e2, pos_tol),
            "tri {i} at clip {clip} t={t}: pos mismatch {:?}/{:?}/{:?} vs {:?}/{:?}/{:?}",
            x.v0,
            x.e1,
            x.e2,
            y.v0,
            y.e1,
            y.e2
        );
        for v in 0..3 {
            let na = oct_decode_snorm16(x.normals[v]);
            let nb = oct_decode_snorm16(y.normals[v]);
            assert!(close(na, nb, nrm_tol), "tri {i} v{v} at clip {clip} t={t}: normal {na:?} vs {nb:?}");
        }
    }
}

#[test]
fn skins_survive_export_and_import() {
    let opts = MeshImportOptions::real_scale().keep_origin();
    let first = load_gltf_bytes_with_options("arm", &arm_glb(), &opts).expect("first import");
    assert!(first.is_skinned());
    let exported = export_glb(&first);
    let second = load_gltf_bytes_with_options("arm_rt", &exported, &opts).expect("second import");
    assert!(second.is_skinned());
    assert!(second.skin.as_ref().unwrap().notes.is_empty(), "{:?}", second.skin.as_ref().unwrap().notes);
    for t in [0.0, 0.5, 1.0] {
        assert_same_pose(&first, &second, 0, t);
    }
}

#[test]
fn exported_skin_is_valid_gltf() {
    let opts = MeshImportOptions::real_scale().keep_origin();
    let asset = load_gltf_bytes_with_options("arm", &arm_glb(), &opts).expect("import");
    let bytes = export_glb(&asset);

    // gltf crate accepts the exported file.
    let parsed = gltf::Gltf::from_slice(&bytes).expect("gltf::Gltf::from_slice must accept exported skin GLB");
    assert_eq!(parsed.document.skins().len(), 1);

    // Parse raw JSON chunk and check every schema rule.
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: Value = serde_json::from_slice(&bytes[20..20 + json_len]).expect("valid JSON chunk");
    let nodes = doc["nodes"].as_array().expect("nodes array");
    for n in nodes {
        if n.get("skin").is_some() {
            assert!(n.get("mesh").is_some(), "every node with skin must also have mesh: {n}");
        }
    }
    let accessors = doc["accessors"].as_array().expect("accessors array");
    let meshes = doc["meshes"].as_array().expect("meshes array");
    let mut saw_joints = false;
    let mut saw_weights = false;
    for m in meshes {
        for p in m["primitives"].as_array().unwrap() {
            let attrs = p["attributes"].as_object().unwrap();
            if let Some(j) = attrs.get("JOINTS_0").and_then(Value::as_u64) {
                saw_joints = true;
                let acc = &accessors[j as usize];
                assert_eq!(acc["componentType"], 5123);
                assert_eq!(acc["type"], "VEC4");
            }
            if let Some(w) = attrs.get("WEIGHTS_0").and_then(Value::as_u64) {
                saw_weights = true;
                let acc = &accessors[w as usize];
                assert_eq!(acc["componentType"], 5126);
                assert_eq!(acc["type"], "VEC4");
            }
        }
    }
    assert!(saw_joints && saw_weights, "exported mesh must have JOINTS_0 and WEIGHTS_0");

    let skins = doc["skins"].as_array().expect("skins array");
    assert_eq!(skins.len(), 1);
    for s in skins {
        let jlen = s["joints"].as_array().unwrap().len();
        let ibm_idx = s["inverseBindMatrices"].as_u64().unwrap() as usize;
        let acc = &accessors[ibm_idx];
        assert_eq!(acc["componentType"], 5126);
        assert_eq!(acc["type"], "MAT4");
        assert_eq!(acc["count"], jlen);
    }
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("meshes")).unwrap();
    d
}

#[test]
fn asset_import_keeps_the_skin() {
    let d = scratch("r17a2-skin-forge-import");
    let src = d.join("src_arm.glb");
    fs::write(&src, arm_glb()).unwrap();
    let opts = MeshImportOptions::real_scale().keep_origin();

    let (dest, first) = import_mesh_file_with_options(&src, &d, "skinned_arm", &opts, false).expect("forge import");
    assert!(dest.is_file());
    assert!(first.is_skinned());

    let reloaded = load_gltf_path_with_options("skinned_arm", &dest, &opts).expect("reload exported glb");
    assert!(reloaded.is_skinned());
    for t in [0.0, 0.5, 1.0] {
        assert_same_pose(&first, &reloaded, 0, t);
    }
    let _ = fs::remove_dir_all(&d);
}

fn unskinned_static() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.3, -0.3, 0.0], [0.3, 0.3, 0.8], [0.6, 0.3, 0.2, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish("exp_static", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], None, 0.8)
}

fn unskinned_animated() -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.2, -0.2, 0.0], [0.2, 0.2, 0.5], [0.2, 0.7, 0.4, 1.0], 0.4, 0.2);
    let id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id, [1.0; 3]),
        MeshNode::from_trs("mover", Some(0), [0.0; 3], id, [1.0; 3]),
    ];
    let clip = AnimationClip::named(
        "bob",
        1.0,
        vec![AnimChannel::linear(
            1,
            vec![0.0, 0.5, 1.0],
            ChannelValues::Translation(vec![[0.0; 3], [0.0, 0.0, 0.3], [0.0; 3]]),
        )],
    );
    MeshAsset::finish_full(
        "exp_anim",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![clip],
        vec![],
        0.9,
    )
}

fn unskinned_textured() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mut tex = vec![0u8; MESH_TEX_BYTES];
    for (i, chunk) in tex.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        chunk[0] = (i & 0xFF) as u8;
        chunk[1] = ((i >> 8) & 0xFF) as u8;
        chunk[2] = 180;
        chunk[3] = 255;
    }
    MeshAsset::finish_full(
        "exp_tex",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![tex],
        0.7,
    )
}

#[test]
fn unskinned_export_is_unchanged() {
    // Baseline FNV-1a 64 hashes recorded on commit b4fe27e before editing gltf_export.rs.
    assert_eq!(fnv1a64(&export_glb(&unskinned_static())), 0xf7e2_a552_a0df_e8de);
    assert_eq!(fnv1a64(&export_glb(&unskinned_animated())), 0xbb5d_d3fa_3e6d_dbe1);
    assert_eq!(fnv1a64(&export_glb(&unskinned_textured())), 0xe37c_03ef_55dd_7f72);
}
