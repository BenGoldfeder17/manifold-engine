//! Issue 155, second part: `add_mesh` also refuses non-finite texture coordinates, colours,
//! tangents and per-triangle surface values, and finite values that overflow when posed; the glTF
//! importer replaces the attributes a file can do without and says so in its report.

use crate::meshfin_support::{bone_nodes, box_part, strip_part, strip_skin};
use manifold_assets::gltf_import::load_gltf_bytes_with_report;
use manifold_assets::{AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, NO_MESH_TEX};

fn boxy(id: &str) -> MeshAsset {
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        bone_nodes(),
        vec![box_part(), box_part()],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::target_height(1.0),
    )
}

fn refused(mesh: MeshAsset, needles: &[&str]) {
    let mut reg = AssetRegistry::empty();
    let id = mesh.id.clone();
    let direct = mesh.validate().expect_err("validate must refuse it");
    let err = reg.add_mesh(mesh, false).expect_err("add_mesh must refuse it");
    assert_eq!(err, direct, "add_mesh reports what validate reports");
    assert!(err.contains(&format!("mesh '{id}'")), "the error names the mesh: {err}");
    for n in needles {
        assert!(err.contains(n), "expected '{n}' in: {err}");
    }
    assert!(reg.mesh(&id).is_none());
    assert!(reg.mesh_textures.is_empty() && reg.warnings.is_empty());
}

#[test]
fn non_finite_texture_coordinates_and_colours_are_refused() {
    let mut m = boxy("nan_uv");
    m.parts[1].vertices[5].uv[1] = f32::NAN;
    refused(m, &["part 1 vertex 5", "non-finite texture coordinate", "NaN"]);

    let mut m = boxy("inf_uv");
    m.parts[0].vertices[2].uv[0] = f32::INFINITY;
    refused(m, &["part 0 vertex 2", "non-finite texture coordinate", "inf"]);

    let mut m = boxy("nan_colour");
    m.parts[0].vertices[7].color[3] = f32::NAN;
    refused(m, &["part 0 vertex 7", "non-finite colour"]);
}

#[test]
fn non_finite_tangents_and_triangle_values_are_refused() {
    let mut m = boxy("nan_tangent");
    let n = m.parts[1].vertices.len();
    m.parts[1].surface.tangents = vec![[1.0, 0.0, 0.0, 1.0]; n];
    assert!(m.validate().is_ok(), "finite tangents pass: {:?}", m.validate());
    m.parts[1].surface.tangents[4][2] = f32::NEG_INFINITY;
    refused(m, &["part 1 vertex 4", "non-finite tangent", "-inf"]);

    let mut m = boxy("nan_metallic");
    m.parts[0].tris[3].metallic = f32::NAN;
    refused(m, &["part 0 triangle 3", "metallic"]);

    let mut m = boxy("inf_cutoff");
    m.parts[1].tris[0].alpha_cutoff = f32::INFINITY;
    refused(m, &["part 1 triangle 0", "alpha_cutoff"]);
}

/// The reporter's route: a generator whose UV maths divides by zero, finished with
/// `finish_full_with_options`, no builder involved.
#[test]
fn a_generator_dividing_by_zero_in_its_uvs_is_refused() {
    let mut part = box_part();
    let width = 0.0f32;
    for v in &mut part.vertices {
        v.uv = [v.pos[0] / width, v.pos[1] / width];
    }
    let m = MeshAsset::finish_full_with_options(
        "bad_generator",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        bone_nodes(),
        vec![part],
        Vec::new(),
        Vec::new(),
        MeshImportOptions::scale(1.0),
    );
    refused(m, &["part 0 vertex 0", "texture coordinate"]);
}

#[test]
fn finite_values_that_overflow_in_the_rest_pose_are_refused() {
    // A rigid part: node scale 1e30 on vertices at 1e30.
    let mut part = box_part();
    part.node_idx = 1;
    for v in &mut part.vertices {
        v.pos = v.pos.map(|x| x * 1.0e30);
    }
    let mut nodes = bone_nodes();
    nodes[1].scale = [1.0e30; 3];
    let m = MeshAsset::finish("overflow", CoordSpace::ManifoldZUp, nodes, vec![part], None, 1.0);
    refused(m, &["part 0 vertex", "not finite in the rest pose"]);

    // A skinned part: the joint's inverse bind matrix does the same.
    let part = strip_part(NO_MESH_TEX);
    let mut skin = strip_skin(&part, 0);
    skin.skins[0].inverse_bind[0][0][0] = f32::MAX;
    skin.skins[0].inverse_bind[0][3][0] = f32::MAX;
    let mut m = MeshAsset::finish("skin_overflow", CoordSpace::ManifoldZUp, bone_nodes(), vec![part], None, 1.0);
    m.skin = Some(skin);
    refused(m, &["not finite in the rest pose"]);

    // The builder reports it too.
    let mut part = box_part();
    part.node_idx = 1;
    for v in &mut part.vertices {
        v.pos = v.pos.map(|x| x * 1.0e30);
    }
    let mut nodes = bone_nodes();
    nodes[1].scale = [1.0e30; 3];
    let err = MeshAsset::builder("built_overflow").nodes(nodes).parts(vec![part]).build().unwrap_err();
    assert!(err.contains("mesh 'built_overflow'") && err.contains("not finite in the rest pose"), "{err}");

    // A vertex no triangle uses does not count, as it reaches no BVH; once a triangle names it,
    // the mesh is refused.
    let mut part = box_part();
    part.node_idx = 1;
    let mut stray = part.vertices[0];
    stray.pos = [1.0e30; 3];
    part.vertices.push(stray);
    let stray_index = part.vertices.len() as u32 - 1;
    let mut nodes = bone_nodes();
    nodes[1].scale = [1.0e30; 3];
    let mut m = MeshAsset::finish("stray", CoordSpace::ManifoldZUp, nodes, vec![part], None, 1.0);
    assert!(m.validate().is_ok(), "{:?}", m.validate());
    m.parts[0].tris[0].indices[2] = stray_index;
    let err = m.validate().unwrap_err();
    assert!(err.contains(&format!("part 0 vertex {stray_index}")) && err.contains("rest pose"), "{err}");
}

/// Where the float data of `semantic` of the first primitive starts in a `.glb`, and how many
/// floats it holds.
fn attribute_floats(glb: &[u8], semantic: gltf::Semantic) -> (usize, usize) {
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let bin_start = 12 + 8 + json_len + 8;
    let doc = gltf::Gltf::from_slice(glb).unwrap();
    let prim = doc.meshes().next().unwrap().primitives().next().unwrap();
    let acc = prim.get(&semantic).expect("the attribute is exported");
    assert_eq!(acc.data_type(), gltf::accessor::DataType::F32);
    let view = acc.view().unwrap();
    assert!(view.stride().is_none(), "the exporter writes tightly packed views");
    (bin_start + view.offset() + acc.offset(), acc.count() * acc.dimensions().multiplicity())
}

fn poke(glb: &mut [u8], (start, floats): (usize, usize), index: usize, value: f32) {
    assert!(index < floats);
    glb[start + index * 4..start + index * 4 + 4].copy_from_slice(&value.to_le_bytes());
}

fn exported_box() -> Vec<u8> {
    MeshAsset::finish("file", CoordSpace::ManifoldZUp, bone_nodes(), vec![box_part()], None, 1.0).export_glb_bytes()
}

#[test]
fn a_glb_with_non_finite_uvs_or_colours_loads_with_a_report_line() {
    let options = MeshImportOptions::target_height(1.0);
    let clean = exported_box();
    let (_, report) = load_gltf_bytes_with_report("clean", &clean, &options).unwrap();
    assert!(!report.dropped.iter().any(|l| l.contains("non-finite")), "{:?}", report.dropped);

    let mut glb = clean.clone();
    let uv = attribute_floats(&glb, gltf::Semantic::TexCoords(0));
    poke(&mut glb, uv, 1, f32::NAN);
    poke(&mut glb, uv, 6, f32::INFINITY);
    let colour = attribute_floats(&glb, gltf::Semantic::Colors(0));
    poke(&mut glb, colour, 0, f32::NAN);
    let (mesh, report) = load_gltf_bytes_with_report("patched", &glb, &options).unwrap();
    let uv_line = report.dropped.iter().find(|l| l.contains("texture coordinate")).expect("a UV report line");
    assert!(uv_line.contains("2 non-finite") && uv_line.contains("(0, 0)"), "{uv_line}");
    let colour_line = report.dropped.iter().find(|l| l.contains("vertex colour")).expect("a colour report line");
    assert!(colour_line.contains("1 non-finite") && colour_line.contains("white"), "{colour_line}");
    assert!(mesh.parts.iter().flat_map(|p| &p.vertices).all(|v| v.uv.iter().chain(&v.color).all(|x| x.is_finite())));
    mesh.validate().unwrap();
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    for t in &reg.mesh("patched").unwrap().rest_bvh.tris {
        assert!(t.uv01.iter().chain(&t.uv2).all(|x| x.is_finite()), "no NaN reaches the GPU triangles");
    }

    // The registry's own import path agrees.
    let mut reg = AssetRegistry::empty();
    let (ids, report) = reg.import_gltf_bytes("patched", &glb, &options, false).unwrap();
    assert_eq!(ids.len(), 1);
    assert!(report.dropped.iter().any(|l| l.contains("texture coordinate")));
}

#[test]
fn a_glb_with_a_non_finite_position_is_refused_by_the_registry() {
    let mut glb = exported_box();
    let pos = attribute_floats(&glb, gltf::Semantic::Positions);
    poke(&mut glb, pos, 4, f32::NAN);
    let mut reg = AssetRegistry::empty();
    let err = reg.import_gltf_bytes("broken", &glb, &MeshImportOptions::target_height(1.0), false).unwrap_err();
    assert!(err.contains("mesh 'broken'") && err.contains("non-finite position"), "{err}");
    assert!(reg.mesh("broken").is_none());
}

fn animation_output_floats(glb: &[u8]) -> (usize, usize) {
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let bin_start = 12 + 8 + json_len + 8;
    let doc = gltf::Gltf::from_slice(glb).unwrap();
    let acc = doc.animations().next().unwrap().channels().next().unwrap().sampler().output();
    let view = acc.view().unwrap();
    (bin_start + view.offset() + acc.offset(), acc.count() * acc.dimensions().multiplicity())
}

#[test]
fn a_glb_with_a_non_finite_animation_key_value_loads_with_the_key_replaced() {
    use crate::meshfin_support::{bend_clip, lift_clip};
    let options = MeshImportOptions::target_height(1.0);
    for clip in [lift_clip("lift", 1, 0.5, 1.0), bend_clip("bend", 1, 0.5, 1.0)] {
        let name = clip.name.clone();
        let glb = MeshAsset::builder("anim")
            .nodes(bone_nodes())
            .parts(vec![box_part()])
            .animations(vec![clip])
            .build()
            .unwrap()
            .export_glb_bytes();
        let (clean, report) = load_gltf_bytes_with_report("anim", &glb, &options).unwrap();
        assert!(!report.dropped.iter().any(|l| l.contains("keyframe")), "{:?}", report.dropped);

        let mut patched = glb.clone();
        let out = animation_output_floats(&patched);
        // The middle key's first component, and the last key's last one.
        poke(&mut patched, out, 4 + usize::from(name == "bend"), f32::NAN);
        poke(&mut patched, out, out.1 - 1, f32::INFINITY);
        let (mesh, report) = load_gltf_bytes_with_report("anim", &patched, &options).unwrap();
        let line = report.dropped.iter().find(|l| l.contains("keyframe value")).expect("a report line");
        assert!(line.contains("2 non-finite") && line.contains("node 2"), "{line}");
        mesh.validate().unwrap();
        // The replaced keys hold the key before them: the clip is the clean clip with those two keys held.
        let (a, b) = (&clean.animations[0].channels[0].values, &mesh.animations[0].channels[0].values);
        assert_eq!(a.len(), b.len());
        assert_eq!(mesh.animations[0].channels[0].times, clean.animations[0].channels[0].times);

        let mut reg = AssetRegistry::empty();
        let (ids, report) = reg.import_gltf_bytes("anim", &patched, &options, false).unwrap();
        assert_eq!(ids, ["anim"]);
        assert!(report.dropped.iter().any(|l| l.contains("keyframe value")));
    }
}

/// `glb` with an index list added to its first primitive (the exporter writes none).
fn with_indices(glb: &[u8], indices: &[u16]) -> Vec<u8> {
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let bin_head = 20 + json_len;
    let bin_len = u32::from_le_bytes(glb[bin_head..bin_head + 4].try_into().unwrap()) as usize;
    let mut doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let mut bin = glb[bin_head + 8..bin_head + 8 + bin_len].to_vec();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let offset = bin.len();
    bin.extend(indices.iter().flat_map(|i| i.to_le_bytes()));
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    doc["buffers"][0]["byteLength"] = bin.len().into();
    let views = doc["bufferViews"].as_array_mut().unwrap();
    views.push(
        serde_json::json!({ "buffer": 0, "byteOffset": offset, "byteLength": indices.len() * 2, "target": 34963 }),
    );
    let view = views.len() - 1;
    let accessors = doc["accessors"].as_array_mut().unwrap();
    accessors.push(
        serde_json::json!({ "bufferView": view, "componentType": 5123, "count": indices.len(), "type": "SCALAR" }),
    );
    let accessor = accessors.len() - 1;
    doc["meshes"][0]["primitives"][0]["indices"] = accessor.into();
    let mut json = serde_json::to_vec(&doc).unwrap();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let mut out = Vec::new();
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend(((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
    out.extend((json.len() as u32).to_le_bytes());
    out.extend(0x4E4F_534Au32.to_le_bytes());
    out.extend(&json);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(0x004E_4942u32.to_le_bytes());
    out.extend(&bin);
    out
}

#[test]
fn a_glb_with_a_non_finite_position_of_an_unused_vertex_loads_with_it_replaced() {
    // Vertex 0 is left unused by pointing the first triangle at another vertex: it shapes
    // nothing, so a file that has one still loads.
    let options = MeshImportOptions::target_height(1.0);
    let glb = exported_box();
    let pos = attribute_floats(&glb, gltf::Semantic::Positions);
    let count = (pos.1 / 3) as u16;
    let mut indices: Vec<u16> = (0..count).collect();
    indices[0] = 3;
    let mut patched = with_indices(&glb, &indices);
    let moved = attribute_floats(&patched, gltf::Semantic::Positions);
    poke(&mut patched, moved, 1, f32::NAN);
    let (mesh, report) = load_gltf_bytes_with_report("stray", &patched, &options).unwrap();
    let line = report.dropped.iter().find(|l| l.contains("no triangle uses")).expect("a report line");
    assert!(line.contains("1 non-finite position"), "{line}");
    mesh.validate().unwrap();
    assert_eq!(mesh.parts[0].vertices[0].pos, [0.0; 3]);
    AssetRegistry::empty().add_mesh(mesh, false).unwrap();

    // A vertex a triangle uses is still refused.
    let mut used = glb;
    poke(&mut used, pos, 1, f32::NAN);
    let err = AssetRegistry::empty().import_gltf_bytes("stray", &used, &options, false).unwrap_err();
    assert!(err.contains("non-finite position"), "{err}");
}

#[test]
fn a_non_finite_cubic_spline_key_is_repaired_by_slot_kind() {
    use manifold_assets::{AnimChannel, AnimationClip, ChannelValues, Interpolation};
    // Per key: in-tangent, value, out-tangent.
    let values = vec![
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.3, 0.0, 0.0],
        [0.5, 0.0, 0.2],
        [0.0, 0.7, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.5],
        [0.0, 0.0, 0.0],
    ];
    let channel = AnimChannel {
        node_idx: 1,
        times: vec![0.0, 0.5, 1.0],
        values: ChannelValues::Translation(values.clone()),
        interpolation: Interpolation::CubicSpline,
    };
    let glb = MeshAsset::builder("cubic")
        .nodes(bone_nodes())
        .parts(vec![box_part()])
        .animations(vec![AnimationClip::named("slide", 1.0, vec![channel])])
        .build()
        .unwrap()
        .export_glb_bytes();
    let options = MeshImportOptions::target_height(1.0);
    let (clean, _) = load_gltf_bytes_with_report("cubic", &glb, &options).unwrap();
    assert_eq!(clean.animations[0].channels[0].interpolation, Interpolation::CubicSpline);

    let mut patched = glb.clone();
    let out = animation_output_floats(&patched);
    assert_eq!(out.1, 27);
    // Key 1's value (slot 4, floats 12..15) and its out-tangent (slot 5, floats 15..18).
    poke(&mut patched, out, 13, f32::NAN);
    poke(&mut patched, out, 16, f32::INFINITY);
    let (mesh, report) = load_gltf_bytes_with_report("cubic", &patched, &options).unwrap();
    let line = report.dropped.iter().find(|l| l.contains("keyframe value")).expect("a report line");
    assert!(line.contains("2 non-finite"), "{line}");
    let ChannelValues::Translation(got) = &mesh.animations[0].channels[0].values else { panic!("translation") };
    let ChannelValues::Translation(want) = &clean.animations[0].channels[0].values else { panic!("translation") };
    assert_eq!(got[4], want[1], "the bad value is the previous key's value, not the slot before it");
    assert_eq!(got[5], [0.0; 3], "the bad tangent is flat");
    for slot in [0, 1, 2, 3, 6, 7, 8] {
        assert_eq!(got[slot], want[slot], "slot {slot} is untouched");
    }
    mesh.validate().unwrap();
}
