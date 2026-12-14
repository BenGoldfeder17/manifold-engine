//! Tests for the realism calibration kit, minimal glTF writer, tangents, and manifest (R28a).

use manifold_assets::math::{cross3, dot3, linear_to_srgb, normalize3, unpack_rough_emit};
use manifold_assets::realism_kit::calibration::CHART_SRGB;
use manifold_assets::realism_kit::geom::{MeshBuilder, generate_tangents};
use manifold_assets::realism_kit::gltf_writer::{
    KitImage, KitMaterial, KitMesh, KitNode, KitPrimitive, KitScene, write_glb,
};
use manifold_assets::realism_kit::manifest::KitManifest;
use manifold_assets::realism_kit::maps::{luminance_rec709, perturb_normal};
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::{MESH_TEX_SIZE, MeshImportOptions, load_gltf_bytes_with_options};

fn quick() -> KitOptions {
    KitOptions { seed: 1, profile: KitProfile::Quick, groups: vec![KitGroup::Calibration] }
}

fn glb<'a>(sink: &'a MemorySink, name: &str) -> &'a [u8] {
    sink.files.get(&format!("meshes/{name}.glb")).unwrap_or_else(|| panic!("missing meshes/{name}.glb"))
}

fn yup_to_kit(v: [f32; 3]) -> [f32; 3] {
    [v[2], v[0], v[1]]
}

fn glb_json(bytes: &[u8]) -> serde_json::Value {
    assert!(bytes.len() >= 20, "glb too short");
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json_type = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    assert_eq!(json_type, 0x4E4F_534A, "first chunk must be JSON");
    serde_json::from_slice(&bytes[20..20 + json_len]).expect("parse GLB JSON chunk")
}

#[test]
fn writer_output_is_valid_glb() {
    let mut scene = KitScene::new("valid_glb_test");

    let mut mat0 = KitMaterial::new("textured");
    mat0.base_color_texture = Some(0);
    let mat1 = KitMaterial::new("large");
    scene.materials = vec![mat0, mat1];
    scene.images.push(KitImage {
        name: "tiny".to_string(),
        width: 2,
        height: 2,
        rgba: vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255],
    });

    // Small textured quad (< 65,535 vertices -> UNSIGNED_SHORT 5123).
    let mut quad = MeshBuilder::new();
    quad.add_quad([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0], [1.0, 1.0]);
    let p_small = quad.finish(0);

    // 70,000-vertex strip primitive (> 65,535 -> UNSIGNED_INT 5125).
    let mut p_large = KitPrimitive::new(1);
    let cols: u32 = 35_000;
    p_large.positions.reserve((cols * 2) as usize);
    p_large.normals.reserve((cols * 2) as usize);
    p_large.uvs.reserve((cols * 2) as usize);
    for i in 0..cols {
        let x = i as f32 * 0.001;
        let u = i as f32 / (cols - 1) as f32;
        p_large.positions.push([x, 0.0, 0.0]);
        p_large.positions.push([x, 0.01, 0.0]);
        p_large.normals.push([0.0, 0.0, 1.0]);
        p_large.normals.push([0.0, 0.0, 1.0]);
        p_large.uvs.push([u, 0.0]);
        p_large.uvs.push([u, 1.0]);
    }
    for i in 0..(cols - 1) {
        let a = i * 2;
        p_large.indices.extend_from_slice(&[a, a + 2, a + 3, a, a + 3, a + 1]);
    }
    assert_eq!(p_large.positions.len(), 70_000);

    scene.meshes.push(KitMesh { name: "two_prims".to_string(), primitives: vec![p_small, p_large] });
    let mut root = KitNode::new("root");
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);

    let bytes = write_glb(&scene).expect("write_glb");
    assert_eq!(&bytes[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, bytes.len());

    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(json_len % 4, 0);
    let bin_hdr = 20 + json_len;
    let bin_len = u32::from_le_bytes(bytes[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
    assert_eq!(bin_len % 4, 0);
    assert_eq!(bin_hdr + 8 + bin_len, bytes.len());

    let doc = gltf::Gltf::from_slice(&bytes).expect("gltf::Gltf::from_slice");
    let json = glb_json(&bytes);
    assert!(json.get("extensionsRequired").is_none(), "must not emit extensionsRequired");

    let prims: Vec<_> = doc.meshes().next().unwrap().primitives().collect();
    assert_eq!(prims.len(), 2);
    assert_eq!(prims[0].indices().unwrap().data_type(), gltf::accessor::DataType::U16);
    assert_eq!(prims[1].indices().unwrap().data_type(), gltf::accessor::DataType::U32);
    let accs = json["accessors"].as_array().unwrap();
    let i0 = json["meshes"][0]["primitives"][0]["indices"].as_u64().unwrap() as usize;
    let i1 = json["meshes"][0]["primitives"][1]["indices"].as_u64().unwrap() as usize;
    assert_eq!(accs[i0]["componentType"].as_u64(), Some(5123));
    assert_eq!(accs[i1]["componentType"].as_u64(), Some(5125));
}

fn minimal_valid_scene() -> KitScene {
    let mut scene = KitScene::new("valid");
    scene.materials.push(KitMaterial::new("m"));
    let mut mb = MeshBuilder::new();
    mb.add_quad([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0], [1.0, 1.0]);
    scene.meshes.push(KitMesh { name: "q".to_string(), primitives: vec![mb.finish(0)] });
    let mut root = KitNode::new("root");
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene
}

#[test]
fn writer_rejects_bad_input_without_panicking() {
    // 1. Attribute length mismatch.
    let mut s = minimal_valid_scene();
    s.meshes[0].primitives[0].normals.pop();
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("normals"), "expected normals mismatch, got: {err}");

    // 2. Index out of range.
    let mut s = minimal_valid_scene();
    s.meshes[0].primitives[0].indices[0] = 99;
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("out of range"), "expected index out of range, got: {err}");

    // 3. indices.len() == 4.
    let mut s = minimal_valid_scene();
    s.meshes[0].primitives[0].indices.truncate(4);
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("multiple of 3"), "expected multiple of 3, got: {err}");

    // 4. NaN position.
    let mut s = minimal_valid_scene();
    s.meshes[0].primitives[0].positions[0][0] = f32::NAN;
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("non-finite"), "expected non-finite position, got: {err}");

    // 5. Zero normal.
    let mut s = minimal_valid_scene();
    s.meshes[0].primitives[0].normals[0] = [0.0, 0.0, 0.0];
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("unit"), "expected unit normal error, got: {err}");

    // 6. Tangent w = 0.5.
    let mut s = minimal_valid_scene();
    s.meshes[0].primitives[0].tangents.as_mut().unwrap()[0][3] = 0.5;
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("handedness"), "expected tangent handedness error, got: {err}");

    // 7. Material index out of range.
    let mut s = minimal_valid_scene();
    s.meshes[0].primitives[0].material = 5;
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("material"), "expected material error, got: {err}");

    // 8. Node child cycle.
    let mut s = minimal_valid_scene();
    let mut n1 = KitNode::new("n1");
    n1.children.push(0);
    s.nodes[0].children.push(1);
    s.nodes.push(n1);
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("cycle") || err.contains("root"), "expected cycle/root error, got: {err}");

    // 9. Image rgba wrong length.
    let mut s = minimal_valid_scene();
    s.images.push(KitImage { name: "bad".to_string(), width: 2, height: 2, rgba: vec![0; 10] });
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("rgba"), "expected rgba length error, got: {err}");

    // 10. emissive_factor of 1.5.
    let mut s = minimal_valid_scene();
    s.materials[0].emissive_factor = [1.5, 0.0, 0.0];
    let err = write_glb(&s).unwrap_err();
    assert!(err.contains("emissive_factor"), "expected emissive_factor error, got: {err}");
}

#[test]
fn writer_round_trips_attributes_through_the_gltf_crate() {
    let mut scene = KitScene::new("box_roundtrip");
    scene.materials.push(KitMaterial::new("m"));
    let mut mb = MeshBuilder::new();
    mb.add_box([-0.2, -0.3, 0.0], [0.4, 0.5, 0.6], 2.0);
    let prim = mb.finish(0);
    let expected_pos = prim.positions.clone();
    let expected_nor = prim.normals.clone();
    let expected_tan = prim.tangents.clone().unwrap();
    let expected_uv = prim.uvs.clone();

    scene.meshes.push(KitMesh { name: "box".to_string(), primitives: vec![prim] });
    let mut root = KitNode::new("root");
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);

    let bytes = write_glb(&scene).expect("write_glb");
    let (doc, buffers, _) = gltf::import_slice(&bytes).expect("gltf::import_slice");
    let gp = doc.meshes().next().unwrap().primitives().next().unwrap();
    let reader = gp.reader(|buf| Some(&buffers[buf.index()].0));

    let pos: Vec<[f32; 3]> = reader.read_positions().unwrap().map(yup_to_kit).collect();
    let nor: Vec<[f32; 3]> = reader.read_normals().unwrap().map(yup_to_kit).collect();
    let tan: Vec<[f32; 4]> = reader.read_tangents().unwrap().map(|t| [t[2], t[0], t[1], t[3]]).collect();
    let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0).unwrap().into_f32().collect();

    assert_eq!(pos.len(), expected_pos.len());
    for i in 0..pos.len() {
        for k in 0..3 {
            assert!((pos[i][k] - expected_pos[i][k]).abs() <= 1e-6);
            assert!((nor[i][k] - expected_nor[i][k]).abs() <= 1e-6);
            assert!((tan[i][k] - expected_tan[i][k]).abs() <= 1e-6);
        }
        assert_eq!(tan[i][3], expected_tan[i][3]);
        for k in 0..2 {
            assert!((uvs[i][k] - expected_uv[i][k]).abs() <= 1e-6);
        }
    }
}

#[test]
fn tangents_follow_the_gltf_convention() {
    // Plain quad: du = +x, dv = -y, N = +z -> T = (+1, 0, 0), w = +1, B = cross(N, T)*w = +y.
    let mut plain = MeshBuilder::new();
    plain.add_quad([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0], [1.0, 1.0]);
    let tp = generate_tangents(&plain.positions, &plain.normals, &plain.uvs, &plain.indices);
    for (t, n) in tp.iter().zip(plain.normals.iter()) {
        assert!((t[0] - 1.0).abs() < 1e-5 && t[1].abs() < 1e-5 && t[2].abs() < 1e-5 && (t[3] - 1.0).abs() < 1e-5);
        let b = cross3(*n, [t[0], t[1], t[2]]);
        let b = [b[0] * t[3], b[1] * t[3], b[2] * t[3]];
        assert!(b[0].abs() < 1e-5 && (b[1] - 1.0).abs() < 1e-5 && b[2].abs() < 1e-5);
    }

    // Mirrored quad: du = -x, dv = -y, N forced to +z -> T = (-1, 0, 0), w = -1, B still +y.
    let mut mir = MeshBuilder::new();
    mir.add_quad_with_normal(
        [1.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, 1.0],
    );
    let tm = generate_tangents(&mir.positions, &mir.normals, &mir.uvs, &mir.indices);
    for (t, n) in tm.iter().zip(mir.normals.iter()) {
        assert!((t[0] + 1.0).abs() < 1e-5 && t[1].abs() < 1e-5 && t[2].abs() < 1e-5 && (t[3] + 1.0).abs() < 1e-5);
        let b = cross3(*n, [t[0], t[1], t[2]]);
        let b = [b[0] * t[3], b[1] * t[3], b[2] * t[3]];
        assert!(b[0].abs() < 1e-5 && (b[1] - 1.0).abs() < 1e-5 && b[2].abs() < 1e-5);
    }

    // UV sphere: unit, orthogonal to N within 1e-4, w == +1 everywhere.
    let mut sp = MeshBuilder::new();
    sp.add_uv_sphere([0.0, 0.0, 0.0], 0.5, 24, 12);
    let ts = generate_tangents(&sp.positions, &sp.normals, &sp.uvs, &sp.indices);
    for (t, n) in ts.iter().zip(sp.normals.iter()) {
        let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "sphere tangent not unit: {len}");
        assert!(dot3([t[0], t[1], t[2]], *n).abs() < 1e-4, "sphere tangent not orthogonal to normal");
        assert_eq!(t[3], 1.0, "sphere tangent handedness must be +1");
    }
}

#[test]
fn calibration_assets_parse_and_import() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick(), &mut sink).expect("generate calibration");
    assert_eq!(manifest.meshes.len(), 9);
    let import_opts = MeshImportOptions::real_scale().keep_origin();

    for entry in &manifest.meshes {
        let bytes = sink.files.get(&entry.file).unwrap_or_else(|| panic!("missing {}", entry.file));
        gltf::Gltf::from_slice(bytes).unwrap_or_else(|e| panic!("gltf validate {} failed: {e}", entry.name));
        let asset = load_gltf_bytes_with_options(&entry.name, bytes, &import_opts)
            .unwrap_or_else(|e| panic!("import {} failed: {e}", entry.name));
        assert_eq!(asset.rest_bvh.tris.len() as u64, entry.triangles, "{} triangle count mismatch", entry.name);
        for k in 0..3 {
            let exp_min = entry.bounds_min_m[k] as f32 / 2.0;
            let exp_max = entry.bounds_max_m[k] as f32 / 2.0;
            assert!(
                (asset.rest_bvh.aabb_min[k] - exp_min).abs() <= 1e-3,
                "{} aabb_min[{k}]: got {} expected {exp_min}",
                entry.name,
                asset.rest_bvh.aabb_min[k]
            );
            assert!(
                (asset.rest_bvh.aabb_max[k] - exp_max).abs() <= 1e-3,
                "{} aabb_max[{k}]: got {} expected {exp_max}",
                entry.name,
                asset.rest_bvh.aabb_max[k]
            );
        }
    }
}

#[test]
fn board_spheres_carry_roughness_and_metallic() {
    let mut sink = MemorySink::default();
    let _ = generate_into(&quick(), &mut sink).expect("generate calibration");
    let bytes = glb(&sink, "kit_calibration_board");
    let asset =
        load_gltf_bytes_with_options("kit_calibration_board", bytes, &MeshImportOptions::real_scale().keep_origin())
            .expect("import board");
    assert_eq!(asset.parts.len(), 51);
    let expected_srgb = (linear_to_srgb(0.5) * 255.0).round() as u32;
    assert_eq!(expected_srgb, 188);
    let expected_rgb = expected_srgb | (expected_srgb << 8) | (expected_srgb << 16);

    for r in 0..7 {
        for c in 0..7 {
            let tri = &asset.parts[1 + 7 * r + c].tris[0];
            assert!(
                (tri.metallic - r as f32 / 6.0).abs() <= 1e-6,
                "sphere ({r},{c}) metallic {} != {}",
                tri.metallic,
                r as f32 / 6.0
            );
            let (rough, _) = unpack_rough_emit(tri.rough_emit);
            assert!((rough - c as f32 / 6.0).abs() <= 2e-5, "sphere ({r},{c}) rough {rough} != {}", c as f32 / 6.0);
            assert_eq!(tri.rgba & 0x00FF_FFFF, expected_rgb, "sphere ({r},{c}) base sRGB");
        }
    }
}

#[test]
fn colour_chart_patches_hold_their_srgb_values() {
    let mut sink = MemorySink::default();
    let _ = generate_into(&quick(), &mut sink).expect("generate calibration");
    let bytes = glb(&sink, "kit_calibration_board");

    // 1. Exact patch centres in the GLB's embedded PNG image.
    let (_, _, images) = gltf::import_slice(bytes).expect("gltf::import_slice");
    assert_eq!(images.len(), 1);
    let img = &images[0];
    let bpp = match img.format {
        gltf::image::Format::R8G8B8A8 => 4,
        gltf::image::Format::R8G8B8 => 3,
        other => panic!("unexpected chart image format {other:?}"),
    };
    let cw = img.width / 6;
    let ch = img.height / 4;
    for (k, &expected_rgb) in CHART_SRGB.iter().enumerate() {
        let col = (k % 6) as u32;
        let row = (k / 6) as u32;
        let x = col * cw + cw / 2;
        let y = row * ch + ch / 2;
        let o = ((y * img.width + x) as usize) * bpp;
        let got = [img.pixels[o], img.pixels[o + 1], img.pixels[o + 2]];
        assert_eq!(got, expected_rgb, "GLB chart patch {k} mismatch");
    }

    // 2. Patch centres in the imported mesh's first texture layer (256x256 resampled copy).
    let asset =
        load_gltf_bytes_with_options("kit_calibration_board", bytes, &MeshImportOptions::real_scale().keep_origin())
            .expect("import board");
    assert!(!asset.textures.is_empty());
    let layer: &[u8] = &asset.textures[0];
    assert_eq!(layer.len(), (MESH_TEX_SIZE * MESH_TEX_SIZE * 4) as usize);
    for (k, &expected_rgb) in CHART_SRGB.iter().enumerate() {
        let col = (k % 6) as f32;
        let row = (k / 6) as f32;
        let u = (col + 0.5) / 6.0;
        let v = (row + 0.5) / 4.0;
        let x = ((u * MESH_TEX_SIZE as f32).floor() as u32).min(MESH_TEX_SIZE - 1);
        let y = ((v * MESH_TEX_SIZE as f32).floor() as u32).min(MESH_TEX_SIZE - 1);
        let o = ((y * MESH_TEX_SIZE + x) * 4) as usize;
        for ch_i in 0..3 {
            let diff = (layer[o + ch_i] as i32 - expected_rgb[ch_i] as i32).abs();
            assert!(
                diff <= 1,
                "imported chart patch {k} ch {ch_i}: got {} expected {}",
                layer[o + ch_i],
                expected_rgb[ch_i]
            );
        }
    }
}

#[test]
fn glass_and_fixture_materials_say_what_they_are() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick(), &mut sink).expect("generate calibration");

    // Thin glass pane.
    let pane_json = glb_json(glb(&sink, "kit_glass_pane"));
    let pane_mat = &pane_json["materials"][0];
    assert_eq!(pane_mat["doubleSided"].as_bool(), Some(true));
    let pane_ext = &pane_mat["extensions"];
    assert_eq!(pane_ext["KHR_materials_transmission"]["transmissionFactor"].as_f64(), Some(1.0));
    assert_eq!(pane_ext["KHR_materials_ior"]["ior"].as_f64(), Some(1.5));
    assert!(pane_ext.get("KHR_materials_volume").is_none());
    let pane_used: Vec<&str> =
        pane_json["extensionsUsed"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(pane_used, vec!["KHR_materials_ior", "KHR_materials_transmission"]);

    // Solid glass bottle.
    let bot_json = glb_json(glb(&sink, "kit_glass_bottle"));
    let bot_ext = &bot_json["materials"][0]["extensions"];
    let vol = &bot_ext["KHR_materials_volume"];
    assert!((vol["thicknessFactor"].as_f64().unwrap() - 0.08).abs() < 1e-6);
    assert!((vol["attenuationDistance"].as_f64().unwrap() - 0.15).abs() < 1e-6);
    let col = vol["attenuationColor"].as_array().unwrap();
    assert!((col[0].as_f64().unwrap() - 0.75).abs() < 1e-6);
    assert!((col[1].as_f64().unwrap() - 0.90).abs() < 1e-6);
    assert!((col[2].as_f64().unwrap() - 0.78).abs() < 1e-6);
    let bot_used: Vec<&str> =
        bot_json["extensionsUsed"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(bot_used, vec!["KHR_materials_ior", "KHR_materials_transmission", "KHR_materials_volume"]);

    // Emissive fixture.
    let fix_json = glb_json(glb(&sink, "kit_emissive_fixture"));
    let diff_mat = &fix_json["materials"][1];
    let ef = diff_mat["emissiveFactor"].as_array().unwrap();
    let ef3 = [
        ef[0].as_f64().unwrap() as f32,
        ef[1].as_f64().unwrap() as f32,
        ef[2].as_f64().unwrap() as f32,
    ];
    let strength = diff_mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64().unwrap();
    let lum = strength * f64::from(luminance_rec709(ef3));
    assert!((lum - 2000.0).abs() / 2000.0 <= 1e-4, "emissive luminance {lum} != 2000");

    let fix_entry = manifest.mesh("kit_emissive_fixture").expect("fixture entry");
    let flux = fix_entry.facts["flux_lm"];
    let expected_flux = std::f64::consts::PI * 2000.0 * 0.3364;
    assert!((flux - expected_flux).abs() / expected_flux <= 1e-6, "flux_lm {flux} != {expected_flux}");
}

#[test]
fn orientation_tiles_light_from_the_left_and_top() {
    let mut sink = MemorySink::default();
    let _ = generate_into(&quick(), &mut sink).expect("generate calibration");

    for tile_name in ["kit_orientation_tile_floor", "kit_orientation_tile_wall"] {
        let bytes = glb(&sink, tile_name);
        let (doc, buffers, images) = gltf::import_slice(bytes).expect("gltf::import_slice tile");
        assert_eq!(images.len(), 1);
        let img = &images[0];
        let bpp = match img.format {
            gltf::image::Format::R8G8B8A8 => 4,
            gltf::image::Format::R8G8B8 => 3,
            other => panic!("unexpected normal format {other:?}"),
        };
        let texel_at = |u: f32, v: f32| -> [u8; 3] {
            let x = ((u * img.width as f32).floor() as u32).min(img.width - 1);
            let y = ((v * img.height as f32).floor() as u32).min(img.height - 1);
            let o = ((y * img.width + x) as usize) * bpp;
            [img.pixels[o], img.pixels[o + 1], img.pixels[o + 2]]
        };

        let prims: Vec<_> = doc.meshes().next().unwrap().primitives().collect();
        assert_eq!(prims.len(), 2);

        // Read constant normal & tangent of plain (0) and mirrored (1) sub-tiles in kit space.
        let read_nt = |p: &gltf::Primitive<'_>| -> ([f32; 3], [f32; 4]) {
            let r = p.reader(|b| Some(&buffers[b.index()].0));
            let n = yup_to_kit(r.read_normals().unwrap().next().unwrap());
            let t_yup = r.read_tangents().unwrap().next().unwrap();
            let t = [t_yup[2], t_yup[0], t_yup[1], t_yup[3]];
            (n, t)
        };
        let (n_plain, t_plain) = read_nt(&prims[0]);
        let (n_mir, t_mir) = read_nt(&prims[1]);
        let t_plain_xyz = [t_plain[0], t_plain[1], t_plain[2]];
        let b_plain = cross3(n_plain, t_plain_xyz);
        let b_plain = [b_plain[0] * t_plain[3], b_plain[1] * t_plain[3], b_plain[2] * t_plain[3]];

        // World lights: from plain sub-tile's image left (-T_plain + N) and image top (B_plain + N).
        let l_left = normalize3([-t_plain[0] + n_plain[0], -t_plain[1] + n_plain[1], -t_plain[2] + n_plain[2]]);
        let l_top = normalize3([b_plain[0] + n_plain[0], b_plain[1] + n_plain[1], b_plain[2] + n_plain[2]]);

        for &cv in &[0.25_f32, 0.50, 0.75] {
            for &cu in &[0.25_f32, 0.50, 0.75] {
                // Plain sub-tile: world-left is u - 0.06, world-right is u + 0.06.
                let nl = perturb_normal(n_plain, t_plain, texel_at(cu - 0.06, cv), 1.0);
                let nr = perturb_normal(n_plain, t_plain, texel_at(cu + 0.06, cv), 1.0);
                assert!(
                    dot3(nl, l_left) - dot3(nr, l_left) >= 0.1,
                    "{tile_name} plain dome ({cu},{cv}) left lighting failed"
                );
                // Mirrored sub-tile: world-left is image-right (u + 0.06), world-right is image-left (u - 0.06).
                let ml = perturb_normal(n_mir, t_mir, texel_at(cu + 0.06, cv), 1.0);
                let mr = perturb_normal(n_mir, t_mir, texel_at(cu - 0.06, cv), 1.0);
                assert!(
                    dot3(ml, l_left) - dot3(mr, l_left) >= 0.1,
                    "{tile_name} mirrored dome ({cu},{cv}) left lighting failed"
                );
                // Top light: image-top is v - 0.06 on both sub-tiles.
                for (tag, n, t) in [("plain", n_plain, t_plain), ("mirrored", n_mir, t_mir)] {
                    let nt = perturb_normal(n, t, texel_at(cu, cv - 0.06), 1.0);
                    let nb = perturb_normal(n, t, texel_at(cu, cv + 0.06), 1.0);
                    assert!(
                        dot3(nt, l_top) - dot3(nb, l_top) >= 0.1,
                        "{tile_name} {tag} dome ({cu},{cv}) top lighting failed"
                    );
                }
            }
        }
    }

    // Reference image: kit_orientation_tile_lit_left.png has left brighter than right for every dome.
    let ref_png = sink.files.get("references/kit_orientation_tile_lit_left.png").expect("lit_left ref");
    let dec = png::Decoder::new(std::io::Cursor::new(ref_png));
    let mut reader = dec.read_info().expect("decode lit_left png");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("read lit_left frame");
    let lum_at = |u: f32, v: f32| -> f32 {
        let x = ((u * info.width as f32).floor() as u32).min(info.width - 1);
        let y = ((v * info.height as f32).floor() as u32).min(info.height - 1);
        buf[((y * info.width + x) * 4) as usize] as f32 / 255.0
    };
    for &cv in &[0.25_f32, 0.50, 0.75] {
        for &cu in &[0.25_f32, 0.50, 0.75] {
            assert!(
                lum_at(cu - 0.06, cv) - lum_at(cu + 0.06, cv) >= 0.1,
                "lit_left reference dome ({cu},{cv}) not brighter on left"
            );
        }
    }
}

#[test]
fn calibration_is_deterministic_and_seed_independent() {
    let mut s1 = MemorySink::default();
    let m1 = generate_into(&quick(), &mut s1).expect("run 1");

    let mut s2 = MemorySink::default();
    let m2 = generate_into(&quick(), &mut s2).expect("run 2");
    assert_eq!(m1, m2);
    assert_eq!(s1.files, s2.files);

    let mut s_seed2 = MemorySink::default();
    let opts2 = KitOptions { seed: 2, ..quick() };
    let _ = generate_into(&opts2, &mut s_seed2).expect("seed 2");
    for (k, v) in &s1.files {
        if k == "kit.toml" {
            continue;
        }
        assert_eq!(s_seed2.files.get(k), Some(v), "calibration file {k} changed with seed");
    }

    // Quick and Full report identical triangle counts for every calibration mesh.
    let mut s_full = MemorySink::default();
    let opts_full = KitOptions { seed: 1, profile: KitProfile::Full, groups: vec![KitGroup::Calibration] };
    let m_full = generate_into(&opts_full, &mut s_full).expect("full calibration");
    assert_eq!(m1.meshes.len(), m_full.meshes.len());
    for (a, b) in m1.meshes.iter().zip(m_full.meshes.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.triangles, b.triangles, "{} triangle count differed between Quick and Full", a.name);
    }
}

#[test]
fn manifest_round_trips_through_toml() {
    let mut sink = MemorySink::default();
    let manifest = generate_into(&quick(), &mut sink).expect("generate calibration");
    let toml_bytes = sink.files.get("kit.toml").expect("kit.toml");
    let toml_str = std::str::from_utf8(toml_bytes).expect("utf-8 kit.toml");
    let parsed = KitManifest::from_toml_str(toml_str).expect("parse kit.toml");
    assert_eq!(parsed, manifest);

    let bad = toml_str.replacen("kit_version = 1", "kit_version = 2", 1);
    let err = KitManifest::from_toml_str(&bad).unwrap_err();
    assert!(err.contains("kit_version"), "expected kit_version error, got: {err}");
}
