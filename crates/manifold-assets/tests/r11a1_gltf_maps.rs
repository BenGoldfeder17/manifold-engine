//! R11a1: glTF core PBR map import, single-UV-set / KHR_texture_transform baking, TANGENT keeping,
//! import reporting, and GLB round-trip export tests.

use std::collections::BTreeSet;
use std::time::Instant;

use manifold_assets::math::pack_rough_emit;
use manifold_assets::{
    MESH_TEX_LARGE_BIT, MeshImportOptions, NO_MESH_TEX, builtin_mesh_catalog, export_glb, is_large_layer,
    load_gltf_bytes_with_options, load_gltf_bytes_with_report,
};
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

fn encode_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(rgba).unwrap();
    }
    buf
}

fn solid_png(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        rgba.extend_from_slice(&px);
    }
    encode_png(w, h, &rgba)
}

fn striped_normal_png(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            // Alternate +x (255, 128, 128) and +y (128, 255, 128) columns so reduction yields alpha < 255.
            if x % 2 == 0 {
                rgba.extend_from_slice(&[255, 128, 128, 255]);
            } else {
                rgba.extend_from_slice(&[128, 255, 128, 255]);
            }
        }
    }
    encode_png(w, h, &rgba)
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Builder for single-quad glTF test fixtures with custom images, materials, UV sets, and tangents.
struct QuadFixture {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
    uv0: Vec<[f32; 2]>,
    uv1: Option<Vec<[f32; 2]>>,
    tangents: Option<Vec<[f32; 4]>>,
    extensions_used: Vec<String>,
}

impl QuadFixture {
    fn new() -> Self {
        Self {
            bin: Vec::new(),
            views: Vec::new(),
            accessors: Vec::new(),
            images: Vec::new(),
            textures: Vec::new(),
            uv0: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            uv1: None,
            tangents: None,
            extensions_used: Vec::new(),
        }
    }

    fn push_view(&mut self, data: &[u8]) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let off = self.bin.len();
        self.bin.extend_from_slice(data);
        let idx = self.views.len();
        self.views.push(json!({ "buffer": 0, "byteOffset": off, "byteLength": data.len() }));
        idx
    }

    fn push_image(&mut self, name: Option<&str>, bytes: &[u8]) -> usize {
        let bv = self.push_view(bytes);
        let img_idx = self.images.len();
        let mut img = json!({ "bufferView": bv, "mimeType": "image/png" });
        if let Some(n) = name {
            img["name"] = json!(n);
        }
        self.images.push(img);
        let tex_idx = self.textures.len();
        self.textures.push(json!({ "source": img_idx }));
        tex_idx
    }

    fn build(mut self, material: Value) -> Vec<u8> {
        let pos = floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
        let nrm = floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        let idx = u16s(&[0, 1, 2, 0, 2, 3]);
        let uv0_f: Vec<f32> = self.uv0.iter().flatten().copied().collect();
        let uv0 = floats(&uv0_f);

        let bv_pos = self.push_view(&pos);
        let bv_nrm = self.push_view(&nrm);
        let bv_idx = self.push_view(&idx);
        let bv_uv0 = self.push_view(&uv0);

        self.accessors.push(json!({
            "bufferView": bv_pos, "componentType": 5126, "count": 4, "type": "VEC3",
            "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
        }));
        self.accessors.push(json!({ "bufferView": bv_nrm, "componentType": 5126, "count": 4, "type": "VEC3" }));
        self.accessors.push(json!({ "bufferView": bv_idx, "componentType": 5123, "count": 6, "type": "SCALAR" }));
        self.accessors.push(json!({ "bufferView": bv_uv0, "componentType": 5126, "count": 4, "type": "VEC2" }));

        let mut attrs = json!({ "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 3 });

        if let Some(uv1_vec) = self.uv1.take() {
            let flat: Vec<f32> = uv1_vec.iter().flatten().copied().collect();
            let bv = self.push_view(&floats(&flat));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": bv, "componentType": 5126, "count": uv1_vec.len(), "type": "VEC2"
            }));
            attrs["TEXCOORD_1"] = json!(acc);
        }

        if let Some(tan_vec) = self.tangents.take() {
            let flat: Vec<f32> = tan_vec.iter().flatten().copied().collect();
            let bv = self.push_view(&floats(&flat));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": bv, "componentType": 5126, "count": tan_vec.len(), "type": "VEC4"
            }));
            attrs["TANGENT"] = json!(acc);
        }

        let mut doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "quad_node", "mesh": 0 }],
            "meshes": [{
                "name": "quad",
                "primitives": [{ "attributes": attrs, "indices": 2, "material": 0 }]
            }],
            "materials": [material],
            "buffers": [{ "byteLength": self.bin.len() }],
            "bufferViews": self.views,
            "accessors": self.accessors,
        });
        if !self.images.is_empty() {
            doc["images"] = json!(self.images);
            doc["textures"] = json!(self.textures);
        }
        if !self.extensions_used.is_empty() {
            doc["extensionsUsed"] = json!(self.extensions_used);
        }
        glb(&doc, &self.bin)
    }
}

fn layer_bytes(asset: &manifold_assets::MeshAsset, word: u32) -> &[u8] {
    if is_large_layer(word) {
        &asset.large_textures[(word & !MESH_TEX_LARGE_BIT) as usize]
    } else {
        &asset.textures[word as usize]
    }
}

#[test]
fn maps_become_layers_of_the_right_kind_and_size() {
    let mut f = QuadFixture::new();
    let t_base = f.push_image(Some("base"), &solid_png(300, 300, [180, 120, 60, 255]));
    let t_norm = f.push_image(Some("norm"), &solid_png(512, 512, [255, 128, 128, 10]));
    let t_mr = f.push_image(Some("mr"), &solid_png(256, 256, [0, 128, 64, 255]));
    let t_occ = f.push_image(Some("occ"), &solid_png(256, 256, [200, 0, 0, 255]));
    let t_emit = f.push_image(Some("emit"), &solid_png(64, 64, [40, 80, 120, 12]));

    let bytes = f.build(json!({
        "name": "full_pbr",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": t_base },
            "metallicRoughnessTexture": { "index": t_mr },
            "roughnessFactor": 0.65,
            "metallicFactor": 0.25
        },
        "normalTexture": { "index": t_norm, "scale": 1.35 },
        "occlusionTexture": { "index": t_occ, "strength": 0.8 },
        "emissiveTexture": { "index": t_emit },
        "emissiveFactor": [1.0, 1.0, 1.0],
        "doubleSided": true
    }));

    let opts = MeshImportOptions::target_height(1.0).with_texture_size(1024);
    let (asset, report) = load_gltf_bytes_with_report("full", &bytes, &opts).unwrap();

    assert_eq!(asset.materials.len(), 1);
    let mat = &asset.materials[0];
    assert_eq!(mat.name, "full_pbr");
    assert!(is_large_layer(mat.base_layer));
    assert!(is_large_layer(mat.normal_layer));
    assert!(!is_large_layer(mat.orm_layer) && mat.orm_layer != NO_MESH_TEX);
    assert!(!is_large_layer(mat.emissive_layer) && mat.emissive_layer != NO_MESH_TEX);
    assert_eq!(asset.large_textures.len(), 2);
    assert_eq!(asset.textures.len(), 2);
    assert!(mat.has_maps());
    assert_eq!(mat.normal_scale, 1.35);
    assert_eq!(mat.occlusion_strength, 0.8);
    assert_eq!(mat.emissive, [1.0, 1.0, 1.0]);
    assert!(mat.double_sided);

    assert_eq!(asset.parts[0].surface.material, 1);
    assert!(asset.parts[0].tris.iter().all(|t| t.tex_layer == mat.base_layer));

    let orm = layer_bytes(&asset, mat.orm_layer);
    assert!(orm.as_chunks::<4>().0.iter().all(|&p| p == [200, 128, 64, 255]));

    let nrm = layer_bytes(&asset, mat.normal_layer);
    for &p in nrm.as_chunks::<4>().0 {
        let nx = 2.0 * (p[0] as f32 / 255.0) - 1.0;
        let ny = 2.0 * (p[1] as f32 / 255.0) - 1.0;
        let nz = 2.0 * (p[2] as f32 / 255.0) - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() <= 2.0 / 127.0, "non-unit normal {p:?} len={len}");
        assert!((nx - 1.0).abs() <= 2.0 / 127.0, "expected +x normal, got {p:?}");
        assert_eq!(p[3], 255, "enlarged normal alpha must be 255");
    }

    let em = layer_bytes(&asset, mat.emissive_layer);
    assert!(em.as_chunks::<4>().0.iter().all(|&p| p == [40, 80, 120, 255]));

    assert_eq!(report.kept.len(), 1);
    assert!(
        report.kept[0].contains("normal map")
            && report.kept[0].contains("ORM")
            && report.kept[0].contains("emissive map")
    );
    assert!(report.dropped.is_empty(), "unexpected drops: {:?}", report.dropped);
    assert!(report.reduced.is_empty(), "unexpected reductions: {:?}", report.reduced);
}

#[test]
fn packed_orm_image_is_taken_as_is() {
    let mut f = QuadFixture::new();
    let t_base = f.push_image(None, &solid_png(64, 64, [200, 200, 200, 255]));
    let mut orm_rgba = Vec::with_capacity(256 * 256 * 4);
    for y in 0..256u32 {
        for x in 0..256u32 {
            orm_rgba.extend_from_slice(&[((x + y) % 256) as u8, (x % 256) as u8, (y % 256) as u8, 37]);
        }
    }
    let t_orm = f.push_image(None, &encode_png(256, 256, &orm_rgba));

    let bytes = f.build(json!({
        "name": "packed",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": t_base },
            "metallicRoughnessTexture": { "index": t_orm }
        },
        "occlusionTexture": { "index": t_orm }
    }));

    let (asset, _) = load_gltf_bytes_with_report("packed", &bytes, &MeshImportOptions::target_height(1.0)).unwrap();
    assert_eq!(asset.textures.len(), 2, "expected base + 1 packed ORM layer");
    let mat = &asset.materials[0];
    let got = layer_bytes(&asset, mat.orm_layer);
    for (g, s) in got.as_chunks::<4>().0.iter().zip(orm_rgba.as_chunks::<4>().0.iter()) {
        assert_eq!(g, &[s[0], s[1], s[2], 255]);
    }
}

#[test]
fn missing_orm_sources_read_as_one() {
    // Only metallic-roughness -> r = 255.
    let mut f1 = QuadFixture::new();
    let t_mr = f1.push_image(None, &solid_png(64, 64, [10, 140, 50, 255]));
    let b1 = f1.build(json!({
        "name": "mr_only",
        "pbrMetallicRoughness": { "metallicRoughnessTexture": { "index": t_mr } }
    }));
    let (a1, _) = load_gltf_bytes_with_report("mr", &b1, &MeshImportOptions::target_height(1.0)).unwrap();
    let orm1 = layer_bytes(&a1, a1.materials[0].orm_layer);
    assert!(orm1.as_chunks::<4>().0.iter().all(|&p| p == [255, 140, 50, 255]));

    // Only occlusion -> g = b = 255.
    let mut f2 = QuadFixture::new();
    let t_occ = f2.push_image(None, &solid_png(64, 64, [175, 20, 30, 255]));
    let b2 = f2.build(json!({
        "name": "occ_only",
        "occlusionTexture": { "index": t_occ }
    }));
    let (a2, _) = load_gltf_bytes_with_report("occ", &b2, &MeshImportOptions::target_height(1.0)).unwrap();
    let orm2 = layer_bytes(&a2, a2.materials[0].orm_layer);
    assert!(orm2.as_chunks::<4>().0.iter().all(|&p| p == [175, 255, 255, 255]));
}

#[test]
fn texture_transform_is_baked_into_the_uvs() {
    let mut f = QuadFixture::new();
    let t_base = f.push_image(None, &solid_png(64, 64, [150, 150, 150, 255]));
    let t_norm = f.push_image(None, &solid_png(64, 64, [128, 128, 255, 255]));
    let t_occ = f.push_image(None, &solid_png(64, 64, [180, 0, 0, 255]));
    f.extensions_used = vec!["KHR_texture_transform".into()];

    let r = std::f32::consts::FRAC_PI_2;
    let tf = json!({ "offset": [0.5, 0.25], "rotation": r, "scale": [2.0, 3.0] });
    let bytes = f.build(json!({
        "name": "xf_mat",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": t_base, "extensions": { "KHR_texture_transform": tf } }
        },
        "normalTexture": { "index": t_norm, "extensions": { "KHR_texture_transform": tf } },
        "occlusionTexture": { "index": t_occ }
    }));

    let (asset, report) = load_gltf_bytes_with_report("xf", &bytes, &MeshImportOptions::target_height(1.0)).unwrap();
    let (s, c) = r.sin_cos();
    let want = |u: f32, v: f32| [0.5 + c * 2.0 * u + s * 3.0 * v, 0.25 - s * 2.0 * u + c * 3.0 * v];
    for (&raw_uv, v) in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].iter().zip(&asset.parts[0].vertices) {
        let exp = want(raw_uv[0], raw_uv[1]);
        assert!(
            (v.uv[0] - exp[0]).abs() < 1.0e-5 && (v.uv[1] - exp[1]).abs() < 1.0e-5,
            "raw={raw_uv:?}: got {:?}, expected {exp:?}",
            v.uv
        );
    }
    assert_ne!(asset.materials[0].normal_layer, NO_MESH_TEX, "normal with matching transform must be kept");
    assert_eq!(asset.materials[0].orm_layer, NO_MESH_TEX, "occlusion without transform must be dropped");
    assert!(
        report.dropped.iter().any(|l| l.contains("occlusionTexture") && l.contains("xf_mat")),
        "expected occlusion drop report, got {:?}",
        report.dropped
    );
}

#[test]
fn maps_on_another_uv_set_are_dropped_and_reported() {
    // Base & MR on set 0, occlusion on set 1 -> ORM from MR only, dropped line naming TEXCOORD_1.
    let mut f1 = QuadFixture::new();
    f1.uv1 = Some(vec![[0.2, 0.3], [0.8, 0.3], [0.8, 0.9], [0.2, 0.9]]);
    let t_base = f1.push_image(None, &solid_png(64, 64, [200, 100, 50, 255]));
    let t_mr = f1.push_image(None, &solid_png(64, 64, [0, 111, 222, 255]));
    let t_occ = f1.push_image(None, &solid_png(64, 64, [55, 0, 0, 255]));
    let b1 = f1.build(json!({
        "name": "mixed_uv",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": t_base, "texCoord": 0 },
            "metallicRoughnessTexture": { "index": t_mr, "texCoord": 0 }
        },
        "occlusionTexture": { "index": t_occ, "texCoord": 1 }
    }));
    let (a1, r1) = load_gltf_bytes_with_report("mixed", &b1, &MeshImportOptions::target_height(1.0)).unwrap();
    let orm = layer_bytes(&a1, a1.materials[0].orm_layer);
    assert!(orm.as_chunks::<4>().0.iter().all(|&p| p == [255, 111, 222, 255]));
    assert!(
        r1.dropped.iter().any(|l| l.contains("TEXCOORD_1") && l.contains("occlusionTexture")),
        "expected TEXCOORD_1 drop, got {:?}",
        r1.dropped
    );

    // All maps on set 1 (with a different set 0) -> UVs come from TEXCOORD_1, nothing dropped.
    let mut f2 = QuadFixture::new();
    let uv1_expected = vec![[0.25, 0.15], [0.75, 0.15], [0.75, 0.85], [0.25, 0.85]];
    f2.uv1 = Some(uv1_expected.clone());
    let t_base2 = f2.push_image(None, &solid_png(64, 64, [200, 100, 50, 255]));
    let t_occ2 = f2.push_image(None, &solid_png(64, 64, [90, 0, 0, 255]));
    let b2 = f2.build(json!({
        "name": "all_uv1",
        "pbrMetallicRoughness": { "baseColorTexture": { "index": t_base2, "texCoord": 1 } },
        "occlusionTexture": { "index": t_occ2, "texCoord": 1 }
    }));
    let (a2, r2) = load_gltf_bytes_with_report("all_uv1", &b2, &MeshImportOptions::target_height(1.0)).unwrap();
    for (v, exp) in a2.parts[0].vertices.iter().zip(&uv1_expected) {
        assert_eq!(v.uv, *exp);
    }
    assert!(r2.dropped.is_empty(), "expected no drops, got {:?}", r2.dropped);
    let orm2 = layer_bytes(&a2, a2.materials[0].orm_layer);
    assert!(orm2.as_chunks::<4>().0.iter().all(|&p| p == [90, 255, 255, 255]));
}

#[test]
fn tangents_are_kept_only_where_a_normal_map_uses_them() {
    let tans = vec![
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, -1.0],
    ];

    // 1. TANGENT + normal map -> kept verbatim.
    let mut f1 = QuadFixture::new();
    f1.tangents = Some(tans.clone());
    let t_norm = f1.push_image(None, &solid_png(64, 64, [128, 128, 255, 255]));
    let b1 = f1.build(json!({ "name": "nrm_tan", "normalTexture": { "index": t_norm } }));
    let (a1, r1) = load_gltf_bytes_with_report("tan1", &b1, &MeshImportOptions::target_height(1.0)).unwrap();
    assert_eq!(a1.parts[0].surface.tangents, tans);
    assert!(r1.dropped.is_empty());

    // 2. TANGENT + no normal map -> empty, no dropped line.
    let mut f2 = QuadFixture::new();
    f2.tangents = Some(tans.clone());
    let b2 = f2.build(json!({ "name": "no_nrm" }));
    let (a2, r2) = load_gltf_bytes_with_report("tan2", &b2, &MeshImportOptions::target_height(1.0)).unwrap();
    assert!(a2.parts[0].surface.tangents.is_empty());
    assert!(r2.dropped.is_empty());

    // 3. TANGENT + normal map + rotation transform -> authored tangents dropped, rebuilt from rotated UVs.
    let mut f3 = QuadFixture::new();
    f3.tangents = Some(tans.clone());
    f3.extensions_used = vec!["KHR_texture_transform".into()];
    let t_norm3 = f3.push_image(None, &solid_png(64, 64, [128, 128, 255, 255]));
    let b3 = f3.build(json!({
        "name": "rot_nrm",
        "normalTexture": {
            "index": t_norm3,
            "extensions": { "KHR_texture_transform": { "rotation": 0.5 } }
        }
    }));
    let (a3, r3) = load_gltf_bytes_with_report("tan3", &b3, &MeshImportOptions::target_height(1.0)).unwrap();
    assert_eq!(a3.parts[0].surface.tangents.len(), a3.parts[0].vertices.len());
    assert_ne!(a3.parts[0].surface.tangents, tans, "rotated UVs must rebuild tangents rather than keep authored ones");
    assert!(
        r3.dropped.iter().any(|l| l.contains("TANGENT") && l.contains("KHR_texture_transform")),
        "expected TANGENT drop line, got {:?}",
        r3.dropped
    );

    // 4. TANGENT accessor with fewer elements than POSITION -> Err.
    let mut f4 = QuadFixture::new();
    f4.tangents = Some(vec![[1.0, 0.0, 0.0, 1.0]; 3]);
    let t_norm4 = f4.push_image(None, &solid_png(64, 64, [128, 128, 255, 255]));
    let b4 = f4.build(json!({ "name": "short_tan", "normalTexture": { "index": t_norm4 } }));
    let err = load_gltf_bytes_with_report("tan4", &b4, &MeshImportOptions::target_height(1.0)).unwrap_err();
    assert!(err.contains("TANGENT"), "{err}");
}

#[test]
fn emissive_colour_and_strength_are_kept() {
    let f = QuadFixture::new();
    let bytes = f.build(json!({
        "name": "glow",
        "pbrMetallicRoughness": { "roughnessFactor": 0.35 },
        "emissiveFactor": [1.0, 0.5, 0.25],
        "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": 8.0 } }
    }));
    let (asset, _) = load_gltf_bytes_with_report("glow", &bytes, &MeshImportOptions::target_height(1.0)).unwrap();
    assert_eq!(asset.materials[0].emissive, [8.0, 4.0, 2.0]);
    assert_eq!(asset.parts[0].tris[0].rough_emit, pack_rough_emit(0.35, 8.0));
}

#[test]
fn reductions_and_unread_extensions_are_reported() {
    let mut f = QuadFixture::new();
    let t_base = f.push_image(Some("wide_tex"), &solid_png(2048, 1024, [120, 160, 200, 255]));
    f.extensions_used = vec!["KHR_materials_clearcoat".into(), "KHR_texture_transform".into()];
    let bytes = f.build(json!({
        "name": "wide_mat",
        "pbrMetallicRoughness": { "baseColorTexture": { "index": t_base } }
    }));
    let opts = MeshImportOptions::target_height(1.0).with_texture_size(1024);
    let (_, report) = load_gltf_bytes_with_report("wide", &bytes, &opts).unwrap();
    assert_eq!(report.reduced.len(), 1, "reduced={:?}", report.reduced);
    assert!(
        report.reduced[0].contains("2048x1024") && report.reduced[0].contains("1024x1024"),
        "unexpected reduction line: {}",
        report.reduced[0]
    );
    let ext_drops: Vec<&String> = report.dropped.iter().filter(|l| l.contains("is not read")).collect();
    assert_eq!(ext_drops.len(), 1, "ext_drops={ext_drops:?}");
    assert!(ext_drops[0].contains("KHR_materials_clearcoat"));
}

#[test]
fn an_undecodable_map_is_dropped_not_fatal() {
    let bogus = b"not a valid png or jpeg at all";

    // Undecodable normal map -> Ok, no normal layer, dropped line naming normalTexture.
    let mut f1 = QuadFixture::new();
    let t_bad = f1.push_image(Some("bad_norm"), bogus);
    let b1 = f1.build(json!({ "name": "mat_bad_nrm", "normalTexture": { "index": t_bad } }));
    let (a1, r1) = load_gltf_bytes_with_report("bad_nrm", &b1, &MeshImportOptions::target_height(1.0)).unwrap();
    assert_eq!(a1.materials[0].normal_layer, NO_MESH_TEX);
    assert!(
        r1.dropped.iter().any(|l| l.contains("normalTexture") && l.contains("mat_bad_nrm")),
        "expected normalTexture drop, got {:?}",
        r1.dropped
    );

    // Same bogus bytes as baseColorTexture -> Err (fatal, unchanged).
    let mut f2 = QuadFixture::new();
    let t_bad2 = f2.push_image(Some("bad_base"), bogus);
    let b2 = f2.build(json!({
        "name": "mat_bad_base",
        "pbrMetallicRoughness": { "baseColorTexture": { "index": t_bad2 } }
    }));
    assert!(load_gltf_bytes_with_report("bad_base", &b2, &MeshImportOptions::target_height(1.0)).is_err());
}

#[test]
fn maps_round_trip_through_the_engine_export() {
    // Test 1's mesh with a 2048x2048 striped normal map (so the 1024 layer has alpha < 255).
    let mut f = QuadFixture::new();
    let t_base = f.push_image(Some("base"), &solid_png(300, 300, [180, 120, 60, 255]));
    let t_norm = f.push_image(Some("norm_2k"), &striped_normal_png(2048, 2048));
    let t_mr = f.push_image(Some("mr"), &solid_png(256, 256, [0, 128, 64, 255]));
    let t_occ = f.push_image(Some("occ"), &solid_png(256, 256, [200, 0, 0, 255]));
    let t_emit = f.push_image(Some("emit"), &solid_png(64, 64, [40, 80, 120, 255]));

    let bytes = f.build(json!({
        "name": "rt_pbr",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": t_base },
            "metallicRoughnessTexture": { "index": t_mr },
            "roughnessFactor": 0.65,
            "metallicFactor": 0.25
        },
        "normalTexture": { "index": t_norm, "scale": 1.35 },
        "occlusionTexture": { "index": t_occ, "strength": 0.75 },
        "emissiveTexture": { "index": t_emit },
        "emissiveFactor": [1.0, 0.5, 0.25],
        "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": 3.0 } },
        "doubleSided": true
    }));

    let opts = MeshImportOptions::target_height(1.0).with_texture_size(1024);
    let orig = load_gltf_bytes_with_options("rt", &bytes, &opts).unwrap();
    let orig_norm = layer_bytes(&orig, orig.materials[0].normal_layer);
    assert!(
        orig_norm.as_chunks::<4>().0.iter().all(|p| p[3] < 255),
        "reduced 2048 striped normal map should store Toksvig alpha < 255"
    );

    let exported = export_glb(&orig);
    let re = load_gltf_bytes_with_options("rt", &exported, &orig.import).unwrap();

    assert_eq!(re.textures, orig.textures, "256 texture layers must round-trip byte-for-byte");
    assert_eq!(re.large_textures, orig.large_textures, "1024 texture layers (incl. Toksvig alpha) must round-trip");
    assert_eq!(re.materials.len(), orig.materials.len());
    let (ma, mb) = (&orig.materials[0], &re.materials[0]);
    assert_eq!(ma.base_layer, mb.base_layer);
    assert_eq!(ma.normal_layer, mb.normal_layer);
    assert_eq!(ma.orm_layer, mb.orm_layer);
    assert_eq!(ma.emissive_layer, mb.emissive_layer);
    assert_eq!(ma.normal_scale, mb.normal_scale);
    assert_eq!(ma.occlusion_strength, mb.occlusion_strength);
    assert_eq!(ma.double_sided, mb.double_sided);
    assert!((ma.roughness - mb.roughness).abs() < 1.0e-6);
    assert!((ma.metallic - mb.metallic).abs() < 1.0e-6);
    for c in 0..3 {
        assert!(
            (ma.emissive[c] - mb.emissive[c]).abs() < 1.0e-6,
            "emissive[{c}]: {} vs {}",
            ma.emissive[c],
            mb.emissive[c]
        );
    }
    assert_eq!(orig.posed_triangles(0, 0.0), re.posed_triangles(0, 0.0));

    // Tangents round-trip through export_glb as well (test 6's mesh).
    let tans = vec![
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, -1.0],
    ];
    let mut ft = QuadFixture::new();
    ft.tangents = Some(tans.clone());
    let t_n = ft.push_image(None, &solid_png(64, 64, [128, 128, 255, 255]));
    let bt = ft.build(json!({ "name": "tan_rt", "normalTexture": { "index": t_n } }));
    let orig_t = load_gltf_bytes_with_options("tan_rt", &bt, &MeshImportOptions::target_height(1.0)).unwrap();
    let re_t = load_gltf_bytes_with_options("tan_rt", &export_glb(&orig_t), &orig_t.import).unwrap();
    assert_eq!(re_t.parts[0].surface.tangents.len(), re_t.parts[0].vertices.len());
    for (ta, tb) in orig_t.parts[0].tris.iter().zip(&re_t.parts[0].tris) {
        for c in 0..3 {
            assert_eq!(
                orig_t.parts[0].surface.tangents[ta.indices[c] as usize],
                re_t.parts[0].surface.tangents[tb.indices[c] as usize]
            );
        }
    }
}

#[test]
fn map_less_files_import_and_export_as_before() {
    let allowed: BTreeSet<&str> = [
        "name",
        "pbrMetallicRoughness",
        "emissiveFactor",
        "extensions",
        "alphaMode",
        "alphaCutoff",
    ]
    .into_iter()
    .collect();

    for m in builtin_mesh_catalog() {
        let glb1 = m.export_glb_bytes();
        let re = load_gltf_bytes_with_options(m.id.clone(), &glb1, &m.import)
            .unwrap_or_else(|e| panic!("re-import '{}' failed: {e}", m.id));
        assert!(re.materials.iter().all(|mat| !mat.has_maps()), "built-in '{}' unexpectedly gained maps", m.id);
        assert!(
            re.parts.iter().all(|p| p.surface.tangents.is_empty()),
            "built-in '{}' unexpectedly gained tangents",
            m.id
        );

        let glb2 = re.export_glb_bytes();
        let json_len = u32::from_le_bytes(glb2[12..16].try_into().unwrap()) as usize;
        let doc: Value = serde_json::from_slice(&glb2[20..20 + json_len]).unwrap();
        if let Some(mats) = doc.get("materials").and_then(Value::as_array) {
            for (mi, mat) in mats.iter().enumerate() {
                for key in mat.as_object().unwrap().keys() {
                    assert!(
                        allowed.contains(key.as_str()),
                        "built-in '{}' material {mi} wrote unexpected key '{key}'",
                        m.id
                    );
                }
            }
        }
    }
}

#[test]
#[ignore]
fn import_time_four_2048_maps() {
    let mut f = QuadFixture::new();
    let t_base = f.push_image(Some("base_2k"), &solid_png(2048, 2048, [180, 120, 60, 255]));
    let t_norm = f.push_image(Some("norm_2k"), &striped_normal_png(2048, 2048));
    let t_orm = f.push_image(Some("orm_2k"), &solid_png(2048, 2048, [200, 128, 64, 255]));
    let t_emit = f.push_image(Some("emit_2k"), &solid_png(2048, 2048, [40, 80, 120, 255]));
    let bytes = f.build(json!({
        "name": "bench_2k",
        "pbrMetallicRoughness": {
            "baseColorTexture": { "index": t_base },
            "metallicRoughnessTexture": { "index": t_orm }
        },
        "normalTexture": { "index": t_norm },
        "occlusionTexture": { "index": t_orm },
        "emissiveTexture": { "index": t_emit },
        "emissiveFactor": [1.0, 1.0, 1.0]
    }));

    let opts = MeshImportOptions::target_height(1.0).with_texture_size(1024);
    let mut times_ms = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let (asset, _rep) = load_gltf_bytes_with_report("bench_2k", &bytes, &opts).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(asset.large_textures.len());
        times_ms.push(ms);
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    println!("R11a1 bench [four 2048x2048 maps -> 1024]: median={:.2} ms (all={:.2?})", times_ms[2], times_ms);
}
