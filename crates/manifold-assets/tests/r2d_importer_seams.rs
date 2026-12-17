//! Characterisation and seam tests for the glTF 2.0 / `.glb` importer and triangle packing hooks.
//!
//! Each synthetic case is chosen so that unrelated stage-A importer extensions leave it untouched:
//! - Case 1: two-node hierarchy (matrix + TRS), indexed `TRIANGLES` with `NORMAL`, `TEXCOORD_0`,
//!   and per-triangle constant `COLOR_0` (no component equal to 1), untextured `MASK` material
//!   (cut-off 0.3, roughness 0.4, metallic 0.7, emissive `[0.2, 0.5, 0.1]` with
//!   `KHR_materials_emissive_strength` 3). Constant per-triangle colours stay averaged, and the
//!   untextured `MASK` material needs no opacity micro-map.
//! - Case 2: `TRIANGLE_STRIP` and `TRIANGLE_FAN` with `POSITION` and `TEXCOORD_0` only (no
//!   normals, no indices, no colours, no material), keeping an empty `PartSurface`.
//! - Case 3: a `POINTS` primitive beside a `TRIANGLES` primitive with varying per-vertex `COLOR_0`
//!   and no `TEXCOORD_*` (not baked without UVs: since issue #154 its colours are packed per
//!   vertex, which changed this case's digest), plus a `LINES`-only file that errors.
//! - Case 4: `OPAQUE` base-colour textures — a 4x4 embedded PNG on `TEXCOORD_1`, and a 300x300
//!   embedded PNG imported with `texture_size = 1024` (large layer). Neither has a cut-off.
//! - Case 5: untextured `BLEND` and `OPAQUE` materials, an ignored mesh in a second non-default
//!   scene, and an animation clip with `LINEAR` translation, `STEP` scale, and `CUBICSPLINE`
//!   rotation (no `LINEAR` rotation slerp).
//! - Case 6: `TEXCOORD_0` accessor shorter than `POSITION` (error).
//! - Case 7: procedural `PartBuilder::add_box` mesh through `MeshAsset::finish_full`, keeping an
//!   empty `PartSurface`.
//! - None of the cases are skinned or registered in an `AssetRegistry`.
//!
//! This file pins the importer's output at stage 0. An item that changes import output on purpose
//! updates, in its own commit, only the expected constants or assertions of the cases its change
//! reaches, and names each case and the reason in its report. It never deletes a case or weakens
//! the check of a case its change does not reach; a change in any other case is a regression.

use std::path::{Path, PathBuf};

use manifold_assets::{
    AtlasImage, CoordSpace, MeshAsset, MeshImportOptions, MeshNode, PartBuilder, PartSurface,
    load_gltf_bytes_with_options, load_gltf_path, pack_material_bits, pack_opacity_micromap,
};
use serde_json::{Value, json};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_tag(hash: &mut u64, tag: &str, bytes: &[u8]) {
    fnv_update(hash, tag.as_bytes());
    fnv_update(hash, &(bytes.len() as u64).to_le_bytes());
    fnv_update(hash, bytes);
}

fn digest_result(res: &Result<MeshAsset, String>) -> u64 {
    let mut h = FNV_OFFSET;
    match res {
        Err(msg) => {
            fnv_tag(&mut h, "ERR", msg.as_bytes());
        }
        Ok(asset) => {
            fnv_tag(&mut h, "OK", &[]);
            fnv_tag(&mut h, "nodes", format!("{:?}", asset.nodes).as_bytes());
            fnv_tag(&mut h, "roots", format!("{:?}", asset.roots).as_bytes());
            fnv_tag(&mut h, "animations", format!("{:?}", asset.animations).as_bytes());
            fnv_tag(
                &mut h,
                "import",
                format!(
                    "MeshImportOptions {{ sizing: {:?}, origin: {:?}, texture_size: {} }}",
                    asset.import.sizing,
                    asset.import.origin,
                    asset.import.texture_size.max_side()
                )
                .as_bytes(),
            );
            fnv_tag(&mut h, "norm_offset", format!("{:?}", asset.norm_offset).as_bytes());
            fnv_tag(&mut h, "norm_scale", format!("{:?}", asset.norm_scale).as_bytes());
            fnv_tag(&mut h, "target_height", format!("{:?}", asset.target_height).as_bytes());
            fnv_tag(&mut h, "tex_base", format!("{:?}", asset.tex_base).as_bytes());
            fnv_tag(&mut h, "large_tex_base", format!("{:?}", asset.large_tex_base).as_bytes());
            fnv_tag(&mut h, "parts_len", &(asset.parts.len() as u64).to_le_bytes());
            for part in &asset.parts {
                fnv_tag(&mut h, "part.node_idx", &(part.node_idx as u64).to_le_bytes());
                fnv_tag(&mut h, "part.vertices", format!("{:?}", part.vertices).as_bytes());
                fnv_tag(&mut h, "part.tris", format!("{:?}", part.tris).as_bytes());
            }
            fnv_tag(&mut h, "textures_len", &(asset.textures.len() as u64).to_le_bytes());
            for tex in &asset.textures {
                fnv_tag(&mut h, "tex", tex);
            }
            fnv_tag(&mut h, "large_textures_len", &(asset.large_textures.len() as u64).to_le_bytes());
            for tex in &asset.large_textures {
                fnv_tag(&mut h, "large_tex", tex);
            }
            let posed =
                if asset.animations.is_empty() { asset.pose_bvh(0.0).tris } else { asset.posed_triangles(0, 0.25) };
            fnv_tag(&mut h, "posed_tris", bytemuck::cast_slice(&posed));
            fnv_tag(&mut h, "rest_bvh.nodes", bytemuck::cast_slice(&asset.rest_bvh.nodes));
            fnv_tag(&mut h, "rest_bvh.tris", bytemuck::cast_slice(&asset.rest_bvh.tris));
        }
    }
    h
}

fn glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(doc).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::with_capacity(total);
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

fn push_aligned(bin: &mut Vec<u8>, bytes: &[u8]) -> (usize, usize) {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let off = bin.len();
    bin.extend_from_slice(bytes);
    (off, bytes.len())
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn png_bytes(w: u32, h: u32) -> Vec<u8> {
    let mut img = AtlasImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            img.rgba[i] = ((x * 17 + y * 5) & 0xFF) as u8;
            img.rgba[i + 1] = ((x * 7 + y * 13) & 0xFF) as u8;
            img.rgba[i + 2] = ((x * 3 + y * 29) & 0xFF) as u8;
            img.rgba[i + 3] = 255;
        }
    }
    img.encode_png().expect("encode test png")
}

/// Case 1: two-node hierarchy (matrix + TRS), indexed TRIANGLES (2 tris), NORMAL, TEXCOORD_0,
/// per-triangle constant COLOR_0 (no component == 1), untextured MASK material with cutoff 0.3,
/// roughness 0.4, metallic 0.7, emissive [0.2, 0.5, 0.1] * emissiveStrength 3.
fn case1() -> Result<MeshAsset, String> {
    let mut bin = Vec::new();
    let (pos_off, pos_len) = push_aligned(
        &mut bin,
        &floats(&[
            // Triangle 0
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // Triangle 1
            1.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.0,
        ]),
    );
    let (nrm_off, nrm_len) = push_aligned(
        &mut bin,
        &floats(&[
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, // Triangle 1 normal
            0.0, 0.6, 0.8, 0.0, 0.6, 0.8, 0.0, 0.6, 0.8,
        ]),
    );
    let (uv_off, uv_len) =
        push_aligned(&mut bin, &floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]));
    // Constant per triangle, no component equal to 1.0, chosen away from sRGB/alpha u8 half-integers.
    // Multiplied by baseColorFactor [0.8, 0.8, 0.8, 0.8] -> [0.032, 0.10, 0.30, 0.60] and [0.25, 0.15, 0.64, 0.40].
    let c0 = [0.04f32, 0.125, 0.375, 0.75];
    let c1 = [0.3125f32, 0.1875, 0.8, 0.5];
    let (col_off, col_len) = push_aligned(
        &mut bin,
        &floats(&[
            c0[0], c0[1], c0[2], c0[3], c0[0], c0[1], c0[2], c0[3], c0[0], c0[1], c0[2], c0[3], // tri 1
            c1[0], c1[1], c1[2], c1[3], c1[0], c1[1], c1[2], c1[3], c1[0], c1[1], c1[2], c1[3],
        ]),
    );
    let (idx_off, idx_len) = push_aligned(&mut bin, &u16s(&[0, 1, 2, 3, 4, 5]));

    // Column-major matrix for node 0: scale 1.25 + translation (0.5, 0.25, -0.5).
    let mat0 = [
        1.25, 0.0, 0.0, 0.0, 0.0, 1.25, 0.0, 0.0, 0.0, 0.0, 1.25, 0.0, 0.5, 0.25, -0.5, 1.0,
    ];
    let doc = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_materials_emissive_strength"],
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "name": "root_mat", "matrix": mat0, "children": [1] },
            {
                "name": "child_trs",
                "translation": [0.1, 0.2, 0.3],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.5, 1.0],
                "mesh": 0
            }
        ],
        "materials": [{
            "name": "mask_mat",
            "alphaMode": "MASK",
            "alphaCutoff": 0.3,
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.8, 0.8, 0.8],
                "roughnessFactor": 0.4,
                "metallicFactor": 0.7
            },
            "emissiveFactor": [0.2, 0.5, 0.1],
            "extensions": {
                "KHR_materials_emissive_strength": { "emissiveStrength": 3.0 }
            }
        }],
        "meshes": [{
            "name": "two_tris",
            "primitives": [{
                "mode": 4,
                "indices": 4,
                "material": 0,
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "COLOR_0": 3 }
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len },
            { "buffer": 0, "byteOffset": col_off, "byteLength": col_len },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.5] },
            { "bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 6, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5126, "count": 6, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR" }
        ]
    });
    load_gltf_bytes_with_options("case1", &glb(&doc, &bin), &MeshImportOptions::target_height(1.0))
}

/// Case 2: TRIANGLE_STRIP and TRIANGLE_FAN with POSITION and TEXCOORD_0 only, no material.
fn case2() -> Result<MeshAsset, String> {
    let mut bin = Vec::new();
    let (s_pos_off, s_pos_len) =
        push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.25]));
    let (s_uv_off, s_uv_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]));
    let (f_pos_off, f_pos_len) =
        push_aligned(&mut bin, &floats(&[2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 3.0, 1.0, 0.0, 2.0, 1.0, 0.5]));
    let (f_uv_off, f_uv_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]));

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "strip_fan", "mesh": 0 }],
        "meshes": [{
            "name": "strip_and_fan",
            "primitives": [
                { "mode": 5, "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } },
                { "mode": 6, "attributes": { "POSITION": 2, "TEXCOORD_0": 3 } }
            ]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": s_pos_off, "byteLength": s_pos_len },
            { "buffer": 0, "byteOffset": s_uv_off, "byteLength": s_uv_len },
            { "buffer": 0, "byteOffset": f_pos_off, "byteLength": f_pos_len },
            { "buffer": 0, "byteOffset": f_uv_off, "byteLength": f_uv_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.25] },
            { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2" },
            { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3", "min": [2.0, 0.0, 0.0], "max": [3.0, 1.0, 0.5] },
            { "bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC2" }
        ]
    });
    load_gltf_bytes_with_options("case2", &glb(&doc, &bin), &MeshImportOptions::target_height(1.0))
}

/// Case 3a: POINTS primitive beside a TRIANGLES primitive with varying COLOR_0 and no TEXCOORD_*.
fn case3_mixed() -> Result<MeshAsset, String> {
    let mut bin = Vec::new();
    let (pos_off, pos_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.25]));
    // Three distinct vertex colours whose averages are [0.25, 0.10, 0.64, 0.8].
    let (col_off, col_len) =
        push_aligned(&mut bin, &floats(&[0.05, 0.02, 0.50, 0.7, 0.25, 0.10, 0.64, 0.8, 0.45, 0.18, 0.78, 0.9]));
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "name": "mixed",
            "primitives": [
                { "mode": 0, "attributes": { "POSITION": 0 } },
                { "mode": 4, "attributes": { "POSITION": 0, "COLOR_0": 1 } }
            ]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": col_off, "byteLength": col_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.25] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC4" }
        ]
    });
    load_gltf_bytes_with_options("case3_mixed", &glb(&doc, &bin), &MeshImportOptions::target_height(1.0))
}

/// Case 3b: file with only LINES (error).
fn case3_lines_only() -> Result<MeshAsset, String> {
    let bin = floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "mode": 1, "attributes": { "POSITION": 0 } }] }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": bin.len() }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 0.0, 0.0] }]
    });
    load_gltf_bytes_with_options("case3_lines", &glb(&doc, &bin), &MeshImportOptions::target_height(1.0))
}

/// Case 4a: base-colour 4x4 PNG on TEXCOORD_1 in an OPAQUE material.
fn case4_texcoord1() -> Result<MeshAsset, String> {
    let mut bin = Vec::new();
    let (pos_off, pos_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    let (uv0_off, uv0_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.5, 0.0, 0.0, 0.5]));
    let (uv1_off, uv1_len) = push_aligned(&mut bin, &floats(&[0.25, 0.25, 0.75, 0.25, 0.25, 0.75]));
    let png = png_bytes(4, 4);
    let (img_off, img_len) = push_aligned(&mut bin, &png);
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "images": [{ "bufferView": 3, "mimeType": "image/png" }],
        "textures": [{ "source": 0 }],
        "materials": [{
            "alphaMode": "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0, "texCoord": 1 }
            }
        }],
        "meshes": [{
            "primitives": [{
                "material": 0,
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2 }
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": uv0_off, "byteLength": uv0_len },
            { "buffer": 0, "byteOffset": uv1_off, "byteLength": uv1_len },
            { "buffer": 0, "byteOffset": img_off, "byteLength": img_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" }
        ]
    });
    load_gltf_bytes_with_options("case4_tc1", &glb(&doc, &bin), &MeshImportOptions::target_height(1.0))
}

/// Case 4b: 300x300 PNG with `texture_size = 1024` (produces a large 1024x1024 layer).
fn case4_large() -> Result<MeshAsset, String> {
    let mut bin = Vec::new();
    let (pos_off, pos_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    let (uv_off, uv_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    let png = png_bytes(300, 300);
    let (img_off, img_len) = push_aligned(&mut bin, &png);
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "images": [{ "bufferView": 2, "mimeType": "image/png" }],
        "textures": [{ "source": 0 }],
        "materials": [{
            "alphaMode": "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0, "texCoord": 0 }
            }
        }],
        "meshes": [{
            "primitives": [{
                "material": 0,
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len },
            { "buffer": 0, "byteOffset": img_off, "byteLength": img_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" }
        ]
    });
    let opts = MeshImportOptions::target_height(1.0).with_texture_size(1024);
    load_gltf_bytes_with_options("case4_large", &glb(&doc, &bin), &opts)
}

/// Case 5: untextured BLEND and OPAQUE materials, ignored mesh in second non-default scene,
/// and animation with LINEAR translation, STEP scale, and CUBICSPLINE rotation.
fn case5() -> Result<MeshAsset, String> {
    let mut bin = Vec::new();
    let (p0_off, p0_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    let (p1_off, p1_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]));
    let (p2_off, p2_len) = push_aligned(&mut bin, &floats(&[10.0, 10.0, 10.0, 11.0, 10.0, 10.0, 10.0, 11.0, 10.0]));
    let (t_off, t_len) = push_aligned(&mut bin, &floats(&[0.0, 1.0]));
    let (tr_off, tr_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.0, 0.0, 2.0, 0.0]));
    let (sc_off, sc_len) = push_aligned(&mut bin, &floats(&[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]));
    // CUBICSPLINE rotation: 3 VEC4 values per keyframe (in-tangent, value, out-tangent).
    let (rot_off, rot_len) = push_aligned(
        &mut bin,
        &floats(&[
            // key 0: in=(0,0,0,0), val=(0,0,0,1), out=(0,0.5,0,0)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0,
            // key 1: in=(0,0.5,0,0), val=(0,0.6,0,0.8), out=(0,0,0,0)
            0.0, 0.5, 0.0, 0.0, 0.0, 0.6, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0,
        ]),
    );

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [
            { "nodes": [0] },
            { "nodes": [1] }
        ],
        "nodes": [
            { "name": "in_default_scene", "mesh": 0 },
            { "name": "other_scene_only", "mesh": 1 }
        ],
        "materials": [
            { "name": "blend_mat", "alphaMode": "BLEND", "pbrMetallicRoughness": { "baseColorFactor": [0.25, 0.64, 0.10, 0.8] } },
            { "name": "opaque_mat", "alphaMode": "OPAQUE", "pbrMetallicRoughness": { "baseColorFactor": [0.64, 0.25, 0.04, 1.0] } }
        ],
        "meshes": [
            {
                "name": "main_mesh",
                "primitives": [
                    { "material": 0, "attributes": { "POSITION": 0 } },
                    { "material": 1, "attributes": { "POSITION": 1 } }
                ]
            },
            {
                "name": "ignored_mesh",
                "primitives": [{ "attributes": { "POSITION": 2 } }]
            }
        ],
        "animations": [{
            "name": "mixed_clip",
            "samplers": [
                { "input": 3, "output": 4, "interpolation": "LINEAR" },
                { "input": 3, "output": 5, "interpolation": "STEP" },
                { "input": 3, "output": 6, "interpolation": "CUBICSPLINE" }
            ],
            "channels": [
                { "sampler": 0, "target": { "node": 0, "path": "translation" } },
                { "sampler": 1, "target": { "node": 0, "path": "scale" } },
                { "sampler": 2, "target": { "node": 0, "path": "rotation" } }
            ]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": p0_off, "byteLength": p0_len },
            { "buffer": 0, "byteOffset": p1_off, "byteLength": p1_len },
            { "buffer": 0, "byteOffset": p2_off, "byteLength": p2_len },
            { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
            { "buffer": 0, "byteOffset": tr_off, "byteLength": tr_len },
            { "buffer": 0, "byteOffset": sc_off, "byteLength": sc_len },
            { "buffer": 0, "byteOffset": rot_off, "byteLength": rot_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 1.0], "max": [1.0, 1.0, 1.0] },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3", "min": [10.0, 10.0, 10.0], "max": [11.0, 11.0, 10.0] },
            { "bufferView": 3, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
            { "bufferView": 4, "componentType": 5126, "count": 2, "type": "VEC3" },
            { "bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3" },
            { "bufferView": 6, "componentType": 5126, "count": 6, "type": "VEC4" }
        ]
    });
    load_gltf_bytes_with_options("case5", &glb(&doc, &bin), &MeshImportOptions::target_height(1.0))
}

/// Case 6: TEXCOORD_0 accessor with fewer elements than POSITION (error).
fn case6_short_texcoord() -> Result<MeshAsset, String> {
    let mut bin = Vec::new();
    let (pos_off, pos_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    let (uv_off, uv_len) = push_aligned(&mut bin, &floats(&[0.0, 0.0, 1.0, 0.0]));
    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } }] }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
            { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC2" }
        ]
    });
    load_gltf_bytes_with_options("case6", &glb(&doc, &bin), &MeshImportOptions::target_height(1.0))
}

/// Case 7: procedural PartBuilder::add_box mesh through MeshAsset::finish_full.
fn case7_procedural() -> Result<MeshAsset, String> {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.75], [0.8, 0.4, 0.2, 1.0], 0.5, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    Ok(MeshAsset::finish_full(
        "case7",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        0.75,
    ))
}

const EXPECT_CASE1: u64 = 0xc15b_5f39_9637_d4e2;
const EXPECT_CASE2: u64 = 0xe098_8419_55b2_e263;
const EXPECT_CASE3_MIXED: u64 = 0xa1b6_c619_3fc0_a6e7;
const EXPECT_CASE3_LINES: u64 = 0xfeaa_b0ec_e9ef_eeba;
const EXPECT_CASE4_TC1: u64 = 0x9133_67f8_1db9_83d9;
const EXPECT_CASE4_LARGE: u64 = 0xcc79_f0a9_c33b_4e28;
const EXPECT_CASE5: u64 = 0xa665_10e5_4b80_c34e;
const EXPECT_CASE6: u64 = 0x31d9_2425_efaf_4020;
const EXPECT_CASE7: u64 = 0xdf5d_4a2d_b416_1223;

#[test]
fn imports_are_unchanged() {
    let cases: [(&str, Result<MeshAsset, String>, u64, bool); 9] = [
        ("case1", case1(), EXPECT_CASE1, true),
        ("case2", case2(), EXPECT_CASE2, true),
        ("case3_mixed", case3_mixed(), EXPECT_CASE3_MIXED, true),
        ("case3_lines", case3_lines_only(), EXPECT_CASE3_LINES, false),
        ("case4_tc1", case4_texcoord1(), EXPECT_CASE4_TC1, true),
        ("case4_large", case4_large(), EXPECT_CASE4_LARGE, true),
        ("case5", case5(), EXPECT_CASE5, true),
        ("case6", case6_short_texcoord(), EXPECT_CASE6, false),
        ("case7", case7_procedural(), EXPECT_CASE7, true),
    ];

    // Sanity check expected Ok/Err polarity and large texture presence before digest check.
    let mut mismatches = Vec::new();
    for (name, res, expected, expect_ok) in &cases {
        assert_eq!(res.is_ok(), *expect_ok, "{name}: unexpected result: {res:?}");
        if *name == "case4_large" {
            let asset = res.as_ref().unwrap();
            assert_eq!(asset.large_textures.len(), 1, "case4_large must produce a large layer");
        }
        if *name == "case5" {
            let asset = res.as_ref().unwrap();
            assert_eq!(asset.parts.len(), 2, "case5 must skip the non-default scene's mesh");
        }
        let got = digest_result(res);
        println!("{name}: 0x{got:016x}");
        if got != *expected {
            mismatches.push(format!("{name}: got 0x{got:016x}, expected 0x{expected:016x}"));
        }
    }
    assert!(mismatches.is_empty(), "digest mismatches:\n{}", mismatches.join("\n"));
}

#[test]
fn hooks_change_nothing_and_packing_is_unchanged() {
    for (name, asset) in [("case1", case1().unwrap()), ("case7", case7_procedural().unwrap())] {
        for (p, part) in asset.parts.iter().enumerate() {
            for t in 0..part.tris.len() {
                assert_eq!(pack_material_bits(&asset, p, t), 0, "{name}: part {p} tri {t}");
            }
        }
        let mut tris = asset.posed_triangles(0, 0.0);
        let copy = bytemuck::cast_slice::<_, u8>(&tris).to_vec();
        pack_opacity_micromap(&mut tris, &asset);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&tris), copy.as_slice(), "{name}: pack_opacity_micromap mutated tris");
        for (i, tri) in tris.iter().chain(asset.rest_bvh.tris.iter()).enumerate() {
            assert_eq!(tri.material >> 16, 0, "{name}: tri {i} has upper material bits set");
            assert_eq!(tri.uv2[2].to_bits(), 0, "{name}: tri {i} has non-zero uv2[2]");
        }
    }
}

#[test]
fn parts_carry_an_empty_surface_record() {
    for (name, asset) in [("case2", case2().unwrap()), ("case7", case7_procedural().unwrap())] {
        assert!(!asset.parts.is_empty(), "{name}: expected at least one part");
        for (p, part) in asset.parts.iter().enumerate() {
            assert_eq!(part.surface, PartSurface::default(), "{name}: part {p} surface not default");
        }
    }
}

fn collect_glbs(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_glbs(&path, out);
        } else if path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
            out.push(path);
        }
    }
}

#[test]
fn import_dump_for_comparison() {
    let (Some(glb_dir_raw), Some(out_dir_raw)) =
        (std::env::var_os("MANIFOLD_R2D_GLB_DIR"), std::env::var_os("MANIFOLD_R2D_OUT"))
    else {
        return;
    };
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let resolve = |raw: std::ffi::OsString| {
        let p = PathBuf::from(raw);
        if p.is_absolute() { p } else { ws_root.join(p) }
    };
    let glb_dir = resolve(glb_dir_raw);
    let out_dir = resolve(out_dir_raw);

    let mut files = Vec::new();
    collect_glbs(&glb_dir, &mut files);
    files.sort();
    assert!(!files.is_empty(), "no .glb files found under {}", glb_dir.display());

    std::fs::create_dir_all(&out_dir).expect("create MANIFOLD_R2D_OUT");
    let mut lines = Vec::with_capacity(files.len());
    for path in &files {
        let rel = path.strip_prefix(&glb_dir).unwrap_or(path).to_string_lossy().replace('\\', "/");
        let id = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh");
        let res = load_gltf_path(id, path, 1.0);
        let d = digest_result(&res);
        lines.push(format!("{rel} {d:016x}"));
    }
    let out_path = out_dir.join("import-digests.txt");
    std::fs::write(&out_path, format!("{}\n", lines.join("\n"))).expect("write import-digests.txt");
    println!("imported {} .glb files -> {}", files.len(), out_path.display());
}
