//! Binary glTF 2.0 (`.glb`) exporter for [`MeshAsset`].
//!
//! The file keeps everything the importer reads back:
//! - the node hierarchy with each node's TRS (or matrix) under one root node. For a mesh built in
//!   engine space ([`CoordSpace::ManifoldZUp`]) with the default sizing (target height, grounded)
//!   the root matrix holds the normalisation (scale + grounding offset) and the Manifold Z-up to
//!   glTF Y-up rotation; every other mesh (anything imported, or finished with non-default
//!   [`crate::gltf_mesh::MeshImportOptions`]) is written in its authored coordinates and units,
//!   the root only changing Z-up to Y-up where needed. Either way, importing the file with the
//!   mesh's own options ([`MeshAsset::import`]) reproduces the same posed mesh, and for the
//!   second kind [`MeshAsset::authored_to_local`] keeps mapping the original authored points. The
//!   one exception is [`MeshAsset::sizing_bounds`]: the file does not record it, and the importer
//!   always measures over the animation, so a mesh sized with [`crate::MeshBounds::RestPose`]
//!   whose clips leave the rest box re-imports with another scale or grounding;
//! - every mesh part as its own node (child of the part's node, in part order), split into
//!   primitives by material;
//! - one material per distinct (roughness, metallic, emission, texture, mesh material) with
//!   `KHR_materials_emissive_strength` when the emission exceeds 1, plus any imported normal,
//!   ORM (`occlusionTexture` + `metallicRoughnessTexture`), emissive map and `doubleSided` flag;
//! - per-triangle colour (`COLOR_0`; per-vertex colour for a part with
//!   [`crate::PartSurface::vertex_colors`]), the vertex normals, triangle texture coordinates and
//!   any kept vertex tangents (`TANGENT`);
//! - a line part ([`crate::PartSurface::line`]), which glTF cannot mark, as an ordinary capped tube
//!   of the line's true radius ([`crate::line::line_part_as_tube`]; a skinned line part is written
//!   unskinned, in its bind pose);
//! - the mesh's texture layers as embedded PNG images;
//! - skins of skinned parts (`JOINTS_0`, `WEIGHTS_0`, inverse bind matrices);
//! - every animation clip, by name, with its interpolation mode.

use crate::gltf_mesh::{ChannelValues, CoordSpace, Interpolation, MeshAsset, MeshPart, StaticTri};
use crate::math::{MAT4_IDENTITY, Mat4, mat4_mul, normalize3, srgb_to_linear, unpack_rgba8, unpack_rough_emit};
use crate::mesh_texture::{
    HUGE_MESH_TEX_BYTES, HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_BYTES, LARGE_MESH_TEX_SIZE, MeshTexClass, mesh_tex_class,
    mesh_tex_index,
};
use serde_json::{Value, json};

#[derive(Default)]
struct GlbBuilder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl GlbBuilder {
    fn align(&mut self) {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
    }

    fn view(&mut self, bytes: &[u8]) -> usize {
        self.align();
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.views.push(json!({ "buffer": 0, "byteOffset": offset, "byteLength": bytes.len() }));
        self.views.len() - 1
    }

    /// Float accessor of `n`-component elements (`ty` = SCALAR / VEC2 / VEC3 / VEC4).
    fn float_accessor(&mut self, data: &[f32], n: usize, ty: &str, min_max: bool) -> usize {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let view = self.view(&bytes);
        let count = data.len() / n;
        let mut acc = json!({
            "bufferView": view,
            "componentType": 5126,
            "count": count,
            "type": ty,
        });
        if min_max && count > 0 {
            let mut lo = vec![f32::INFINITY; n];
            let mut hi = vec![f32::NEG_INFINITY; n];
            for e in data.chunks_exact(n) {
                for i in 0..n {
                    lo[i] = lo[i].min(e[i]);
                    hi[i] = hi[i].max(e[i]);
                }
            }
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        self.accessors.push(acc);
        self.accessors.len() - 1
    }

    /// Unsigned 16-bit integer accessor of `n`-component elements (`ty` = VEC4, etc.), no min/max.
    fn u16_accessor(&mut self, data: &[u16], n: usize, ty: &str) -> usize {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let view = self.view(&bytes);
        let count = data.len() / n;
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5123,
            "count": count,
            "type": ty,
        }));
        self.accessors.len() - 1
    }
}

/// Z-up (Manifold) to Y-up (glTF): `(x, y, z) -> (y, z, x)`.
const ZUP_TO_YUP: Mat4 = [
    [0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
/// Y-up (glTF) to Z-up (Manifold): `(x, y, z) -> (z, x, y)`.
const YUP_TO_ZUP: Mat4 = [
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn flatten(m: &Mat4) -> Vec<f32> {
    m.iter().flat_map(|c| c.iter().copied()).collect()
}

#[derive(Clone, Copy, PartialEq)]
struct MatKey {
    rough_emit: u32,
    metallic_bits: u32,
    tex_layer: u32,
    alpha_cutoff_bits: u32,
    material: u16,
    /// [`crate::PartSurface::double_sided`] of the part (a two-sided sheet without a material).
    double_sided: bool,
}

fn mat_key(part: &MeshPart, st: &StaticTri) -> MatKey {
    MatKey {
        rough_emit: st.rough_emit,
        metallic_bits: st.metallic.to_bits(),
        tex_layer: st.tex_layer,
        alpha_cutoff_bits: st.alpha_cutoff.to_bits(),
        material: part.surface.material,
        double_sided: part.surface.double_sided,
    }
}

fn encode_png_rgba(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        if let Ok(mut writer) = enc.write_header() {
            let _ = writer.write_image_data(rgba);
        }
    }
    buf
}

/// Serialise `asset` as a binary glTF 2.0 file (see the module docs for what is kept).
pub fn export_glb(asset: &MeshAsset) -> Vec<u8> {
    if asset.parts.iter().any(|p| p.surface.line) {
        let mut tubes = asset.clone();
        for (pi, part) in tubes.parts.iter_mut().enumerate() {
            if part.surface.line {
                *part = crate::line::line_part_as_tube(part);
                if let Some(skin) = tubes.skin.as_mut()
                    && let Some(slot) = skin.parts.get_mut(pi)
                {
                    *slot = None;
                }
            }
        }
        return export_glb(&tubes);
    }
    let mut b = GlbBuilder::default();
    let node_count = asset.nodes.len();

    // --- Root node ---
    // A mesh built in engine space with the default sizing is written normalised:
    // glTF Y-up <- (scale * (P * p + offset)). Every other mesh is written in its authored
    // coordinates (the root only changes Z-up to Y-up when needed), so re-importing with
    // `asset.import` gives the same mesh and the authored origin and units survive (except that
    // `sizing_bounds` is not recorded: see the module docs).
    let s = asset.norm_scale;
    let o = asset.norm_offset;
    let norm: Mat4 = if asset.coord_space == CoordSpace::ManifoldZUp && asset.import.is_default_sizing() {
        [
            [s, 0.0, 0.0, 0.0],
            [0.0, s, 0.0, 0.0],
            [0.0, 0.0, s, 0.0],
            [s * o[0], s * o[1], s * o[2], 1.0],
        ]
    } else if asset.import.origin == crate::gltf_mesh::MeshOrigin::Authored && o != [0.0, 0.0, 0.0] {
        // Split chunks of a grounded model carry the whole model's grounding offset while keeping
        // authored origin: bake that offset into the root node so re-import with `keep_origin`
        // reproduces identical local coordinates without moving vertices.
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [o[0], o[1], o[2], 1.0],
        ]
    } else {
        MAT4_IDENTITY
    };
    let to_manifold = match asset.coord_space {
        CoordSpace::ManifoldZUp => MAT4_IDENTITY,
        CoordSpace::GltfYUp => YUP_TO_ZUP,
    };
    let root_matrix = mat4_mul(&ZUP_TO_YUP, &mat4_mul(&norm, &to_manifold));

    let animated_nodes: Vec<bool> = {
        let mut v = vec![false; node_count];
        for clip in &asset.animations {
            for ch in &clip.channels {
                if ch.node_idx < node_count {
                    v[ch.node_idx] = true;
                }
            }
        }
        v
    };

    let mut nodes: Vec<Value> = Vec::with_capacity(1 + node_count + asset.parts.len());
    nodes.push(json!({
        "name": "manifold_root",
        "matrix": flatten(&root_matrix),
        "children": asset.roots.iter().filter(|&&r| r < node_count).map(|r| r + 1).collect::<Vec<_>>(),
    }));
    let mut node_children: Vec<Vec<usize>> =
        asset.nodes.iter().map(|n| n.children.iter().filter(|&&c| c < node_count).map(|c| c + 1).collect()).collect();
    let first_part_node = 1 + node_count;
    for (pi, part) in asset.parts.iter().enumerate() {
        if part.node_idx < node_count {
            node_children[part.node_idx].push(first_part_node + pi);
        }
    }
    for (i, n) in asset.nodes.iter().enumerate() {
        let mut v = json!({ "name": n.name });
        match n.base_matrix {
            Some(m) if !animated_nodes[i] => v["matrix"] = json!(flatten(&m)),
            _ => {
                v["translation"] = json!(n.translation);
                v["rotation"] = json!(n.rotation);
                v["scale"] = json!(n.scale);
            }
        }
        if !node_children[i].is_empty() {
            v["children"] = json!(node_children[i]);
        }
        nodes.push(v);
    }

    // --- Materials, textures & images ---
    let mut mat_keys: Vec<MatKey> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut uses_emissive_strength = false;
    let mut image_for_layer: Vec<Option<usize>> = vec![None; asset.textures.len()];
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    for (layer, rgba) in asset.textures.iter().enumerate() {
        if rgba.len() == crate::gltf_mesh::MESH_TEX_BYTES {
            let png = encode_png_rgba(rgba, crate::bvh::MESH_TEX_SIZE, crate::bvh::MESH_TEX_SIZE);
            let view = b.view(&png);
            images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
            textures.push(json!({ "source": images.len() - 1, "sampler": 0 }));
            image_for_layer[layer] = Some(textures.len() - 1);
        }
    }
    let mut image_for_large: Vec<Option<usize>> = vec![None; asset.large_textures.len()];
    for (layer, rgba) in asset.large_textures.iter().enumerate() {
        if rgba.len() == LARGE_MESH_TEX_BYTES {
            let png = encode_png_rgba(rgba, LARGE_MESH_TEX_SIZE, LARGE_MESH_TEX_SIZE);
            let view = b.view(&png);
            images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
            textures.push(json!({ "source": images.len() - 1, "sampler": 0 }));
            image_for_large[layer] = Some(textures.len() - 1);
        }
    }
    let mut image_for_huge: Vec<Option<usize>> = vec![None; asset.huge_textures.len()];
    for (layer, rgba) in asset.huge_textures.iter().enumerate() {
        if rgba.len() == HUGE_MESH_TEX_BYTES {
            let png = encode_png_rgba(rgba, HUGE_MESH_TEX_SIZE, HUGE_MESH_TEX_SIZE);
            let view = b.view(&png);
            images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
            textures.push(json!({ "source": images.len() - 1, "sampler": 0 }));
            image_for_huge[layer] = Some(textures.len() - 1);
        }
    }
    let tex_for_layer = |layer: u32| -> Option<usize> {
        let idx = mesh_tex_index(layer) as usize;
        match mesh_tex_class(layer) {
            Some(MeshTexClass::Standard) => image_for_layer.get(idx).copied().flatten(),
            Some(MeshTexClass::Large) => image_for_large.get(idx).copied().flatten(),
            Some(MeshTexClass::Huge) => image_for_huge.get(idx).copied().flatten(),
            None => None,
        }
    };
    let mut material_index = |key: MatKey, b_mats: &mut Vec<Value>, uses: &mut bool| -> usize {
        if let Some(i) = mat_keys.iter().position(|k| *k == key) {
            return i;
        }
        let mm = (key.material != 0).then(|| asset.materials.get((key.material - 1) as usize)).flatten();
        let (rough, emit) = unpack_rough_emit(key.rough_emit);
        let mm_non_grey = mm.is_some_and(|m| m.emissive[0] != m.emissive[1] || m.emissive[1] != m.emissive[2]);
        let mm_hdr_over_4 = mm.is_some_and(|m| m.emissive[0].max(m.emissive[1]).max(m.emissive[2]) > 4.0);
        let mm_rich = mm.is_some_and(|m| m.has_maps() || m.double_sided || mm_non_grey || mm_hdr_over_4);
        let mut m = json!({
            "name": format!("{}_mat{}", asset.id, b_mats.len()),
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": if mm_rich { mm.unwrap().metallic } else { f32::from_bits(key.metallic_bits) },
                "roughnessFactor": if mm_rich { mm.unwrap().roughness } else { rough },
            },
        });
        if let Some(mesh_mat) = mm.filter(|_| mm_rich) {
            let e = mesh_mat.emissive;
            let max_e = e[0].max(e[1]).max(e[2]);
            if max_e > 0.0 {
                if max_e <= 1.0 {
                    m["emissiveFactor"] = json!(e);
                } else {
                    m["emissiveFactor"] = json!([e[0] / max_e, e[1] / max_e, e[2] / max_e]);
                    m["extensions"] = json!({ "KHR_materials_emissive_strength": { "emissiveStrength": max_e } });
                    *uses = true;
                }
            }
        } else if emit > 0.0 {
            if emit <= 1.0 {
                m["emissiveFactor"] = json!([emit, emit, emit]);
            } else {
                m["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
                m["extensions"] = json!({ "KHR_materials_emissive_strength": { "emissiveStrength": emit } });
                *uses = true;
            }
        }
        let cutoff = f32::from_bits(key.alpha_cutoff_bits);
        if cutoff > 0.0 {
            m["alphaMode"] = json!("MASK");
            m["alphaCutoff"] = json!(cutoff);
        }
        if let Some(tex) = tex_for_layer(key.tex_layer) {
            m["pbrMetallicRoughness"]["baseColorTexture"] = json!({ "index": tex });
        }
        if let Some(mesh_mat) = mm {
            if let Some(tex) = tex_for_layer(mesh_mat.normal_layer) {
                let mut nt = json!({ "index": tex });
                if mesh_mat.normal_scale != 1.0 {
                    nt["scale"] = json!(mesh_mat.normal_scale);
                }
                m["normalTexture"] = nt;
            }
            if let Some(tex) = tex_for_layer(mesh_mat.orm_layer) {
                let mut ot = json!({ "index": tex });
                if mesh_mat.occlusion_strength != 1.0 {
                    ot["strength"] = json!(mesh_mat.occlusion_strength);
                }
                m["occlusionTexture"] = ot;
                m["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({ "index": tex });
            }
            if let Some(tex) = tex_for_layer(mesh_mat.emissive_layer) {
                m["emissiveTexture"] = json!({ "index": tex });
            }
        }
        if key.double_sided || mm.is_some_and(|mesh_mat| mesh_mat.double_sided) {
            m["doubleSided"] = json!(true);
        }
        mat_keys.push(key);
        b_mats.push(m);
        b_mats.len() - 1
    };

    // --- One glTF mesh per part, one primitive per run of equal material ---
    let mut meshes: Vec<Value> = Vec::new();
    for (pi, part) in asset.parts.iter().enumerate() {
        let part_skin = asset.skin.as_ref().and_then(|s| s.parts.get(pi)).and_then(Option::as_ref);
        let has_tangents = !part.surface.tangents.is_empty() && part.surface.tangents.len() == part.vertices.len();
        let mut primitives = Vec::new();
        let mut start = 0usize;
        while start < part.tris.len() {
            let key = mat_key(part, &part.tris[start]);
            let mut end = start + 1;
            while end < part.tris.len() && mat_key(part, &part.tris[end]) == key {
                end += 1;
            }
            let mut pos = Vec::new();
            let mut nrm = Vec::new();
            let mut tan = Vec::new();
            let mut uvs = Vec::new();
            let mut col = Vec::new();
            let mut jnt: Vec<u16> = Vec::new();
            let mut wgt: Vec<f32> = Vec::new();
            for st in &part.tris[start..end] {
                let (Some(va), Some(vb), Some(vc)) = (
                    part.vertices.get(st.indices[0] as usize),
                    part.vertices.get(st.indices[1] as usize),
                    part.vertices.get(st.indices[2] as usize),
                ) else {
                    continue;
                };
                let geo = {
                    let e1 = crate::math::sub3(vb.pos, va.pos);
                    let e2 = crate::math::sub3(vc.pos, va.pos);
                    normalize3(crate::math::cross3(e1, e2))
                };
                // The engine stores albedo sRGB-encoded; glTF vertex colours are linear.
                let c = unpack_rgba8(st.rgba);
                let rgba = [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]), c[3]];
                for v in [va, vb, vc] {
                    pos.extend_from_slice(&v.pos);
                    let n = v.normal;
                    let n = if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 1.0e-12 { normalize3(n) } else { geo };
                    nrm.extend_from_slice(&n);
                    uvs.extend_from_slice(&v.uv);
                    if part.surface.vertex_colors {
                        // Per-vertex colours are sRGB-encoded too; the alpha stays the triangle's.
                        let lin = |x: f32| srgb_to_linear(if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 });
                        col.extend_from_slice(&[lin(v.color[0]), lin(v.color[1]), lin(v.color[2]), c[3]]);
                    } else {
                        col.extend_from_slice(&rgba);
                    }
                }
                if has_tangents {
                    for idx in st.indices {
                        tan.extend_from_slice(&part.surface.tangents[idx as usize]);
                    }
                }
                if let Some(ps) = part_skin {
                    for idx in st.indices {
                        jnt.extend_from_slice(&ps.joints[idx as usize]);
                        wgt.extend_from_slice(&ps.weights[idx as usize]);
                    }
                }
            }
            if !pos.is_empty() {
                let mat = material_index(key, &mut materials, &mut uses_emissive_strength);
                let a_pos = b.float_accessor(&pos, 3, "VEC3", true);
                let a_nrm = b.float_accessor(&nrm, 3, "VEC3", false);
                let a_uv = b.float_accessor(&uvs, 2, "VEC2", false);
                let a_col = b.float_accessor(&col, 4, "VEC4", false);
                let mut attrs = json!({ "POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv, "COLOR_0": a_col });
                if has_tangents {
                    let a_tan = b.float_accessor(&tan, 4, "VEC4", false);
                    attrs["TANGENT"] = json!(a_tan);
                }
                if part_skin.is_some() {
                    let a_jnt = b.u16_accessor(&jnt, 4, "VEC4");
                    let a_wgt = b.float_accessor(&wgt, 4, "VEC4", false);
                    attrs["JOINTS_0"] = json!(a_jnt);
                    attrs["WEIGHTS_0"] = json!(a_wgt);
                }
                primitives.push(json!({
                    "attributes": attrs,
                    "material": mat,
                    "mode": 4,
                }));
            }
            start = end;
        }
        let mut part_node = json!({ "name": format!("{}_part{pi}", asset.id) });
        if !primitives.is_empty() {
            meshes.push(json!({ "name": format!("{}_part{pi}", asset.id), "primitives": primitives }));
            part_node["mesh"] = json!(meshes.len() - 1);
            if let Some(ps) = part_skin {
                part_node["skin"] = json!(ps.skin);
            }
        }
        nodes.push(part_node);
    }

    // --- Skins ---
    let mut skins_json: Vec<Value> = Vec::new();
    if let Some(mesh_skin) = &asset.skin {
        for s in &mesh_skin.skins {
            let joints: Vec<usize> = s.joints.iter().map(|&j| j + 1).collect();
            let flat_ibms: Vec<f32> = s.inverse_bind.iter().flat_map(|m| m.iter().flatten().copied()).collect();
            let ibm_acc = b.float_accessor(&flat_ibms, 16, "MAT4", false);
            skins_json.push(json!({
                "name": s.name,
                "joints": joints,
                "inverseBindMatrices": ibm_acc,
            }));
        }
    }

    // --- Animations ---
    let mut animations: Vec<Value> = Vec::new();
    for clip in &asset.animations {
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        // glTF has no explicit clip length: keep a duration longer than the last key by holding
        // the last value of the first linear/step channel until the end.
        let last_key = clip.channels.iter().filter_map(|c| c.times.last().copied()).fold(0.0f32, f32::max);
        let mut pad_done = clip.duration.is_nan() || clip.duration <= last_key + 1.0e-6;
        for ch in &clip.channels {
            if ch.node_idx >= node_count || !ch.is_well_formed() {
                continue;
            }
            let mut times = ch.times.clone();
            let (path, mut flat, n, ty): (&str, Vec<f32>, usize, &str) = match &ch.values {
                ChannelValues::Translation(v) => ("translation", v.iter().flatten().copied().collect(), 3, "VEC3"),
                ChannelValues::Rotation(v) => ("rotation", v.iter().flatten().copied().collect(), 4, "VEC4"),
                ChannelValues::Scale(v) => ("scale", v.iter().flatten().copied().collect(), 3, "VEC3"),
            };
            if !pad_done && ch.interpolation != Interpolation::CubicSpline {
                let last: Vec<f32> = flat[flat.len() - n..].to_vec();
                times.push(clip.duration);
                flat.extend_from_slice(&last);
                pad_done = true;
            }
            let input = b.float_accessor(&times, 1, "SCALAR", true);
            let output = b.float_accessor(&flat, n, ty, false);
            samplers.push(json!({
                "input": input,
                "output": output,
                "interpolation": ch.interpolation.as_gltf_str(),
            }));
            channels.push(json!({
                "sampler": samplers.len() - 1,
                "target": { "node": ch.node_idx + 1, "path": path },
            }));
        }
        if !channels.is_empty() {
            animations.push(json!({ "name": clip.name, "samplers": samplers, "channels": channels }));
        }
    }

    b.align();
    let mut gltf_json = json!({
        "asset": { "version": "2.0", "generator": "Manifold Engine glTF exporter" },
        "scene": 0,
        "scenes": [{ "name": asset.id, "nodes": [0] }],
        "nodes": nodes,
    });
    if !b.bin.is_empty() {
        gltf_json["buffers"] = json!([{ "byteLength": b.bin.len() }]);
    }
    if !b.views.is_empty() {
        gltf_json["bufferViews"] = json!(b.views);
        gltf_json["accessors"] = json!(b.accessors);
    }
    if !meshes.is_empty() {
        gltf_json["meshes"] = json!(meshes);
    }
    if !skins_json.is_empty() {
        gltf_json["skins"] = json!(skins_json);
    }
    if !materials.is_empty() {
        gltf_json["materials"] = json!(materials);
    }
    if !images.is_empty() {
        gltf_json["images"] = json!(images);
        gltf_json["textures"] = json!(textures);
        // Linear filtering with linear mipmaps, repeat wrap (how the GPU samples base colour).
        gltf_json["samplers"] = json!([{ "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497 }]);
    }
    if !animations.is_empty() {
        gltf_json["animations"] = json!(animations);
    }
    if uses_emissive_strength {
        gltf_json["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
    }

    let mut json_bytes = serde_json::to_vec(&gltf_json).unwrap_or_default();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let has_bin = !b.bin.is_empty();
    let total_len = 12 + 8 + json_bytes.len() + if has_bin { 8 + b.bin.len() } else { 0 };
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if has_bin {
        out.extend_from_slice(&(b.bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&b.bin);
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::bvh::{GpuMeshTri, NO_MESH_TEX};
    use crate::gltf_mesh::*;
    use crate::math::{QUAT_IDENTITY, oct_decode_snorm16, quat_from_axis_angle};
    use crate::mesh_texture::{LARGE_MESH_TEX_BYTES, MeshTexClass, mesh_tex_class, mesh_tex_index};

    fn assert_same_pose(a: &MeshAsset, b: &MeshAsset, clip: usize, t: f32) {
        let ta: Vec<GpuMeshTri> = a.posed_triangles(clip, t);
        let tb: Vec<GpuMeshTri> = b.posed_triangles(clip, t);
        assert_eq!(ta.len(), tb.len(), "{}: triangle count", a.id);
        let tol = 2.0e-4;
        let close = |x: [f32; 3], y: [f32; 3]| (0..3).all(|i| (x[i] - y[i]).abs() <= tol);
        for (i, (x, y)) in ta.iter().zip(&tb).enumerate() {
            assert!(
                close(x.v0, y.v0) && close(x.e1, y.e1) && close(x.e2, y.e2),
                "{} clip {clip} t={t} tri {i}: {:?}/{:?}/{:?} vs {:?}/{:?}/{:?}",
                a.id,
                x.v0,
                x.e1,
                x.e2,
                y.v0,
                y.e1,
                y.e2
            );
            assert_eq!(x.rgba, y.rgba, "{} tri {i} colour", a.id);
            assert_eq!(x.rough_emit, y.rough_emit, "{} tri {i} roughness/emission", a.id);
            assert_eq!((x.uv01, x.uv2), (y.uv01, y.uv2), "{} tri {i} uv", a.id);
            assert_eq!(x.material, y.material, "{} tri {i} metallic/cutout", a.id);
            for k in 0..3 {
                let (na, nb) = (oct_decode_snorm16(x.normals[k]), oct_decode_snorm16(y.normals[k]));
                assert!((0..3).all(|c| (na[c] - nb[c]).abs() < 2.0e-3), "{} tri {i} normal {na:?} vs {nb:?}", a.id);
            }
            match (x.tex_layer, y.tex_layer) {
                (NO_MESH_TEX, NO_MESH_TEX) => {}
                (la, lb) => {
                    fn content(m: &MeshAsset, l: u32) -> &[u8] {
                        let idx = mesh_tex_index(l);
                        match mesh_tex_class(l) {
                            Some(MeshTexClass::Huge) => &m.huge_textures[(idx - m.huge_tex_base) as usize],
                            Some(MeshTexClass::Large) => &m.large_textures[(idx - m.large_tex_base) as usize],
                            _ => &m.textures[(idx - m.tex_base) as usize],
                        }
                    }
                    assert_eq!(mesh_tex_class(la), mesh_tex_class(lb), "{} tri {i} array", a.id);
                    assert!(content(a, la) == content(b, lb), "{} tri {i} texture content", a.id);
                }
            }
        }
    }

    fn assert_round_trip(a: &MeshAsset) -> MeshAsset {
        let glb = a.export_glb_bytes();
        let b = load_gltf_bytes_with_options(a.id.clone(), &glb, &a.import)
            .unwrap_or_else(|e| panic!("re-import of '{}' failed: {e}", a.id));
        assert_eq!(a.import, b.import, "{} options", a.id);
        assert!((a.target_height - b.target_height).abs() < 1e-4, "{} height", a.id);
        assert_eq!(a.rest_bvh.tris.len(), b.rest_bvh.tris.len(), "{}", a.id);
        for k in 0..3 {
            assert!((a.rest_bvh.aabb_min[k] - b.rest_bvh.aabb_min[k]).abs() < 1e-3, "{} bounds", a.id);
            assert!((a.rest_bvh.aabb_max[k] - b.rest_bvh.aabb_max[k]).abs() < 1e-3, "{} bounds", a.id);
        }
        let ma: Vec<f32> = a.parts.iter().flat_map(|p| p.tris.iter().map(|t| t.metallic)).collect();
        let mb: Vec<f32> = b.parts.iter().flat_map(|p| p.tris.iter().map(|t| t.metallic)).collect();
        assert_eq!(ma, mb, "{} metallic", a.id);
        assert_eq!(a.clip_count(), b.clip_count(), "{} clip count", a.id);
        for c in 0..a.clip_count() {
            assert_eq!(a.clip_name(c), b.clip_name(c), "{} clip name", a.id);
            assert!((a.clip_duration(c) - b.clip_duration(c)).abs() < 1e-5, "{} clip duration", a.id);
            let d = a.clip_duration(c);
            for t in [0.0, d * 0.13, d * 0.5, d * 0.77, d * 1.4] {
                assert_same_pose(a, &b, c, t);
            }
        }
        assert_same_pose(a, &b, usize::MAX, 0.0);
        b
    }

    #[test]
    fn every_builtin_mesh_round_trips_through_glb_with_materials_and_animation() {
        for m in builtin_mesh_catalog() {
            assert_round_trip(&m);
        }
    }

    fn layer(seed: u8) -> Vec<u8> {
        (0..MESH_TEX_BYTES).map(|i| (i as u8).wrapping_mul(seed).wrapping_add(seed)).collect()
    }

    /// Textured, multi-clip mesh using all three interpolation modes, metallic and emission > 1.
    fn showcase_mesh() -> MeshAsset {
        let nodes = vec![
            MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
            MeshNode::from_trs("arm", Some(0), [0.0, 0.0, 0.5], QUAT_IDENTITY, [1.0; 3]),
        ];
        let mut body = PartBuilder::new(0);
        body.set_texture(0);
        body.set_metallic(0.7);
        body.add_box([-0.3, -0.3, 0.0], [0.3, 0.3, 0.5], [0.9, 0.5, 0.2, 1.0], 0.33, 2.7);
        body.set_texture(NO_MESH_TEX);
        body.set_metallic(0.0);
        body.add_uv_sphere([0.0, 0.0, 0.7], 0.15, 6, 8, [0.2, 0.8, 0.3, 1.0], 0.6, 0.0);
        let mut arm = PartBuilder::new(1);
        arm.set_texture(1);
        arm.add_frustum_z([0.2, 0.0], 0.0, 0.4, 0.05, 0.03, 7, [1.0; 4], 0.2, 0.6);
        let spin = AnimationClip::named(
            "spin",
            2.0,
            vec![AnimChannel::linear(
                1,
                vec![0.0, 1.0, 2.0],
                ChannelValues::Rotation(vec![
                    quat_from_axis_angle([0.0, 0.0, 1.0], 0.0),
                    quat_from_axis_angle([0.0, 0.0, 1.0], 3.0),
                    quat_from_axis_angle([0.0, 0.0, 1.0], 6.0),
                ]),
            )],
        );
        let hop = AnimationClip::named(
            "hop",
            1.5,
            vec![AnimChannel {
                node_idx: 1,
                times: vec![0.0, 0.5, 1.0],
                values: ChannelValues::Translation(vec![[0.0, 0.0, 0.5], [0.0, 0.0, 0.8], [0.0, 0.0, 0.6]]),
                interpolation: Interpolation::Step,
            }],
        );
        let wobble = AnimationClip::named(
            "wobble",
            1.0,
            vec![AnimChannel {
                node_idx: 1,
                times: vec![0.0, 1.0],
                values: ChannelValues::Scale(vec![
                    [0.0; 3],
                    [1.0; 3],
                    [2.0, 0.0, 0.0],
                    [0.0, 3.0, 0.0],
                    [1.5, 1.0, 1.0],
                    [0.0; 3],
                ]),
                interpolation: Interpolation::CubicSpline,
            }],
        );
        MeshAsset::finish_full(
            "showcase",
            "test",
            "round-trip showcase",
            CoordSpace::ManifoldZUp,
            nodes,
            vec![body.finish(), arm.finish()],
            vec![spin, hop, wobble],
            vec![layer(3), layer(7)],
            0.9,
        )
    }

    #[test]
    fn textured_multi_clip_mesh_round_trips_and_keeps_clip_names() {
        let a = showcase_mesh();
        assert_eq!(a.clip_index("hop"), Some(1));
        let b = assert_round_trip(&a);
        assert_eq!(b.textures.len(), 2);
        assert_eq!(b.clip_index("wobble"), Some(2));
        // A second round trip stays identical too (exporting an imported Y-up mesh).
        assert_round_trip(&b);
        // Step really steps: between keys the pose equals the earlier key.
        let p1 = a.posed_triangles(1, 0.6);
        let p2 = a.posed_triangles(1, 0.9);
        assert_eq!(p1[p1.len() - 1].v0, p2[p2.len() - 1].v0);
    }

    /// The showcase mesh rebuilt with explicit sizing / origin options.
    fn showcase_with(options: MeshImportOptions) -> MeshAsset {
        let m = showcase_mesh();
        MeshAsset::finish_full_with_options(
            m.id,
            m.category,
            m.description,
            m.coord_space,
            m.nodes,
            m.parts,
            m.animations,
            m.textures.iter().map(|t| t.to_vec()).collect(),
            options,
        )
    }

    #[test]
    fn every_sizing_and_origin_combination_round_trips_and_keeps_the_authored_mapping() {
        let marker = [0.3, -0.3, 0.5]; // a corner of the body box, in the builder's Z-up space
        for sizing in [MeshSizing::TargetHeight(0.9), MeshSizing::RealScale, MeshSizing::Scale(0.37)] {
            for origin in [MeshOrigin::Grounded, MeshOrigin::Authored] {
                let a = showcase_with(MeshImportOptions { sizing, origin, ..MeshImportOptions::target_height(1.0) });
                let b = assert_round_trip(&a);
                // Exporting the imported (Y-up) mesh again changes nothing either.
                let c = assert_round_trip(&b);
                // The engine-space position of an authored point is the same before and after
                // the round trips (the file keeps the authored coordinates, now Y-up). A Z-up
                // mesh with the default options is written normalised instead (so the baked
                // starter files stay as they were): its authored space is then the engine space.
                let yup = [marker[1], marker[2], marker[0]];
                let want = a.authored_to_local(marker);
                let checked: &[&MeshAsset] = if a.import.is_default_sizing() { &[&c] } else { &[&b, &c] };
                let yup = if a.import.is_default_sizing() { b.local_to_authored(want) } else { yup };
                for m in checked {
                    let got = m.authored_to_local(yup);
                    assert!(
                        (0..3).all(|k| (got[k] - want[k]).abs() < 1e-4),
                        "{sizing:?} {origin:?}: {got:?} vs {want:?}"
                    );
                    let back = m.local_to_authored(got);
                    assert!((0..3).all(|k| (back[k] - yup[k]).abs() < 1e-4), "{back:?} vs {yup:?}");
                }
            }
        }
    }

    #[test]
    fn large_texture_layers_round_trip_as_large_layers() {
        // The arm part uses a 1024x1024 layer; with texture_size 1024 it comes back large, with
        // the default it comes back as a 256 layer (area-filtered).
        let mut m = showcase_mesh();
        let large: Vec<u8> = (0..LARGE_MESH_TEX_BYTES).map(|i| (i / 4 % 251) as u8 | 1).collect();
        let layer = m.push_large_texture(large.clone()).unwrap();
        assert_eq!(layer, crate::mesh_texture::MESH_TEX_LARGE_BIT);
        for t in &mut m.parts[1].tris {
            t.tex_layer = layer;
        }
        let a = MeshAsset::finish_full_with_options(
            m.id,
            m.category,
            m.description,
            m.coord_space,
            m.nodes,
            m.parts,
            m.animations,
            m.textures.iter().map(|t| t.to_vec()).collect(),
            MeshImportOptions::target_height(0.9).with_texture_size(1024),
        )
        .with_large_textures(vec![large]);
        assert!(a.rest_bvh.tris.iter().any(|t| crate::mesh_texture::is_large_layer(t.tex_layer)));
        let b = assert_round_trip(&a);
        // (Layer 1 is no longer used by any triangle, so it is not imported.)
        assert_eq!((b.textures.len(), b.large_textures.len()), (1, 1));
        let small = load_gltf_bytes(a.id.clone(), &a.export_glb_bytes(), 0.9).unwrap();
        assert_eq!((small.textures.len(), small.large_textures.len()), (2, 0));
        assert!(small.rest_bvh.tris.iter().all(|t| !crate::mesh_texture::is_large_layer(t.tex_layer)));
    }

    #[test]
    fn exported_glb_chunks_are_aligned_and_sized() {
        let glb = showcase_mesh().export_glb_bytes();
        let total = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
        assert_eq!(total, glb.len());
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert_eq!(json_len % 4, 0);
        let bin_len = u32::from_le_bytes(glb[20 + json_len..24 + json_len].try_into().unwrap()) as usize;
        assert_eq!(bin_len % 4, 0);
        assert_eq!(20 + json_len + 8 + bin_len, glb.len());
        let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
        assert_eq!(json["extensionsUsed"][0], "KHR_materials_emissive_strength");
        assert_eq!(json["images"].as_array().unwrap().len(), 2);
        assert_eq!(json["animations"].as_array().unwrap().len(), 3);
    }
}
