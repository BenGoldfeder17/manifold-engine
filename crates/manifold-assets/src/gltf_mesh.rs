//! glTF 2.0 / `.glb` importer, TRS animation evaluator, binary `.glb` exporter, and 3D Mesh Primitive Builder.

use crate::bvh::{BuiltBvh, GpuMeshTri, MESH_TEX_SIZE, NO_MESH_TEX, build_bvh};
use crate::math::{
    MAT4_IDENTITY, Mat4, QUAT_IDENTITY, Quat, cross3, lerp3, mat4_from_trs, mat4_mul,
    mat4_transform_dir, mat4_transform_point, normalize3, oct_encode_snorm16, pack_rgba_f32,
    pack_rough_emit, pack_uv_u16x2, quat_slerp, sub3, unpack_rgba8, unpack_uv_u16x2,
};
use std::f32::consts::{PI, TAU};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordSpace {
    GltfYUp,
    ManifoldZUp,
}

#[derive(Clone, Debug)]
pub enum ChannelValues {
    Translation(Vec<[f32; 3]>),
    Rotation(Vec<Quat>),
    Scale(Vec<[f32; 3]>),
}

#[derive(Clone, Debug)]
pub struct AnimChannel {
    pub node_idx: usize,
    pub times: Vec<f32>,
    pub values: ChannelValues,
}

#[derive(Clone, Debug)]
pub struct AnimationClip {
    pub duration: f32,
    pub channels: Vec<AnimChannel>,
}

#[derive(Clone, Debug)]
pub struct MeshNode {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub base_matrix: Option<Mat4>,
    pub translation: [f32; 3],
    pub rotation: Quat,
    pub scale: [f32; 3],
}

impl MeshNode {
    pub fn from_trs(
        name: impl Into<String>,
        parent: Option<usize>,
        translation: [f32; 3],
        rotation: Quat,
        scale: [f32; 3],
    ) -> Self {
        Self {
            name: name.into(),
            parent,
            children: Vec::new(),
            base_matrix: None,
            translation,
            rotation,
            scale,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct StaticTri {
    pub indices: [u32; 3],
    pub tex_layer: u32,
    pub rgba: u32,
    pub rough_emit: u32,
    pub uv0: u32,
    pub uv1: u32,
    pub uv2: u32,
}

#[derive(Clone, Debug)]
pub struct MeshPart {
    pub node_idx: usize,
    pub vertices: Vec<MeshVertex>,
    pub tris: Vec<StaticTri>,
}

/// Complete 3D model (imported from `.glb`/`.gltf` or procedurally constructed) with TRS animation.
#[derive(Clone, Debug)]
pub struct MeshAsset {
    pub id: String,
    pub category: String,
    pub description: String,
    pub coord_space: CoordSpace,
    pub nodes: Vec<MeshNode>,
    pub roots: Vec<usize>,
    pub parts: Vec<MeshPart>,
    pub animation: Option<AnimationClip>,
    pub norm_offset: [f32; 3],
    pub norm_scale: f32,
    pub target_height: f32,
    pub rest_bvh: BuiltBvh,
}

impl MeshAsset {
    pub fn finish(
        id: impl Into<String>,
        coord_space: CoordSpace,
        nodes: Vec<MeshNode>,
        parts: Vec<MeshPart>,
        animation: Option<AnimationClip>,
        target_height: f32,
    ) -> Self {
        Self::finish_with_meta(
            id,
            "general",
            "3D Mesh Asset",
            coord_space,
            nodes,
            parts,
            animation,
            target_height,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_with_meta(
        id: impl Into<String>,
        category: impl Into<String>,
        description: impl Into<String>,
        coord_space: CoordSpace,
        mut nodes: Vec<MeshNode>,
        parts: Vec<MeshPart>,
        animation: Option<AnimationClip>,
        target_height: f32,
    ) -> Self {
        for n in &mut nodes {
            n.children.clear();
        }
        let mut roots = Vec::new();
        for idx in 0..nodes.len() {
            if let Some(p) = nodes[idx].parent {
                if p < nodes.len() && p != idx {
                    nodes[p].children.push(idx);
                } else {
                    nodes[idx].parent = None;
                    roots.push(idx);
                }
            } else {
                roots.push(idx);
            }
        }

        let mut tmp = Self {
            id: id.into(),
            category: category.into(),
            description: description.into(),
            coord_space,
            nodes,
            roots,
            parts,
            animation,
            norm_offset: [0.0; 3],
            norm_scale: 1.0,
            target_height,
            rest_bvh: BuiltBvh {
                nodes: Vec::new(),
                tris: Vec::new(),
                aabb_min: [0.0; 3],
                aabb_max: [0.0; 3],
            },
        };

        let raw_tris = tmp.evaluate_raw_tris(0.0);
        if !raw_tris.is_empty() {
            let (mut lo, mut hi) = raw_tris[0].aabb();
            for t in &raw_tris[1..] {
                let (tlo, thi) = t.aabb();
                for a in 0..3 {
                    lo[a] = lo[a].min(tlo[a]);
                    hi[a] = hi[a].max(thi[a]);
                }
            }
            let h = (hi[2] - lo[2]).max(1.0e-4);
            tmp.norm_scale = target_height.max(0.05) / h;
            tmp.norm_offset = [-(lo[0] + hi[0]) * 0.5, -(lo[1] + hi[1]) * 0.5, -lo[2]];
        }
        tmp.rest_bvh = tmp.pose_bvh(0.0);
        tmp
    }

    pub fn is_animated(&self) -> bool {
        self.animation
            .as_ref()
            .is_some_and(|a| !a.channels.is_empty() && a.duration > 0.0)
    }

    pub fn pose_bvh(&self, time_secs: f32) -> BuiltBvh {
        if !self.is_animated() && !self.rest_bvh.nodes.is_empty() {
            return self.rest_bvh.clone();
        }
        let mut tris = self.evaluate_raw_tris(time_secs);
        let s = self.norm_scale;
        let off = self.norm_offset;
        for t in &mut tris {
            t.v0 = [
                (t.v0[0] + off[0]) * s,
                (t.v0[1] + off[1]) * s,
                (t.v0[2] + off[2]) * s,
            ];
            t.e1 = [t.e1[0] * s, t.e1[1] * s, t.e1[2] * s];
            t.e2 = [t.e2[0] * s, t.e2[1] * s, t.e2[2] * s];
        }
        build_bvh(&tris)
    }

    fn evaluate_raw_tris(&self, time_secs: f32) -> Vec<GpuMeshTri> {
        let mut local_t: Vec<[f32; 3]> = self.nodes.iter().map(|n| n.translation).collect();
        let mut local_r: Vec<Quat> = self.nodes.iter().map(|n| n.rotation).collect();
        let mut local_s: Vec<[f32; 3]> = self.nodes.iter().map(|n| n.scale).collect();
        let mut animated_flag = vec![false; self.nodes.len()];

        if let Some(clip) = &self.animation
            && clip.duration > 1.0e-5
        {
            let t = time_secs.rem_euclid(clip.duration);
            for ch in &clip.channels {
                if ch.node_idx >= self.nodes.len() || ch.times.is_empty() {
                    continue;
                }
                animated_flag[ch.node_idx] = true;
                let (i0, i1, alpha) = sample_cursor(&ch.times, t);
                match &ch.values {
                    ChannelValues::Translation(v) => {
                        local_t[ch.node_idx] = lerp3(v[i0], v[i1], alpha);
                    }
                    ChannelValues::Rotation(v) => {
                        local_r[ch.node_idx] = quat_slerp(v[i0], v[i1], alpha);
                    }
                    ChannelValues::Scale(v) => {
                        local_s[ch.node_idx] = lerp3(v[i0], v[i1], alpha);
                    }
                }
            }
        }

        let mut world_mats = vec![MAT4_IDENTITY; self.nodes.len()];
        for &root in &self.roots {
            eval_node_recursive(
                &self.nodes,
                root,
                &MAT4_IDENTITY,
                &local_t,
                &local_r,
                &local_s,
                &animated_flag,
                &mut world_mats,
            );
        }

        let map_p = |p: [f32; 3]| -> [f32; 3] {
            match self.coord_space {
                CoordSpace::GltfYUp => [p[2], p[0], p[1]],
                CoordSpace::ManifoldZUp => p,
            }
        };

        let mut out = Vec::new();
        for part in &self.parts {
            let m = &world_mats[part.node_idx];
            for st in &part.tris {
                let va = &part.vertices[st.indices[0] as usize];
                let vb = &part.vertices[st.indices[1] as usize];
                let vc = &part.vertices[st.indices[2] as usize];
                let p0 = map_p(mat4_transform_point(m, va.pos));
                let p1 = map_p(mat4_transform_point(m, vb.pos));
                let p2 = map_p(mat4_transform_point(m, vc.pos));
                let e1 = sub3(p1, p0);
                let e2 = sub3(p2, p0);
                let n_raw = map_p(mat4_transform_dir(m, va.normal));
                let geom_n = cross3(e1, e2);
                let n = if (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]) > 1e-8
                {
                    normalize3(n_raw)
                } else {
                    normalize3(geom_n)
                };
                out.push(GpuMeshTri {
                    v0: p0,
                    tex_layer: st.tex_layer,
                    e1,
                    rgba: st.rgba,
                    e2,
                    rough_emit: st.rough_emit,
                    uvs: [st.uv0, st.uv1, st.uv2, oct_encode_snorm16(n)],
                });
            }
        }
        out
    }

    pub fn export_glb_bytes(&self) -> Vec<u8> {
        let bvh = self.pose_bvh(0.0);
        let tri_count = bvh.tris.len();
        let vert_count = tri_count * 3;

        let pos_bytes_len = vert_count * 12;
        let norm_bytes_len = vert_count * 12;
        let uv_bytes_len = vert_count * 8;
        let col_bytes_len = vert_count * 16;
        let total_bin = pos_bytes_len + norm_bytes_len + uv_bytes_len + col_bytes_len;

        let mut bin = Vec::with_capacity(total_bin);
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];

        let to_gltf = |p: [f32; 3]| -> [f32; 3] { [p[1], p[2], p[0]] };

        for tri in &bvh.tris {
            let p0 = to_gltf(tri.v0);
            let p1 = to_gltf([
                tri.v0[0] + tri.e1[0],
                tri.v0[1] + tri.e1[1],
                tri.v0[2] + tri.e1[2],
            ]);
            let p2 = to_gltf([
                tri.v0[0] + tri.e2[0],
                tri.v0[1] + tri.e2[1],
                tri.v0[2] + tri.e2[2],
            ]);
            for p in [p0, p1, p2] {
                for a in 0..3 {
                    min_p[a] = min_p[a].min(p[a]);
                    max_p[a] = max_p[a].max(p[a]);
                    bin.extend_from_slice(&p[a].to_le_bytes());
                }
            }
        }
        if tri_count == 0 {
            min_p = [0.0; 3];
            max_p = [0.0; 3];
        }

        for tri in &bvh.tris {
            let n = to_gltf(crate::math::oct_decode_snorm16(tri.uvs[3]));
            for _ in 0..3 {
                for c in n {
                    bin.extend_from_slice(&c.to_le_bytes());
                }
            }
        }

        for tri in &bvh.tris {
            for uv_packed in [tri.uvs[0], tri.uvs[1], tri.uvs[2]] {
                let uv = unpack_uv_u16x2(uv_packed);
                bin.extend_from_slice(&uv[0].to_le_bytes());
                bin.extend_from_slice(&uv[1].to_le_bytes());
            }
        }

        for tri in &bvh.tris {
            let rgba = unpack_rgba8(tri.rgba);
            for _ in 0..3 {
                for c in rgba {
                    bin.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let norm_offset = pos_bytes_len;
        let uv_offset = norm_offset + norm_bytes_len;
        let col_offset = uv_offset + uv_bytes_len;

        let gltf_json = serde_json::json!({
            "asset": {
                "version": "2.0",
                "generator": "Manifold Engine Starter Content Baker"
            },
            "scene": 0,
            "scenes": [{ "name": self.id, "nodes": [0] }],
            "nodes": [{ "name": self.id, "mesh": 0 }],
            "materials": [{
                "name": format!("{}_mat", self.id),
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.15,
                    "roughnessFactor": 0.55
                }
            }],
            "meshes": [{
                "name": self.id,
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 1,
                        "TEXCOORD_0": 2,
                        "COLOR_0": 3
                    },
                    "material": 0,
                    "mode": 4
                }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": pos_bytes_len, "target": 34962 },
                { "buffer": 0, "byteOffset": norm_offset, "byteLength": norm_bytes_len, "target": 34962 },
                { "buffer": 0, "byteOffset": uv_offset, "byteLength": uv_bytes_len, "target": 34962 },
                { "buffer": 0, "byteOffset": col_offset, "byteLength": col_bytes_len, "target": 34962 }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": vert_count,
                    "type": "VEC3",
                    "min": min_p,
                    "max": max_p
                },
                {
                    "bufferView": 1,
                    "componentType": 5126,
                    "count": vert_count,
                    "type": "VEC3"
                },
                {
                    "bufferView": 2,
                    "componentType": 5126,
                    "count": vert_count,
                    "type": "VEC2"
                },
                {
                    "bufferView": 3,
                    "componentType": 5126,
                    "count": vert_count,
                    "type": "VEC4"
                }
            ]
        });

        let mut json_bytes = serde_json::to_vec(&gltf_json).unwrap_or_default();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }
}

fn eval_node_recursive(
    nodes: &[MeshNode],
    idx: usize,
    parent_mat: &Mat4,
    local_t: &[[f32; 3]],
    local_r: &[Quat],
    local_s: &[[f32; 3]],
    animated_flag: &[bool],
    out_world: &mut [Mat4],
) {
    let local = if !animated_flag[idx]
        && let Some(m) = nodes[idx].base_matrix
    {
        m
    } else {
        mat4_from_trs(local_t[idx], local_r[idx], local_s[idx])
    };
    let w = mat4_mul(parent_mat, &local);
    out_world[idx] = w;
    for &ch in &nodes[idx].children {
        eval_node_recursive(
            nodes,
            ch,
            &w,
            local_t,
            local_r,
            local_s,
            animated_flag,
            out_world,
        );
    }
}

fn sample_cursor(times: &[f32], t: f32) -> (usize, usize, f32) {
    if times.len() == 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0);
    }
    let idx = times.partition_point(|&kt| kt <= t).saturating_sub(1);
    let i1 = (idx + 1).min(last);
    let dt = (times[i1] - times[idx]).max(1.0e-6);
    (idx, i1, ((t - times[idx]) / dt).clamp(0.0, 1.0))
}

pub fn load_gltf_from_path(
    id: impl Into<String>,
    path: &Path,
    target_height: f32,
    textures: &mut Vec<Vec<u8>>,
) -> Result<MeshAsset, String> {
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| format!("failed to import glTF '{}': {e}", path.display()))?;
    build_mesh_from_gltf(id.into(), &doc, &buffers, &images, target_height, textures)
}

pub fn load_gltf_from_bytes(
    id: impl Into<String>,
    bytes: &[u8],
    target_height: f32,
    textures: &mut Vec<Vec<u8>>,
) -> Result<MeshAsset, String> {
    let (doc, buffers, images) =
        gltf::import_slice(bytes).map_err(|e| format!("failed to import glTF bytes: {e}"))?;
    build_mesh_from_gltf(id.into(), &doc, &buffers, &images, target_height, textures)
}

fn build_mesh_from_gltf(
    id: String,
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    target_height: f32,
    textures: &mut Vec<Vec<u8>>,
) -> Result<MeshAsset, String> {
    let mut nodes: Vec<MeshNode> = doc
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            let base_matrix = match n.transform() {
                gltf::scene::Transform::Matrix { matrix } => Some(matrix),
                gltf::scene::Transform::Decomposed { .. } => None,
            };
            MeshNode {
                name: n.name().unwrap_or("node").to_string(),
                parent: None,
                children: Vec::new(),
                base_matrix,
                translation: t,
                rotation: r,
                scale: s,
            }
        })
        .collect();

    for n in doc.nodes() {
        let p = n.index();
        for ch in n.children() {
            if ch.index() < nodes.len() {
                nodes[ch.index()].parent = Some(p);
            }
        }
    }
    if nodes.is_empty() {
        nodes.push(MeshNode::from_trs(
            "root",
            None,
            [0.0; 3],
            QUAT_IDENTITY,
            [1.0; 3],
        ));
    }

    let mut image_to_layer: Vec<u32> = Vec::with_capacity(images.len());
    for img in images {
        let layer_idx = textures.len() as u32;
        textures.push(resample_gltf_image_256(img));
        image_to_layer.push(layer_idx);
    }

    let mut parts = Vec::new();
    for node in doc.nodes() {
        let Some(mesh) = node.mesh() else { continue };
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            if positions.len() < 3 {
                continue;
            }
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0; 3]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0; 2]; positions.len()]);
            let colors: Vec<[f32; 4]> = reader
                .read_colors(0)
                .map(|c| c.into_rgba_f32().collect())
                .unwrap_or_else(|| vec![[1.0; 4]; positions.len()]);

            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let factor = pbr.base_color_factor();
            let rough = pbr.roughness_factor();
            let emit_v = mat.emissive_factor();
            let emit = emit_v[0].max(emit_v[1]).max(emit_v[2]);
            let tex_layer = pbr
                .base_color_texture()
                .and_then(|info| image_to_layer.get(info.texture().source().index()).copied())
                .unwrap_or(NO_MESH_TEX);

            let vertices: Vec<MeshVertex> = (0..positions.len())
                .map(|i| MeshVertex {
                    pos: positions[i],
                    normal: normals[i],
                    uv: uvs[i],
                    color: [
                        colors[i][0] * factor[0],
                        colors[i][1] * factor[1],
                        colors[i][2] * factor[2],
                        colors[i][3] * factor[3],
                    ],
                })
                .collect();

            let raw_indices: Vec<u32> = reader
                .read_indices()
                .map(|ind| ind.into_u32().collect())
                .unwrap_or_else(|| (0..positions.len() as u32).collect());

            let mut tris = Vec::with_capacity(raw_indices.len() / 3);
            for chunk in raw_indices.chunks_exact(3) {
                let (i0, i1, i2) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);
                if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
                    continue;
                }
                let avg_col = [
                    (vertices[i0].color[0] + vertices[i1].color[0] + vertices[i2].color[0]) / 3.0,
                    (vertices[i0].color[1] + vertices[i1].color[1] + vertices[i2].color[1]) / 3.0,
                    (vertices[i0].color[2] + vertices[i1].color[2] + vertices[i2].color[2]) / 3.0,
                    1.0,
                ];
                tris.push(StaticTri {
                    indices: [chunk[0], chunk[1], chunk[2]],
                    tex_layer,
                    rgba: pack_rgba_f32(avg_col),
                    rough_emit: pack_rough_emit(rough, emit),
                    uv0: pack_uv_u16x2(vertices[i0].uv),
                    uv1: pack_uv_u16x2(vertices[i1].uv),
                    uv2: pack_uv_u16x2(vertices[i2].uv),
                });
            }
            if !tris.is_empty() {
                parts.push(MeshPart {
                    node_idx: node.index(),
                    vertices,
                    tris,
                });
            }
        }
    }

    if parts.is_empty() {
        return Err("glTF contained zero triangle primitives".into());
    }

    let animation = doc.animations().next().map(|anim| {
        let mut duration = 0.0f32;
        let mut channels = Vec::new();
        for ch in anim.channels() {
            let node_idx = ch.target().node().index();
            let reader = ch.reader(|buf| Some(&buffers[buf.index()]));
            let Some(inputs) = reader.read_inputs() else {
                continue;
            };
            let times: Vec<f32> = inputs.collect();
            if let Some(&last) = times.last() {
                duration = duration.max(last);
            }
            let Some(outputs) = reader.read_outputs() else {
                continue;
            };
            let values = match outputs {
                gltf::animation::util::ReadOutputs::Translations(it) => {
                    ChannelValues::Translation(it.collect())
                }
                gltf::animation::util::ReadOutputs::Rotations(it) => {
                    ChannelValues::Rotation(it.into_f32().collect())
                }
                gltf::animation::util::ReadOutputs::Scales(it) => {
                    ChannelValues::Scale(it.collect())
                }
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            channels.push(AnimChannel {
                node_idx,
                times,
                values,
            });
        }
        AnimationClip { duration, channels }
    });

    Ok(MeshAsset::finish(
        id,
        CoordSpace::GltfYUp,
        nodes,
        parts,
        animation,
        target_height,
    ))
}

fn resample_gltf_image_256(img: &gltf::image::Data) -> Vec<u8> {
    let dst = MESH_TEX_SIZE as usize;
    let mut out = vec![255u8; dst * dst * 4];
    let sw = img.width.max(1) as usize;
    let sh = img.height.max(1) as usize;
    for y in 0..dst {
        let sy = (y * sh / dst).min(sh - 1);
        for x in 0..dst {
            let sx = (x * sw / dst).min(sw - 1);
            let si = sy * sw + sx;
            let (r, g, b, a) = match img.format {
                gltf::image::Format::R8G8B8A8 => {
                    let k = si * 4;
                    (
                        img.pixels[k],
                        img.pixels[k + 1],
                        img.pixels[k + 2],
                        img.pixels[k + 3],
                    )
                }
                gltf::image::Format::R8G8B8 => {
                    let k = si * 3;
                    (img.pixels[k], img.pixels[k + 1], img.pixels[k + 2], 255)
                }
                _ => (255, 255, 255, 255),
            };
            let di = (y * dst + x) * 4;
            out[di] = r;
            out[di + 1] = g;
            out[di + 2] = b;
            out[di + 3] = a;
        }
    }
    out
}

/// Multi-primitive procedural 3D mesh builder supporting boxes, smooth cylinders, cones, spheres, tori, and prisms.
pub struct PartBuilder {
    node_idx: usize,
    vertices: Vec<MeshVertex>,
    tris: Vec<StaticTri>,
}

impl PartBuilder {
    pub fn new(node_idx: usize) -> Self {
        Self {
            node_idx,
            vertices: Vec::new(),
            tris: Vec::new(),
        }
    }

    pub fn add_quad(
        &mut self,
        quad: [[f32; 3]; 4],
        normal: [f32; 3],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let rgba = pack_rgba_f32(color);
        let rough_emit = pack_rough_emit(rough, emit);
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let base = self.vertices.len() as u32;
        for (i, &pos) in quad.iter().enumerate() {
            self.vertices.push(MeshVertex {
                pos,
                normal,
                uv: uvs[i],
                color,
            });
        }
        for &(a, b, c) in &[(0u32, 1, 2), (0, 2, 3)] {
            self.tris.push(StaticTri {
                indices: [base + a, base + b, base + c],
                tex_layer: NO_MESH_TEX,
                rgba,
                rough_emit,
                uv0: pack_uv_u16x2(uvs[a as usize]),
                uv1: pack_uv_u16x2(uvs[b as usize]),
                uv2: pack_uv_u16x2(uvs[c as usize]),
            });
        }
    }

    pub fn add_tri(
        &mut self,
        pts: [[f32; 3]; 3],
        normal: [f32; 3],
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let rgba = pack_rgba_f32(color);
        let rough_emit = pack_rough_emit(rough, emit);
        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
        let base = self.vertices.len() as u32;
        for (i, &pos) in pts.iter().enumerate() {
            self.vertices.push(MeshVertex {
                pos,
                normal,
                uv: uvs[i],
                color,
            });
        }
        self.tris.push(StaticTri {
            indices: [base, base + 1, base + 2],
            tex_layer: NO_MESH_TEX,
            rgba,
            rough_emit,
            uv0: pack_uv_u16x2(uvs[0]),
            uv1: pack_uv_u16x2(uvs[1]),
            uv2: pack_uv_u16x2(uvs[2]),
        });
    }

    pub fn add_box(&mut self, lo: [f32; 3], hi: [f32; 3], color: [f32; 4], rough: f32, emit: f32) {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [1.0, 0.0, 0.0],
                [
                    [hi[0], lo[1], lo[2]],
                    [hi[0], hi[1], lo[2]],
                    [hi[0], hi[1], hi[2]],
                    [hi[0], lo[1], hi[2]],
                ],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [lo[0], hi[1], lo[2]],
                    [lo[0], lo[1], lo[2]],
                    [lo[0], lo[1], hi[2]],
                    [lo[0], hi[1], hi[2]],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [
                    [hi[0], hi[1], lo[2]],
                    [lo[0], hi[1], lo[2]],
                    [lo[0], hi[1], hi[2]],
                    [hi[0], hi[1], hi[2]],
                ],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [lo[0], lo[1], lo[2]],
                    [hi[0], lo[1], lo[2]],
                    [hi[0], lo[1], hi[2]],
                    [lo[0], lo[1], hi[2]],
                ],
            ),
            (
                [0.0, 0.0, 1.0],
                [
                    [lo[0], lo[1], hi[2]],
                    [hi[0], lo[1], hi[2]],
                    [hi[0], hi[1], hi[2]],
                    [lo[0], hi[1], hi[2]],
                ],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [lo[0], hi[1], lo[2]],
                    [hi[0], hi[1], lo[2]],
                    [hi[0], lo[1], lo[2]],
                    [lo[0], lo[1], lo[2]],
                ],
            ),
        ];
        for (n, q) in faces {
            self.add_quad(q, n, color, rough, emit);
        }
    }

    /// Vertical frustum / cylinder / cone along `+Z` from `(cx, cy, z0)` (`r0`) to `(cx, cy, z1)` (`r1`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_frustum_z(
        &mut self,
        center_xy: [f32; 2],
        z0: f32,
        z1: f32,
        r0: f32,
        r1: f32,
        sides: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let n_sides = sides.max(3);
        let dz = (z1 - z0).max(1e-5);
        let slope_z = (r0 - r1) / dz;
        for i in 0..n_sides {
            let a0 = (i as f32 / n_sides as f32) * TAU;
            let a1 = ((i + 1) as f32 / n_sides as f32) * TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let am = 0.5 * (a0 + a1);
            let (sm, cm) = am.sin_cos();
            let side_n = normalize3([cm, sm, slope_z]);

            let p00 = [center_xy[0] + c0 * r0, center_xy[1] + s0 * r0, z0];
            let p10 = [center_xy[0] + c1 * r0, center_xy[1] + s1 * r0, z0];
            let p11 = [center_xy[0] + c1 * r1, center_xy[1] + s1 * r1, z1];
            let p01 = [center_xy[0] + c0 * r1, center_xy[1] + s0 * r1, z1];

            if r1 <= 1e-4 {
                self.add_tri([p00, p10, [center_xy[0], center_xy[1], z1]], side_n, color, rough, emit);
            } else {
                self.add_quad([p00, p10, p11, p01], side_n, color, rough, emit);
                self.add_tri(
                    [[center_xy[0], center_xy[1], z1], p01, p11],
                    [0.0, 0.0, 1.0],
                    color,
                    rough,
                    emit,
                );
            }
            if r0 > 1e-4 {
                self.add_tri(
                    [[center_xy[0], center_xy[1], z0], p10, p00],
                    [0.0, 0.0, -1.0],
                    color,
                    rough,
                    emit,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_cylinder_x(
        &mut self,
        x0: f32,
        x1: f32,
        cy: f32,
        cz: f32,
        radius: f32,
        sides: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let n_sides = sides.max(4);
        for i in 0..n_sides {
            let a0 = (i as f32 / n_sides as f32) * TAU;
            let a1 = ((i + 1) as f32 / n_sides as f32) * TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let (sm, cm) = (0.5 * (a0 + a1)).sin_cos();
            let p00 = [x0, cy + c0 * radius, cz + s0 * radius];
            let p10 = [x0, cy + c1 * radius, cz + s1 * radius];
            let p11 = [x1, cy + c1 * radius, cz + s1 * radius];
            let p01 = [x1, cy + c0 * radius, cz + s0 * radius];
            self.add_quad([p00, p01, p11, p10], [0.0, cm, sm], color, rough, emit);
            self.add_tri([[x1, cy, cz], p01, p11], [1.0, 0.0, 0.0], color, rough, emit);
            self.add_tri([[x0, cy, cz], p10, p00], [-1.0, 0.0, 0.0], color, rough, emit);
        }
    }

    pub fn add_uv_sphere(
        &mut self,
        center: [f32; 3],
        radius: f32,
        rings: usize,
        sectors: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let nr = rings.max(4);
        let ns = sectors.max(6);
        for r in 0..nr {
            let v0 = (r as f32 / nr as f32) * PI;
            let v1 = ((r + 1) as f32 / nr as f32) * PI;
            let (sv0, cv0) = v0.sin_cos();
            let (sv1, cv1) = v1.sin_cos();
            for s in 0..ns {
                let u0 = (s as f32 / ns as f32) * TAU;
                let u1 = ((s + 1) as f32 / ns as f32) * TAU;
                let (su0, cu0) = u0.sin_cos();
                let (su1, cu1) = u1.sin_cos();

                let pt = |sv: f32, cv: f32, su: f32, cu: f32| -> ([f32; 3], [f32; 3]) {
                    let n = [sv * cu, sv * su, cv];
                    (
                        [
                            center[0] + radius * n[0],
                            center[1] + radius * n[1],
                            center[2] + radius * n[2],
                        ],
                        n,
                    )
                };
                let (p00, n00) = pt(sv0, cv0, su0, cu0);
                let (p10, _) = pt(sv0, cv0, su1, cu1);
                let (p11, n11) = pt(sv1, cv1, su1, cu1);
                let (p01, _) = pt(sv1, cv1, su0, cu0);
                let avg_n = normalize3([n00[0] + n11[0], n00[1] + n11[1], n00[2] + n11[2]]);
                self.add_quad([p00, p01, p11, p10], avg_n, color, rough, emit);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_torus_z(
        &mut self,
        center: [f32; 3],
        major_r: f32,
        minor_r: f32,
        major_segs: usize,
        minor_segs: usize,
        color: [f32; 4],
        rough: f32,
        emit: f32,
    ) {
        let nm = major_segs.max(6);
        let nn = minor_segs.max(4);
        for i in 0..nm {
            let a0 = (i as f32 / nm as f32) * TAU;
            let a1 = ((i + 1) as f32 / nm as f32) * TAU;
            let (sa0, ca0) = a0.sin_cos();
            let (sa1, ca1) = a1.sin_cos();
            for j in 0..nn {
                let b0 = (j as f32 / nn as f32) * TAU;
                let b1 = ((j + 1) as f32 / nn as f32) * TAU;
                let pt = |sa: f32, ca: f32, b: f32| -> ([f32; 3], [f32; 3]) {
                    let (sb, cb) = b.sin_cos();
                    let rad = major_r + minor_r * cb;
                    (
                        [center[0] + rad * ca, center[1] + rad * sa, center[2] + minor_r * sb],
                        [cb * ca, cb * sa, sb],
                    )
                };
                let (p00, n00) = pt(sa0, ca0, b0);
                let (p10, _) = pt(sa1, ca1, b0);
                let (p11, n11) = pt(sa1, ca1, b1);
                let (p01, _) = pt(sa0, ca0, b1);
                let n = normalize3([n00[0] + n11[0], n00[1] + n11[1], n00[2] + n11[2]]);
                self.add_quad([p00, p10, p11, p01], n, color, rough, emit);
            }
        }
    }

    pub fn finish(self) -> MeshPart {
        MeshPart {
            node_idx: self.node_idx,
            vertices: self.vertices,
            tris: self.tris,
        }
    }
}

pub use crate::mesh_catalog::{
    builtin_cargo_crate, builtin_column_pillar, builtin_mesh_catalog, builtin_obelisk_core,
    builtin_sentinel_construct, builtin_survey_drone,
};
