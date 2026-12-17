//! Posed-triangle evaluation of a [`MeshAsset`]: skinning or node animation applied once per
//! vertex, with reusable scratch buffers so repeated poses allocate nothing.
//!
//! Everything that depends only on a vertex (its posed position, its octahedral-encoded normal and
//! the quantized angle of its stored tangent) is computed once per vertex; a triangle then only
//! indexes those arrays. For the meshes `tests/issues/issue_95_pose_fast_path.rs` builds (skinned
//! and rigid, with and without stored tangents) the output is bit-for-bit what encoding every
//! triangle corner on its own gives; that test holds the per-corner evaluation as its reference.
//! The reference does not model what posing gained later: mirrored nodes (a negative determinant,
//! `tests/issues/issue_138_node_transforms.rs`), line radii (scaled with an animated node in
//! `tests/merge_tri_material_bits.rs`, with the mesh in `tests/issues/issue_158_line.rs`) and
//! per-vertex colours (`tests/issues/issue_154_vertex_colour.rs`) are covered by those tests
//! instead.

use crate::bvh::{BuiltBvh, GpuMeshTri, build_bvh};
use crate::gltf_mesh::{
    CoordSpace, MAX_SKIN_INFLUENCES, MeshAsset, MeshVertex, PoseKind, mat3_mul_vec, mat4_linear_det, normal_matrix,
};
use crate::line::{matrix_scale, scale_line_radii};
use crate::math::{
    MAT4_IDENTITY, Mat4, Quat, cross3, dot3, mat4_mul, mat4_transform_dir, mat4_transform_point, normalize3,
    oct_decode_snorm16, oct_encode_snorm16, pack_tri_material, sub3,
};
use crate::tangents::{encode_tangent_angle, pack_tri_tangent_angles};
use crate::tri_material_bits::pack_material_bits;
use crate::vertex_color::vertex_color_eligible;
use std::cell::RefCell;

/// Marks a vertex tangent that cannot be packed (non-finite, or parallel to the vertex normal).
const TANGENT_INVALID: u32 = u32::MAX;

/// A thread's scratch keeps at most this many posed triangles (6 MiB), and per-vertex buffers
/// for three times as many vertices, between poses; a larger mesh's buffers are released after
/// use.
const SCRATCH_KEEP_TRIS: usize = 65_536;

/// One joint's skinning matrices for the current pose.
#[derive(Clone, Copy)]
struct JointPose {
    /// `world * inverse_bind`.
    mat: Mat4,
    /// `mat` as the weighted blend gives it for a single influence of weight 1 (`0 + 1 * mat`,
    /// which turns `-0.0` entries into `+0.0`), and its normal matrix: what a vertex bound to this
    /// joint alone uses, without blending.
    single: Mat4,
    single_normal: [[f32; 3]; 3],
}

/// Buffers of the node walk in [`MeshAsset::node_world_matrices_into`].
#[derive(Default)]
pub(crate) struct NodeScratch {
    pub(crate) local_t: Vec<[f32; 3]>,
    pub(crate) local_r: Vec<Quat>,
    pub(crate) local_s: Vec<[f32; 3]>,
    pub(crate) animated: Vec<bool>,
    pub(crate) visited: Vec<bool>,
    pub(crate) stack: Vec<(usize, Mat4)>,
}

/// Reusable buffers for posing; one per thread (see [`with_pose_scratch`]).
#[derive(Default)]
pub(crate) struct PoseScratch {
    nodes: NodeScratch,
    world: Vec<Mat4>,
    /// Every skin's joints, one skin after another; skin `s` is `joints[skin_start[s]..skin_start[s + 1]]`.
    joints: Vec<JointPose>,
    skin_start: Vec<usize>,
    /// Per vertex of the part being posed.
    pos: Vec<[f32; 3]>,
    /// Encoded normal, valid where `nrm_ok` (otherwise the triangle's face normal is used).
    nrm_enc: Vec<u32>,
    nrm_ok: Vec<bool>,
    /// Posed tangent (`w` = bitangent sign) and its quantized angle against the vertex normal
    /// ([`TANGENT_INVALID`] when it cannot be packed, or when the vertex has no normal).
    tan: Vec<[f32; 4]>,
    tan_q: Vec<u32>,
    /// Uniform scale of each vertex's skinning matrix, for the radii of a line part's triangles
    /// ([`crate::PartSurface::line`]); empty for other parts.
    scale: Vec<f32>,
    /// Posed triangles in mesh order, before the BVH reorders them.
    tris: Vec<GpuMeshTri>,
}

thread_local! {
    static POSE_SCRATCH: RefCell<PoseScratch> = RefCell::new(PoseScratch::default());
}

/// Run `f` with this thread's [`PoseScratch`] (a fresh one if it is already in use).
pub(crate) fn with_pose_scratch<R>(f: impl FnOnce(&mut PoseScratch) -> R) -> R {
    POSE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => f(&mut scratch),
        Err(_) => f(&mut PoseScratch::default()),
    })
}

/// Quantized angle of posed tangent `t` against the normal stored as `n_enc`, or
/// [`TANGENT_INVALID`]. The angle is taken against the decoded normal, as the shader decodes it.
#[inline]
fn corner_tangent(n_enc: u32, t: [f32; 4]) -> u32 {
    if !t.iter().all(|v| v.is_finite()) {
        return TANGENT_INVALID;
    }
    let n = oct_decode_snorm16(n_enc);
    let tv = [t[0], t[1], t[2]];
    let nt = dot3(n, tv);
    let ox = tv[0] - n[0] * nt;
    let oy = tv[1] - n[1] * nt;
    let oz = tv[2] - n[2] * nt;
    if (ox * ox + oy * oy + oz * oz) > 1.0e-12 { encode_tangent_angle(n, tv) } else { TANGENT_INVALID }
}

/// A posed raw normal as it is stored, and whether it is one at all (a vertex without a normal
/// takes its triangle's face normal instead).
#[inline]
fn encode_normal(n_raw: [f32; 3]) -> (u32, bool) {
    let ok = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]) > 1e-12;
    (if ok { oct_encode_snorm16(normalize3(n_raw)) } else { 0 }, ok)
}

impl PoseScratch {
    /// Record one posed vertex: position, raw (unnormalised) normal and, with `tangent`, its posed
    /// tangent.
    #[inline]
    fn push_vertex(&mut self, pos: [f32; 3], n_raw: [f32; 3], tangent: Option<[f32; 4]>) {
        let (enc, ok) = encode_normal(n_raw);
        self.push_encoded(pos, enc, ok, tangent);
    }

    /// [`PoseScratch::push_vertex`] with the normal already encoded by [`encode_normal`].
    #[inline]
    fn push_encoded(&mut self, pos: [f32; 3], enc: u32, ok: bool, tangent: Option<[f32; 4]>) {
        self.pos.push(pos);
        self.nrm_enc.push(enc);
        self.nrm_ok.push(ok);
        if let Some(t) = tangent {
            self.tan.push(t);
            self.tan_q.push(if ok { corner_tangent(enc, t) } else { TANGENT_INVALID });
        }
    }

    /// Drop the per-vertex buffers after a mesh too large to keep them for.
    fn release_large_buffers(&mut self) {
        if self.pos.capacity() > 3 * SCRATCH_KEEP_TRIS {
            self.pos = Vec::new();
            self.nrm_enc = Vec::new();
            self.nrm_ok = Vec::new();
            self.tan = Vec::new();
            self.tan_q = Vec::new();
            self.scale = Vec::new();
        }
    }
}

impl MeshAsset {
    /// Posed triangles of clip `clip` at `time_secs` (`None` = rest pose) in Manifold Z-up space,
    /// in the mesh's own order, written over `out`: raw, or with `normalise` in local engine cells
    /// (`(p + norm_offset) * norm_scale`).
    pub(crate) fn evaluate_posed_into(
        &self,
        clip: Option<usize>,
        time_secs: f32,
        normalise: bool,
        scratch: &mut PoseScratch,
        out: &mut Vec<GpuMeshTri>,
    ) {
        let PoseScratch { nodes, world, .. } = scratch;
        self.node_world_matrices_into(clip, time_secs, nodes, world);
        let y_up = self.coord_space == CoordSpace::GltfYUp;
        let map_p = |p: [f32; 3]| -> [f32; 3] { if y_up { [p[2], p[0], p[1]] } else { p } };

        scratch.joints.clear();
        scratch.skin_start.clear();
        if let Some(mesh_skin) = &self.skin {
            for s in &mesh_skin.skins {
                scratch.skin_start.push(scratch.joints.len());
                for (&jn, ibm) in s.joints.iter().zip(&s.inverse_bind) {
                    let gw = scratch.world.get(jn).copied().unwrap_or(MAT4_IDENTITY);
                    let mat = mat4_mul(&gw, ibm);
                    let mut single: Mat4 = [[0.0; 4]; 4];
                    for c in 0..4 {
                        for r in 0..4 {
                            single[c][r] += 1.0 * mat[c][r];
                        }
                    }
                    scratch.joints.push(JointPose { mat, single, single_normal: normal_matrix(&single) });
                }
            }
            scratch.skin_start.push(scratch.joints.len());
        }

        let (s, off) = (self.norm_scale, self.norm_offset);
        out.clear();
        out.reserve(self.parts.iter().map(|p| p.tris.len()).sum());
        for (part_idx, part) in self.parts.iter().enumerate() {
            let has_tangents = !part.surface.tangents.is_empty() && part.surface.tangents.len() == part.vertices.len();
            let (vertex_colors, line) = (part.surface.vertex_colors, part.surface.line);
            scratch.pos.clear();
            scratch.nrm_enc.clear();
            scratch.nrm_ok.clear();
            scratch.tan.clear();
            scratch.tan_q.clear();
            scratch.scale.clear();
            // A node-animated part's one matrix scale (a skinned line part scales per vertex).
            let mut part_scale = 1.0f32;
            // A rigid part on a mirroring node: its winding is reversed (see below).
            let mut mirrored = false;

            let part_skin = self.skin.as_ref().and_then(|sk| sk.parts.get(part_idx)).and_then(Option::as_ref);
            let skin_range =
                part_skin.and_then(|ps| Some(*scratch.skin_start.get(ps.skin)?..*scratch.skin_start.get(ps.skin + 1)?));
            if let (Some(ps), Some(range)) = (part_skin, skin_range) {
                for (vi, v) in part.vertices.iter().enumerate() {
                    let js = ps.joints[vi];
                    let ws = ps.weights[vi];
                    let mut used = 0usize;
                    let mut last = 0usize;
                    for (k, &w) in ws.iter().enumerate() {
                        if w.is_finite() && w > 0.0 {
                            used += 1;
                            last = k;
                        }
                    }
                    let jm = &scratch.joints[range.clone()];
                    let (m, nmat) = if used == 1 && ws[last] == 1.0 {
                        let j = &jm[js[last] as usize];
                        (j.single, j.single_normal)
                    } else {
                        // Only the three rows the transforms below read are blended.
                        let mut m: Mat4 = [[0.0; 4]; 4];
                        let mut w_sum = 0.0f32;
                        for k in 0..MAX_SKIN_INFLUENCES {
                            let w = ws[k];
                            if !w.is_finite() || w <= 0.0 {
                                continue;
                            }
                            w_sum += w;
                            let g = &jm[js[k] as usize].mat;
                            for c in 0..4 {
                                for r in 0..3 {
                                    m[c][r] += w * g[c][r];
                                }
                            }
                        }
                        if w_sum <= 1.0e-6 {
                            m = MAT4_IDENTITY;
                        }
                        (m, normal_matrix(&m))
                    };
                    if line {
                        scratch.scale.push(matrix_scale(&m));
                    }
                    let tangent = has_tangents.then(|| {
                        let t = part.surface.tangents[vi];
                        let td = map_p(mat4_transform_dir(&m, [t[0], t[1], t[2]]));
                        [td[0], td[1], td[2], t[3]]
                    });
                    scratch.push_vertex(
                        map_p(mat4_transform_point(&m, v.pos)),
                        map_p(mat3_mul_vec(&nmat, v.normal)),
                        tangent,
                    );
                }
            } else {
                let m = scratch.world.get(part.node_idx).copied().unwrap_or(MAT4_IDENTITY);
                let nmat = normal_matrix(&m);
                if line {
                    part_scale = matrix_scale(&m);
                }
                // A node that mirrors (negative determinant: an odd number of negative scales) turns
                // every triangle inside out, and the cofactor matrix then points normals inward.
                // Reverse the winding and the normals (and the tangent handedness) so the surface
                // still faces out, as glTF asks of a mirrored node.
                mirrored = mat4_linear_det(&m) < 0.0;
                let n_sign = if mirrored { -1.0f32 } else { 1.0 };
                // One matrix for the whole part, so consecutive vertices with the same normal (a
                // flat face) share its encoding.
                let mut last: Option<([u32; 3], (u32, bool))> = None;
                for (vi, v) in part.vertices.iter().enumerate() {
                    let tangent = has_tangents.then(|| {
                        let t = part.surface.tangents[vi];
                        let td = map_p(mat4_transform_dir(&m, [t[0], t[1], t[2]]));
                        [td[0], td[1], td[2], t[3] * n_sign]
                    });
                    let normal_bits = v.normal.map(f32::to_bits);
                    let (enc, ok) = match last {
                        Some((bits, encoded)) if bits == normal_bits => encoded,
                        _ => {
                            let encoded = encode_normal(map_p(mat3_mul_vec(&nmat, v.normal)).map(|c| c * n_sign));
                            last = Some((normal_bits, encoded));
                            encoded
                        }
                    };
                    scratch.push_encoded(map_p(mat4_transform_point(&m, v.pos)), enc, ok, tangent);
                }
            }

            // The material id and transmissive flag depend on the part only.
            let part_bits = pack_material_bits(self, part_idx, 0);
            let (pos, nrm_enc, nrm_ok) = (&scratch.pos, &scratch.nrm_enc, &scratch.nrm_ok);
            let (tan, tan_q, scale) = (&scratch.tan, &scratch.tan_q, &scratch.scale);
            let rgb = |v: &MeshVertex| [v.color[0], v.color[1], v.color[2]];
            for st in &part.tris {
                let mut idx = st.indices.map(|i| i as usize);
                if mirrored {
                    idx.swap(1, 2);
                }
                let [i0, i1, i2] = idx;
                let (Some(va), Some(vb), Some(vc)) =
                    (part.vertices.get(i0), part.vertices.get(i1), part.vertices.get(i2))
                else {
                    continue;
                };
                let p0 = pos[i0];
                let e1 = sub3(pos[i1], p0);
                let e2 = sub3(pos[i2], p0);
                let mut normals = [nrm_enc[i0], nrm_enc[i1], nrm_enc[i2]];
                let mut angles = if has_tangents { [tan_q[i0], tan_q[i1], tan_q[i2]] } else { [0; 3] };
                if !(nrm_ok[i0] && nrm_ok[i1] && nrm_ok[i2]) {
                    // A vertex without a normal uses the face normal, and its tangent is measured
                    // against that.
                    let face_enc = oct_encode_snorm16(normalize3(cross3(e1, e2)));
                    for (k, &i) in idx.iter().enumerate() {
                        if !nrm_ok[i] {
                            normals[k] = face_enc;
                            if has_tangents {
                                angles[k] = corner_tangent(face_enc, tan[i]);
                            }
                        }
                    }
                }
                let uv2_w = if has_tangents && angles.iter().all(|&q| q != TANGENT_INVALID) {
                    let sign = if tan[i0][3] + tan[i1][3] + tan[i2][3] >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                    f32::from_bits(pack_tri_tangent_angles(angles, sign))
                } else {
                    0.0
                };
                let (v0, e1, e2) = if normalise {
                    (
                        [(p0[0] + off[0]) * s, (p0[1] + off[1]) * s, (p0[2] + off[2]) * s],
                        [e1[0] * s, e1[1] * s, e1[2] * s],
                        [e2[0] * s, e2[1] * s, e2[2] * s],
                    )
                } else {
                    (p0, e1, e2)
                };
                let mut tri = GpuMeshTri {
                    v0,
                    tex_layer: self.absolute_layer(st.tex_layer),
                    e1,
                    rgba: st.rgba,
                    e2,
                    rough_emit: st.rough_emit,
                    normals,
                    material: pack_tri_material(st.metallic, st.alpha_cutoff) | part_bits,
                    uv01: [va.uv[0], va.uv[1], vb.uv[0], vb.uv[1]],
                    uv2: [vc.uv[0], vc.uv[1], 0.0, uv2_w],
                };
                if vertex_colors && vertex_color_eligible(tri.material, tri.tex_layer, has_tangents) {
                    tri.set_vertex_colors([rgb(va), rgb(vb), rgb(vc)]);
                }
                if line {
                    // The radii scale with the posing matrix and then, like the corners, with the
                    // normalisation.
                    scale_line_radii(&mut tri, scale.get(i0).copied().unwrap_or(part_scale));
                    if normalise {
                        scale_line_radii(&mut tri, s);
                    }
                }
                out.push(tri);
            }
        }
        scratch.release_large_buffers();
    }

    /// Frame builder posing, written into `out` (whose allocations are reused): an animated mesh,
    /// skinned or moved by its nodes, refits `topology` (or its rest BVH when `None`) unless
    /// `rebuild` is set or the refit root grows past [`crate::REFIT_MAX_AREA_GROWTH`] times the
    /// topology's own half area, in which case it is rebuilt with the SAH. A mesh without
    /// animation is built with the SAH ([`PoseKind::Rigid`]).
    pub(crate) fn pose_for_frame_into(
        &self,
        clip: usize,
        time_secs: f32,
        topology: Option<&BuiltBvh>,
        rebuild: bool,
        scratch: &mut PoseScratch,
        out: &mut BuiltBvh,
    ) -> PoseKind {
        let clip = self.playable_clip(clip);
        let mut tris = std::mem::take(&mut scratch.tris);
        self.evaluate_posed_into(clip, time_secs, true, scratch, &mut tris);
        let kind = if !self.is_animated() {
            *out = build_bvh(&tris);
            PoseKind::Rigid
        } else if !rebuild
            && crate::bvh::refit_bvh_into(
                topology.unwrap_or(&self.rest_bvh),
                &tris,
                crate::bvh::REFIT_MAX_AREA_GROWTH,
                out,
            )
        {
            PoseKind::Refit
        } else {
            *out = build_bvh(&tris);
            PoseKind::Rebuilt
        };
        if tris.capacity() <= SCRATCH_KEEP_TRIS {
            scratch.tris = tris;
        }
        kind
    }
}
