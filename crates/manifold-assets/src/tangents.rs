//! Deterministic MikkTSpace-equivalent vertex tangent generation and `GpuMeshTri::uv2[3]` packing.
//!
//! Each triangle's three vertex tangents are packed into a single `u32` (stored in
//! `GpuMeshTri::uv2[3]` via `f32::from_bits` / `bitcast<u32>`):
//! - bit 31 ([`TANGENT_PRESENT_BIT`]): `1` = vertex tangents present, `0` = absent (shader uses
//!   the per-triangle UV-derivative fallback).
//! - bit 30 ([`TANGENT_SIGN_BIT`]): bitangent sign (`0` = `+1.0`, `1` = `-1.0`, matching glTF
//!   `T.w`, where `B = cross(N, T) * sign` points to image top / `-v`).
//! - bits 0..9, 10..19, 20..29: 10-bit quantized angle `[0..1023]` mapping `[0, 2*PI)` of each
//!   vertex tangent `t0, t1, t2` projected into the deterministic orthonormal basis
//!   [`tangent_basis`] of its decoded vertex normal `n0, n1, n2`.

use crate::gltf_mesh::MeshPart;
use crate::math::{add3, cross3, dot3, normalize3, sub3};
use std::collections::HashMap;
use std::f32::consts::TAU;

/// `uv2[3]` bit indicating packed per-vertex tangents are present.
pub const TANGENT_PRESENT_BIT: u32 = 0x8000_0000;
/// `uv2[3]` bit holding the bitangent handedness sign (`0` = `+1.0`, `1` = `-1.0`).
pub const TANGENT_SIGN_BIT: u32 = 0x4000_0000;
/// Number of quantization bits per vertex tangent angle.
pub const TANGENT_ANGLE_BITS: u32 = 10;
/// Bit mask for one 10-bit quantized vertex tangent angle (`0..=1023`).
pub const TANGENT_ANGLE_MASK: u32 = (1 << TANGENT_ANGLE_BITS) - 1;
/// Number of discrete angle steps in `[0, 2*PI)`.
const TANGENT_ANGLE_STEPS: f32 = (1u32 << TANGENT_ANGLE_BITS) as f32;
/// Threshold separating the upper and lower Duff/Frisvad hemispheres.
///
/// Placed at `-0.6137` (away from the `n.z == 0` equator of vertical walls and cylinders, away
/// from common regular slopes `-0.5`, `-0.707`, `-0.866`, `-1.0`, and away from exact 3-4-5
/// diagonals like `n.z = -0.6`) so `|sign + n.z| >= 0.3863` everywhere on the unit sphere and
/// octahedral snorm16 decode rounding cannot flip branches on common normals. Must match
/// `tangent_basis` in `light_mesh.wgsl` bit-for-bit.
const BASIS_Z_SPLIT: f32 = -0.6137;

/// Deterministic branchless orthonormal basis `(b1, b2)` perpendicular to unit normal `n`
/// (`b1 x b2 = +n`, Duff/Frisvad construction).
///
/// Matches `tangent_basis` in `crates/manifold-render/src/light_mesh.wgsl` bit-for-bit.
#[inline]
pub fn tangent_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let sign = if n[2] >= BASIS_Z_SPLIT { 1.0_f32 } else { -1.0_f32 };
    let a = -1.0_f32 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let b1 = [1.0_f32 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]];
    let b2 = [b, sign + n[1] * n[1] * a, -n[1]];
    (b1, b2)
}

/// Quantize tangent direction `t` (projected perpendicular to unit normal `n`) to a 10-bit angle
/// in `0..1024` mapping `[0, 2*PI)` around `n` in [`tangent_basis`].
#[inline]
pub fn encode_tangent_angle(n: [f32; 3], t: [f32; 3]) -> u32 {
    let nt = dot3(n, t);
    let ortho = [t[0] - n[0] * nt, t[1] - n[1] * nt, t[2] - n[2] * nt];
    if dot3(ortho, ortho) <= 1.0e-12 {
        return 0;
    }
    let (b1, b2) = tangent_basis(n);
    let x = dot3(ortho, b1);
    let y = dot3(ortho, b2);
    let mut angle = y.atan2(x);
    if angle < 0.0 {
        angle += TAU;
    }
    if !angle.is_finite() {
        return 0;
    }
    ((angle * (TANGENT_ANGLE_STEPS / TAU)).round() as u32) & TANGENT_ANGLE_MASK
}

/// Reconstruct the unit tangent perpendicular to unit normal `n` from its 10-bit quantized angle.
#[inline]
pub fn decode_tangent_angle(n: [f32; 3], q: u32) -> [f32; 3] {
    let angle = (q & TANGENT_ANGLE_MASK) as f32 * (TAU / TANGENT_ANGLE_STEPS);
    let (s, c) = angle.sin_cos();
    let (b1, b2) = tangent_basis(n);
    [b1[0] * c + b2[0] * s, b1[1] * c + b2[1] * s, b1[2] * c + b2[2] * s]
}

/// Pack three vertex tangents and a triangle bitangent sign (`+1.0` or `-1.0`) relative to the
/// three unit vertex normals into the `u32` payload stored in `GpuMeshTri::uv2[3]`.
#[inline]
pub fn pack_tri_tangents(normals: [[f32; 3]; 3], tangents: [[f32; 3]; 3], bitangent_sign: f32) -> u32 {
    let q0 = encode_tangent_angle(normals[0], tangents[0]);
    let q1 = encode_tangent_angle(normals[1], tangents[1]);
    let q2 = encode_tangent_angle(normals[2], tangents[2]);
    pack_tri_tangent_angles([q0, q1, q2], bitangent_sign)
}

/// [`pack_tri_tangents`] from three angles already quantized by [`encode_tangent_angle`] (each
/// against its own vertex normal), so a vertex shared by several triangles is encoded once.
#[inline]
pub fn pack_tri_tangent_angles(angles: [u32; 3], bitangent_sign: f32) -> u32 {
    let sign_bit = if bitangent_sign < 0.0 { TANGENT_SIGN_BIT } else { 0 };
    TANGENT_PRESENT_BIT
        | sign_bit
        | (angles[0] & TANGENT_ANGLE_MASK)
        | ((angles[1] & TANGENT_ANGLE_MASK) << TANGENT_ANGLE_BITS)
        | ((angles[2] & TANGENT_ANGLE_MASK) << (2 * TANGENT_ANGLE_BITS))
}

/// Unpack a `GpuMeshTri::uv2[3]` tangent word relative to the three unit vertex normals.
/// Returns `None` when [`TANGENT_PRESENT_BIT`] is clear.
#[inline]
pub fn unpack_tri_tangents(normals: [[f32; 3]; 3], packed: u32) -> Option<([[f32; 3]; 3], f32)> {
    if (packed & TANGENT_PRESENT_BIT) == 0 {
        return None;
    }
    let sign = if (packed & TANGENT_SIGN_BIT) != 0 { -1.0_f32 } else { 1.0_f32 };
    let t0 = decode_tangent_angle(normals[0], packed & TANGENT_ANGLE_MASK);
    let t1 = decode_tangent_angle(normals[1], (packed >> TANGENT_ANGLE_BITS) & TANGENT_ANGLE_MASK);
    let t2 = decode_tangent_angle(normals[2], (packed >> (2 * TANGENT_ANGLE_BITS)) & TANGENT_ANGLE_MASK);
    Some(([t0, t1, t2], sign))
}

#[inline]
fn canon_f32(v: f32) -> u32 {
    if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() }
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

/// Grouping key for MikkTSpace-equivalent tangent welding: matching position, unit normal, UV,
/// and bitangent handedness.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct WeldKey {
    pos: [u32; 3],
    normal: [u32; 3],
    uv: [u32; 2],
    neg_sign: bool,
}

impl WeldKey {
    #[inline]
    fn new(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2], neg_sign: bool) -> Self {
        Self {
            pos: [canon_f32(pos[0]), canon_f32(pos[1]), canon_f32(pos[2])],
            normal: [canon_f32(normal[0]), canon_f32(normal[1]), canon_f32(normal[2])],
            uv: [canon_f32(uv[0]), canon_f32(uv[1])],
            neg_sign,
        }
    }
}

struct GroupAccum {
    sum_t: [f32; 3],
    neg_sign: bool,
}

/// Deterministic MikkTSpace-equivalent per-vertex tangent generator in the glTF convention
/// (`B = cross(N, T.xyz) * T.w` points to `-v`, image top).
///
/// Accumulates interior-angle-weighted projected UV tangents in strict triangle order, welding
/// corners that share `(position, normal, uv, handedness)` so both indexed meshes and de-indexed
/// triangle soups produce seam-free smooth tangents while preserving hard normal, UV, and
/// mirrored-UV seams. Vertices touching only degenerate UV triangles receive a deterministic
/// orthogonal fallback from [`tangent_basis`] with `w = +1.0`.
pub fn generate_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let vcount = positions.len().min(normals.len()).min(uvs.len());
    if vcount == 0 {
        return Vec::new();
    }

    // Pre-normalise authored vertex normals (zero when missing, e.g. glTF without NORMAL).
    let mut unit_normals = Vec::with_capacity(vcount);
    let mut has_normal = Vec::with_capacity(vcount);
    for n in &normals[..vcount] {
        let ok = n.iter().all(|v| v.is_finite()) && dot3(*n, *n) > 1.0e-12;
        if ok {
            unit_normals.push(normalize3(*n));
            has_normal.push(true);
        } else {
            unit_normals.push([0.0, 0.0, 0.0]);
            has_normal.push(false);
        }
    }

    let mut fallback_face_n = vec![[0.0_f32; 3]; vcount];
    let mut groups: Vec<GroupAccum> = Vec::new();
    let mut group_by_key: HashMap<WeldKey, usize> = HashMap::new();
    // Per vertex index: best incident group (positive-handedness group and negative-handedness
    // group tracked separately so each vertex picks its dominant handedness deterministically).
    let mut vert_pos_group: Vec<Option<(usize, f32)>> = vec![None; vcount];
    let mut vert_neg_group: Vec<Option<(usize, f32)>> = vec![None; vcount];

    for tri in indices.as_chunks::<3>().0 {
        let idx = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if idx[0] >= vcount || idx[1] >= vcount || idx[2] >= vcount {
            continue;
        }
        let p = [positions[idx[0]], positions[idx[1]], positions[idx[2]]];
        let uv = [uvs[idx[0]], uvs[idx[1]], uvs[idx[2]]];
        if !p.iter().flatten().all(|v| v.is_finite()) || !uv.iter().flatten().all(|v| v.is_finite()) {
            continue;
        }

        let e1 = sub3(p[1], p[0]);
        let e2 = sub3(p[2], p[0]);
        let face_cross = cross3(e1, e2);
        let face_len = len3(face_cross);
        let face_n = if face_len > 1.0e-12 { scale3(face_cross, 1.0 / face_len) } else { [0.0, 0.0, 1.0] };
        for &vi in &idx {
            if !has_normal[vi] {
                fallback_face_n[vi] = add3(fallback_face_n[vi], face_cross);
            }
        }

        let du1 = uv[1][0] - uv[0][0];
        let dv1 = uv[1][1] - uv[0][1];
        let du2 = uv[2][0] - uv[0][0];
        let dv2 = uv[2][1] - uv[0][1];
        let det = du1 * dv2 - dv1 * du2;
        if det.abs() <= 1.0e-12 {
            continue;
        }
        let inv_det = 1.0 / det;
        let dp_du = scale3(sub3(scale3(e1, dv2), scale3(e2, dv1)), inv_det);
        let dp_dv = scale3(sub3(scale3(e2, du1), scale3(e1, du2)), inv_det);
        let neg_dp_dv = [-dp_dv[0], -dp_dv[1], -dp_dv[2]];

        for c in 0..3 {
            let vi = idx[c];
            let a = sub3(p[(c + 1) % 3], p[c]);
            let b = sub3(p[(c + 2) % 3], p[c]);
            let la = len3(a);
            let lb = len3(b);
            if la <= 1.0e-12 || lb <= 1.0e-12 {
                continue;
            }
            let angle = (dot3(a, b) / (la * lb)).clamp(-1.0, 1.0).acos();
            if angle <= 1.0e-12 {
                continue;
            }
            let vn = if has_normal[vi] { unit_normals[vi] } else { face_n };
            let proj_t = sub3(dp_du, scale3(vn, dot3(vn, dp_du)));
            let proj_b = sub3(neg_dp_dv, scale3(vn, dot3(vn, neg_dp_dv)));
            let lt = len3(proj_t);
            let lb2 = len3(proj_b);
            if lt <= 1.0e-12 {
                continue;
            }
            let unit_t = scale3(proj_t, 1.0 / lt);
            let neg_sign = if lb2 > 1.0e-12 { dot3(cross3(vn, unit_t), proj_b) < 0.0 } else { false };

            let key = WeldKey::new(p[c], vn, uv[c], neg_sign);
            let gid = match group_by_key.get(&key) {
                Some(&id) => id,
                None => {
                    let id = groups.len();
                    groups.push(GroupAccum { sum_t: [0.0; 3], neg_sign });
                    group_by_key.insert(key, id);
                    id
                }
            };
            let g = &mut groups[gid];
            g.sum_t = add3(g.sum_t, scale3(unit_t, angle));

            let slot = if neg_sign { &mut vert_neg_group[vi] } else { &mut vert_pos_group[vi] };
            match slot {
                Some((cur_id, cur_w)) if *cur_id == gid => *cur_w += angle,
                Some((_, cur_w)) if angle > *cur_w => *slot = Some((gid, angle)),
                None => *slot = Some((gid, angle)),
                _ => {}
            }
        }
    }

    let mut out = Vec::with_capacity(vcount);
    for vi in 0..vcount {
        let vn = if has_normal[vi] {
            unit_normals[vi]
        } else if dot3(fallback_face_n[vi], fallback_face_n[vi]) > 1.0e-12 {
            normalize3(fallback_face_n[vi])
        } else {
            [0.0, 0.0, 1.0]
        };

        let chosen = match (vert_pos_group[vi], vert_neg_group[vi]) {
            (Some((pg, pw)), Some((ng, nw))) => {
                // Deterministic tie-break: positive handedness wins on equal weight.
                if nw > pw { Some(ng) } else { Some(pg) }
            }
            (Some((pg, _)), None) => Some(pg),
            (None, Some((ng, _))) => Some(ng),
            (None, None) => None,
        };

        let (t, w) = if let Some(gid) = chosen {
            let g = &groups[gid];
            let ortho = sub3(g.sum_t, scale3(vn, dot3(vn, g.sum_t)));
            let l = len3(ortho);
            let w = if g.neg_sign { -1.0_f32 } else { 1.0_f32 };
            if l >= 1.0e-6 { (scale3(ortho, 1.0 / l), w) } else { (tangent_basis(vn).0, 1.0_f32) }
        } else {
            (tangent_basis(vn).0, 1.0_f32)
        };
        out.push([t[0], t[1], t[2], w]);
    }
    out
}

/// Generate MikkTSpace-equivalent per-vertex tangents for one [`MeshPart`] (one entry per vertex).
pub fn generate_part_tangents(part: &MeshPart) -> Vec<[f32; 4]> {
    let positions: Vec<[f32; 3]> = part.vertices.iter().map(|v| v.pos).collect();
    let normals: Vec<[f32; 3]> = part.vertices.iter().map(|v| v.normal).collect();
    let uvs: Vec<[f32; 2]> = part.vertices.iter().map(|v| v.uv).collect();
    let mut indices = Vec::with_capacity(part.tris.len() * 3);
    for tri in &part.tris {
        indices.extend_from_slice(&tri.indices);
    }
    generate_tangents(&positions, &normals, &uvs, &indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{oct_decode_snorm16, oct_encode_snorm16};

    #[test]
    fn exact_345_normal_stays_separated_from_basis_z_split_and_round_trips() {
        let n = [0.8_f32, 0.0, -0.6];
        let dec = oct_decode_snorm16(oct_encode_snorm16(n));
        assert!(
            (dec[2] - BASIS_Z_SPLIT).abs() > 1.0e-2,
            "decoded 3-4-5 normal z={} too close to BASIS_Z_SPLIT={}",
            dec[2],
            BASIS_Z_SPLIT
        );
        assert_eq!(n[2] >= BASIS_Z_SPLIT, dec[2] >= BASIS_Z_SPLIT);

        let tangents = [[0.6_f32, 0.0, 0.8], [0.0, 1.0, 0.0], [-0.6, 0.0, -0.8]];
        let packed = pack_tri_tangents([n; 3], tangents, -1.0);
        let (unpacked, sign) = unpack_tri_tangents([dec; 3], packed).expect("tangents present");
        assert_eq!(sign, -1.0);
        for (orig, got) in tangents.iter().zip(&unpacked) {
            let d = dot3(*orig, *got);
            assert!(d > 0.999, "tangent round-trip diverged across snorm16 decode: orig={orig:?} got={got:?} dot={d}");
        }
    }
}
