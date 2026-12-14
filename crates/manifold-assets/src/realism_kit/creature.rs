//! Skinned quadruped creature generator (`kit_creature_00`..`09`): 22-joint skeleton, tube mesh
//! (~30,720 triangles in Full), distance-weighted `JOINTS_0`/`WEIGHTS_0`, `TANGENT`, coat/fur maps,
//! looping `walk` clip, and CPU linear-blend-skinning posing twin [`pose_creature`].

use super::geom::{bounds, generate_tangents};
use super::gltf_writer::{
    KitAnimation, KitChannel, KitImage, KitMaterial, KitMesh, KitNode, KitPath, KitPrimitive, KitScene, KitSkin,
    write_glb,
};
use super::manifest::{KitImportHints, KitMeshEntry, round_1e6};
use super::maps::height_to_normal_map;
use super::noise::{tangent_basis, value_noise2_periodic, value_noise2_periodic_xy};
use super::{KitGroup, KitOptions, KitProfile, KitSink, group_rng};
use crate::math::{
    MAT4_IDENTITY, Mat4, QUAT_IDENTITY, add3, cross3, dot3, linear_to_srgb, mat4_from_trs, mat4_mul,
    mat4_transform_point, normalize3, quat_slerp, sub3,
};
use manifold_core::Rng;
use manifold_core::rng::hash3;
use std::collections::BTreeMap;
use std::f32::consts::TAU;

/// Number of joints in the quadruped skeleton.
pub const CREATURE_JOINTS: usize = 22;

/// Joint names in node index order `0..22`.
pub const CREATURE_JOINT_NAMES: [&str; CREATURE_JOINTS] = [
    "root", "pelvis", "spine1", "spine2", "chest", "neck", "head", "tail1", "tail2", "tail3", "fl_upper", "fl_lower",
    "fl_foot", "fr_upper", "fr_lower", "fr_foot", "hl_upper", "hl_lower", "hl_foot", "hr_upper", "hr_lower", "hr_foot",
];

const JOINT_PARENTS: [Option<usize>; CREATURE_JOINTS] = [
    None,     // 0 root
    Some(0),  // 1 pelvis
    Some(1),  // 2 spine1
    Some(2),  // 3 spine2
    Some(3),  // 4 chest
    Some(4),  // 5 neck
    Some(5),  // 6 head
    Some(1),  // 7 tail1
    Some(7),  // 8 tail2
    Some(8),  // 9 tail3
    Some(4),  // 10 fl_upper
    Some(10), // 11 fl_lower
    Some(11), // 12 fl_foot
    Some(4),  // 13 fr_upper
    Some(13), // 14 fr_lower
    Some(14), // 15 fr_foot
    Some(1),  // 16 hl_upper
    Some(16), // 17 hl_lower
    Some(17), // 18 hl_foot
    Some(1),  // 19 hr_upper
    Some(19), // 20 hr_lower
    Some(20), // 21 hr_foot
];

const BASE_BIND_POS: [[f32; 3]; CREATURE_JOINTS] = [
    [0.00, 0.00, 0.00],   // 0 root
    [-0.45, 0.00, 0.82],  // 1 pelvis
    [-0.18, 0.00, 0.86],  // 2 spine1
    [0.10, 0.00, 0.88],   // 3 spine2
    [0.36, 0.00, 0.88],   // 4 chest
    [0.52, 0.00, 0.98],   // 5 neck
    [0.66, 0.00, 1.16],   // 6 head
    [-0.60, 0.00, 0.84],  // 7 tail1
    [-0.80, 0.00, 0.78],  // 8 tail2
    [-0.98, 0.00, 0.70],  // 9 tail3
    [0.36, 0.14, 0.78],   // 10 fl_upper
    [0.38, 0.14, 0.44],   // 11 fl_lower
    [0.38, 0.14, 0.11],   // 12 fl_foot
    [0.36, -0.14, 0.78],  // 13 fr_upper
    [0.38, -0.14, 0.44],  // 14 fr_lower
    [0.38, -0.14, 0.11],  // 15 fr_foot
    [-0.45, 0.14, 0.76],  // 16 hl_upper
    [-0.50, 0.14, 0.42],  // 17 hl_lower
    [-0.44, 0.14, 0.11],  // 18 hl_foot
    [-0.45, -0.14, 0.76], // 19 hr_upper
    [-0.50, -0.14, 0.42], // 20 hr_lower
    [-0.44, -0.14, 0.11], // 21 hr_foot
];

const BASE_NOSE: [f32; 3] = [0.92, 0.0, 1.10];
const BASE_TAIL_TIP: [f32; 3] = [-1.18, 0.0, 0.62];
/// Toe centreline z chosen so the ~45 deg ankle-to-toe tube ring (radius 0.035) rests flush on z = 0.
const BASE_TOE_Z: f32 = 0.025;

const BODY_RADII: [f32; 11] = [0.035, 0.10, 0.075, 0.20, 0.21, 0.20, 0.17, 0.06, 0.04, 0.025, 0.008];
const LEG_RADII: [f32; 5] = [0.07, 0.07, 0.045, 0.035, 0.035];

const COAT_PALETTE: [[f32; 3]; 5] = [
    [0.42, 0.30, 0.18], // tan
    [0.30, 0.30, 0.30], // grey
    [0.20, 0.13, 0.08], // brown
    [0.05, 0.05, 0.05], // black
    [0.45, 0.20, 0.08], // red
];

/// Number of creature variants per profile (`10` Full, `2` Quick).
pub(crate) fn creature_variant_count(profile: KitProfile) -> u32 {
    match profile {
        KitProfile::Full => 10,
        KitProfile::Quick => 2,
    }
}

/// Exact triangle count for any creature variant at `profile` (`30,720` Full, `1,088` Quick).
pub(crate) fn creature_triangle_count(profile: KitProfile) -> u64 {
    let ([rb, rl], [sb, sl]) = match profile {
        KitProfile::Full => ([160u64, 40], [72u64, 24]),
        KitProfile::Quick => ([24u64, 8], [12u64, 8]),
    };
    2 * sb * rb + 4 * 2 * sl * rl
}

/// Parameters defining one skinned quadruped variant.
#[derive(Clone, Debug, PartialEq)]
pub struct CreatureParams {
    pub name: String,
    pub scale: f32,
    pub leg_length: f32,
    pub girth: f32,
    pub tail_length: f32,
    pub coat: u32,
    pub pattern: u32,
    pub seed: u32,
    /// `[body_rings, leg_rings]`.
    pub rings: [u32; 2],
    /// `[body_segments, leg_segments]`.
    pub segments: [u32; 2],
    pub texture_px: u32,
}

impl CreatureParams {
    /// Draw parameters for variant `index` from `rng` in deterministic order (`scale`,
    /// `leg_length`, `girth`, `tail_length`, `coat`, `pattern`, `seed`). Variant 0 forces
    /// `scale = leg_length = girth = tail_length = 1.0` so its skeleton matches the reference table.
    pub fn variant(profile: KitProfile, index: u32, rng: &mut Rng) -> Self {
        let mut scale = 0.8 + 0.45 * rng.f32();
        let mut leg_length = 0.9 + 0.25 * rng.f32();
        let mut girth = 0.85 + 0.30 * rng.f32();
        let mut tail_length = 0.6 + 0.80 * rng.f32();
        let coat = rng.below(5) as u32;
        let pattern = rng.below(3) as u32;
        let seed = rng.next_u32();
        if index == 0 {
            scale = 1.0;
            leg_length = 1.0;
            girth = 1.0;
            tail_length = 1.0;
        }
        let (rings, segments, texture_px) = match profile {
            KitProfile::Full => ([160, 40], [72, 24], 512),
            KitProfile::Quick => ([24, 8], [12, 8], 64),
        };
        Self {
            name: format!("kit_creature_{index:02}"),
            scale,
            leg_length,
            girth,
            tail_length,
            coat,
            pattern,
            seed,
            rings,
            segments,
            texture_px,
        }
    }
}

/// Built skinned quadruped geometry, skeleton, weights, and `walk` animation clip (no images).
#[derive(Clone, Debug)]
pub struct Creature {
    pub params: CreatureParams,
    pub joint_parent: [Option<usize>; CREATURE_JOINTS],
    pub bind_pos: [[f32; 3]; CREATURE_JOINTS],
    pub prim: KitPrimitive,
    /// `0` = body, `1..=4` = `fl, fr, hl, hr` legs.
    pub tube_of_vertex: Vec<u8>,
    pub clip: KitAnimation,
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

pub(crate) struct RigPoints {
    pub bind_pos: [[f32; 3]; CREATURE_JOINTS],
    pub nose: [f32; 3],
    pub tail_tip: [f32; 3],
    pub toes: [[f32; 3]; 4],
}

type WeightCandidate = (u16, Vec<([f32; 3], [f32; 3])>);

/// Compute scaled skeleton bind positions, nose, tail tip, and the four toe endpoints (`fl, fr, hl, hr`).
pub(crate) fn creature_rig_points(p: &CreatureParams) -> RigPoints {
    let mut pos = BASE_BIND_POS;
    let mut nose = BASE_NOSE;
    let mut tail_tip = BASE_TAIL_TIP;

    // Apply tail_length relative to tail1 (joint 7).
    let t1 = pos[7];
    for j in [8usize, 9] {
        pos[j] = add3(t1, scale3(sub3(pos[j], t1), p.tail_length));
    }
    tail_tip = add3(t1, scale3(sub3(tail_tip, t1), p.tail_length));

    // Apply leg_length: raise body and upper leg hips so toes stay at BASE_TOE_Z before scaling.
    let dz_front = (p.leg_length - 1.0) * (BASE_BIND_POS[10][2] - BASE_TOE_Z);
    for pt in &mut pos[1..=9] {
        pt[2] += dz_front;
    }
    nose[2] += dz_front;
    tail_tip[2] += dz_front;

    let leg_specs = [(10usize, 11usize, 12usize), (13, 14, 15), (16, 17, 18), (19, 20, 21)];
    let mut toes = [[0.0f32; 3]; 4];
    for (li, &(ju, jl, jf)) in leg_specs.iter().enumerate() {
        let base_u_z = BASE_BIND_POS[ju][2];
        let base_l_z = BASE_BIND_POS[jl][2];
        let base_f_z = BASE_BIND_POS[jf][2];
        let new_u_z = BASE_TOE_Z + (base_u_z - BASE_TOE_Z) * p.leg_length;
        pos[ju][2] = new_u_z;
        pos[jl][2] = BASE_TOE_Z + (base_l_z - BASE_TOE_Z) * p.leg_length;
        pos[jf][2] = BASE_TOE_Z + (base_f_z - BASE_TOE_Z) * p.leg_length;
        toes[li] = [pos[jf][0] + 0.08, pos[jf][1], BASE_TOE_Z];
    }

    // Uniform scale around the origin (root stays at [0, 0, 0]).
    for pt in &mut pos[1..CREATURE_JOINTS] {
        *pt = scale3(*pt, p.scale);
    }
    nose = scale3(nose, p.scale);
    tail_tip = scale3(tail_tip, p.scale);
    for toe in &mut toes {
        *toe = scale3(*toe, p.scale);
    }
    RigPoints { bind_pos: pos, nose, tail_tip, toes }
}

/// Evaluate centripetal Catmull-Rom segment `(p0, p1, p2, p3)` at `u in [0, 1]` between `p1` and `p2`.
fn catmull_rom_centripetal(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], u: f32) -> [f32; 3] {
    let dt = |a: [f32; 3], b: [f32; 3]| -> f32 { len3(sub3(b, a)).max(1.0e-5).sqrt() };
    let t0 = 0.0_f32;
    let t1 = t0 + dt(p0, p1);
    let t2 = t1 + dt(p1, p2);
    let t3 = t2 + dt(p2, p3);
    let t = t1 + u * (t2 - t1);

    let mix = |a: [f32; 3], b: [f32; 3], ta: f32, tb: f32| -> [f32; 3] {
        let w = (t - ta) / (tb - ta).max(1.0e-6);
        add3(scale3(a, 1.0 - w), scale3(b, w))
    };
    let a1 = mix(p0, p1, t0, t1);
    let a2 = mix(p1, p2, t1, t2);
    let a3 = mix(p2, p3, t2, t3);
    let b1 = mix(a1, a2, t0, t2);
    let b2 = mix(a2, a3, t1, t3);
    mix(b1, b2, t1, t2)
}

/// Resample a centripetal Catmull-Rom spline through `controls` (with per-control `radii`) at
/// `ring_count` equally spaced arc-length samples. Returns `(points, radii, arc_s, total_len)`.
fn resample_spline(
    controls: &[[f32; 3]],
    ctrl_radii: &[f32],
    ring_count: usize,
) -> (Vec<[f32; 3]>, Vec<f32>, Vec<f32>, f32) {
    let m = controls.len();
    assert!(m >= 2 && m == ctrl_radii.len());
    const SUB: usize = 24;

    let mut dense_pts = Vec::with_capacity((m - 1) * SUB + 1);
    let mut dense_arc = Vec::with_capacity((m - 1) * SUB + 1);
    let mut ctrl_arc = vec![0.0f32; m];
    dense_pts.push(controls[0]);
    dense_arc.push(0.0);

    for seg in 0..(m - 1) {
        let p0 = if seg == 0 { sub3(scale3(controls[0], 2.0), controls[1]) } else { controls[seg - 1] };
        let p1 = controls[seg];
        let p2 = controls[seg + 1];
        let p3 = if seg + 2 >= m { sub3(scale3(controls[m - 1], 2.0), controls[m - 2]) } else { controls[seg + 2] };
        for s in 1..=SUB {
            let pt = if s == SUB { p2 } else { catmull_rom_centripetal(p0, p1, p2, p3, s as f32 / SUB as f32) };
            let prev = *dense_pts.last().unwrap();
            let acc = *dense_arc.last().unwrap() + len3(sub3(pt, prev));
            dense_pts.push(pt);
            dense_arc.push(acc);
        }
        ctrl_arc[seg + 1] = *dense_arc.last().unwrap();
    }

    let total_len = (*dense_arc.last().unwrap()).max(1.0e-5);
    let mut pts = Vec::with_capacity(ring_count);
    let mut rads = Vec::with_capacity(ring_count);
    let mut arcs = Vec::with_capacity(ring_count);

    let mut d_idx = 0usize;
    let mut c_idx = 0usize;
    for r in 0..ring_count {
        let s = if ring_count <= 1 { 0.0 } else { total_len * (r as f32 / (ring_count - 1) as f32) };
        while d_idx + 1 < dense_arc.len() - 1 && dense_arc[d_idx + 1] < s {
            d_idx += 1;
        }
        let d_span = (dense_arc[d_idx + 1] - dense_arc[d_idx]).max(1.0e-6);
        let du = ((s - dense_arc[d_idx]) / d_span).clamp(0.0, 1.0);
        let pt = add3(dense_pts[d_idx], scale3(sub3(dense_pts[d_idx + 1], dense_pts[d_idx]), du));

        while c_idx + 1 < m - 1 && ctrl_arc[c_idx + 1] < s {
            c_idx += 1;
        }
        let c_span = (ctrl_arc[c_idx + 1] - ctrl_arc[c_idx]).max(1.0e-6);
        let cu = ((s - ctrl_arc[c_idx]) / c_span).clamp(0.0, 1.0);
        let rad = ctrl_radii[c_idx] + (ctrl_radii[c_idx + 1] - ctrl_radii[c_idx]) * cu;

        pts.push(pt);
        rads.push(rad);
        arcs.push(s);
    }

    (pts, rads, arcs, total_len)
}

/// Rotation-minimising frames `(tangent, up_ax, left_ax)` along `pts` with first reference `+z`
/// (so `cross(up_ax, left_ax) == tangent`).
fn tube_rmf_frames(pts: &[[f32; 3]]) -> Vec<([f32; 3], [f32; 3], [f32; 3])> {
    let m = pts.len();
    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let t = if i == 0 {
            sub3(pts[1], pts[0])
        } else if i + 1 == m {
            sub3(pts[m - 1], pts[m - 2])
        } else {
            sub3(pts[i + 1], pts[i - 1])
        };
        tangents.push(normalize3(t));
    }

    let t0 = tangents[0];
    let ref_up = if t0[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let mut left = normalize3(cross3(t0, ref_up));
    let mut up = cross3(left, t0);
    let mut frames = Vec::with_capacity(m);
    frames.push((t0, up, left));

    for i in 0..(m - 1) {
        let v1 = sub3(pts[i + 1], pts[i]);
        let c1 = dot3(v1, v1);
        let (up_l, t_l) = if c1 > 1.0e-12 {
            let ul = sub3(up, scale3(v1, 2.0 * dot3(v1, up) / c1));
            let tl = sub3(tangents[i], scale3(v1, 2.0 * dot3(v1, tangents[i]) / c1));
            (ul, tl)
        } else {
            (up, tangents[i])
        };
        let v2 = sub3(tangents[i + 1], t_l);
        let c2 = dot3(v2, v2);
        let up_next = if c2 > 1.0e-12 { sub3(up_l, scale3(v2, 2.0 * dot3(v2, up_l) / c2)) } else { up_l };
        let t_next = tangents[i + 1];
        let proj = sub3(up_next, scale3(t_next, dot3(up_next, t_next)));
        up = if len3(proj) > 1.0e-6 { normalize3(proj) } else { tangent_basis(t_next).0 };
        left = cross3(t_next, up);
        frames.push((t_next, up, left));
    }
    frames
}

#[inline]
fn dist_point_segment(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = sub3(b, a);
    let ap = sub3(p, a);
    let denom = dot3(ab, ab);
    let t = if denom > 1.0e-12 { (dot3(ap, ab) / denom).clamp(0.0, 1.0) } else { 0.0 };
    let closest = add3(a, scale3(ab, t));
    len3(sub3(p, closest))
}

/// Compute up to 4 normalised `(joints, weights)` from candidate `(joint_idx, segments)` at point `c`.
fn compute_ring_weights(c: [f32; 3], candidates: &[WeightCandidate]) -> ([u16; 4], [f32; 4]) {
    let mut scored: Vec<(u16, f32)> = candidates
        .iter()
        .map(|(j, segs)| {
            let best = segs
                .iter()
                .map(|&(a, b)| {
                    let d = dist_point_segment(c, a, b).max(0.02);
                    let d2 = d * d;
                    1.0 / (d2 * d2)
                })
                .fold(0.0_f32, f32::max);
            (*j, best)
        })
        .collect();

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(4);

    let sum0: f32 = scored.iter().map(|s| s.1).sum();
    let mut kept: Vec<(u16, f32)> = if sum0 > 0.0 {
        scored.iter().map(|&(j, s)| (j, s / sum0)).filter(|&(_, w)| w >= 0.01).collect()
    } else {
        vec![(candidates[0].0, 1.0)]
    };
    if kept.is_empty() {
        kept.push((scored[0].0, 1.0));
    }
    let sum1: f32 = kept.iter().map(|s| s.1).sum();
    for entry in &mut kept {
        entry.1 /= sum1;
    }

    let mut joints = [0u16; 4];
    let mut weights = [0.0f32; 4];
    for (k, &(j, w)) in kept.iter().enumerate() {
        joints[k] = j;
        weights[k] = w;
    }
    // Set the largest weight (slot 0) to exact `1.0 - sum(others)` so the f32 sum is 1.
    let others: f32 = weights[1] + weights[2] + weights[3];
    weights[0] = (1.0 - others).max(0.0);
    (joints, weights)
}

#[allow(clippy::too_many_arguments)]
fn append_skinned_tube(
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
    indices: &mut Vec<u32>,
    joints: &mut Vec<[u16; 4]>,
    weights: &mut Vec<[f32; 4]>,
    tube_of_vertex: &mut Vec<u8>,
    tube_id: u8,
    pts: &[[f32; 3]],
    rads: &[f32],
    arcs: &[f32],
    total_len: f32,
    segs: u32,
    side_aspect: f32,
    u_range: (f32, f32),
    v_range: (f32, f32),
    candidates: &[WeightCandidate],
) {
    let m = pts.len();
    let stride = segs + 1;
    let frames = tube_rmf_frames(pts);
    let ring_start = positions.len() as u32;

    let mut ring_jw = Vec::with_capacity(m);
    for i in 0..m {
        let jw = compute_ring_weights(pts[i], candidates);
        ring_jw.push(jw);
        let (t, up, left) = frames[i];
        let rad = rads[i];
        let dr_ds = if i == 0 {
            (rads[1] - rads[0]) / (arcs[1] - arcs[0]).max(1.0e-5)
        } else if i + 1 == m {
            (rads[m - 1] - rads[m - 2]) / (arcs[m - 1] - arcs[m - 2]).max(1.0e-5)
        } else {
            (rads[i + 1] - rads[i - 1]) / (arcs[i + 1] - arcs[i - 1]).max(1.0e-5)
        };
        let v_uv = v_range.0 + (v_range.1 - v_range.0) * (arcs[i] / total_len);

        for k in 0..=segs {
            let frac = k as f32 / segs as f32;
            let phi = if k == segs { 0.0 } else { frac * TAU };
            let (sp, cp) = phi.sin_cos();
            let offset = add3(scale3(up, rad * cp), scale3(left, rad * side_aspect * sp));
            let pos = add3(pts[i], offset);
            let ellip_n = normalize3(add3(scale3(up, cp), scale3(left, sp / side_aspect)));
            let nor = normalize3(sub3(ellip_n, scale3(t, dr_ds)));
            let u_uv = u_range.0 + (u_range.1 - u_range.0) * frac;

            positions.push(pos);
            normals.push(nor);
            uvs.push([u_uv, v_uv]);
            joints.push(jw.0);
            weights.push(jw.1);
            tube_of_vertex.push(tube_id);
        }
    }

    for i in 0..(m as u32 - 1) {
        let r0 = ring_start + i * stride;
        let r1 = r0 + stride;
        for k in 0..segs {
            let a = r0 + k;
            let b = a + 1;
            let c = r1 + k;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    // Start cap (normal -t[0], outward).
    let start_c = positions.len() as u32;
    positions.push(pts[0]);
    normals.push(scale3(frames[0].0, -1.0));
    uvs.push([0.5 * (u_range.0 + u_range.1), v_range.0]);
    joints.push(ring_jw[0].0);
    weights.push(ring_jw[0].1);
    tube_of_vertex.push(tube_id);
    for k in 0..segs {
        indices.extend_from_slice(&[ring_start + k + 1, ring_start + k, start_c]);
    }

    // End cap (normal +t[m - 1], outward).
    let end_c = positions.len() as u32;
    positions.push(pts[m - 1]);
    normals.push(frames[m - 1].0);
    uvs.push([0.5 * (u_range.0 + u_range.1), v_range.1]);
    joints.push(ring_jw[m - 1].0);
    weights.push(ring_jw[m - 1].1);
    tube_of_vertex.push(tube_id);
    let last_ring = ring_start + (m as u32 - 1) * stride;
    for k in 0..segs {
        indices.extend_from_slice(&[last_ring + k, last_ring + k + 1, end_c]);
    }
}

#[inline]
fn rot_x(a: f32) -> [f32; 4] {
    let (s, c) = (0.5 * a).sin_cos();
    [s, 0.0, 0.0, c]
}

#[inline]
fn rot_y(a: f32) -> [f32; 4] {
    let (s, c) = (0.5 * a).sin_cos();
    [0.0, s, 0.0, c]
}

#[inline]
fn rot_z(a: f32) -> [f32; 4] {
    let (s, c) = (0.5 * a).sin_cos();
    [0.0, 0.0, s, c]
}

/// Build the looping 1.0 s `walk` clip (25 keys `k / 24`, key 24 == key 0, rotations only).
fn build_walk_clip() -> KitAnimation {
    let times: Vec<f32> = (0..=24u32).map(|k| k as f32 / 24.0).collect();
    let sample_phases: Vec<f32> = (0..=24u32).map(|k| if k == 24 { 0.0 } else { k as f32 / 24.0 }).collect();

    let mut channels = Vec::new();
    fn push_rot(
        channels: &mut Vec<KitChannel>,
        times: &[f32],
        phases: &[f32],
        node: usize,
        f: impl Fn(f32) -> [f32; 4],
    ) {
        let values: Vec<[f32; 4]> = phases.iter().map(|&p| f(p)).collect();
        channels.push(KitChannel { node, path: KitPath::Rotation, times: times.to_vec(), values });
    }

    // Legs: hl (0.00), fl (0.25), hr (0.50), fr (0.75) in forward walk sequence `q = 2pi * (p - offset)`.
    for (ju, jl, jf, offset) in [
        (16usize, 17usize, 18usize, 0.00_f32),
        (10, 11, 12, 0.25),
        (19, 20, 21, 0.50),
        (13, 14, 15, 0.75),
    ] {
        push_rot(&mut channels, &times, &sample_phases, ju, move |p| rot_y(0.38 * (TAU * (p - offset)).sin()));
        push_rot(&mut channels, &times, &sample_phases, jl, move |p| {
            rot_y(0.60 * (-(TAU * (p - offset)).cos()).max(0.0))
        });
        push_rot(&mut channels, &times, &sample_phases, jf, move |p| {
            rot_y(-0.30 * (-(TAU * (p - offset)).cos()).max(0.0))
        });
    }

    // Spine, chest, neck, head, tail.
    push_rot(&mut channels, &times, &sample_phases, 1, |p| rot_x(0.05 * (TAU * p).sin()));
    push_rot(&mut channels, &times, &sample_phases, 4, |p| rot_x(-0.05 * (TAU * p).sin()));
    push_rot(&mut channels, &times, &sample_phases, 2, |p| rot_z(0.04 * (TAU * p).cos()));
    push_rot(&mut channels, &times, &sample_phases, 3, |p| rot_z(-0.04 * (TAU * p).cos()));
    push_rot(&mut channels, &times, &sample_phases, 5, |p| rot_y(0.06 * (2.0 * TAU * p).sin()));
    push_rot(&mut channels, &times, &sample_phases, 6, |p| rot_y(-0.04 * (2.0 * TAU * p).sin()));
    for k in 1..=3usize {
        let kf = k as f32;
        push_rot(&mut channels, &times, &sample_phases, 6 + k, move |p| rot_z(0.25 * (TAU * p - 0.6 * kf).sin()));
    }

    KitAnimation { name: "walk".to_string(), channels }
}

/// Build the creature's geometry, skinning weights, and `walk` clip without generating images.
pub fn build_creature(p: &CreatureParams) -> Result<Creature, String> {
    let RigPoints { bind_pos, nose, tail_tip, toes } = creature_rig_points(p);

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    let mut tube_of_vertex = Vec::new();

    // Body tube: nose -> head -> neck -> chest -> spine2 -> spine1 -> pelvis -> tail1..3 -> tail_tip.
    let body_ctrl = [
        nose,
        bind_pos[6],
        bind_pos[5],
        bind_pos[4],
        bind_pos[3],
        bind_pos[2],
        bind_pos[1],
        bind_pos[7],
        bind_pos[8],
        bind_pos[9],
        tail_tip,
    ];
    let body_rads: Vec<f32> = BODY_RADII.iter().map(|&r| r * p.girth * p.scale).collect();
    let (b_pts, b_rads, b_arcs, b_len) = resample_spline(&body_ctrl, &body_rads, p.rings[0] as usize);

    let body_candidates: Vec<WeightCandidate> = vec![
        (1, vec![(bind_pos[1], bind_pos[2]), (bind_pos[1], bind_pos[7])]),
        (2, vec![(bind_pos[2], bind_pos[3])]),
        (3, vec![(bind_pos[3], bind_pos[4])]),
        (4, vec![(bind_pos[4], bind_pos[5])]),
        (5, vec![(bind_pos[5], bind_pos[6])]),
        (6, vec![(bind_pos[6], nose)]),
        (7, vec![(bind_pos[7], bind_pos[8])]),
        (8, vec![(bind_pos[8], bind_pos[9])]),
        (9, vec![(bind_pos[9], tail_tip)]),
    ];

    append_skinned_tube(
        &mut positions,
        &mut normals,
        &mut uvs,
        &mut indices,
        &mut joints,
        &mut weights,
        &mut tube_of_vertex,
        0,
        &b_pts,
        &b_rads,
        &b_arcs,
        b_len,
        p.segments[0],
        0.85,
        (0.0, 1.0),
        (0.0, 0.70),
        &body_candidates,
    );

    // Four leg tubes: fl, fr, hl, hr.
    let leg_rads: Vec<f32> = LEG_RADII.iter().map(|&r| r * p.scale).collect();
    let legs = [
        (4usize, 10usize, 11usize, 12usize),
        (4, 13, 14, 15),
        (1, 16, 17, 18),
        (1, 19, 20, 21),
    ];
    for (k, &(attach, ju, jl, jf)) in legs.iter().enumerate() {
        let start = add3(bind_pos[ju], [0.0, 0.0, 0.06 * p.scale]);
        let leg_ctrl = [start, bind_pos[ju], bind_pos[jl], bind_pos[jf], toes[k]];
        let (l_pts, l_rads, l_arcs, l_len) = resample_spline(&leg_ctrl, &leg_rads, p.rings[1] as usize);

        let leg_candidates: Vec<WeightCandidate> = vec![
            (attach as u16, vec![(bind_pos[attach], bind_pos[ju])]),
            (ju as u16, vec![(bind_pos[ju], bind_pos[jl])]),
            (jl as u16, vec![(bind_pos[jl], bind_pos[jf])]),
            (jf as u16, vec![(bind_pos[jf], toes[k])]),
        ];

        let u0 = k as f32 / 4.0;
        let u1 = (k + 1) as f32 / 4.0;
        append_skinned_tube(
            &mut positions,
            &mut normals,
            &mut uvs,
            &mut indices,
            &mut joints,
            &mut weights,
            &mut tube_of_vertex,
            (k + 1) as u8,
            &l_pts,
            &l_rads,
            &l_arcs,
            l_len,
            p.segments[1],
            1.0,
            (u0, u1),
            (0.72, 1.0),
            &leg_candidates,
        );
    }

    let tangents = generate_tangents(&positions, &normals, &uvs, &indices);
    let mut prim = KitPrimitive::new(0);
    prim.positions = positions;
    prim.normals = normals;
    prim.tangents = Some(tangents);
    prim.joints = Some(joints);
    prim.weights = Some(weights);
    prim.uvs = uvs;
    prim.indices = indices;

    Ok(Creature {
        params: p.clone(),
        joint_parent: JOINT_PARENTS,
        bind_pos,
        prim,
        tube_of_vertex,
        clip: build_walk_clip(),
    })
}

fn coat_textures(p: &CreatureParams) -> (Vec<u8>, Vec<u8>) {
    let sz = p.texture_px.max(16);
    let n = (sz as usize) * (sz as usize);
    let sf = sz as f32;
    let base_col = COAT_PALETTE[(p.coat as usize) % COAT_PALETTE.len()];
    let belly_col = [0.75_f32, 0.70, 0.62];

    let mut albedo = vec![255u8; n * 4];
    let mut height_m = vec![0.0f32; n];

    for y in 0..sz {
        let v = (y as f32 + 0.5) / sf;
        let row = (y as usize) * (sz as usize);
        for x in 0..sz {
            let u = (x as f32 + 0.5) / sf;
            let idx = row + x as usize;

            let mut col = base_col;
            if v < 0.71 {
                let jitter = 1.0 + 0.08 * (2.0 * value_noise2_periodic(u, v, 64, p.seed) - 1.0);
                for ch in &mut col {
                    *ch *= jitter;
                }
                if (u - 0.5).abs() < 0.12 {
                    for c in 0..3 {
                        col[c] = col[c] * 0.6 + belly_col[c] * 0.4;
                    }
                }
                match p.pattern {
                    1 => {
                        // Dorsal stripe.
                        if !(0.06..=0.94).contains(&u) {
                            for ch in &mut col {
                                *ch *= 0.5;
                            }
                        }
                    }
                    2 => {
                        // Hashed 16x16 spots.
                        let gx = (u * 16.0).floor() as i32;
                        let gy = (v * 16.0).floor() as i32;
                        let mut spotted = false;
                        'spot: for dy in -1..=1i32 {
                            for dx in -1..=1i32 {
                                let cx = (gx + dx).rem_euclid(16) as u32;
                                let cy = (gy + dy).rem_euclid(16) as u32;
                                let h = hash3(cx, cy, p.seed ^ 0x5907);
                                if (h & 0xFF) < 72 {
                                    let sx = (cx as f32 + 0.25 + 0.5 * (((h >> 8) & 0xFF) as f32 / 255.0)) / 16.0;
                                    let sy = (cy as f32 + 0.25 + 0.5 * (((h >> 16) & 0xFF) as f32 / 255.0)) / 16.0;
                                    let mut ddx = u - sx;
                                    if ddx > 0.5 {
                                        ddx -= 1.0;
                                    } else if ddx < -0.5 {
                                        ddx += 1.0;
                                    }
                                    let ddy = v - sy;
                                    let rad = 0.015 + 0.015 * (((h >> 24) & 0xFF) as f32 / 255.0);
                                    if ddx * ddx + ddy * ddy < rad * rad {
                                        spotted = true;
                                        break 'spot;
                                    }
                                }
                            }
                        }
                        if spotted {
                            for ch in &mut col {
                                *ch *= 0.55;
                            }
                        }
                    }
                    _ => {}
                }
            } else if v > 0.95 {
                for ch in &mut col {
                    *ch *= 0.6;
                }
            }

            let o = idx * 4;
            albedo[o] = (linear_to_srgb(col[0].clamp(0.0, 1.0)) * 255.0).round() as u8;
            albedo[o + 1] = (linear_to_srgb(col[1].clamp(0.0, 1.0)) * 255.0).round() as u8;
            albedo[o + 2] = (linear_to_srgb(col[2].clamp(0.0, 1.0)) * 255.0).round() as u8;
            albedo[o + 3] = 255;

            let mut fur = 0.0f32;
            let mut amp = 1.0f32;
            for k in 0..3u32 {
                fur +=
                    amp * (2.0 * value_noise2_periodic_xy(u, v, 128u32 << k, 16u32 << k, p.seed.wrapping_add(k)) - 1.0);
                amp *= 0.5;
            }
            height_m[idx] = (0.5 + 0.5 * fur).clamp(0.0, 1.0) * 0.002;
        }
    }

    let normal = height_to_normal_map(&height_m, sz, sz, 1.5 / sf, true);
    (albedo, normal)
}

#[inline]
fn translation_mat4_cols(t: [f32; 3]) -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

#[inline]
fn translation_mat4_flat(t: [f32; 3]) -> Mat4 {
    translation_mat4_cols(t)
}

/// Package a built [`Creature`] into a skinned, animated [`KitScene`] with coat and fur maps.
pub fn creature_scene(c: &Creature) -> Result<KitScene, String> {
    let (albedo, normal) = coat_textures(&c.params);
    let mut scene = KitScene::new(&c.params.name);

    // Joint nodes 0..22.
    let mut nodes: Vec<KitNode> = (0..CREATURE_JOINTS)
        .map(|j| {
            let mut n = KitNode::new(CREATURE_JOINT_NAMES[j]);
            let offset = match c.joint_parent[j] {
                Some(par) => sub3(c.bind_pos[j], c.bind_pos[par]),
                None => c.bind_pos[j],
            };
            n.translation = offset;
            n
        })
        .collect();
    for (j, par) in c.joint_parent.iter().enumerate() {
        if let Some(p_idx) = *par {
            nodes[p_idx].children.push(j);
        }
    }

    // Node 22: skinned mesh node (identity TRS, scene root).
    let mut mesh_node = KitNode::new(&c.params.name);
    mesh_node.mesh = Some(0);
    mesh_node.skin = Some(0);
    nodes.push(mesh_node);

    let inverse_bind: Vec<[[f32; 4]; 4]> =
        c.bind_pos.iter().map(|&bp| translation_mat4_cols([-bp[0], -bp[1], -bp[2]])).collect();

    let mut mat = KitMaterial::new("coat");
    mat.base_color_texture = Some(0);
    mat.normal_texture = Some(1);
    mat.roughness_factor = 0.75;
    mat.metallic_factor = 0.0;

    scene.nodes = nodes;
    scene.roots = vec![0, CREATURE_JOINTS];
    scene.meshes.push(KitMesh { name: c.params.name.clone(), primitives: vec![c.prim.clone()] });
    scene.materials.push(mat);
    scene.images = vec![
        KitImage {
            name: format!("{}_albedo", c.params.name),
            width: c.params.texture_px,
            height: c.params.texture_px,
            rgba: albedo,
        },
        KitImage {
            name: format!("{}_normal", c.params.name),
            width: c.params.texture_px,
            height: c.params.texture_px,
            rgba: normal,
        },
    ];
    scene.skins.push(KitSkin {
        name: format!("{}_skin", c.params.name),
        joints: (0..CREATURE_JOINTS).collect(),
        inverse_bind,
        skeleton: Some(0),
    });
    scene.animations.push(c.clip.clone());
    Ok(scene)
}

fn sample_channel_rot(ch: &KitChannel, t: f32) -> [f32; 4] {
    let n = ch.times.len();
    if n == 0 {
        return QUAT_IDENTITY;
    }
    if n == 1 || t <= ch.times[0] {
        return ch.values[0];
    }
    if t >= ch.times[n - 1] {
        return ch.values[n - 1];
    }
    let idx = ch.times.partition_point(|&tk| tk <= t).saturating_sub(1).min(n - 2);
    let t0 = ch.times[idx];
    let t1 = ch.times[idx + 1];
    let alpha = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
    quat_slerp(ch.values[idx], ch.values[idx + 1], alpha)
}

/// World-space 4×4 column-major matrices for all 22 joints at clip time `t` (`None` = bind pose).
pub fn joint_world_matrices(c: &Creature, t: Option<f32>) -> [Mat4; CREATURE_JOINTS] {
    let mut rots = [QUAT_IDENTITY; CREATURE_JOINTS];
    if let Some(raw_t) = t {
        let dur = c.clip.channels.iter().filter_map(|ch| ch.times.last().copied()).fold(0.0_f32, f32::max);
        let wt = if dur > 0.0 { raw_t.rem_euclid(dur) } else { 0.0 };
        for ch in &c.clip.channels {
            if ch.path == KitPath::Rotation && ch.node < CREATURE_JOINTS {
                rots[ch.node] = sample_channel_rot(ch, wt);
            }
        }
    }

    let mut world = [MAT4_IDENTITY; CREATURE_JOINTS];
    for j in 0..CREATURE_JOINTS {
        let offset = match c.joint_parent[j] {
            Some(par) => sub3(c.bind_pos[j], c.bind_pos[par]),
            None => c.bind_pos[j],
        };
        let local = mat4_from_trs(offset, rots[j], [1.0, 1.0, 1.0]);
        world[j] = match c.joint_parent[j] {
            Some(par) => mat4_mul(&world[par], &local),
            None => local,
        };
    }
    world
}

/// Kit-frame vertex positions of `c` at clip time `t` (`None` = bind pose) by CPU linear-blend
/// skinning (reference twin for verifying glTF skin import).
pub fn pose_creature(c: &Creature, t: Option<f32>) -> Vec<[f32; 3]> {
    let world = joint_world_matrices(c, t);
    let mut skin_mats = [MAT4_IDENTITY; CREATURE_JOINTS];
    for j in 0..CREATURE_JOINTS {
        let ibm = translation_mat4_flat([-c.bind_pos[j][0], -c.bind_pos[j][1], -c.bind_pos[j][2]]);
        skin_mats[j] = mat4_mul(&world[j], &ibm);
    }

    let joints = c.prim.joints.as_deref().unwrap_or(&[]);
    let weights = c.prim.weights.as_deref().unwrap_or(&[]);
    let mut out = Vec::with_capacity(c.prim.positions.len());

    for (i, &pos) in c.prim.positions.iter().enumerate() {
        let js = joints[i];
        let ws = weights[i];
        let mut p = [0.0f32; 3];
        for k in 0..4 {
            let w = ws[k];
            if w != 0.0 {
                let tp = mat4_transform_point(&skin_mats[js[k] as usize], pos);
                p[0] += w * tp[0];
                p[1] += w * tp[1];
                p[2] += w * tp[2];
            }
        }
        out.push(p);
    }
    out
}

/// Generate the `creature` kit group (10 Full / 2 Quick skinned quadruped variants).
pub(crate) fn generate_creatures(opts: &KitOptions, sink: &mut dyn KitSink) -> Result<Vec<KitMeshEntry>, String> {
    let count = creature_variant_count(opts.profile);
    let mut rng = group_rng(opts.seed, KitGroup::Creature);
    let mut entries = Vec::with_capacity(count as usize);

    for idx in 0..count {
        let params = CreatureParams::variant(opts.profile, idx, &mut rng);
        let creature = build_creature(&params)?;
        let scene = creature_scene(&creature)?;
        let file = format!("meshes/{}.glb", params.name);
        let bytes = write_glb(&scene)?;
        sink.put(&file, &bytes)?;

        let (lo, hi) = bounds(&scene.meshes[0].primitives);
        let RigPoints { nose, tail_tip, .. } = creature_rig_points(&params);
        let shoulder_height_m = creature.bind_pos[4][2];
        let body_length_m = nose[0] - tail_tip[0];

        let mut facts = BTreeMap::new();
        facts.insert("body_length_m".to_string(), round_1e6(body_length_m));
        facts.insert("cycle_s".to_string(), 1.0);
        facts.insert("joints".to_string(), CREATURE_JOINTS as f64);
        facts.insert("scale".to_string(), round_1e6(params.scale));
        facts.insert("shoulder_height_m".to_string(), round_1e6(shoulder_height_m));
        facts.insert("speed_m_s".to_string(), round_1e6(1.1 * params.scale));

        entries.push(KitMeshEntry {
            name: params.name.clone(),
            group: KitGroup::Creature.name().to_string(),
            file,
            triangles: scene.triangle_count(),
            vertices: scene.vertex_count(),
            primitives: 1,
            materials: 1,
            bounds_min_m: [round_1e6(lo[0]), round_1e6(lo[1]), round_1e6(lo[2])],
            bounds_max_m: [round_1e6(hi[0]), round_1e6(hi[1]), round_1e6(hi[2])],
            origin: "ground under the body".to_string(),
            import: KitImportHints { real_scale: true, keep_origin: true, texture_size: params.texture_px },
            maps: vec!["base_color".to_string(), "normal".to_string()],
            tangents: true,
            tags: vec!["skinned".to_string(), "creature".to_string()],
            facts,
            clips: vec!["walk".to_string()],
            notes: "22-joint skinned quadruped with looping in-place walk clip (1.0 s); pose_creature is the CPU posing twin"
                .to_string(),
        });
    }

    Ok(entries)
}
