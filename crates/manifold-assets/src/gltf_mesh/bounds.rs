//! Sizing bounds of a mesh: the box its vertices sweep over the animation (or the rest pose),
//! measured from posed vertex positions only, plus the skinning helpers the triangle evaluation
//! shares with it.

use super::{CoordSpace, MAX_SKIN_INFLUENCES, MeshAsset, MeshSkin, clip_sample_times};
use crate::bvh::AABB_PAD;
use crate::math::{MAT4_IDENTITY, Mat4, mat4_mul, mat4_transform_point, sub3};
use std::cell::Cell;

/// Which poses a mesh is measured over when it is sized and grounded
/// ([`MeshAsset::sizing_bounds`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshBounds {
    /// Every playable clip, at each keyframe time plus 24 uniform times (at most 256 samples per
    /// clip); the rest pose when the mesh has no playable clip. The default.
    #[default]
    Animation,
    /// The rest pose only (the nodes as built, no clip applied): one pose, whatever the number of
    /// clips. Motion that leaves the rest pose's box is then not accounted for in the scale, the
    /// grounding or [`MeshAsset::target_height`].
    RestPose,
}

thread_local! {
    static BOUNDS_POSES: Cell<u64> = const { Cell::new(0) };
}

/// How many poses this thread has evaluated to measure sizing bounds since it started (a work
/// counter for tests: one per clip sample, or one for a rest pose).
#[doc(hidden)]
pub fn bounds_pose_evaluations() -> u64 {
    BOUNDS_POSES.with(Cell::get)
}

/// Joint matrices (`joint world * inverse bind`) of every skin of `skin` for the node world
/// matrices `world_mats`; empty without a skin.
pub(super) fn skin_joint_matrices(skin: Option<&MeshSkin>, world_mats: &[Mat4]) -> Vec<Vec<Mat4>> {
    match skin {
        Some(mesh_skin) => mesh_skin
            .skins
            .iter()
            .map(|s| {
                s.joints
                    .iter()
                    .zip(&s.inverse_bind)
                    .map(|(&jn, ibm)| {
                        let gw = world_mats.get(jn).copied().unwrap_or(MAT4_IDENTITY);
                        mat4_mul(&gw, ibm)
                    })
                    .collect()
            })
            .collect(),
        None => Vec::new(),
    }
}

/// Linear blend of the joint matrices `jm` for one vertex's joints `js` and weights `ws`
/// (non-finite and non-positive weights are skipped; a vertex without weight keeps its place).
#[inline]
pub(super) fn blend_skin_matrix(jm: &[Mat4], js: [u16; MAX_SKIN_INFLUENCES], ws: [f32; MAX_SKIN_INFLUENCES]) -> Mat4 {
    let mut m: Mat4 = [[0.0; 4]; 4];
    let mut w_sum = 0.0f32;
    for k in 0..MAX_SKIN_INFLUENCES {
        let w = ws[k];
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        w_sum += w;
        let g = &jm[js[k] as usize];
        for c in 0..4 {
            for r in 0..4 {
                m[c][r] += w * g[c][r];
            }
        }
    }
    if w_sum <= 1.0e-6 {
        m = MAT4_IDENTITY;
    }
    m
}

type Bounds = Option<([f32; 3], [f32; 3])>;

impl MeshAsset {
    /// Union of the raw (un-normalised) triangle bounds over the poses [`MeshAsset::sizing_bounds`]
    /// names: the whole animation, or the rest pose.
    pub(super) fn raw_bounds_over_animation(&self) -> Bounds {
        let mut acc: Bounds = None;
        let mut scratch: Vec<[f32; 3]> = Vec::new();
        if self.sizing_bounds == MeshBounds::Animation && self.is_animated() {
            for (ci, clip) in self.animations.iter().enumerate() {
                if !clip.is_playable() {
                    continue;
                }
                for t in clip_sample_times(clip) {
                    self.fold_pose_bounds(Some(ci), t, &mut acc, &mut scratch);
                }
            }
        } else {
            self.fold_pose_bounds(None, 0.0, &mut acc, &mut scratch);
        }
        acc
    }

    /// The first `(part, vertex)` whose rest-pose position is not finite although the mesh's own
    /// numbers are (finite values that overflow under the node or joint transforms), if any. Only
    /// vertices a triangle uses count. Not a sizing measurement: the pose counter is untouched.
    pub(super) fn rest_pose_overflow(&self) -> Option<(usize, usize)> {
        let world_mats = self.node_world_matrices(None, 0.0);
        let joint_mats = skin_joint_matrices(self.skin.as_ref(), &world_mats);
        let finite = |p: [f32; 3]| p.iter().all(|x| x.is_finite());
        for (part_idx, part) in self.parts.iter().enumerate() {
            let part_skin = self.skin.as_ref().and_then(|s| s.parts.get(part_idx)).and_then(Option::as_ref);
            let skinned = part_skin.and_then(|ps| joint_mats.get(ps.skin).map(|jm| (ps, jm)));
            let node = world_mats.get(part.node_idx).copied().unwrap_or(MAT4_IDENTITY);
            let bad = |vi: usize| -> bool {
                let Some(v) = part.vertices.get(vi) else {
                    return false;
                };
                match skinned {
                    Some((ps, jm)) => match (ps.joints.get(vi), ps.weights.get(vi)) {
                        (Some(&js), Some(&ws)) => !finite(mat4_transform_point(&blend_skin_matrix(jm, js, ws), v.pos)),
                        _ => false,
                    },
                    None => !finite(mat4_transform_point(&node, v.pos)),
                }
            };
            let mut seen = vec![false; part.vertices.len()];
            for st in &part.tris {
                for vi in st.indices.map(|i| i as usize) {
                    if let Some(s) = seen.get_mut(vi)
                        && !std::mem::replace(s, true)
                        && bad(vi)
                    {
                        return Some((part_idx, vi));
                    }
                }
            }
        }
        None
    }

    /// Fold the padded box of every triangle of one pose into `acc`. Only positions are posed (no
    /// normals, tangents or packed triangles); the result is bit for bit the union of
    /// `GpuMeshTri::aabb` over `evaluate_raw_tris(clip, time_secs)`, which is what sizing used
    /// before. Triangles with an index out of range or a non-finite corner are skipped.
    fn fold_pose_bounds(&self, clip: Option<usize>, time_secs: f32, acc: &mut Bounds, scratch: &mut Vec<[f32; 3]>) {
        BOUNDS_POSES.with(|c| c.set(c.get() + 1));
        let world_mats = self.node_world_matrices(clip, time_secs);
        let joint_mats = skin_joint_matrices(self.skin.as_ref(), &world_mats);
        let map_p = |p: [f32; 3]| -> [f32; 3] {
            match self.coord_space {
                CoordSpace::GltfYUp => [p[2], p[0], p[1]],
                CoordSpace::ManifoldZUp => p,
            }
        };
        for (part_idx, part) in self.parts.iter().enumerate() {
            scratch.clear();
            let part_skin = self.skin.as_ref().and_then(|s| s.parts.get(part_idx)).and_then(Option::as_ref);
            if let Some(ps) = part_skin
                && let Some(jm) = joint_mats.get(ps.skin)
            {
                scratch.extend(part.vertices.iter().enumerate().map(|(vi, v)| {
                    let m = blend_skin_matrix(jm, ps.joints[vi], ps.weights[vi]);
                    map_p(mat4_transform_point(&m, v.pos))
                }));
            } else {
                let m = world_mats.get(part.node_idx).copied().unwrap_or(MAT4_IDENTITY);
                scratch.extend(part.vertices.iter().map(|v| map_p(mat4_transform_point(&m, v.pos))));
            }
            for st in &part.tris {
                let [i0, i1, i2] = st.indices.map(|i| i as usize);
                let (Some(&p0), Some(&p1), Some(&p2)) = (scratch.get(i0), scratch.get(i1), scratch.get(i2)) else {
                    continue;
                };
                // The same arithmetic as `GpuMeshTri::aabb` on `(v0, e1, e2)`.
                let (e1, e2) = (sub3(p1, p0), sub3(p2, p0));
                let v1 = [p0[0] + e1[0], p0[1] + e1[1], p0[2] + e1[2]];
                let v2 = [p0[0] + e2[0], p0[1] + e2[1], p0[2] + e2[2]];
                let tlo = [
                    p0[0].min(v1[0]).min(v2[0]) - AABB_PAD,
                    p0[1].min(v1[1]).min(v2[1]) - AABB_PAD,
                    p0[2].min(v1[2]).min(v2[2]) - AABB_PAD,
                ];
                let thi = [
                    p0[0].max(v1[0]).max(v2[0]) + AABB_PAD,
                    p0[1].max(v1[1]).max(v2[1]) + AABB_PAD,
                    p0[2].max(v1[2]).max(v2[2]) + AABB_PAD,
                ];
                if !(tlo.iter().chain(thi.iter()).all(|v| v.is_finite())) {
                    continue;
                }
                *acc = Some(match *acc {
                    None => (tlo, thi),
                    Some((lo, hi)) => (
                        [lo[0].min(tlo[0]), lo[1].min(tlo[1]), lo[2].min(tlo[2])],
                        [hi[0].max(thi[0]), hi[1].max(thi[1]), hi[2].max(thi[2])],
                    ),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        AnimChannel, AnimationClip, ChannelValues, Interpolation, MeshImportOptions, MeshNode, PartBuilder, PartSkin,
        Skin,
    };
    use super::*;
    use crate::bvh::GpuMeshTri;
    use crate::math::{QUAT_IDENTITY, quat_from_axis_angle};

    /// Sizing bounds as they were measured before: full triangles for every sample.
    fn reference_bounds(mesh: &MeshAsset) -> Bounds {
        let mut acc: Bounds = None;
        let mut add = |tris: &[GpuMeshTri]| {
            for t in tris {
                let (tlo, thi) = t.aabb();
                if !(tlo.iter().chain(thi.iter()).all(|v| v.is_finite())) {
                    continue;
                }
                acc = Some(match acc {
                    None => (tlo, thi),
                    Some((lo, hi)) => (
                        [lo[0].min(tlo[0]), lo[1].min(tlo[1]), lo[2].min(tlo[2])],
                        [hi[0].max(thi[0]), hi[1].max(thi[1]), hi[2].max(thi[2])],
                    ),
                });
            }
        };
        if mesh.is_animated() {
            for (ci, clip) in mesh.animations.iter().enumerate() {
                if !clip.is_playable() {
                    continue;
                }
                for t in clip_sample_times(clip) {
                    add(&mesh.evaluate_raw_tris(Some(ci), t));
                }
            }
        } else {
            add(&mesh.evaluate_raw_tris(None, 0.0));
        }
        acc
    }

    fn bits(b: Bounds) -> Option<([u32; 3], [u32; 3])> {
        b.map(|(lo, hi)| (lo.map(f32::to_bits), hi.map(f32::to_bits)))
    }

    fn clips() -> Vec<AnimationClip> {
        let swing = |name: &str, node: usize, angle: f32, secs: f32| {
            AnimationClip::named(
                name,
                secs,
                vec![
                    AnimChannel::linear(
                        node,
                        vec![0.0, secs * 0.37, secs],
                        ChannelValues::Rotation(vec![
                            QUAT_IDENTITY,
                            quat_from_axis_angle([0.3, 1.0, 0.2], angle),
                            QUAT_IDENTITY,
                        ]),
                    ),
                    AnimChannel {
                        node_idx: 0,
                        times: vec![0.0, secs * 0.5, secs],
                        values: ChannelValues::Translation(vec![[0.0; 3], [0.21, -0.4, 1.3], [0.0; 3]]),
                        interpolation: Interpolation::Step,
                    },
                ],
            )
        };
        vec![swing("a", 1, 1.1, 0.8), swing("b", 2, -2.3, 1.7), swing("c", 1, 0.4, 0.33)]
    }

    fn nodes() -> Vec<MeshNode> {
        vec![
            MeshNode::from_trs("root", None, [0.1, 0.2, 0.3], QUAT_IDENTITY, [1.0, 1.1, 0.9]),
            MeshNode::from_trs("mid", Some(0), [0.0, 0.0, 0.7], quat_from_axis_angle([0.0, 1.0, 0.0], 0.3), [1.0; 3]),
            MeshNode::from_trs("tip", Some(1), [0.0, 0.1, 0.6], QUAT_IDENTITY, [0.8; 3]),
        ]
    }

    fn rigid(space: CoordSpace, options: MeshImportOptions) -> MeshAsset {
        let mut parts = Vec::new();
        for n in 0..3 {
            let mut b = PartBuilder::new(n);
            b.add_box([-0.21, -0.13, 0.0], [0.17, 0.19, 0.55], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
            b.add_uv_sphere([0.05, 0.02, 0.6], 0.23, 7, 5, [0.2, 0.3, 0.8, 1.0], 0.4, 0.0);
            parts.push(b.finish());
        }
        MeshAsset::finish_full_with_options("rigid", "t", "t", space, nodes(), parts, clips(), Vec::new(), options)
    }

    fn skinned(space: CoordSpace, options: MeshImportOptions) -> MeshAsset {
        let mut b = PartBuilder::new(0);
        b.add_frustum_z([0.0, 0.0], 0.0, 1.4, 0.2, 0.2, 9, [0.5, 0.5, 0.5, 1.0], 0.5, 0.0);
        let part = b.finish();
        let n = part.vertices.len();
        let weights: Vec<[f32; 4]> = part
            .vertices
            .iter()
            .map(|v| {
                let w = (v.pos[2] / 1.4).clamp(0.0, 1.0);
                [1.0 - w, w * 0.75, w * 0.25, 0.0]
            })
            .collect();
        let mut rigid_b = PartBuilder::new(2);
        rigid_b.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.3], [1.0; 4], 0.5, 0.0);
        let mesh = MeshAsset::finish_full_with_options(
            "skinned",
            "t",
            "t",
            space,
            nodes(),
            vec![part, rigid_b.finish()],
            clips(),
            Vec::new(),
            options,
        );
        let ibm = |t: [f32; 3]| {
            let mut m = MAT4_IDENTITY;
            m[3] = [-t[0], -t[1], -t[2], 1.0];
            m
        };
        let skin = MeshSkin {
            skins: vec![Skin {
                name: "s".into(),
                joints: vec![0, 1, 2],
                inverse_bind: vec![ibm([0.1, 0.2, 0.3]), ibm([0.1, 0.2, 1.0]), ibm([0.1, 0.3, 1.6])],
            }],
            parts: vec![Some(PartSkin { skin: 0, joints: vec![[0, 1, 2, 0]; n], weights }), None],
            notes: Vec::new(),
        };
        mesh.with_skin(skin).unwrap()
    }

    #[test]
    fn positions_only_bounds_equal_the_full_triangle_bounds_bit_for_bit() {
        let all_options = [
            MeshImportOptions::target_height(1.3),
            MeshImportOptions::real_scale(),
            MeshImportOptions::scale(0.7).keep_origin(),
        ];
        let mut checked = 0;
        for space in [CoordSpace::ManifoldZUp, CoordSpace::GltfYUp] {
            for options in all_options {
                for mesh in [rigid(space, options), skinned(space, options)] {
                    let new = mesh.raw_bounds_over_animation();
                    assert!(new.is_some());
                    assert_eq!(bits(new), bits(reference_bounds(&mesh)), "{} {space:?} {options:?}", mesh.id);
                    // The stored normalisation is the one the reference bounds give.
                    let mut again = mesh.clone();
                    again.compute_normalization();
                    assert_eq!(again.norm_offset.map(f32::to_bits), mesh.norm_offset.map(f32::to_bits));
                    assert_eq!(again.norm_scale.to_bits(), mesh.norm_scale.to_bits());
                    assert_eq!(again.target_height.to_bits(), mesh.target_height.to_bits());
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 12);
    }

    #[test]
    fn static_meshes_and_bad_triangles_measure_as_before() {
        let mut b = PartBuilder::new(0);
        b.add_box([-1.0, -2.0, 0.5], [3.0, 0.25, 4.0], [1.0; 4], 0.5, 0.0);
        let mut part = b.finish();
        // An index out of range and a non-finite corner: both skipped by sizing, as before.
        part.tris[0].indices[1] = 9_999;
        part.vertices[5].pos[0] = f32::NAN;
        let mesh = MeshAsset::finish("static", CoordSpace::GltfYUp, Vec::new(), vec![part], None, 2.0);
        assert_eq!(bits(mesh.raw_bounds_over_animation()), bits(reference_bounds(&mesh)));
    }

    /// Wall time of the old and the new measurement on a zombie-sized skinned mesh; run with
    /// `cargo test -p manifold-assets --release --lib bounds::tests::timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing printout, not an assertion"]
    fn timing_of_old_and_new_bounds() {
        let mut b = PartBuilder::new(0);
        for i in 0..40 {
            b.add_uv_sphere([0.0, 0.0, 0.035 * i as f32], 0.2, 20, 12, [0.5; 4], 0.5, 0.0);
        }
        let part = b.finish();
        let n = part.vertices.len();
        let tris = part.tris.len();
        let weights: Vec<[f32; 4]> = part
            .vertices
            .iter()
            .map(|v| {
                let w = (v.pos[2] / 1.4).clamp(0.0, 1.0);
                [1.0 - w, w * 0.75, w * 0.25, 0.0]
            })
            .collect();
        let mut many = clips();
        many.extend(clips());
        let skin = MeshSkin {
            skins: vec![Skin { name: "s".into(), joints: vec![0, 1, 2], inverse_bind: vec![MAT4_IDENTITY; 3] }],
            parts: vec![Some(PartSkin { skin: 0, joints: vec![[0, 1, 2, 0]; n], weights })],
            notes: Vec::new(),
        };
        let mut mesh =
            MeshAsset::assemble("t", "t", "t", CoordSpace::ManifoldZUp, nodes(), vec![part], many, Vec::new(), {
                MeshImportOptions::scale(1.0).keep_origin()
            });
        mesh.skin = Some(skin);
        let t0 = std::time::Instant::now();
        let old = reference_bounds(&mesh);
        let old_secs = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let new = mesh.raw_bounds_over_animation();
        let new_secs = t1.elapsed().as_secs_f64();
        assert_eq!(bits(old), bits(new));
        mesh.sizing_bounds = MeshBounds::RestPose;
        let t2 = std::time::Instant::now();
        let _ = mesh.raw_bounds_over_animation();
        let rest_secs = t2.elapsed().as_secs_f64();
        println!(
            "{tris} triangles, {} clips: full triangles {:.1} ms, positions only {:.1} ms, rest pose only {:.3} ms",
            mesh.animations.len(),
            old_secs * 1e3,
            new_secs * 1e3,
            rest_secs * 1e3
        );
    }
}
