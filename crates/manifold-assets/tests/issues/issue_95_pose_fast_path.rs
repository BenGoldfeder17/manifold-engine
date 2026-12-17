//! Issue 95: posing does its normal / tangent encoding once per vertex instead of once per
//! triangle corner. The posed triangles must stay bit-for-bit what the per-corner evaluation gave,
//! which `reference_posed_triangles` (the evaluation as it was before the change, written against
//! the public mesh data) checks for skinned and rigid meshes, with and without stored tangents.

use std::time::Instant;

use manifold_assets::gltf_mesh::{MeshPart, MeshVertex, PartSurface, StaticTri};
use manifold_assets::math::{
    MAT4_IDENTITY, Mat4, cross3, dot3, mat4_mul, mat4_transform_dir, mat4_transform_point, normalize3,
    oct_decode_snorm16, oct_encode_snorm16, pack_rgba_f32, pack_rough_emit, pack_tri_material, quat_from_axis_angle,
    sub3,
};
use manifold_assets::tangents::{TANGENT_PRESENT_BIT, pack_tri_tangent_angles, pack_tri_tangents};
use manifold_assets::tri_material_bits::pack_material_bits;
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, GpuMeshTri, MAX_SKIN_INFLUENCES, MeshAsset,
    MeshImportOptions, MeshNode, MeshSkin, NO_MESH_TEX, PartSkin, REFIT_MAX_AREA_GROWTH, Skin, refit_bvh_from,
};

fn normal_matrix(m: &Mat4) -> [[f32; 3]; 3] {
    let a = |r: usize, c: usize| m[c][r];
    let mut out = [[0.0f32; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
            let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
            *v = a(r1, c1) * a(r2, c2) - a(r1, c2) * a(r2, c1);
        }
    }
    out
}

fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Posed positions, raw normals and tangents of one part's vertices.
type PosedVertices = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 4]>);

/// `MeshAsset::posed_triangles` as it was before issue 95: every triangle corner normalises and
/// encodes its normal and, with stored tangents, decodes it again and runs `atan2`.
fn reference_posed_triangles(mesh: &MeshAsset, clip: usize, time_secs: f32) -> Vec<GpuMeshTri> {
    // A clip the mesh does not have, or cannot play, gives the rest pose.
    let world_mats = mesh.node_world_matrices(Some(clip), time_secs);
    let map_p = |p: [f32; 3]| -> [f32; 3] {
        match mesh.coord_space {
            CoordSpace::GltfYUp => [p[2], p[0], p[1]],
            CoordSpace::ManifoldZUp => p,
        }
    };
    let joint_mats: Vec<Vec<Mat4>> = match &mesh.skin {
        Some(mesh_skin) => mesh_skin
            .skins
            .iter()
            .map(|s| {
                s.joints
                    .iter()
                    .zip(&s.inverse_bind)
                    .map(|(&jn, ibm)| mat4_mul(&world_mats.get(jn).copied().unwrap_or(MAT4_IDENTITY), ibm))
                    .collect()
            })
            .collect(),
        None => Vec::new(),
    };
    let pack_uv2_w = |n_enc: [u32; 3], t0: [f32; 4], t1: [f32; 4], t2: [f32; 4]| -> f32 {
        let n0 = oct_decode_snorm16(n_enc[0]);
        let n1 = oct_decode_snorm16(n_enc[1]);
        let n2 = oct_decode_snorm16(n_enc[2]);
        let valid = |n: [f32; 3], t: [f32; 4]| -> bool {
            if !t.iter().all(|v| v.is_finite()) {
                return false;
            }
            let tv = [t[0], t[1], t[2]];
            let nt = dot3(n, tv);
            let ox = tv[0] - n[0] * nt;
            let oy = tv[1] - n[1] * nt;
            let oz = tv[2] - n[2] * nt;
            (ox * ox + oy * oy + oz * oz) > 1.0e-12
        };
        if valid(n0, t0) && valid(n1, t1) && valid(n2, t2) {
            let sign = if t0[3] + t1[3] + t2[3] >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            f32::from_bits(pack_tri_tangents(
                [n0, n1, n2],
                [[t0[0], t0[1], t0[2]], [t1[0], t1[1], t1[2]], [t2[0], t2[1], t2[2]]],
                sign,
            ))
        } else {
            0.0
        }
    };

    let mut out = Vec::new();
    for (part_idx, part) in mesh.parts.iter().enumerate() {
        let has_tangents = !part.surface.tangents.is_empty() && part.surface.tangents.len() == part.vertices.len();
        let part_skin = mesh.skin.as_ref().and_then(|s| s.parts.get(part_idx)).and_then(Option::as_ref);
        let vn = |n_raw: [f32; 3], face_n: [f32; 3]| {
            if (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]) > 1e-12 {
                oct_encode_snorm16(normalize3(n_raw))
            } else {
                oct_encode_snorm16(face_n)
            }
        };
        let (posed_pos, posed_nrm, posed_tan): PosedVertices = if let Some(ps) = part_skin
            && let Some(jm) = joint_mats.get(ps.skin)
        {
            let mut pos = Vec::new();
            let mut nrm = Vec::new();
            let mut tan = Vec::new();
            for (vi, v) in part.vertices.iter().enumerate() {
                let js = ps.joints[vi];
                let ws = ps.weights[vi];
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
                let nmat = normal_matrix(&m);
                pos.push(map_p(mat4_transform_point(&m, v.pos)));
                nrm.push(map_p(mat3_mul_vec(&nmat, v.normal)));
                if has_tangents {
                    let t = part.surface.tangents[vi];
                    let td = map_p(mat4_transform_dir(&m, [t[0], t[1], t[2]]));
                    tan.push([td[0], td[1], td[2], t[3]]);
                }
            }
            (pos, nrm, tan)
        } else {
            let m = world_mats.get(part.node_idx).copied().unwrap_or(MAT4_IDENTITY);
            let nmat = normal_matrix(&m);
            let pos = part.vertices.iter().map(|v| map_p(mat4_transform_point(&m, v.pos))).collect();
            let nrm = part.vertices.iter().map(|v| map_p(mat3_mul_vec(&nmat, v.normal))).collect();
            let tan = if has_tangents {
                part.surface
                    .tangents
                    .iter()
                    .map(|t| {
                        let td = map_p(mat4_transform_dir(&m, [t[0], t[1], t[2]]));
                        [td[0], td[1], td[2], t[3]]
                    })
                    .collect()
            } else {
                Vec::new()
            };
            (pos, nrm, tan)
        };
        for (tri_idx, st) in part.tris.iter().enumerate() {
            let [i0, i1, i2] = st.indices.map(|i| i as usize);
            let (Some(va), Some(vb), Some(vc)) = (part.vertices.get(i0), part.vertices.get(i1), part.vertices.get(i2))
            else {
                continue;
            };
            let p0 = posed_pos[i0];
            let e1 = sub3(posed_pos[i1], p0);
            let e2 = sub3(posed_pos[i2], p0);
            let face_n = normalize3(cross3(e1, e2));
            let normals = [vn(posed_nrm[i0], face_n), vn(posed_nrm[i1], face_n), vn(posed_nrm[i2], face_n)];
            let uv2_w =
                if has_tangents { pack_uv2_w(normals, posed_tan[i0], posed_tan[i1], posed_tan[i2]) } else { 0.0 };
            out.push(GpuMeshTri {
                v0: p0,
                tex_layer: mesh.absolute_layer(st.tex_layer),
                e1,
                rgba: st.rgba,
                e2,
                rough_emit: st.rough_emit,
                normals,
                material: pack_tri_material(st.metallic, st.alpha_cutoff) | pack_material_bits(mesh, part_idx, tri_idx),
                uv01: [va.uv[0], va.uv[1], vb.uv[0], vb.uv[1]],
                uv2: [vc.uv[0], vc.uv[1], 0.0, uv2_w],
            });
        }
    }
    let s = mesh.norm_scale;
    let off = mesh.norm_offset;
    for t in &mut out {
        t.v0 = [(t.v0[0] + off[0]) * s, (t.v0[1] + off[1]) * s, (t.v0[2] + off[2]) * s];
        t.e1 = [t.e1[0] * s, t.e1[1] * s, t.e1[2] * s];
        t.e2 = [t.e2[0] * s, t.e2[1] * s, t.e2[2] * s];
    }
    out
}

#[derive(Clone, Copy)]
struct TubeOpts {
    rings: usize,
    sectors: usize,
    joints: usize,
    tangents: bool,
    /// Tangent `w` (bitangent sign) of every vertex.
    handedness: f32,
    coord: CoordSpace,
    skinned: bool,
    /// Adds vertices without a normal, tangents parallel to the normal or non-finite, vertices
    /// with no weight, with three and four influences, and a non-uniform scale channel.
    awkward: bool,
}

impl TubeOpts {
    fn game_sized(tangents: bool) -> Self {
        Self {
            rings: 41,
            sectors: 60,
            joints: 24,
            tangents,
            handedness: 1.0,
            coord: CoordSpace::ManifoldZUp,
            skinned: true,
            awkward: false,
        }
    }

    fn small() -> Self {
        Self { rings: 13, sectors: 12, joints: 5, ..Self::game_sized(true) }
    }
}

/// A tube along +z that curls (clip 0, 2 s). Skinned to a joint chain, or (`skinned: false`) one
/// rigid part on an animated node.
fn tube(id: &str, o: TubeOpts) -> MeshAsset {
    let (length, radius) = (4.0f32, 0.2f32);
    let color = [0.6, 0.7, 0.85, 1.0];
    let mut vertices = Vec::new();
    let mut tangents = Vec::new();
    let mut joints_attr: Vec<[u16; MAX_SKIN_INFLUENCES]> = Vec::new();
    let mut weights_attr: Vec<[f32; MAX_SKIN_INFLUENCES]> = Vec::new();
    for r in 0..o.rings {
        let frac = r as f32 / (o.rings - 1) as f32;
        let jf = frac * (o.joints - 1) as f32;
        let j0 = (jf.floor() as usize).min(o.joints - 1);
        let j1 = (j0 + 1).min(o.joints - 1);
        let w1 = jf - j0 as f32;
        for s in 0..o.sectors {
            let vi = r * o.sectors + s;
            let ang = (s as f32 / o.sectors as f32) * std::f32::consts::TAU;
            let (sa, ca) = ang.sin_cos();
            let mut normal = [ca, sa, 0.0];
            let mut tangent = [-sa, ca, 0.0, o.handedness];
            let mut js = [j0 as u16, j1 as u16, 0, 0];
            let mut ws = [1.0 - w1, w1, 0.0, 0.0];
            if o.awkward {
                match vi % 11 {
                    1 => normal = [0.0; 3],
                    2 => tangent = [ca, sa, 0.0, o.handedness],
                    3 => tangent = [f32::NAN, 0.0, 0.0, o.handedness],
                    4 => ws = [0.0; 4],
                    5 => {
                        js = [j0 as u16, j1 as u16, 0, (o.joints - 1) as u16];
                        ws = [0.4, 0.3, 0.2, 0.1];
                    }
                    6 => {
                        js = [0, 0, j1 as u16, 0];
                        ws = [0.0, 0.0, 1.0, 0.0];
                    }
                    7 => tangent[3] = -o.handedness,
                    8 => normal = [1.0e-7, 0.0, 0.0],
                    _ => {}
                }
            }
            vertices.push(MeshVertex {
                pos: [radius * ca, radius * sa, frac * length],
                normal,
                uv: [s as f32 / o.sectors as f32 * 3.0, frac],
                color,
            });
            tangents.push(tangent);
            joints_attr.push(js);
            weights_attr.push(ws);
        }
    }
    let mut tris = Vec::new();
    for r in 0..(o.rings - 1) {
        for s in 0..o.sectors {
            let s1 = (s + 1) % o.sectors;
            let a = (r * o.sectors + s) as u32;
            let b = (r * o.sectors + s1) as u32;
            let c = ((r + 1) * o.sectors + s1) as u32;
            let d = ((r + 1) * o.sectors + s) as u32;
            for indices in [[a, b, c], [a, c, d]] {
                tris.push(StaticTri {
                    indices,
                    tex_layer: NO_MESH_TEX,
                    rgba: pack_rgba_f32(color),
                    rough_emit: pack_rough_emit(0.45, 0.0),
                    metallic: (tris.len() % 3) as f32 * 0.5,
                    alpha_cutoff: 0.0,
                });
            }
        }
    }
    if o.awkward {
        // A zero-area triangle whose corners have no normal either, and one naming a missing vertex.
        let n = vertices.len() as u32;
        for _ in 0..3 {
            vertices.push(MeshVertex { pos: [0.1, 0.1, 0.1], normal: [0.0; 3], uv: [0.0; 2], color });
            tangents.push([1.0, 0.0, 0.0, 1.0]);
            joints_attr.push([0; 4]);
            weights_attr.push([1.0, 0.0, 0.0, 0.0]);
        }
        let proto = tris[0];
        tris.push(StaticTri { indices: [n, n + 1, n + 2], ..proto });
        tris.push(StaticTri { indices: [0, 1, n + 3], ..proto });
    }
    let surface = PartSurface { tangents: if o.tangents { tangents } else { Vec::new() }, ..PartSurface::default() };
    let n_nodes = if o.skinned { o.joints } else { 2 };
    let part = MeshPart { node_idx: n_nodes - 1, vertices, tris, surface };

    let dz = length / (o.joints - 1) as f32;
    let q_id = [0.0, 0.0, 0.0, 1.0];
    let q_step = quat_from_axis_angle([1.0, 0.0, 0.0], (90.0_f32 / o.joints as f32).to_radians());
    let mut nodes = Vec::new();
    let mut ibms = Vec::new();
    let mut channels = Vec::new();
    for j in 0..n_nodes {
        let parent = if j == 0 { None } else { Some(j - 1) };
        let tr = if j == 0 { [0.0; 3] } else { [0.0, 0.0, dz] };
        nodes.push(MeshNode::from_trs(format!("j{j}"), parent, tr, q_id, [1.0; 3]));
        let mut ibm = MAT4_IDENTITY;
        ibm[3][2] = -(j as f32 * dz);
        ibms.push(ibm);
        channels.push(AnimChannel::linear(j, vec![0.0, 1.0, 2.0], ChannelValues::Rotation(vec![q_id, q_step, q_id])));
    }
    if o.awkward || !o.skinned {
        channels.push(AnimChannel::linear(
            n_nodes - 1,
            vec![0.0, 1.0, 2.0],
            ChannelValues::Scale(vec![[1.0; 3], [1.6, 0.7, 1.2], [1.0; 3]]),
        ));
    }
    let mesh = MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        o.coord,
        nodes,
        vec![part],
        vec![AnimationClip::named("curl", 2.0, channels)],
        vec![],
        MeshImportOptions::scale(0.7),
    );
    if !o.skinned {
        return mesh;
    }
    mesh.with_skin(MeshSkin {
        skins: vec![Skin { name: format!("{id}_skin"), joints: (0..o.joints).collect(), inverse_bind: ibms }],
        parts: vec![Some(PartSkin { skin: 0, joints: joints_attr, weights: weights_attr })],
        notes: vec![],
    })
    .expect("attach tube skin")
}

fn assert_same_bits(mesh: &MeshAsset, clip: usize, t: f32, what: &str) {
    let got = mesh.posed_triangles(clip, t);
    let want = reference_posed_triangles(mesh, clip, t);
    assert_eq!(got.len(), want.len(), "{what} at t={t}: triangle count");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(bytemuck::bytes_of(g), bytemuck::bytes_of(w), "{what} at t={t}: triangle {i} differs");
    }
}

const TIMES: [f32; 6] = [0.0, 0.13, 0.5, 1.0, 1.37, 7.9];

#[test]
fn skinned_poses_are_bit_identical_to_per_corner_evaluation() {
    for tangents in [false, true] {
        for coord in [CoordSpace::ManifoldZUp, CoordSpace::GltfYUp] {
            for awkward in [false, true] {
                let o = TubeOpts { tangents, coord, awkward, ..TubeOpts::small() };
                let mesh = tube("skinned", o);
                assert!(mesh.is_skinned());
                let what = format!("skinned tangents={tangents} coord={coord:?} awkward={awkward}");
                for t in TIMES {
                    assert_same_bits(&mesh, 0, t, &what);
                }
                // A clip the mesh does not have is the rest pose.
                assert_same_bits(&mesh, 9, 0.4, &what);
            }
        }
    }
}

#[test]
fn rigid_animated_poses_are_bit_identical_to_per_corner_evaluation() {
    for tangents in [false, true] {
        for coord in [CoordSpace::ManifoldZUp, CoordSpace::GltfYUp] {
            for awkward in [false, true] {
                let o = TubeOpts { tangents, coord, awkward, skinned: false, ..TubeOpts::small() };
                let mesh = tube("rigid", o);
                assert!(!mesh.is_skinned() && mesh.is_animated());
                let what = format!("rigid tangents={tangents} coord={coord:?} awkward={awkward}");
                for t in TIMES {
                    assert_same_bits(&mesh, 0, t, &what);
                }
            }
        }
    }
}

#[test]
fn mirrored_handedness_and_tangent_words_survive() {
    for handedness in [1.0f32, -1.0] {
        let mesh = tube("hand", TubeOpts { handedness, ..TubeOpts::small() });
        for t in TIMES {
            assert_same_bits(&mesh, 0, t, "handedness");
        }
        let tris = mesh.posed_triangles(0, 0.5);
        assert!(
            tris.iter().all(|t| t.uv2[3].to_bits() & TANGENT_PRESENT_BIT != 0),
            "every triangle keeps its tangents"
        );
    }
    // Awkward meshes have triangles whose tangent word is dropped (0) and triangles that keep it.
    let mesh = tube("awkward", TubeOpts { awkward: true, ..TubeOpts::small() });
    let tris = mesh.posed_triangles(0, 0.5);
    assert!(tris.iter().any(|t| t.uv2[3].to_bits() == 0));
    assert!(tris.iter().any(|t| t.uv2[3].to_bits() & TANGENT_PRESENT_BIT != 0));
}

#[test]
fn packing_three_angles_matches_packing_three_tangents() {
    let n = [normalize3([0.2, -0.5, 0.8]), normalize3([-0.7, 0.1, -0.9]), [0.0, 0.0, 1.0]];
    let t = [[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.4, -1.0, 0.0]];
    for sign in [1.0f32, -1.0] {
        let whole = pack_tri_tangents(n, t, sign);
        let q = [
            manifold_assets::tangents::encode_tangent_angle(n[0], t[0]),
            manifold_assets::tangents::encode_tangent_angle(n[1], t[1]),
            manifold_assets::tangents::encode_tangent_angle(n[2], t[2]),
        ];
        assert_eq!(pack_tri_tangent_angles(q, sign), whole);
    }
}

#[test]
fn fast_rounding_is_f32_round() {
    use manifold_assets::math::round_to_i32;
    let check = |v: f32| assert_eq!(round_to_i32(v), v.round() as i32, "round({v:?})");
    for k in -(1i32 << 18)..=(1 << 18) {
        // Every multiple of 1/8 up to 32768, which covers every tie and both of its neighbours.
        let v = k as f32 / 8.0;
        check(v);
        check(f32::from_bits(v.to_bits() + 1));
        check(f32::from_bits(v.to_bits().wrapping_sub(1)));
    }
    for v in [
        0.0,
        -0.0,
        0.499_999_97,
        -0.499_999_97,
        8_388_607.5,
        -8_388_607.5,
        f32::NAN,
        f32::MIN_POSITIVE,
    ] {
        check(v);
    }
    let mut state = 0x9E37_79B9u32;
    for _ in 0..2_000_000 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let v = (state >> 8) as f32 / (1u32 << 24) as f32 * 65_536.0 - 32_768.0;
        check(v);
    }
    // The packers that use it: every 8-bit level and its ties.
    for k in 0..=2040u32 {
        let v = k as f32 / 2040.0;
        let want = (v.clamp(0.0, 1.0) * 255.0).round() as u32;
        assert_eq!(pack_tri_material(v, 0.0), want);
        assert_eq!(pack_tri_material(0.0, v), want << 8);
    }
}

#[test]
fn posed_bvh_holds_the_reference_triangles() {
    for o in [TubeOpts::small(), TubeOpts { awkward: true, ..TubeOpts::small() }] {
        let mesh = tube("bvh", o);
        for t in [0.2f32, 0.9] {
            let want = reference_posed_triangles(&mesh, 0, t);
            let got = mesh.pose_bvh_clip(0, t);
            let expect = refit_bvh_from(&mesh.rest_bvh, &want, REFIT_MAX_AREA_GROWTH)
                .unwrap_or_else(|| manifold_assets::build_bvh(&want));
            assert_eq!(got.tris, expect.tris);
            assert_eq!(got.nodes, expect.nodes);
            assert_eq!(got.order, expect.order);
        }
    }
}

/// `cargo test -p manifold-assets --release --test issues -- --ignored --nocapture issue_95_pose_fast_path::`
#[test]
#[ignore]
fn posing_time_with_and_without_tangents() {
    for tangents in [false, true] {
        let mesh = tube("bench", TubeOpts::game_sized(tangents));
        assert_eq!(mesh.rest_bvh.tris.len(), 4_800);
        let time = |f: &dyn Fn(f32) -> usize| -> f64 {
            let mut best = f64::MAX;
            for round in 0..7 {
                let t0 = Instant::now();
                let mut n = 0usize;
                for i in 0..200 {
                    n += f(0.01 * i as f32 + round as f32 * 0.003);
                }
                std::hint::black_box(n);
                best = best.min(t0.elapsed().as_secs_f64() * 1000.0 / 200.0);
            }
            best
        };
        let old_tris = time(&|t| reference_posed_triangles(&mesh, 0, t).len());
        let new_tris = time(&|t| mesh.posed_triangles(0, t).len());
        println!(
            "issue 95 bench, 4,800-triangle skinned mesh, tangents={tangents}: per-corner reference {old_tris:.3} ms, \
             posed_triangles {new_tris:.3} ms per pose"
        );
    }
}
