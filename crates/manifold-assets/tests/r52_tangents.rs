//! R52 CPU tests: Duff/Frisvad tangent basis, `uv2.w` 10-bit angle packing/unpacking accuracy,
//! in-house MikkTSpace-equivalent tangent generator, glTF `TANGENT` import/rebuild, and
//! rigid/skinned tangent transformation & re-packing in `evaluate_raw_tris`.

use manifold_assets::gltf_mesh::{MeshVertex, StaticTri};
use manifold_assets::math::{cross3, dot3, normalize3, oct_decode_snorm16, oct_encode_snorm16, quat_from_axis_angle};
use manifold_assets::realism_kit::KitProfile;
use manifold_assets::realism_kit::geom::{MeshBuilder, generate_tangents as kit_generate_tangents};
use manifold_assets::realism_kit::gltf_writer::write_glb;
use manifold_assets::realism_kit::spheres::decimated_sphere;
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, GpuMeshTri, Interpolation, MeshAsset, MeshImportOptions,
    MeshMaterial, MeshNode, MeshPart, MeshSkin, NO_MESH_TEX, PartSkin, PartSurface, Skin, TANGENT_PRESENT_BIT,
    TANGENT_SIGN_BIT, TextureSize, decode_tangent_angle, encode_tangent_angle, generate_part_tangents,
    generate_tangents, load_gltf_bytes_with_options, pack_tri_tangents, tangent_basis, unpack_tri_tangents,
};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

fn fibonacci_sphere_normals(count: usize) -> Vec<[f32; 3]> {
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    (0..count)
        .map(|i| {
            let y = 1.0 - (i as f32 + 0.5) * 2.0 / count as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * i as f32;
            normalize3([theta.cos() * r, theta.sin() * r, y])
        })
        .collect()
}

#[test]
fn tangent_basis_is_orthonormal_and_right_handed_across_sphere() {
    let mut normals = vec![
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        normalize3([0.6, 0.8, 0.0]),
        normalize3([0.8, 0.0, -0.6]),
        normalize3([0.8, 0.0, -0.6001]),
        normalize3([0.8, 0.0, -0.5999]),
        normalize3([1.0e-5, -1.0e-5, -1.0]),
        normalize3([1.0e-5, 1.0e-5, 1.0]),
    ];
    normals.extend(fibonacci_sphere_normals(1024));

    for n in normals {
        let (b1, b2) = tangent_basis(n);
        assert!(b1.iter().all(|v| v.is_finite()), "non-finite b1 for {n:?}");
        assert!(b2.iter().all(|v| v.is_finite()), "non-finite b2 for {n:?}");
        assert!((dot3(b1, b1) - 1.0).abs() < 1.0e-5, "|b1|^2 != 1 for {n:?}: {b1:?}");
        assert!((dot3(b2, b2) - 1.0).abs() < 1.0e-5, "|b2|^2 != 1 for {n:?}: {b2:?}");
        assert!(dot3(b1, n).abs() < 1.0e-5, "b1 . n != 0 for {n:?}");
        assert!(dot3(b2, n).abs() < 1.0e-5, "b2 . n != 0 for {n:?}");
        assert!(dot3(b1, b2).abs() < 1.0e-5, "b1 . b2 != 0 for {n:?}");
        let c = cross3(b1, b2);
        assert!(dot3(c, n) > 0.9999, "basis must be right-handed (b1 x b2 == +n) for {n:?}, got {c:?}");
    }
}

#[test]
fn pack_unpack_round_trip_within_0_2_degrees() {
    let mut normals = vec![
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        normalize3([0.6, 0.8, 0.0]),
        normalize3([0.8, 0.0, -0.6]),
        normalize3([0.8, 0.0, -0.6001]),
        normalize3([1.0e-4, 0.0, -1.0]),
    ];
    normals.extend(fibonacci_sphere_normals(256));

    let mut max_err_deg = 0.0_f32;
    for &n_raw in &normals {
        // Test through octahedral snorm16 decode, matching the GPU triangle path.
        let n = oct_decode_snorm16(oct_encode_snorm16(n_raw));
        let (b1, b2) = tangent_basis(n);
        for step in 0..72 {
            let theta = (step as f32 + 0.37) * (TAU / 72.0);
            let (s, c) = theta.sin_cos();
            let t = normalize3([b1[0] * c + b2[0] * s, b1[1] * c + b2[1] * s, b1[2] * c + b2[2] * s]);
            let q = encode_tangent_angle(n, t);
            let t_dec = decode_tangent_angle(n, q);
            let err_deg = dot3(t, t_dec).clamp(-1.0, 1.0).acos().to_degrees();
            max_err_deg = max_err_deg.max(err_deg);
            assert!(err_deg <= 0.2, "angle error {err_deg:.4} deg > 0.2 deg for n={n:?}, theta={theta}");
            assert!(dot3(n, t_dec).abs() < 1.0e-5, "decoded tangent not orthogonal to normal");
        }
    }
    assert!(max_err_deg <= 0.2, "max round-trip error {max_err_deg:.4} deg exceeded 0.2 deg");

    // Full triangle pack/unpack with both signs and high q2 angles (including 1016..=1023 with
    // bit 30 set, whose u32 bit pattern has all-ones f32 exponent).
    let n_tri = [
        oct_decode_snorm16(oct_encode_snorm16([0.0, 0.0, 1.0])),
        oct_decode_snorm16(oct_encode_snorm16([0.0, 0.0, -1.0])),
        oct_decode_snorm16(oct_encode_snorm16([1.0, 0.0, 0.0])),
    ];
    for &sign in &[1.0_f32, -1.0_f32] {
        for q2 in [0u32, 512, 1016, 1020, 1023] {
            let t0 = decode_tangent_angle(n_tri[0], 17);
            let t1 = decode_tangent_angle(n_tri[1], 703);
            let t2 = decode_tangent_angle(n_tri[2], q2);
            let packed = pack_tri_tangents(n_tri, [t0, t1, t2], sign);
            assert_ne!(packed & TANGENT_PRESENT_BIT, 0);
            assert_eq!((packed & TANGENT_SIGN_BIT) != 0, sign < 0.0);

            // Round-trip through `GpuMeshTri.uv2[3]` (`f32::from_bits`) and `PartialEq`.
            let tri = GpuMeshTri {
                v0: [0.0; 3],
                tex_layer: NO_MESH_TEX,
                e1: [1.0, 0.0, 0.0],
                rgba: 0xFFFF_FFFF,
                e2: [0.0, 1.0, 0.0],
                rough_emit: 0,
                normals: [
                    oct_encode_snorm16(n_tri[0]),
                    oct_encode_snorm16(n_tri[1]),
                    oct_encode_snorm16(n_tri[2]),
                ],
                material: 0,
                uv01: [0.0, 0.0, 1.0, 0.0],
                uv2: [0.0, 1.0, 0.0, f32::from_bits(packed)],
            };
            assert_eq!(tri, tri, "GpuMeshTri PartialEq must hold for all packed uv2.w bits (q2={q2}, sign={sign})");
            let (dec_ts, dec_sign) = unpack_tri_tangents(n_tri, tri.uv2[3].to_bits()).expect("present");
            assert_eq!(dec_sign, sign);
            for (orig, dec) in [t0, t1, t2].into_iter().zip(dec_ts) {
                let err_deg = dot3(orig, dec).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(err_deg <= 0.2, "tri round-trip err {err_deg:.4} deg");
            }
        }
    }

    assert!(unpack_tri_tangents(n_tri, 0).is_none());
}

fn angle_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    let c = cross3(a, b);
    let sin_a = dot3(c, c).sqrt();
    let cos_a = dot3(a, b);
    sin_a.atan2(cos_a).to_degrees()
}

#[test]
fn generate_tangents_matches_kit_and_welds_deindexed_meshes() {
    let mut mb = MeshBuilder::new();
    mb.add_uv_sphere([0.0, 0.0, 0.5], 0.5, 24, 12);

    let got = generate_tangents(&mb.positions, &mb.normals, &mb.uvs, &mb.indices);
    let kit = kit_generate_tangents(&mb.positions, &mb.normals, &mb.uvs, &mb.indices);
    assert_eq!(got.len(), mb.positions.len());

    for i in 0..got.len() {
        let g = got[i];
        let k = kit[i];
        assert_eq!(g[3], k[3], "vertex {i} sign mismatch");
        let n = normalize3(mb.normals[i]);
        let g3 = [g[0], g[1], g[2]];
        let k3 = [k[0], k[1], k[2]];
        assert!((dot3(g3, g3) - 1.0).abs() < 1.0e-5, "non-unit tangent at {i}");
        assert!(dot3(g3, n).abs() < 1.0e-5, "tangent not perpendicular to normal at {i}");
        let ang_deg = angle_deg(g3, k3);
        assert!(ang_deg < 0.5, "vertex {i} diverged from kit by {ang_deg:.3} deg");
    }

    // De-index the smooth sphere into triangle soup: welding by (pos, normal, uv, sign) must
    // produce identical smooth tangents to the indexed mesh (zero seams across shared vertices).
    let mut soup_pos = Vec::with_capacity(mb.indices.len());
    let mut soup_nrm = Vec::with_capacity(mb.indices.len());
    let mut soup_uv = Vec::with_capacity(mb.indices.len());
    let mut soup_idx = Vec::with_capacity(mb.indices.len());
    for (k, &vi) in mb.indices.iter().enumerate() {
        soup_pos.push(mb.positions[vi as usize]);
        soup_nrm.push(mb.normals[vi as usize]);
        soup_uv.push(mb.uvs[vi as usize]);
        soup_idx.push(k as u32);
    }
    let soup_tan = generate_tangents(&soup_pos, &soup_nrm, &soup_uv, &soup_idx);
    for (k, &vi) in mb.indices.iter().enumerate() {
        let a = got[vi as usize];
        let b = soup_tan[k];
        assert_eq!(a[3], b[3]);
        let ang_deg = angle_deg([a[0], a[1], a[2]], [b[0], b[1], b[2]]);
        assert!(ang_deg < 1.0e-3, "de-indexed weld mismatch at corner {k}: {ang_deg:.6} deg");
    }

    // Plain vs UV-mirrored quads sharing a seam: +1 and -1 handednesses stay cleanly separated.
    let mut tiles = MeshBuilder::new();
    tiles.add_quad_with_normal(
        [-1.0, 0.5, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, 1.0],
    );
    tiles.add_quad_with_normal(
        [1.0, 0.5, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, 1.0],
    );
    let tile_tan = generate_tangents(&tiles.positions, &tiles.normals, &tiles.uvs, &tiles.indices);
    for t in &tile_tan[0..4] {
        assert!((t[0] - 1.0).abs() < 1e-5 && t[3] == 1.0, "plain quad tangent {t:?}");
    }
    for t in &tile_tan[4..8] {
        assert!((t[0] + 1.0).abs() < 1e-5 && t[3] == -1.0, "mirrored quad tangent {t:?}");
    }
}

#[test]
fn gltf_import_preserves_authored_and_generates_missing_tangents() {
    let (with_scene, _) = decimated_sphere(KitProfile::Quick, true).expect("decimated sphere with tangents");
    let (without_scene, _) = decimated_sphere(KitProfile::Quick, false).expect("decimated sphere without tangents");
    let with_glb = write_glb(&with_scene).expect("write with_glb");
    let without_glb = write_glb(&without_scene).expect("write without_glb");

    let opts = MeshImportOptions::real_scale().keep_origin().with_texture_size(TextureSize::S256);
    let m_with = load_gltf_bytes_with_options("sphere_tan", &with_glb, &opts).expect("import with");
    let m_without = load_gltf_bytes_with_options("sphere_notan", &without_glb, &opts).expect("import without");

    assert_eq!(m_with.parts[0].surface.tangents.len(), m_with.parts[0].vertices.len());
    assert_eq!(m_without.parts[0].surface.tangents.len(), m_without.parts[0].vertices.len());

    let tris_with = m_with.posed_triangles(0, 0.0);
    let tris_without = m_without.posed_triangles(0, 0.0);
    assert_eq!(tris_with.len(), tris_without.len());

    for (i, (ta, tb)) in tris_with.iter().zip(&tris_without).enumerate() {
        let pa = ta.uv2[3].to_bits();
        let pb = tb.uv2[3].to_bits();
        assert_ne!(pa & TANGENT_PRESENT_BIT, 0, "authored tri {i} missing packed tangent bit");
        assert_ne!(pb & TANGENT_PRESENT_BIT, 0, "generated tri {i} missing packed tangent bit");
        let ns = [
            oct_decode_snorm16(ta.normals[0]),
            oct_decode_snorm16(ta.normals[1]),
            oct_decode_snorm16(ta.normals[2]),
        ];
        let (ts_a, sa) = unpack_tri_tangents(ns, pa).unwrap();
        let (ts_b, sb) = unpack_tri_tangents(ns, pb).unwrap();
        assert_eq!(sa, sb, "tri {i} bitangent sign mismatch");
        for c in 0..3 {
            let err_deg = dot3(ts_a[c], ts_b[c]).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(err_deg <= 0.5, "tri {i} corner {c} authored vs generated tangent diff {err_deg:.3} deg");
        }
    }
}

#[test]
fn rigid_and_skinned_transforms_repack_tangents_perpendicular_to_deformed_normals() {
    // Build a 1-quad skinned mesh on the XY plane (normal +Z, tangent +X, w = +1) driven by one
    // bone rotating 90 deg around +Y (so +X -> -Z, +Z -> +X).
    let verts = vec![
        MeshVertex { pos: [0.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0], color: [1.0; 4] },
        MeshVertex { pos: [1.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0], color: [1.0; 4] },
        MeshVertex { pos: [1.0, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0], color: [1.0; 4] },
        MeshVertex { pos: [0.0, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0], color: [1.0; 4] },
    ];
    let tris = vec![
        StaticTri {
            indices: [0, 1, 2],
            tex_layer: NO_MESH_TEX,
            rgba: 0xFFFF_FFFF,
            rough_emit: 0,
            metallic: 0.0,
            alpha_cutoff: 0.0,
        },
        StaticTri {
            indices: [0, 2, 3],
            tex_layer: NO_MESH_TEX,
            rgba: 0xFFFF_FFFF,
            rough_emit: 0,
            metallic: 0.0,
            alpha_cutoff: 0.0,
        },
    ];
    let mut part = MeshPart {
        node_idx: 0,
        vertices: verts,
        tris,
        surface: PartSurface { material: 1, tangents: Vec::new(), uvs_missing: false },
    };
    part.surface.tangents = generate_part_tangents(&part);
    assert_eq!(part.surface.tangents.len(), 4);

    let q_ident = [0.0, 0.0, 0.0, 1.0];
    let q_rot90_y = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_2);
    let anim = AnimationClip::named(
        "bend",
        1.0,
        vec![AnimChannel {
            node_idx: 1,
            times: vec![0.0, 1.0],
            values: ChannelValues::Rotation(vec![q_ident, q_rot90_y]),
            interpolation: Interpolation::Linear,
        }],
    );

    let nodes = vec![
        MeshNode::from_trs("mesh_node", None, [0.0; 3], q_ident, [1.0; 3]),
        MeshNode::from_trs("bone0", None, [0.0; 3], q_ident, [1.0; 3]),
    ];

    let skin = MeshSkin {
        skins: vec![Skin {
            name: "s0".into(),
            joints: vec![1],
            inverse_bind: vec![manifold_assets::math::MAT4_IDENTITY],
        }],
        parts: vec![Some(PartSkin {
            skin: 0,
            joints: vec![[0, 0, 0, 0]; 4],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 4],
        })],
        notes: Vec::new(),
    };

    let skinned = MeshAsset::finish_full_with_options(
        "skinned_quad",
        "test",
        "skinned tangent test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part.clone()],
        vec![anim],
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
    .with_materials(vec![MeshMaterial { name: "m".into(), ..MeshMaterial::default() }])
    .with_skin(skin)
    .expect("attach skin");

    // Rest pose (t = 0): normal = (0, 0, 1), tangent = (1, 0, 0).
    // Halfway (t = 0.5 -> 45 deg around +Y): normal = (sin45, 0, cos45), tangent = (cos45, 0, -sin45).
    // End (t = 0.999 -> ~90 deg around +Y): normal = (1, 0, 0), tangent = (0, 0, -1).
    for (time, expected_n, expected_t) in [
        (0.0_f32, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        (0.5_f32, normalize3([1.0, 0.0, 1.0]), normalize3([1.0, 0.0, -1.0])),
        (0.999_f32, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
    ] {
        let posed = skinned.posed_triangles(0, time);
        assert_eq!(posed.len(), 2);
        for tri in &posed {
            let packed = tri.uv2[3].to_bits();
            assert_ne!(packed & TANGENT_PRESENT_BIT, 0, "skinned tri at t={time} missing tangent bit");
            let ns = [
                oct_decode_snorm16(tri.normals[0]),
                oct_decode_snorm16(tri.normals[1]),
                oct_decode_snorm16(tri.normals[2]),
            ];
            let (ts, sign) = unpack_tri_tangents(ns, packed).expect("unpacked");
            assert_eq!(sign, 1.0);
            for c in 0..3 {
                assert!(
                    dot3(ns[c], ts[c]).abs() < 1.0e-4,
                    "deformed tangent not orthogonal to deformed normal at t={time}"
                );
                let n_err = dot3(ns[c], expected_n).clamp(-1.0, 1.0).acos().to_degrees();
                let t_err = dot3(ts[c], expected_t).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(n_err < 0.5, "t={time} normal err {n_err:.3} deg (got {:?}, want {expected_n:?})", ns[c]);
                assert!(t_err < 0.5, "t={time} tangent err {t_err:.3} deg (got {:?}, want {expected_t:?})", ts[c]);
            }
        }
    }

    // Rigid animated mesh: node 0 rotates 90 deg around +Z (so tangent +X -> +Y, normal stays +Z).
    let rigid_anim = AnimationClip::named(
        "spin",
        1.0,
        vec![AnimChannel {
            node_idx: 0,
            times: vec![0.0, 1.0],
            values: ChannelValues::Rotation(vec![q_ident, quat_from_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2)]),
            interpolation: Interpolation::Linear,
        }],
    );
    let rigid = MeshAsset::finish_full_with_options(
        "rigid_quad",
        "test",
        "rigid tangent test",
        CoordSpace::ManifoldZUp,
        vec![MeshNode::from_trs("root", None, [0.0; 3], q_ident, [1.0; 3])],
        vec![part],
        vec![rigid_anim],
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    );
    let posed = rigid.posed_triangles(0, 0.999);
    let ns = [
        oct_decode_snorm16(posed[0].normals[0]),
        oct_decode_snorm16(posed[0].normals[1]),
        oct_decode_snorm16(posed[0].normals[2]),
    ];
    let (ts, sign) = unpack_tri_tangents(ns, posed[0].uv2[3].to_bits()).expect("rigid tangent packed");
    assert_eq!(sign, 1.0);
    let err = dot3(ts[0], [0.0, 1.0, 0.0]).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(err < 0.5, "rigid rotated tangent err {err:.3} deg (got {:?})", ts[0]);
}
