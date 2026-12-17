//! Issue 143: `manifold_assets::math` has quaternion multiply, conjugate, vector rotation and
//! Euler conversion, and `MeshAsset` has an explicit rest-pose call.

use std::f32::consts::{FRAC_PI_2, PI};

use manifold_assets::math::{
    QUAT_IDENTITY, Quat, mat4_from_quat, mat4_from_trs, mat4_mul, mat4_transform_dir, quat_conjugate,
    quat_from_axis_angle, quat_from_euler, quat_from_euler_deg, quat_mul, quat_rotate_vec3, quat_to_euler,
};
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, MeshAsset, MeshImportOptions, MeshNode, PartBuilder,
};

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

fn near3(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() <= eps)
}

/// Two quaternions give the same rotation (`q` and `-q` do).
fn same_rotation(a: Quat, b: Quat) -> bool {
    [X, Y, Z, [0.3, -0.7, 0.2]].iter().all(|&v| near3(quat_rotate_vec3(a, v), quat_rotate_vec3(b, v), 1e-5))
}

fn samples() -> Vec<Quat> {
    vec![
        quat_from_axis_angle(X, 0.7),
        quat_from_axis_angle(Y, -1.3),
        quat_from_axis_angle(Z, 2.4),
        quat_from_axis_angle([1.0, 2.0, -0.5], 1.1),
        quat_from_axis_angle([-0.3, 0.1, 0.9], -2.9),
    ]
}

#[test]
fn quat_mul_applies_the_right_factor_first_like_mat4_mul() {
    for a in samples() {
        for b in samples() {
            let q = quat_mul(a, b);
            let m = mat4_mul(&mat4_from_quat(a), &mat4_from_quat(b));
            for v in [X, Y, Z, [0.4, -0.2, 0.9]] {
                assert!(near3(quat_rotate_vec3(q, v), mat4_transform_dir(&m, v), 1e-5), "a={a:?} b={b:?} v={v:?}");
                // b first, then a.
                assert!(near3(quat_rotate_vec3(q, v), quat_rotate_vec3(a, quat_rotate_vec3(b, v)), 1e-5));
            }
        }
    }
    // A quarter turn about X, then one about Z, takes +Y up and then leaves it there.
    let q = quat_mul(quat_from_axis_angle(Z, FRAC_PI_2), quat_from_axis_angle(X, FRAC_PI_2));
    assert!(near3(quat_rotate_vec3(q, Y), Z, 1e-6));
    assert!(near3(quat_rotate_vec3(q, X), Y, 1e-6));
}

#[test]
fn identity_is_exact_and_the_conjugate_inverts() {
    for q in samples() {
        assert_eq!(quat_mul(QUAT_IDENTITY, q), q);
        assert_eq!(quat_mul(q, QUAT_IDENTITY), q);
        let back = quat_mul(q, quat_conjugate(q));
        assert!(near3([back[0], back[1], back[2]], [0.0; 3], 1e-6) && (back[3] - 1.0).abs() < 1e-6);
        let v = [0.2, 0.5, -0.8];
        assert!(near3(quat_rotate_vec3(quat_conjugate(q), quat_rotate_vec3(q, v)), v, 1e-5));
    }
}

#[test]
fn rotate_vec3_matches_the_matrix() {
    for q in samples() {
        let m = mat4_from_trs([0.0; 3], q, [1.0; 3]);
        for v in [X, Y, Z, [0.4, -0.2, 0.9]] {
            assert!(near3(quat_rotate_vec3(q, v), mat4_transform_dir(&m, v), 1e-5));
        }
    }
}

#[test]
fn euler_is_x_then_y_then_z_about_fixed_axes() {
    assert!(same_rotation(quat_from_euler(0.6, 0.0, 0.0), quat_from_axis_angle(X, 0.6)));
    assert!(same_rotation(quat_from_euler(0.0, -0.9, 0.0), quat_from_axis_angle(Y, -0.9)));
    assert!(same_rotation(quat_from_euler(0.0, 0.0, 2.2), quat_from_axis_angle(Z, 2.2)));
    let (x, y, z) = (0.4, -1.1, 2.0);
    let composed =
        quat_mul(quat_from_axis_angle(Z, z), quat_mul(quat_from_axis_angle(Y, y), quat_from_axis_angle(X, x)));
    assert!(same_rotation(quat_from_euler(x, y, z), composed));
    // Degrees: 90 about X lifts +Y to +Z, then 90 about Z does not move it; +X goes to +Y.
    let q = quat_from_euler_deg([90.0, 0.0, 90.0]);
    assert!(near3(quat_rotate_vec3(q, Y), Z, 1e-6));
    assert!(near3(quat_rotate_vec3(q, X), Y, 1e-6));
    // 90 about Y takes +Z to +X (right-handed).
    assert!(near3(quat_rotate_vec3(quat_from_euler_deg([0.0, 90.0, 0.0]), Z), X, 1e-6));
}

#[test]
fn to_euler_inverts_from_euler() {
    for e in [
        [0.3f32, 0.2, -0.5],
        [-2.0, 1.2, 3.0],
        [1.5, -1.4, 0.1],
        [0.0, 0.0, 0.0],
        [3.0, 0.5, -3.0],
    ] {
        let q = quat_from_euler(e[0], e[1], e[2]);
        let back = quat_to_euler(q);
        assert!(near3(back, e, 2e-4), "{e:?} -> {back:?}");
    }
    // Gimbal lock: the angles differ, the rotation does not.
    for e in [[0.7f32, FRAC_PI_2, -0.4], [-1.2, -FRAC_PI_2, 2.0], [0.0, FRAC_PI_2, 0.0]] {
        let q = quat_from_euler(e[0], e[1], e[2]);
        let back = quat_to_euler(q);
        assert!(back.iter().all(|v| v.is_finite() && v.abs() <= PI + 1e-5));
        assert!(same_rotation(quat_from_euler(back[0], back[1], back[2]), q), "{e:?} -> {back:?}");
    }
}

/// One box on a node resting at `z = 1`; when `animated`, a clip holds the node at `z = 3`.
fn lifted_box(animated: bool) -> MeshAsset {
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("lift", Some(0), [0.0, 0.0, 1.0], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [1.0; 4], 0.5, 0.0);
    let clips = if animated {
        let ch = AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![[0.0, 0.0, 3.0]; 2]));
        vec![AnimationClip::named("up", 1.0, vec![ch])]
    } else {
        Vec::new()
    };
    MeshAsset::finish_full_with_options(
        "lifted_box",
        "test",
        "",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        clips,
        Vec::new(),
        MeshImportOptions::scale(1.0).keep_origin(),
    )
}

fn lowest_z(tris: &[manifold_assets::GpuMeshTri]) -> f32 {
    tris.iter().flat_map(|t| [t.v0[2], t.v0[2] + t.e1[2], t.v0[2] + t.e2[2]]).fold(f32::INFINITY, f32::min)
}

#[test]
fn rest_triangles_are_the_rest_pose_not_clip_zero() {
    let m = lifted_box(true);
    let rest = m.rest_triangles();
    assert_eq!(rest.len(), 12);
    assert!((lowest_z(&rest) - 1.0).abs() < 1e-6, "rest pose sits at the node's own translation");
    // Clip 0 at time 0 is the animated pose, not the rest pose.
    assert!((lowest_z(&m.posed_triangles(0, 0.0)) - 3.0).abs() < 1e-6);
    assert_ne!(rest, m.posed_triangles(0, 0.5));
    // The old way to ask for it, a clip that does not exist, still gives the same triangles.
    assert_eq!(rest, m.posed_triangles(usize::MAX, 0.0));

    let world = m.rest_node_world_matrices();
    assert_eq!(world.len(), 2);
    assert_eq!(world[1][3], [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(world, m.node_world_matrices(None, 0.0));
    assert_eq!(m.node_world_matrices(Some(0), 0.0)[1][3], [0.0, 0.0, 3.0, 1.0]);

    // `rest_bvh` of an animated mesh is clip 0 at time 0; `rest_pose_bvh` is the rest pose.
    assert!((lowest_z(&m.rest_pose_bvh().tris) - 1.0).abs() < 1e-6);
    assert!((lowest_z(&m.rest_bvh.tris) - 3.0).abs() < 1e-6);
}

#[test]
fn rest_triangles_of_a_static_mesh_are_its_only_pose() {
    let m = lifted_box(false);
    assert_eq!(m.rest_triangles(), m.posed_triangles(0, 0.0));
    assert_eq!(m.rest_pose_bvh().tris.len(), m.rest_bvh.tris.len());
    assert!((lowest_z(&m.rest_pose_bvh().tris) - 1.0).abs() < 1e-6);
}
