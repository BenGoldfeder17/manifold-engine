//! Issue 140: finishing a mesh measures its bounds from positions only, once per sample, and can
//! be told to measure the rest pose alone. Work is counted, not timed.

mod meshfin_support;

use manifold_assets::gltf_mesh::bounds_pose_evaluations;
use manifold_assets::{CoordSpace, MeshAsset, MeshBounds, MeshImportOptions, MeshSkin, NO_MESH_TEX};
use meshfin_support::{bend_clip, bone_nodes, box_part, finish_fingerprint, lift_clip, strip_part, strip_skin};

/// Each test clip has keys at 0, half and full length, which are among its 25 uniform samples.
const SAMPLES_PER_CLIP: u64 = 25;

fn clips() -> Vec<manifold_assets::AnimationClip> {
    vec![
        bend_clip("bend", 2, 1.2, 1.0),
        lift_clip("lift", 1, 0.4, 2.0),
        bend_clip("back", 2, -0.7, 0.5),
    ]
}

fn counted<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let before = bounds_pose_evaluations();
    let out = f();
    (out, bounds_pose_evaluations() - before)
}

fn old_route(options: MeshImportOptions) -> MeshAsset {
    let part = strip_part(NO_MESH_TEX);
    let skin = strip_skin(&part, 0);
    MeshAsset::finish_full_with_options(
        "zombie",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        bone_nodes(),
        vec![part],
        clips(),
        Vec::new(),
        options,
    )
    .with_skin(skin)
    .unwrap()
}

fn builder(options: MeshImportOptions) -> manifold_assets::MeshBuilder {
    let part = strip_part(NO_MESH_TEX);
    let skin = strip_skin(&part, 0);
    MeshAsset::builder("zombie")
        .category("test")
        .description("test")
        .options(options)
        .nodes(bone_nodes())
        .parts(vec![part])
        .animations(clips())
        .skin(skin)
}

#[test]
fn the_builder_poses_each_sample_once_and_the_old_route_twice() {
    let options = MeshImportOptions::target_height(1.5);
    let (built, builder_poses) = counted(|| builder(options).build().unwrap());
    assert_eq!(builder_poses, 3 * SAMPLES_PER_CLIP, "one pose per clip sample");

    let (old, old_poses) = counted(|| old_route(options));
    assert_eq!(old_poses, 2 * 3 * SAMPLES_PER_CLIP, "finish, then with_skin, each measure every sample");

    // Same mesh either way.
    assert_eq!(finish_fingerprint(&built), finish_fingerprint(&old));
}

#[test]
fn rest_pose_bounds_pose_the_mesh_once() {
    let options = MeshImportOptions::scale(0.5).keep_origin();
    let (mesh, poses) = counted(|| builder(options).rest_pose_bounds().build().unwrap());
    assert_eq!(poses, 1);
    assert_eq!(mesh.sizing_bounds, MeshBounds::RestPose);
    assert_eq!(mesh.norm_scale, 0.5);
    assert_eq!(mesh.norm_offset, [0.0; 3]);
    // The strip is 1.0 tall at rest; the clips bend and lift it, which rest-pose bounds ignore.
    assert!((mesh.target_height - 0.5).abs() < 1.0e-4, "{}", mesh.target_height);
    assert!(mesh.is_animated() && mesh.is_skinned());

    // With scale + keep_origin the bounds only feed target_height: scale and origin are the same
    // as when every sample is measured.
    let full = builder(options).build().unwrap();
    assert_eq!(full.norm_scale.to_bits(), mesh.norm_scale.to_bits());
    assert_eq!(full.norm_offset, mesh.norm_offset);
    assert!(full.target_height > mesh.target_height, "the lift clip raises the animated height");
}

#[test]
fn rest_pose_bounds_ground_by_the_rest_pose() {
    let mesh = builder(MeshImportOptions::target_height(2.0)).rest_pose_bounds().build().unwrap();
    // Height 1.0 at rest scaled to 2.0 (the padding of the box is 1e-5).
    assert!((mesh.norm_scale - 2.0).abs() < 1.0e-3, "{}", mesh.norm_scale);
    assert!(mesh.norm_offset[2].abs() < 1.0e-4);
    let animated = builder(MeshImportOptions::target_height(2.0)).build().unwrap();
    assert!(animated.norm_scale < mesh.norm_scale, "measured over the lift clip the model is taller");
}

#[test]
fn a_skin_without_skinned_parts_is_not_measured_again() {
    let mesh = MeshAsset::finish_full_with_options(
        "rigid",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        bone_nodes(),
        vec![box_part()],
        clips(),
        Vec::new(),
        MeshImportOptions::target_height(1.0),
    );
    let before = finish_fingerprint(&mesh);
    let rigid_skin = MeshSkin { skins: Vec::new(), parts: vec![None], notes: vec!["nothing skinned".into()] };
    let (mesh, poses) = counted(|| mesh.with_skin(rigid_skin).unwrap());
    assert_eq!(poses, 0);
    assert_eq!(finish_fingerprint(&mesh), before);
    assert!(!mesh.needs_refresh());
}

#[test]
fn a_static_mesh_is_posed_once() {
    let (_, poses) =
        counted(|| MeshAsset::finish("static", CoordSpace::GltfYUp, Vec::new(), vec![box_part()], None, 1.0));
    assert_eq!(poses, 1);
}
