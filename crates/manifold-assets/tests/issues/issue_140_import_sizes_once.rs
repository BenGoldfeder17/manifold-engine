//! Issue 140: importing a skinned `.glb` measures its sizing bounds once, with the skin applied
//! (the importer used to size the mesh, attach the skin and size it again).

use crate::meshfin_support::{bend_clip, bone_nodes, box_part, lift_clip, strip_part, strip_skin};
use manifold_assets::gltf_import::load_gltf_bytes_with_report;
use manifold_assets::gltf_mesh::bounds_pose_evaluations;
use manifold_assets::{MeshAsset, MeshImportOptions, NO_MESH_TEX};

/// Each test clip has keys at 0, half and full length, which are among its 25 uniform samples.
const SAMPLES_PER_CLIP: u64 = 25;

fn counted<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let before = bounds_pose_evaluations();
    let out = f();
    (out, bounds_pose_evaluations() - before)
}

fn skinned_glb() -> Vec<u8> {
    let part = strip_part(NO_MESH_TEX);
    let skin = strip_skin(&part, 0);
    MeshAsset::builder("zombie")
        .nodes(bone_nodes())
        .parts(vec![part])
        .animations(vec![bend_clip("bend", 2, 1.2, 1.0), lift_clip("lift", 1, 0.4, 2.0)])
        .skin(skin)
        .build()
        .unwrap()
        .export_glb_bytes()
}

#[test]
fn a_skinned_import_poses_each_sample_once() {
    let glb = skinned_glb();
    let options = MeshImportOptions::target_height(1.5);
    let ((mesh, _), poses) = counted(|| load_gltf_bytes_with_report("zombie", &glb, &options).unwrap());
    assert!(mesh.is_skinned() && mesh.animations.len() == 2);
    assert_eq!(poses, 2 * SAMPLES_PER_CLIP, "one measurement over the two clips");
    assert!(!mesh.needs_refresh());

    // The single measurement gives what the two-step route gives.
    let mut two_step = mesh.clone();
    let skin = two_step.skin.take().unwrap();
    two_step.refresh().unwrap();
    let unskinned = two_step.clone();
    let two_step = two_step.with_skin(skin).unwrap();
    assert_eq!(mesh.norm_offset.map(f32::to_bits), two_step.norm_offset.map(f32::to_bits));
    assert_eq!(mesh.norm_scale.to_bits(), two_step.norm_scale.to_bits());
    assert_eq!(mesh.target_height.to_bits(), two_step.target_height.to_bits());
    // The skin moves the strip: the same mesh sized without its skin comes out differently, so
    // the comparison above is not trivially true.
    assert_ne!(
        (unskinned.norm_scale.to_bits(), unskinned.norm_offset.map(f32::to_bits)),
        (mesh.norm_scale.to_bits(), mesh.norm_offset.map(f32::to_bits)),
        "sizing without the skin must differ for this test to prove anything"
    );
    assert!((mesh.target_height - 1.5).abs() < 1.0e-6);
}

#[test]
fn an_unskinned_import_still_poses_each_sample_once() {
    let glb = MeshAsset::builder("crate")
        .nodes(bone_nodes())
        .parts(vec![box_part()])
        .animations(vec![lift_clip("lift", 1, 0.4, 2.0)])
        .build()
        .unwrap()
        .export_glb_bytes();
    let ((mesh, _), poses) =
        counted(|| load_gltf_bytes_with_report("crate", &glb, &MeshImportOptions::target_height(1.0)).unwrap());
    assert!(!mesh.is_skinned());
    assert_eq!(poses, SAMPLES_PER_CLIP);
}
