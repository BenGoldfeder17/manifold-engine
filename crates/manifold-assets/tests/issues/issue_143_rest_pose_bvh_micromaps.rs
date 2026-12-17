//! Issue 143 follow-up: `MeshAsset::rest_pose_bvh` gives the same kind of BVH for a static and
//! for an animated mesh: rest-pose triangles that carry opacity micromaps.

use manifold_assets::math::QUAT_IDENTITY;
use manifold_assets::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, MESH_TEX_SIZE, MeshAsset, MeshImportOptions, MeshNode,
    PartBuilder,
};

/// A cut-out card whose texture is transparent everywhere, so every sub-triangle of its
/// micromaps is classified (a word that is not zero).
fn card(animated: bool) -> MeshAsset {
    let side = MESH_TEX_SIZE as usize;
    let tex: Vec<u8> = (0..side * side).flat_map(|_| [255u8, 255, 255, 0]).collect();
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], QUAT_IDENTITY, [1.0; 3]),
        MeshNode::from_trs("leaf", Some(0), [0.0, 0.0, 0.5], QUAT_IDENTITY, [1.0; 3]),
    ];
    let mut pb = PartBuilder::new(1);
    pb.set_texture(0);
    pb.set_alpha_cutoff(0.5);
    pb.add_quad(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [0.0, -1.0, 0.0],
        [1.0; 4],
        0.5,
        0.0,
    );
    let clips = if animated {
        // The clip holds the leaf away from its rest position, so clip 0 is not the rest pose.
        let ch = AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![[0.0, 0.0, 2.0]; 2]));
        vec![AnimationClip::named("lift", 1.0, vec![ch])]
    } else {
        Vec::new()
    };
    MeshAsset::finish_full_with_options(
        "card",
        "test",
        "",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        clips,
        vec![tex],
        MeshImportOptions::scale(1.0).keep_origin(),
    )
}

fn words(bvh: &manifold_assets::BuiltBvh) -> Vec<u32> {
    let mut w: Vec<u32> = bvh.tris.iter().map(|t| t.uv2[2].to_bits()).collect();
    w.sort_unstable();
    w
}

#[test]
fn rest_pose_bvh_carries_micromaps_for_static_and_animated_meshes() {
    let fixed = card(false);
    let moving = card(true);
    assert!(!fixed.is_animated() && moving.is_animated());

    let a = fixed.rest_pose_bvh();
    let b = moving.rest_pose_bvh();
    assert_eq!(a.tris.len(), 2);
    assert_eq!(b.tris.len(), 2);
    // Every sub-triangle is "transparent" (2), never "unknown" (0).
    assert!(words(&a).iter().all(|w| *w == 0xAAAA_AAAA), "{:x?}", words(&a));
    assert_eq!(words(&a), words(&b), "animated rest pose BVH differs in its micromaps");

    // It is the rest pose (z = 0.5..1.5), not clip 0 (z = 2..3), with the same bounds as the
    // static mesh.
    assert_eq!(a.aabb_min, b.aabb_min);
    assert_eq!(a.aabb_max, b.aabb_max);
    assert!((b.aabb_min[2] - 0.5).abs() < 1e-3 && (b.aabb_max[2] - 1.5).abs() < 1e-3, "{:?}", (b.aabb_min, b.aabb_max));
    // The cached field of the animated mesh is still clip 0 at time 0, without micromaps.
    assert!((moving.rest_bvh.aabb_min[2] - 2.0).abs() < 1e-3);
    assert!(moving.rest_bvh.tris.iter().all(|t| t.uv2[2].to_bits() == 0));
    // `rest_triangles` itself stays free of micromaps, as documented.
    assert!(moving.rest_triangles().iter().all(|t| t.uv2[2].to_bits() == 0));
}
