//! Issue 139: clips added to a finished mesh refresh its sizing and rest BVH, and a mesh whose
//! clips were pushed by hand is caught by the registry.

mod meshfin_support;

use manifold_assets::bvh::build_bvh;
use manifold_assets::{AnimationClip, AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, NO_MESH_TEX};
use meshfin_support::{bend_clip, bone_nodes, box_part, finish_fingerprint, lift_clip, strip_part, strip_skin};

fn finished(id: &str, clips: Vec<AnimationClip>) -> MeshAsset {
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        bone_nodes(),
        vec![box_part()],
        clips,
        Vec::new(),
        MeshImportOptions::target_height(1.0),
    )
}

fn skinned(clips: Vec<AnimationClip>) -> MeshAsset {
    let part = strip_part(NO_MESH_TEX);
    let skin = strip_skin(&part, 0);
    MeshAsset::builder("bendy")
        .options(MeshImportOptions::target_height(1.0))
        .nodes(bone_nodes())
        .parts(vec![part])
        .animations(clips)
        .skin(skin)
        .build()
        .unwrap()
}

fn tri_bytes(m: &MeshAsset) -> Vec<u8> {
    bytemuck::cast_slice(&m.rest_bvh.tris).to_vec()
}

#[test]
fn add_animation_gives_the_mesh_finished_with_the_clip() {
    // The clip lifts the box 3 units: the animated bounds are four times as tall.
    let with_clip = finished("lifted", vec![lift_clip("lift", 0, 3.0, 1.0)]);
    let mut later = finished("lifted", Vec::new());
    let stale = finish_fingerprint(&later);
    assert_eq!(later.add_animation(lift_clip("lift", 0, 3.0, 1.0)), 0);
    assert_ne!(finish_fingerprint(&later), stale, "the sizing and rest BVH must follow the new clip");
    assert_eq!(finish_fingerprint(&later), finish_fingerprint(&with_clip));
    assert!((later.norm_scale - 0.25).abs() < 1.0e-3, "{}", later.norm_scale);
    assert!(!later.needs_refresh());
}

#[test]
fn several_clips_are_added_with_one_refresh_and_unnamed_ones_get_names() {
    let clips = || {
        vec![
            lift_clip("lift", 0, 3.0, 1.0),
            AnimationClip::new(2.0, lift_clip("", 1, 1.0, 2.0).channels),
        ]
    };
    let mut mesh = finished("multi", vec![lift_clip("first", 0, 0.5, 1.0)]);
    let before = manifold_assets::gltf_mesh::bounds_pose_evaluations();
    assert_eq!(mesh.add_animations(clips()), 1..3);
    let poses = manifold_assets::gltf_mesh::bounds_pose_evaluations() - before;
    assert_eq!(poses, 3 * 25, "three clips, each sample posed once");
    assert_eq!(mesh.clip_name(2), Some("clip2"));
    assert_eq!(mesh.clip_index("lift"), Some(1));

    let mut all = vec![lift_clip("first", 0, 0.5, 1.0)];
    all.extend(clips());
    assert_eq!(finish_fingerprint(&mesh), finish_fingerprint(&finished("multi", all.clone())));

    let mut replaced = finished("multi", Vec::new());
    replaced.set_animations(all.clone());
    assert_eq!(finish_fingerprint(&replaced), finish_fingerprint(&finished("multi", all)));
}

#[test]
fn refresh_follows_edits_made_by_hand() {
    let mut mesh = finished("by_hand", Vec::new());
    assert!(!mesh.needs_refresh());
    mesh.animations.push(lift_clip("", 0, 3.0, 1.0));
    assert!(mesh.needs_refresh());
    mesh.refresh();
    assert!(!mesh.needs_refresh());
    assert_eq!(mesh.clip_name(0), Some("clip0"));
    assert_eq!(finish_fingerprint(&mesh), finish_fingerprint(&finished("by_hand", vec![lift_clip("", 0, 3.0, 1.0)])));

    // Node links are rebuilt too: re-parenting the box's node under the lifted one moves the box.
    let mut mesh = finished("relinked", vec![lift_clip("lift", 1, 3.0, 1.0)]);
    let unaffected = mesh.norm_scale;
    mesh.nodes[0].parent = Some(1);
    mesh.nodes[1].parent = None;
    mesh.refresh();
    assert_eq!(mesh.roots, vec![1]);
    assert_eq!(mesh.nodes[1].children, vec![0, 2]);
    assert!(mesh.norm_scale < unaffected * 0.5, "the box now rides the lifted node");
}

#[test]
fn the_registry_rebuilds_the_rest_bvh_of_a_mesh_with_pushed_clips_and_warns() {
    let mut mesh = skinned(Vec::new());
    let (scale, offset) = (mesh.norm_scale, mesh.norm_offset);
    let static_bvh = tri_bytes(&mesh);
    // Clip 0 bends the strip already at its first key, so the old rest BVH is the wrong pose.
    let mut bend = bend_clip("bend", 2, 1.2, 1.0);
    if let manifold_assets::ChannelValues::Rotation(keys) = &mut bend.channels[0].values {
        keys[0] = keys[1];
    }
    mesh.animations.push(bend);
    assert!(mesh.needs_refresh());
    assert_eq!(tri_bytes(&mesh), static_bvh, "nothing rebuilt it yet");

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh, false).unwrap();
    let stored = reg.mesh("bendy").unwrap();
    let expected = build_bvh(&stored.posed_triangles(0, 0.0));
    assert_eq!(tri_bytes(stored), bytemuck::cast_slice::<_, u8>(&expected.tris).to_vec());
    assert_ne!(tri_bytes(stored), static_bvh);
    // The size is left alone and the game is told.
    assert_eq!((stored.norm_scale, stored.norm_offset), (scale, offset));
    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
    assert!(reg.warnings[0].contains("mesh 'bendy'") && reg.warnings[0].contains("refresh"), "{:?}", reg.warnings);

    // Clips added through the API need no warning.
    let mut mesh = skinned(Vec::new());
    mesh.id = "bendy_ok".into();
    mesh.add_animation(bend_clip("bend", 2, 1.2, 1.0));
    reg.add_mesh(mesh, false).unwrap();
    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
}

#[test]
fn a_skinned_mesh_refits_inside_its_boxes_after_clips_are_added() {
    let mut mesh = skinned(Vec::new());
    mesh.add_animations([bend_clip("bend", 2, 1.4, 1.0), lift_clip("lift", 1, 0.8, 2.0)]);
    assert_eq!(finish_fingerprint(&mesh), {
        let all = vec![bend_clip("bend", 2, 1.4, 1.0), lift_clip("lift", 1, 0.8, 2.0)];
        finish_fingerprint(&skinned(all))
    });
    for clip in 0..2 {
        for step in 0..8 {
            let t = step as f32 * 0.21;
            let bvh = mesh.pose_bvh_clip(clip, t);
            assert_eq!(bvh.tris.len(), 4);
            for tri in mesh.posed_triangles(clip, t) {
                let (lo, hi) = tri.aabb();
                for a in 0..3 {
                    assert!(
                        lo[a] >= bvh.aabb_min[a] - 1.0e-4 && hi[a] <= bvh.aabb_max[a] + 1.0e-4,
                        "clip {clip} t {t}"
                    );
                }
            }
        }
    }
}
