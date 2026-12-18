//! Issue 139: clips added to a finished mesh refresh its sizing and rest BVH, and a mesh whose
//! clips were pushed by hand is caught by the registry.

use crate::meshfin_support::{bend_clip, bone_nodes, box_part, finish_fingerprint, lift_clip, strip_part, strip_skin};
use manifold_assets::bvh::build_bvh;
use manifold_assets::{AnimationClip, AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, NO_MESH_TEX};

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
    assert_eq!(later.add_animation(lift_clip("lift", 0, 3.0, 1.0)), Ok(0));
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
    assert_eq!(mesh.add_animations(clips()), Ok(1..3));
    let poses = manifold_assets::gltf_mesh::bounds_pose_evaluations() - before;
    assert_eq!(poses, 3 * 25, "three clips, each sample posed once");
    assert_eq!(mesh.clip_name(2), Some("clip2"));
    assert_eq!(mesh.clip_index("lift"), Some(1));

    let mut all = vec![lift_clip("first", 0, 0.5, 1.0)];
    all.extend(clips());
    assert_eq!(finish_fingerprint(&mesh), finish_fingerprint(&finished("multi", all.clone())));

    let mut replaced = finished("multi", Vec::new());
    replaced.set_animations(all.clone()).unwrap();
    assert_eq!(finish_fingerprint(&replaced), finish_fingerprint(&finished("multi", all)));
}

#[test]
fn refresh_follows_edits_made_by_hand() {
    let mut mesh = finished("by_hand", Vec::new());
    assert!(!mesh.needs_refresh());
    mesh.animations.push(lift_clip("", 0, 3.0, 1.0));
    assert!(mesh.needs_refresh());
    mesh.refresh().unwrap();
    assert!(!mesh.needs_refresh());
    assert_eq!(mesh.clip_name(0), Some("clip0"));
    assert_eq!(finish_fingerprint(&mesh), finish_fingerprint(&finished("by_hand", vec![lift_clip("", 0, 3.0, 1.0)])));

    // Node links are rebuilt too: re-parenting the box's node under the lifted one moves the box.
    let mut mesh = finished("relinked", vec![lift_clip("lift", 1, 3.0, 1.0)]);
    let unaffected = mesh.norm_scale;
    mesh.nodes[0].parent = Some(1);
    mesh.nodes[1].parent = None;
    mesh.refresh().unwrap();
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
    mesh.add_animation(bend_clip("bend", 2, 1.2, 1.0)).unwrap();
    reg.add_mesh(mesh, false).unwrap();
    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
}

#[test]
fn a_skinned_mesh_refits_inside_its_boxes_after_clips_are_added() {
    let mut mesh = skinned(Vec::new());
    mesh.add_animations([bend_clip("bend", 2, 1.4, 1.0), lift_clip("lift", 1, 0.8, 2.0)]).unwrap();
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

/// A bend clip that is already bent at its first key, so it shows in the rest pose.
fn bent_at_rest(angle: f32) -> AnimationClip {
    let mut clip = bend_clip("bend", 2, angle, 1.0);
    if let manifold_assets::ChannelValues::Rotation(keys) = &mut clip.channels[0].values {
        keys[0] = keys[1];
    }
    clip
}

#[test]
fn a_clip_replaced_by_one_with_the_same_timing_but_other_poses_needs_a_refresh() {
    let mut mesh = skinned(vec![bent_at_rest(0.3)]);
    assert!(!mesh.needs_refresh());
    let before = tri_bytes(&mesh);
    // Same duration, nodes and key times; only the rotations differ.
    mesh.animations[0] = bent_at_rest(1.2);
    assert!(mesh.needs_refresh(), "key values count");
    assert_eq!(tri_bytes(&mesh), before, "nothing rebuilt it yet");

    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh.clone(), false).unwrap();
    let stored = reg.mesh("bendy").unwrap();
    let expected = build_bvh(&stored.posed_triangles(0, 0.0));
    assert_eq!(tri_bytes(stored), bytemuck::cast_slice::<_, u8>(&expected.tris).to_vec());
    assert_ne!(tri_bytes(stored), before, "the rest BVH follows the new poses");
    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
    assert!(reg.warnings[0].contains("mesh 'bendy'") && reg.warnings[0].contains("refresh"), "{:?}", reg.warnings);

    // Refreshing clears it, and the same keys do not trip it.
    mesh.refresh().unwrap();
    assert!(!mesh.needs_refresh());
    mesh.animations[0] = bent_at_rest(1.2);
    assert!(!mesh.needs_refresh(), "an equal clip is not a change");
}

/// An edit that breaks a skin.
type SkinEdit = fn(&mut manifold_assets::MeshSkin);

#[test]
fn refresh_and_add_animation_return_an_error_for_a_bad_hand_written_skin() {
    let base = skinned(vec![bend_clip("bend", 2, 1.2, 1.0)]);
    let fingerprint = finish_fingerprint(&base);
    let break_it: [(&str, SkinEdit); 4] = [
        ("joints of a part shorter than its vertices", |s| {
            s.parts[0].as_mut().unwrap().joints.pop();
        }),
        ("a joint past the skin's joints", |s| s.parts[0].as_mut().unwrap().joints[3][0] = 9),
        ("a negative weight", |s| s.parts[0].as_mut().unwrap().weights[2][0] = -0.5),
        ("more part entries than parts", |s| s.parts.push(None)),
    ];
    for (what, edit) in break_it {
        let mut mesh = base.clone();
        edit(mesh.skin.as_mut().unwrap());
        let skin_before = mesh.skin.clone();
        let err = mesh.refresh().expect_err(what);
        assert!(err.contains("mesh 'bendy'"), "{what}: {err}");
        assert_eq!(finish_fingerprint(&mesh), fingerprint, "{what}: the mesh is left as it was");
        assert!(mesh.add_animation(lift_clip("lift", 1, 0.5, 1.0)).is_err(), "{what}");
        assert!(mesh.add_animations([lift_clip("lift", 1, 0.5, 1.0)]).is_err(), "{what}");
        assert!(mesh.set_animations(Vec::new()).is_err(), "{what}");
        assert_eq!(mesh.animations.len(), 1, "{what}: no clip was added or dropped");
        assert_eq!(mesh.skin, skin_before);
    }
    // A shorter parts list is fine: the missing parts are posed by their node.
    let mut mesh = base.clone();
    mesh.parts.push(box_part());
    mesh.refresh().unwrap();
}

#[test]
fn a_rigid_part_added_to_a_skinned_mesh_after_with_skin_still_registers_and_poses_by_its_node() {
    // The game builds the skinned mesh, then pushes a rigid weapon part (no skin entry).
    let mut mesh = skinned(vec![bend_clip("bend", 2, 1.2, 1.0)]);
    let mut weapon = box_part();
    weapon.node_idx = 2;
    mesh.parts.push(weapon);
    assert!(mesh.validate().is_ok(), "{:?}", mesh.validate());
    mesh.refresh().unwrap();
    // The weapon (the last 12 triangles) is posed rigidly by its node (the upper bone): its
    // corners are the node's world matrix applied to its rest vertices, then normalised.
    let (rest, bent) = (mesh.posed_triangles(0, 0.0), mesh.posed_triangles(0, 0.5));
    let weapon_part = mesh.parts.len() - 1;
    let weapon_tris = mesh.parts[weapon_part].tris.len();
    let expected = |time: f32| -> Vec<[f32; 3]> {
        let world = mesh.node_world_matrices(Some(0), time)[2];
        mesh.parts[weapon_part]
            .tris
            .iter()
            .flat_map(|t| t.indices)
            .map(|i| {
                let p = manifold_assets::math::mat4_transform_point(
                    &world,
                    mesh.parts[weapon_part].vertices[i as usize].pos,
                );
                [0, 1, 2].map(|k| (p[k] + mesh.norm_offset[k]) * mesh.norm_scale)
            })
            .collect()
    };
    let weapon_corners = |tris: &[manifold_assets::GpuMeshTri]| -> Vec<[f32; 3]> {
        tris[tris.len() - weapon_tris..]
            .iter()
            .flat_map(|t| {
                let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
                [t.v0, add(t.v0, t.e1), add(t.v0, t.e2)]
            })
            .collect()
    };
    for (tris, time) in [(&rest, 0.0), (&bent, 0.5)] {
        let (got, want) = (weapon_corners(tris), expected(time));
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((0..3).all(|k| (g[k] - w[k]).abs() < 1.0e-4), "t={time}: posed {g:?}, node transform gives {w:?}");
        }
    }
    assert_ne!(
        weapon_corners(&rest).iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
        weapon_corners(&bent).iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "the weapon moves with the upper bone"
    );
    // The skinned strip moves too.
    assert_ne!(
        bytemuck::cast_slice::<_, u8>(&rest[..4]),
        bytemuck::cast_slice::<_, u8>(&bent[..4]),
        "the skinned strip moves with its clip"
    );
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(mesh.clone(), false).unwrap();
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);

    // A skin list longer than the parts, and the exact checks of `with_skin`, still refuse.
    let mut longer = mesh.clone();
    longer.skin.as_mut().unwrap().parts.extend([None, None]);
    let err = AssetRegistry::empty().add_mesh(longer, false).unwrap_err();
    assert!(err.contains("skin.parts has"), "{err}");
    let skin = mesh.skin.clone().unwrap();
    let err = mesh.with_skin(skin).unwrap_err();
    assert!(err.contains("skin.parts has 1 entries but mesh has 2 parts"), "{err}");
}

#[test]
fn a_skin_that_moves_no_vertex_does_not_make_a_stale_mesh_current() {
    let rigid_only = || manifold_assets::MeshSkin { skins: Vec::new(), parts: vec![None], notes: Vec::new() };
    let mut stale = finished("stale", Vec::new());
    stale.animations.push(lift_clip("lift", 0, 3.0, 1.0));
    assert!(stale.needs_refresh());
    let stale = stale.with_skin(rigid_only()).unwrap();
    assert!(stale.needs_refresh(), "its sizing still comes from the old clips");

    let current = finished("current", vec![lift_clip("lift", 0, 3.0, 1.0)]).with_skin(rigid_only()).unwrap();
    assert!(!current.needs_refresh());
}
