//! Issue 44: a game draws meshes without actors through `GameSession::extra_meshes`, a plain
//! per-frame list the session draws but never changes or saves in checkpoints.

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, INST_FLAG_PORTAL_DUP, MeshAsset,
    MeshGpuFrame, MeshNode, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, LevelMeta, Plane, Pose};
use manifold_gameplay::{ExtraMesh, GameSession, PlayerInput, ViewVisibility};

const DT: f32 = 1.0 / 60.0;

/// A 0.2-cell box made in the test.
fn registry() -> AssetRegistry {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let block = MeshAsset::finish_full(
        "test_block",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        1.0,
    );
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(block, false).unwrap();
    reg
}

/// A session on an open 4 x 4 room with no actors or NPCs, and the room's cells `cells[y][x]`.
fn session() -> (GameSession, Vec<Vec<CellId>>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(4, 4, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let cells = (0..4).map(|y| (0..4).map(|x| r.at(x, y)).collect()).collect();
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let s = GameSession::new(world, registry(), PostProfile::CleanModern);
    assert!(s.actors.is_empty() && s.npcs.is_empty());
    (s, cells)
}

fn block_at(cell: CellId) -> ExtraMesh {
    ExtraMesh { mesh_id: "test_block".into(), pose: Pose::new(cell, 0.5, 0.5, 0.4), ..ExtraMesh::default() }
}

/// Cells of the frame's own-cell (not portal copy) instances, in order.
fn pivot_cells(frame: &MeshGpuFrame) -> Vec<CellId> {
    frame.instances.iter().filter(|i| i.meta[2] & INST_FLAG_PORTAL_DUP == 0).map(|i| i.cell).collect()
}

#[test]
fn extra_meshes_are_drawn_without_actors() {
    let (mut s, cells) = session();
    assert!(s.extra_meshes.is_empty(), "a new session has no extra meshes");
    assert!(s.build_visual_entities().0.instances.is_empty());

    let wanted = [cells[1][1], cells[2][3], cells[3][0]];
    s.extra_meshes = wanted.iter().map(|&c| block_at(c)).collect();
    // An unknown mesh id is skipped.
    s.extra_meshes.insert(1, ExtraMesh { mesh_id: "no_such_mesh".into(), ..block_at(cells[0][2]) });
    // An absolute height lands exactly there, not above this cell's raised floor.
    s.world.cell_mut(cells[2][2]).floor = Plane::flat(0.3);
    s.extra_meshes.push(ExtraMesh { z: 0.7, absolute_z: true, ..block_at(cells[2][2]) });

    let (frame, _) = s.build_visual_entities();
    assert!(frame.instances.len() >= 3, "{} instances", frame.instances.len());
    let mut expect = wanted.to_vec();
    expect.push(cells[2][2]);
    assert_eq!(pivot_cells(&frame), expect, "one instance per known mesh, in list order");
    let last = frame.instances.iter().rfind(|i| i.meta[2] & INST_FLAG_PORTAL_DUP == 0).unwrap();
    // Upright and unscaled: local z = chart z - 0.7 (it would be - 1.0 above the floor).
    assert!((last.c2l_row2[3] + 0.7).abs() < 1e-5, "absolute height: c2l row 2 = {:?}", last.c2l_row2);

    let before = s.extra_meshes.clone();
    for _ in 0..30 {
        let _ = s.step(&PlayerInput::default(), DT);
    }
    assert_eq!(s.extra_meshes, before, "the session does not change the list");
    assert_eq!(pivot_cells(&s.build_visual_entities().0), expect);
}

#[test]
fn view_visibility_is_respected() {
    let (mut s, cells) = session();
    let guest = s.add_guest(Pose::new(cells[0][1], 0.5, 0.5, 0.0)).expect("guest");
    assert_eq!(guest, 1);
    s.extra_meshes = vec![
        ExtraMesh { view_visibility: ViewVisibility::HiddenIn(1), ..block_at(cells[1][1]) },
        block_at(cells[2][2]),
        ExtraMesh { view_visibility: ViewVisibility::OnlyIn(1), ..block_at(cells[3][3]) },
    ];
    assert_eq!(pivot_cells(&s.build_visual_entities_for_view(0).0), vec![cells[1][1], cells[2][2]]);
    let view1 = s.build_visual_entities_for_view(1).0;
    assert_eq!(pivot_cells(&view1), vec![cells[2][2], cells[3][3]]);
    assert!(view1.instances.iter().all(|i| i.cell != cells[1][1]), "hidden in view 1, copies too");
}

#[test]
fn remove_guest_shifts_extra_mesh_visibility() {
    let (mut s, cells) = session();
    assert_eq!(s.add_guest(Pose::new(cells[0][1], 0.5, 0.5, 0.0)).unwrap(), 1);
    assert_eq!(s.add_guest(Pose::new(cells[0][2], 0.5, 0.5, 0.0)).unwrap(), 2);
    s.extra_meshes = vec![
        ExtraMesh { view_visibility: ViewVisibility::OnlyIn(1), ..block_at(cells[1][1]) },
        ExtraMesh { view_visibility: ViewVisibility::OnlyIn(2), ..block_at(cells[2][2]) },
        ExtraMesh { view_visibility: ViewVisibility::HiddenIn(2), ..block_at(cells[3][3]) },
    ];

    assert!(s.remove_guest(1).is_some());
    assert_eq!(s.extra_meshes[0].view_visibility, ViewVisibility::All);
    assert_eq!(s.extra_meshes[1].view_visibility, ViewVisibility::OnlyIn(1));
    assert_eq!(s.extra_meshes[2].view_visibility, ViewVisibility::HiddenIn(1));

    // Former guest 2 is now player 1: it sees the formerly OnlyIn(2) mesh and not HiddenIn(2).
    assert_eq!(pivot_cells(&s.build_visual_entities_for_view(0).0), vec![cells[1][1], cells[3][3]]);
    assert_eq!(pivot_cells(&s.build_visual_entities_for_view(1).0), vec![cells[1][1], cells[2][2]]);
}

#[test]
fn unknown_names_are_reported_once() {
    let (mut s, cells) = session();
    s.extra_meshes = vec![
        ExtraMesh { mesh_id: "kerb_red".into(), ..block_at(cells[1][1]) },
        block_at(cells[2][2]),
        ExtraMesh { mesh_id: "kerb_red".into(), ..block_at(cells[3][3]) },
        ExtraMesh { anim_clip: Some("wobble".into()), ..block_at(cells[0][3]) },
    ];
    let before = s.setup_warnings.len();
    for _ in 0..10 {
        let _ = s.step(&PlayerInput::default(), DT);
    }
    let new = &s.setup_warnings[before..];
    assert_eq!(new.iter().filter(|w| w.contains("'kerb_red'")).count(), 1, "one warning per unknown mesh id: {new:?}");
    assert_eq!(new.iter().filter(|w| w.contains("'wobble'")).count(), 1, "one warning per unknown clip: {new:?}");
    assert_eq!(new.len(), 2, "{new:?}");
    // The unknown mesh is still not drawn; the others are.
    assert_eq!(pivot_cells(&s.build_visual_entities().0), vec![cells[2][2], cells[0][3]]);

    // A new unknown id is reported at the next step, the old one not again.
    s.extra_meshes.push(ExtraMesh { mesh_id: "kerb_blue".into(), ..block_at(cells[1][2]) });
    for _ in 0..5 {
        let _ = s.step(&PlayerInput::default(), DT);
    }
    let new = &s.setup_warnings[before..];
    assert_eq!(new.len(), 3, "{new:?}");
    assert!(new[2].contains("'kerb_blue'"), "{new:?}");
}

/// A box on a child node; clip "lift" holds it 0.5 up, clip "slide" moves it from 0 to 0.6
/// along +X over 1 second.
fn two_clip_mesh() -> MeshAsset {
    let mut pb = PartBuilder::new(1);
    pb.add_box([-0.25, -0.25, 0.0], [0.25, 0.25, 0.5], [1.0; 4], 0.5, 0.0);
    let id = [0.0, 0.0, 0.0, 1.0];
    let nodes = vec![
        MeshNode::from_trs("root", None, [0.0; 3], id, [1.0; 3]),
        MeshNode::from_trs("body", Some(0), [0.0; 3], id, [1.0; 3]),
    ];
    let clip = |name: &str, a: [f32; 3], b: [f32; 3]| {
        AnimationClip::named(
            name,
            1.0,
            vec![AnimChannel::linear(1, vec![0.0, 1.0], ChannelValues::Translation(vec![a, b]))],
        )
    };
    let clips = vec![
        clip("lift", [0.0, 0.0, 0.5], [0.0, 0.0, 0.5]),
        clip("slide", [0.0; 3], [0.6, 0.0, 0.0]),
    ];
    MeshAsset::finish_full(
        "two_clip",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        clips,
        vec![],
        1.0,
    )
}

#[test]
fn animation_reaches_the_frame() {
    let (mut s, cells) = session();
    s.assets.add_mesh(two_clip_mesh(), false).unwrap();
    let mesh = s.assets.mesh("two_clip").unwrap();
    assert_eq!(mesh.clip_index("slide"), Some(1));
    let (clip, t) = (1, 0.3);
    let want = mesh.pose_bvh_clip(clip, t).tris;
    // The pose depends on both the clip and the time, so dropping either would show.
    assert_ne!(want, mesh.pose_bvh_clip(0, t).tris);
    assert_ne!(want, mesh.pose_bvh_clip(clip, 0.0).tris);

    s.extra_meshes = vec![ExtraMesh {
        mesh_id: "two_clip".into(),
        pose: Pose::new(cells[1][1], 0.5, 0.5, 0.0),
        anim_clip: Some("slide".into()),
        anim_time: t,
        ..ExtraMesh::default()
    }];
    let (frame, _) = s.build_visual_entities();
    let inst = frame.instances.first().expect("an instance");
    let got = frame.tri_slice(inst.meta[3], want.len() as u32);
    assert!(got == Some(&want[..]), "the frame's triangles are not clip 'slide' at {t} s");
}

#[test]
fn not_saved_in_checkpoints() {
    let (mut s, cells) = session();
    s.extra_meshes = vec![block_at(cells[1][1])];
    let state = s.capture_state();

    // Changed after the snapshot: restoring keeps the game's current list.
    let now = vec![block_at(cells[2][2]), ExtraMesh { scale: 1.5, ..block_at(cells[3][1]) }];
    s.extra_meshes = now.clone();
    s.restore_state(&state);
    assert_eq!(s.extra_meshes, now);

    s.extra_meshes.clear();
    s.restore_state(&state);
    assert!(s.extra_meshes.is_empty(), "a checkpoint does not bring the list back");
}

#[test]
fn motion_key_flows_to_mesh_gpu_frame() {
    let (mut s, cells) = session();
    s.extra_meshes = vec![
        ExtraMesh { motion_key: 0, ..block_at(cells[1][1]) },
        ExtraMesh { motion_key: 12345, ..block_at(cells[2][2]) },
    ];
    let (frame, _) = s.build_visual_entities();
    assert_eq!(frame.instance_motion_keys.len(), frame.instances.len());
    assert!(frame.instance_motion_keys.contains(&0));
    assert!(frame.instance_motion_keys.contains(&12345));
}
