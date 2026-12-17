//! Issue 98: `ExtraMesh` entries can be culled by distance from the view's camera and can name
//! their mesh and clip without owned strings.

use manifold_assets::{
    AnimChannel, AnimationClip, AssetRegistry, ChannelValues, CoordSpace, INST_FLAG_PORTAL_DUP, MeshAsset,
    MeshGpuFrame, MeshNode, PartBuilder,
};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Pose};
use manifold_gameplay::{ExtraMesh, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

fn block() -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.1, -0.1, 0.0], [0.1, 0.1, 0.2], [0.8, 0.3, 0.2, 1.0], 0.6, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full(
        "block",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        1.0,
    )
}

/// A box on a child node with clips "lift" and "slide".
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

fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(block(), false).unwrap();
    reg.add_mesh(two_clip_mesh(), false).unwrap();
    reg
}

/// Two 20 x 1 corridors, the east end of the first glued to the west end of the second; the
/// player stands at the west end of the first. `cells[i]` is `i` cells east of the player.
fn corridor_session() -> (GameSession, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(20, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let c = b.euclidean_room(20, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.link(a.at(19, 0), 0, c.at(0, 0), 2, EdgeKind::Open);
    let cells: Vec<CellId> = (0..20).map(|x| a.at(x, 0)).chain((0..20).map(|x| c.at(x, 0))).collect();
    let world = b.finish(LevelMeta { spawn: Pose::new(cells[0], 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (GameSession::new(world, registry(), PostProfile::CleanModern), cells)
}

fn at(cell: CellId) -> ExtraMesh {
    ExtraMesh { mesh_id: "block".into(), pose: Pose::new(cell, 0.5, 0.5, 0.0), ..ExtraMesh::default() }
}

fn pivot_cells(frame: &MeshGpuFrame) -> Vec<CellId> {
    frame.instances.iter().filter(|i| i.meta[2] & INST_FLAG_PORTAL_DUP == 0).map(|i| i.cell).collect()
}

#[test]
fn without_a_cull_distance_every_entry_is_drawn() {
    let (mut s, cells) = corridor_session();
    s.extra_meshes = cells.iter().map(|&c| at(c)).collect();
    assert_eq!(ExtraMesh::default().cull_distance, 0.0);
    assert_eq!(pivot_cells(&s.build_visual_entities().0), cells, "all 40, as before");
    assert_eq!(s.last_extra_meshes_culled(), 0);
}

#[test]
fn entries_beyond_their_cull_distance_are_not_drawn() {
    let (mut s, cells) = corridor_session();
    // Entry i is i cells from the camera; each has its own distance.
    s.extra_meshes = cells.iter().map(|&c| ExtraMesh { cull_distance: 12.25, ..at(c) }).collect();
    s.extra_meshes[30].cull_distance = 35.0; // far, but allowed farther
    s.extra_meshes[5].cull_distance = 3.0; // near, but allowed less
    s.extra_meshes[39].cull_distance = 0.0; // never culled
    let mut want: Vec<CellId> = (0..=12).filter(|&i| i != 5).map(|i| cells[i]).collect();
    want.extend([cells[30], cells[39]]);
    assert_eq!(pivot_cells(&s.build_visual_entities().0), want);
    assert_eq!(s.last_extra_meshes_culled(), 40 - want.len());

    // The distance follows the camera: after the player walks 10 cells east, entries 0..=22 are
    // within 12.25 cells.
    s.player.pose = Pose::new(cells[10], 0.5, 0.5, 0.0);
    let drawn = pivot_cells(&s.build_visual_entities().0);
    assert!(drawn.contains(&cells[0]) && drawn.contains(&cells[22]) && !drawn.contains(&cells[23]), "{drawn:?}");
    // Stepping the session leaves the list alone.
    let before = s.extra_meshes.clone();
    let _ = s.step(&PlayerInput::default(), DT);
    assert_eq!(s.extra_meshes, before);
}

/// Cell 25 lies in the second corridor: its distance is measured through the glued edge.
#[test]
fn distance_is_measured_through_portals() {
    let (mut s, cells) = corridor_session();
    s.extra_meshes = vec![ExtraMesh { cull_distance: 24.0, ..at(cells[25]) }];
    assert!(s.build_visual_entities().0.instances.is_empty(), "25 cells away through the portal");
    assert_eq!(s.last_extra_meshes_culled(), 1);
    s.extra_meshes[0].cull_distance = 26.0;
    assert_eq!(pivot_cells(&s.build_visual_entities().0), vec![cells[25]]);

    let table = s.view_distances(0, 30.0).expect("player 0 has a view");
    let d = table.distance(&Pose::new(cells[25], 0.5, 0.5, 0.0)).expect("within range");
    assert!((d - 25.0).abs() < 1.0e-3, "distance {d}");
    assert_eq!(table.distance(&Pose::new(cells[39], 0.5, 0.5, 0.0)), None, "39 cells is beyond the 30-cell table");
    assert!(s.view_distances(7, 30.0).is_none(), "no such view");
}

#[test]
fn a_handle_draws_the_same_instances_as_the_id() {
    let (mut s, cells) = corridor_session();
    let handle = s.assets.mesh_handle("block").expect("the mesh is registered");
    assert_eq!(handle.index(), s.assets.mesh_index("block").unwrap() as usize);
    assert!(s.assets.mesh_handle("no_such_mesh").is_none());

    s.extra_meshes = vec![at(cells[3]), at(cells[7])];
    let by_id = s.build_visual_entities().0;
    s.extra_meshes = vec![
        ExtraMesh::with_handle(handle, Pose::new(cells[3], 0.5, 0.5, 0.0)),
        ExtraMesh::with_handle(handle, Pose::new(cells[7], 0.5, 0.5, 0.0)),
    ];
    assert!(s.extra_meshes.iter().all(|e| e.mesh_id.capacity() == 0), "no string is allocated for a handle");
    let by_handle = s.build_visual_entities().0;
    assert_eq!(by_handle.instances, by_id.instances);
    let _ = s.step(&PlayerInput::default(), DT);
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
}

#[test]
fn a_handle_of_another_registry_is_reported_once_and_not_drawn() {
    let (mut s, cells) = corridor_session();
    let foreign = registry().mesh_handle("block").unwrap();
    assert!(s.assets.mesh_by_handle(foreign).is_none());
    // A clone of the session's registry shares its identity.
    assert!(s.assets.mesh_by_handle(s.assets.clone().mesh_handle("block").unwrap()).is_some());

    s.extra_meshes = vec![
        ExtraMesh::with_handle(foreign, Pose::new(cells[2], 0.5, 0.5, 0.0)),
        ExtraMesh::with_handle(foreign, Pose::new(cells[3], 0.5, 0.5, 0.0)),
        at(cells[4]),
    ];
    assert_eq!(pivot_cells(&s.build_visual_entities().0), vec![cells[4]]);
    for _ in 0..5 {
        let _ = s.step(&PlayerInput::default(), DT);
    }
    let reports = s.setup_warnings.iter().filter(|w| w.contains("mesh handle")).count();
    assert_eq!(reports, 1, "{:?}", s.setup_warnings);
}

#[test]
fn clip_index_plays_the_same_pose_as_the_clip_name() {
    let (mut s, cells) = corridor_session();
    let handle = s.assets.mesh_handle("two_clip").unwrap();
    let slide = s.assets.mesh("two_clip").unwrap().clip_index("slide").unwrap() as u32;
    let pose = Pose::new(cells[2], 0.5, 0.5, 0.0);
    let tris = |s: &GameSession| {
        let frame = s.build_visual_entities().0;
        let inst = frame.instances[0];
        frame.tri_slice(inst.meta[3], 12).expect("12 triangles").to_vec()
    };

    s.extra_meshes = vec![ExtraMesh {
        mesh_id: "two_clip".into(),
        pose,
        anim_clip: Some("slide".into()),
        anim_time: 0.3,
        ..ExtraMesh::default()
    }];
    let by_name = tris(&s);
    s.extra_meshes = vec![ExtraMesh { clip: Some(slide), anim_time: 0.3, ..ExtraMesh::with_handle(handle, pose) }];
    assert!(s.extra_meshes[0].anim_clip.is_none());
    assert!(tris(&s) == by_name, "clip index {slide} is clip 'slide'");

    // An index the mesh does not have plays clip 0, like an unknown name.
    s.extra_meshes[0].clip = Some(99);
    let out_of_range = tris(&s);
    s.extra_meshes[0].clip = Some(0);
    assert!(tris(&s) == out_of_range);
    assert!(out_of_range != by_name);
}

/// An entry that keeps an unknown clip name is reported once, however many frames it stays.
#[test]
fn an_unknown_clip_name_is_reported_once() {
    let (mut s, cells) = corridor_session();
    s.extra_meshes = (0..3)
        .map(|i| ExtraMesh { mesh_id: "two_clip".into(), anim_clip: Some("no_such_clip".into()), ..at(cells[i]) })
        .collect();
    for _ in 0..20 {
        let _ = s.step(&PlayerInput::default(), DT);
    }
    let reports = s.setup_warnings.iter().filter(|w| w.contains("no_such_clip")).count();
    assert_eq!(reports, 1, "{:?}", s.setup_warnings);
}
