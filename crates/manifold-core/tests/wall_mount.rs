//! `wall_mount_pose`: something mounted with the helper stands in front of the visible wall surface
//! (which sits `WALL_T` inside the cell edge) and faces the cell (issue 32).

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::{WALL_T, mat};
use manifold_core::march::{Surf, march};
use manifold_core::topo::{EDGE_N, wall_mount_pose};
use manifold_core::world::{EdgeKind, LevelMeta, World};

fn one_room() -> World {
    let mut b = WorldBuilder::new();
    b.euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    b.finish(LevelMeta::default())
}

#[test]
fn a_thin_panel_mounted_on_each_wall_is_in_front_of_the_wall_and_faces_the_cell() {
    let w = one_room();
    for edge in 0..4u8 {
        for along in [0.15f32, 0.5, 0.85] {
            let pose = wall_mount_pose(0, edge, along, 0.02);
            let n = EDGE_N[edge as usize];
            // The panel is a quad in the plane through `pose` with the pose's forward as normal.
            let fwd = [pose.yaw.cos(), pose.yaw.sin()];
            assert!(
                (fwd[0] + n[0]).abs() < 1e-5 && (fwd[1] + n[1]).abs() < 1e-5,
                "edge {edge}: must face into the cell"
            );
            // Ray from the cell centre to the panel: it reaches the panel plane before the wall.
            let o = [0.5, 0.5, 1.0];
            let to = [pose.x - o[0], pose.y - o[1]];
            let dist = to[0].hypot(to[1]);
            let d = [to[0] / dist, to[1] / dist, 0.0];
            let hit = march(&w, 0, o, d, 10.0, 8);
            assert_eq!(hit.surf, Surf::Wall, "edge {edge} along {along}");
            assert!(
                dist < hit.t - 0.015,
                "edge {edge} along {along}: panel at {dist} must be in front of the wall at {}",
                hit.t
            );
            // ... and the plane test: the ray meets the panel plane (normal = forward) in front of the wall.
            let denom = d[0] * fwd[0] + d[1] * fwd[1];
            assert!(denom < 0.0, "ray runs against the panel's facing");
            let t_plane = ((pose.x - o[0]) * fwd[0] + (pose.y - o[1]) * fwd[1]) / denom;
            assert!(t_plane > 0.0 && t_plane < hit.t);
        }
    }
}

#[test]
fn along_follows_the_counter_clockwise_wall_offset_convention() {
    // East runs south to north, north east to west, west north to south, south west to east.
    let e = wall_mount_pose(0, 0, 0.2, 0.0);
    let n = wall_mount_pose(0, 1, 0.2, 0.0);
    let ww = wall_mount_pose(0, 2, 0.2, 0.0);
    let s = wall_mount_pose(0, 3, 0.2, 0.0);
    assert!(e.y < 0.5 && n.x > 0.5 && ww.y > 0.5 && s.x < 0.5);
    assert!((e.x - (1.0 - WALL_T)).abs() < 1e-6 && (s.y - WALL_T).abs() < 1e-6);
}

#[test]
fn the_checked_world_method_rejects_open_edges_and_bad_numbers() {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(2, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    let w = b.finish(LevelMeta::default());
    let (a, c) = (r.at(0, 0), r.at(1, 0));
    assert_eq!(w.cell(a).edges[0].kind, EdgeKind::Open);
    assert!(w.wall_mount_pose(a, 0, 0.5, 0.02).is_err(), "open edge has no wall");
    assert!(w.wall_mount_pose(a, 1, 0.5, 0.02).is_ok());
    assert!(w.wall_mount_pose(99, 1, 0.5, 0.02).is_err());
    assert!(w.wall_mount_pose(c, 4, 0.5, 0.02).is_err());
    assert!(w.wall_mount_pose(c, 1, 1.5, 0.02).is_err());
    assert!(w.wall_mount_pose(c, 1, 0.5, -0.1).is_err());
    assert!(w.wall_mount_pose(c, 1, f32::NAN, 0.02).is_err());
    let p = w.wall_mount_pose(c, 2 + 1, 0.5, 0.02).unwrap();
    assert_eq!(p.cell, c);
}
