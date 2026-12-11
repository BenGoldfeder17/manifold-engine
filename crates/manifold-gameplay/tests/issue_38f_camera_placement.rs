//! A game camera written outside its cell is placed in the cell that holds the point (issue #38):
//! along the straight line from the cell's centre first, then, where that line meets an edge
//! with no cell behind it (a pillar, a room corner), in the first cell by portal steps within
//! reach whose square holds it. Placement, not occlusion: a camera behind a closed door is
//! placed; only a point no reachable cell holds is refused.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::topo::{pass_link, unfold_within};
use manifold_core::view::{Camera, PostProfile};
use manifold_core::world::{CellId, EdgeKind, LevelMeta, Pose, World};
use manifold_gameplay::GameSession;
use std::collections::HashMap;

/// Cells at the given grid squares, linked to their east and north neighbours.
fn cells(sq: &[(i32, i32)], spawn: (i32, i32)) -> (World, HashMap<(i32, i32), CellId>) {
    let mut b = WorldBuilder::new();
    let mut at = HashMap::new();
    for &s in sq {
        at.insert(s, b.add_cell());
    }
    for &(x, y) in sq {
        let c = at[&(x, y)];
        if let Some(&e) = at.get(&(x + 1, y)) {
            b.link(c, 0, e, 2, EdgeKind::Open);
        }
        if let Some(&n) = at.get(&(x, y + 1)) {
            b.link(c, 1, n, 3, EdgeKind::Open);
        }
    }
    let w = b.finish(LevelMeta { spawn: Pose::new(at[&spawn], 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (w, at)
}

/// An open 7 x 5 floor with one pillar (no cell) at (3, 3).
fn pillar_floor() -> (World, HashMap<(i32, i32), CellId>) {
    let mut sq = Vec::new();
    for y in 0..5 {
        for x in 0..7 {
            if (x, y) != (3, 3) {
                sq.push((x, y));
            }
        }
    }
    cells(&sq, (4, 2))
}

fn session(world: World) -> GameSession {
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

fn camera(cell: CellId, pos: [f32; 3], yaw: f32) -> Camera {
    Camera { cell, pos, yaw, pitch: -0.1, roll: 0.02, mirror: false, fov_y: 1.1 }
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4)
}

#[test]
fn camera_past_a_pillar_in_clear_sight_is_placed() {
    let (w, at) = pillar_floor();
    let kart = at[&(4, 2)];
    let mut s = session(w);
    // The chase camera at global (1.5, 3.9), cell (1, 3), written in the kart's cell; the line
    // from the kart cell's centre crosses y = 3 inside the pillar.
    s.set_camera_override(0, Some(camera(kart, [-2.5, 1.9, 0.8], 0.4)));
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let v = s.camera_override(0).expect("the camera is placed");
    assert_eq!(v.cell, at[&(1, 3)], "{v:?}");
    assert!(close(v.pos, [0.5, 0.9, 0.8]), "{:?}", v.pos);
    assert!((v.yaw - 0.4).abs() < 1e-5 && !v.mirror && v.pitch == -0.1 && v.roll == 0.02, "{v:?}");
    assert_eq!(s.view_camera(0), v);
}

#[test]
fn camera_past_a_room_corner_is_placed() {
    // The L room: row 0 = columns 0..3, row 1 = columns 1..3 (no cell at (0, 1)).
    let sq = [(0, 0), (1, 0), (2, 0), (3, 0), (1, 1), (2, 1), (3, 1)];
    let (w, at) = cells(&sq, (3, 1));
    let kart = at[&(3, 1)];
    let mut s = session(w);
    s.set_camera_override(0, Some(camera(kart, [-2.5, -0.09, 0.8], 0.0)));
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let v = s.camera_override(0).expect("the camera is placed");
    assert_eq!(v.cell, at[&(0, 0)], "{v:?}");
    assert!(close(v.pos, [0.5, 0.91, 0.8]), "{:?}", v.pos);
}

#[test]
fn the_straight_line_wins_where_it_succeeds() {
    // S with N1 north of it and T east of N1 (Euclidean); S's east edge is glued to a separate
    // room R whose north edge leads to Y. T's south edge has nothing behind it, so T and Y both
    // appear in the square north-east of S: T two steps away by the straight line (north, then
    // east), Y two steps away by the flood's first branch (east, then north).
    let mut b = WorldBuilder::new();
    let (s0, n1, t, r, y) = (b.add_cell(), b.add_cell(), b.add_cell(), b.add_cell(), b.add_cell());
    b.link(s0, 1, n1, 3, EdgeKind::Open);
    b.link(n1, 0, t, 2, EdgeKind::Open);
    b.link(s0, 0, r, 2, EdgeKind::Open);
    b.link(r, 1, y, 3, EdgeKind::Open);
    let w = b.finish(LevelMeta { spawn: Pose::new(s0, 0.5, 0.5, 0.0), ..LevelMeta::default() });

    let p = [1.2f32, 1.9];
    let reach = ((p[0] - 0.5).powi(2) + (p[1] - 0.5).powi(2)).sqrt() + 1.0;
    let flood_first = unfold_within(&w, s0, [0.5, 0.5], reach, 4096, pass_link).iter().find_map(|u| {
        let q = u.to_root.inverse().point(p);
        ((0.0..=1.0).contains(&q[0]) && (0.0..=1.0).contains(&q[1])).then_some(u.cell)
    });
    assert_eq!(flood_first, Some(y), "the flood alone would pick the room behind the glued edge");

    let mut s = session(w);
    s.set_camera_override(0, Some(camera(s0, [p[0], p[1], 0.8], 0.0)));
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let v = s.camera_override(0).expect("the camera is placed");
    assert_eq!(v.cell, t, "the straight line reaches T: {v:?}");
    assert_ne!(Some(v.cell), flood_first);
    assert!(close(v.pos, [0.2, 0.9, 0.8]), "{:?}", v.pos);
}

#[test]
fn fallback_carries_height_and_yaw() {
    // Room 1: S and E side by side (no cell north of S). E's north edge is glued to room 2's
    // single cell B by B's east edge (a quarter turn), with a lift of 0.3.
    let mut b = WorldBuilder::new();
    let (s0, e, cb) = (b.add_cell(), b.add_cell(), b.add_cell());
    b.link(s0, 0, e, 2, EdgeKind::Open);
    b.link_ex(e, 1, cb, 0, EdgeKind::Open, false, 0.3);
    let w = b.finish(LevelMeta { spawn: Pose::new(s0, 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut s = session(w);
    // The point (1.3, 1.6) of S's chart is in B's image; the line from S's centre leaves S
    // through its north edge, which has no cell behind it.
    s.set_camera_override(0, Some(camera(s0, [1.3, 1.6, 0.8], 0.2)));
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let v = s.camera_override(0).expect("the camera is placed by the fallback");
    assert_eq!(v.cell, cb, "{v:?}");
    // E's north edge (x, 1) meets B's east edge at (1, x): E's point (0.3, 1.6) is B's (0.4, 0.3).
    assert!(close(v.pos, [0.4, 0.3, 0.8 + 0.3]), "{:?}", v.pos);
    // Going north in E is going west in B: the yaw turns a quarter turn.
    let want_yaw = 0.2 + std::f32::consts::FRAC_PI_2;
    assert!((v.yaw - want_yaw).abs() < 1e-4, "yaw {} vs {want_yaw}", v.yaw);
    assert!(!v.mirror && v.pitch == -0.1 && v.roll == 0.02, "{v:?}");
}

#[test]
fn camera_behind_a_closed_door_is_placed() {
    let mut b = WorldBuilder::new();
    let (a, c) = (b.add_cell(), b.add_cell());
    b.link(a, 0, c, 2, EdgeKind::Wall);
    let w = b.finish(LevelMeta { spawn: Pose::new(a, 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut s = session(w);
    s.set_camera_override(0, Some(camera(a, [1.5, 0.5, 0.8], 0.0)));
    assert!(s.setup_warnings.is_empty(), "{:?}", s.setup_warnings);
    let v = s.camera_override(0).expect("placement, not occlusion");
    assert_eq!(v.cell, c);
    assert!(close(v.pos, [0.5, 0.5, 0.8]), "{:?}", v.pos);
}

#[test]
fn point_no_cell_holds_is_refused_once() {
    let (w, at) = pillar_floor();
    let kart = at[&(4, 2)];
    let mut s = session(w);
    let good = camera(kart, [0.5, 0.5, 0.8], 0.0);
    s.set_camera_override(0, Some(good));
    let before = s.camera_override(0).expect("a camera inside its cell");
    // Global (3.5, 3.5): inside the pillar, where there is no cell.
    for frame in 0..10 {
        s.set_camera_override(0, Some(camera(kart, [-0.5, 1.5, 0.8], frame as f32 * 0.1)));
    }
    assert_eq!(s.camera_override(0), Some(before), "the view keeps its camera");
    assert_eq!(s.setup_warnings.len(), 1, "{:?}", s.setup_warnings);
    assert!(s.setup_warnings[0].contains("no cell within"), "{:?}", s.setup_warnings);
}

#[test]
fn far_camera_is_bounded() {
    // One cell: a camera 200 cells away is refused.
    let mut b = WorldBuilder::new();
    let a = b.add_cell();
    let w = b.finish(LevelMeta { spawn: Pose::new(a, 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let mut s = session(w);
    s.set_camera_override(0, Some(camera(a, [200.5, 0.5, 0.8], 0.0)));
    assert_eq!(s.camera_override(0), None);
    assert_eq!(s.setup_warnings.len(), 1, "{:?}", s.setup_warnings);

    // Two cells repeating without end: A and B alternate east-west, A is glued to itself
    // north-south, B has nothing north or south. Every square of the plane holds A or B, but the
    // line from A's centre to (1.5, 200.5) leaves B through its north edge, and the image of B
    // holding the point is 201 steps away, past the flood's cap: refused, and the call returns.
    let mut b = WorldBuilder::new();
    let (ca, cb) = (b.add_cell(), b.add_cell());
    b.link(ca, 0, cb, 2, EdgeKind::Open);
    b.link(cb, 0, ca, 2, EdgeKind::Open);
    b.link(ca, 1, ca, 3, EdgeKind::Open);
    let w = b.finish(LevelMeta { spawn: Pose::new(ca, 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let p = [1.5f32, 200.5];
    let reach = ((p[0] - 0.5).powi(2) + (p[1] - 0.5).powi(2)).sqrt() + 1.0;
    let holds = |cap: usize| {
        unfold_within(&w, ca, [0.5, 0.5], reach, cap, pass_link).iter().any(|u| {
            let q = u.to_root.inverse().point(p);
            (0.0..=1.0).contains(&q[0]) && (0.0..=1.0).contains(&q[1])
        })
    };
    assert!(holds(1 << 20), "an unbounded flood finds the image of B holding the point");
    assert!(!holds(4096), "a flood of 4096 images does not reach it");
    let mut s = session(w);
    s.set_camera_override(0, Some(camera(ca, [p[0], p[1], 0.8], 0.0)));
    assert_eq!(s.camera_override(0), None);
    assert_eq!(s.setup_warnings.len(), 1, "{:?}", s.setup_warnings);
}
