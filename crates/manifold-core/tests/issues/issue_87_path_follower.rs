//! Issue #87 (review): a smoothed `find_path` leg can span the whole 18-step search window, so
//! steering at the next waypoint with a short `direction_to` flood found no direction on open
//! ground and the documented loop took that for arrival. `NavPath::legs` carries each leg in
//! its start's chart and `PathFollower` keeps the next waypoint in the agent's chart through
//! every edge it crosses, so an agent walks any leg, the path's own way through portals.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, BODY_R, mat};
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_core::{
    Body, NavOptions, NavPath, NavPoint, NavSteer, PathFollower, direction_to, find_path, try_move, walk_clear,
};

const AGENT: Body = Body { radius: BODY_R, height: BODY_H };

fn free(_: CellId, _: [f32; 2]) -> bool {
    false
}

fn room(b: &mut WorldBuilder, w: u32, h: u32) -> Patch {
    b.euclidean_room(w, h, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0)
}

fn finish(b: WorldBuilder, spawn: CellId, mode: GeometryMode) -> World {
    b.finish(LevelMeta { geometry_mode: mode, spawn: Pose::new(spawn, 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn mid(cell: CellId) -> NavPoint {
    NavPoint::new(cell, [0.5, 0.5])
}

fn near(a: NavPoint, b: NavPoint) -> bool {
    a.cell == b.cell && (a.pos[0] - b.pos[0]).hypot(a.pos[1] - b.pos[1]) < 0.06
}

/// An agent a game moves itself, as in the AGENTS.md example.
struct Zombie {
    pose: Pose,
    path: NavPath,
    follower: PathFollower,
}

/// One frame of the AGENTS.md steering loop, verbatim but for the names: steer, walk with
/// `try_move`, tell the follower. Returns what the follower said and how far the agent went.
fn zombie_frame(world: &World, zombie: &mut Zombie, body: Body, speed: f32, dt: f32) -> (NavSteer, f32) {
    let here = NavPoint::new(zombie.pose.cell, [zombie.pose.x, zombie.pose.y]);
    let steer = zombie.follower.steer(&zombie.path, here, 0.05);
    let mut walked = 0.0;
    if let NavSteer::Toward { dir, dist } = steer {
        let step = (speed * dt).min(dist);
        let mv = try_move(world, here.cell, here.pos, [dir[0] * step, dir[1] * step], body);
        zombie.follower.moved(mv.cell, mv.xf);
        zombie.pose = Pose {
            cell: mv.cell,
            x: mv.p[0],
            y: mv.p[1],
            yaw: mv.xf.yaw(dir[1].atan2(dir[0])),
            mirror: zombie.pose.mirror ^ mv.xf.mirror,
        };
        walked = step;
    }
    (steer, walked)
}

/// Run the loop until the follower says `Arrived` (or give up after `frames`): where the
/// agent ended, how far it walked, and every answer that was not `Toward`.
fn walk(world: &World, path: &NavPath, body: Body, frames: usize) -> (NavPoint, f32, Vec<NavSteer>) {
    let start = path.points[0];
    let mut zombie = Zombie {
        pose: Pose::new(start.cell, start.pos[0], start.pos[1], 0.0),
        path: path.clone(),
        follower: PathFollower::new(path),
    };
    let (mut walked, mut other) = (0.0, Vec::new());
    for _ in 0..frames {
        let (steer, step) = zombie_frame(world, &mut zombie, body, 2.0, 1.0 / 60.0);
        walked += step;
        if !matches!(steer, NavSteer::Toward { .. }) {
            other.push(steer);
            break;
        }
    }
    (NavPoint::new(zombie.pose.cell, [zombie.pose.x, zombie.pose.y]), walked, other)
}

/// Each leg is the offset from its point to the next one in that point's chart, the legs add
/// up to the length, and the agent can walk every one.
fn assert_legs(world: &World, path: &NavPath, agent: Body) {
    assert_eq!(path.legs.len() + 1, path.points.len());
    let mut length = 0.0;
    for (k, leg) in path.legs.iter().enumerate() {
        let from = path.points[k];
        let to = [from.pos[0] + leg[0], from.pos[1] + leg[1]];
        assert!(walk_clear(world, from, to, agent), "leg {k} {from:?} + {leg:?} is not a clear walk");
        length += leg[0].hypot(leg[1]);
    }
    assert!((length - path.length).abs() < 1e-3, "length {} but the legs add up to {length}", path.length);
}

/// The agent walked the path's length: never longer (it was sent no other way), and shorter
/// only by what arriving within 0.05 of each waypoint saves (a little at each turn, at most
/// 0.05 at the end).
fn along_the_path(walked: f32, path: &NavPath) -> bool {
    walked <= path.length + 1e-3 && walked >= path.length - 0.05 - 0.01 * path.legs.len() as f32
}

#[test]
fn the_documented_steering_loop_walks_a_long_smoothed_leg_on_open_ground() {
    // The review's case: an open 24x24 field, 9 cells east and 8 north.
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 24, 24);
    let world = finish(b, p.base, GeometryMode::Euclidean);
    let (start, goal) = (mid(p.at(2, 2)), mid(p.at(11, 10)));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).expect("open ground");
    assert_eq!(path.points, [start, goal], "one straight leg");
    assert_eq!(path.legs.len(), 1);
    assert!((path.legs[0][0] - 9.0).abs() < 1e-4 && (path.legs[0][1] - 8.0).abs() < 1e-4, "{:?}", path.legs);
    assert!((path.length - 9f32.hypot(8.0)).abs() < 1e-3);
    assert_legs(&world, &path, AGENT);
    // The old way: the waypoint's cell is 17 steps away, beyond a flood of 8.
    assert_eq!(direction_to(&world, start, goal, 8), None);

    // 12 cells at 2 cells/s is 361 frames.
    let (end, walked, other) = walk(&world, &path, AGENT, 2000);
    assert_eq!(other, [NavSteer::Arrived]);
    assert!(near(end, goal), "the agent ended at {end:?}, not {goal:?}");
    assert!(along_the_path(walked, &path), "walked {walked} for a path of {}", path.length);
}

#[test]
fn a_follower_keeps_to_the_path_across_turned_mirrored_and_lifted_links() {
    // (edge of B the link arrives at, mirror, lift)
    for (to_edge, flip, dz) in [
        (2u8, false, 0.0f32),
        (3, false, 0.0),
        (1, false, 0.0),
        (0, false, 0.0),
        (2, true, 0.0),
        (3, true, 0.0),
        (2, false, 0.8),
    ] {
        // Two 6x6 rooms, east of A's row 2 to the middle of B's side `to_edge`: long legs.
        let mut b = WorldBuilder::new();
        let a = room(&mut b, 6, 6);
        let bp = b.euclidean_room(6, 6, dz, dz + 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        let b_cell = [bp.at(5, 2), bp.at(2, 5), bp.at(0, 2), bp.at(2, 0)][to_edge as usize];
        b.link_ex(a.at(5, 2), 0, b_cell, to_edge, EdgeKind::Open, flip, dz);
        let world = finish(b, a.base, GeometryMode::NonEuclidean);
        for (start, goal) in [
            (NavPoint::new(a.at(0, 0), [0.3, 0.3]), NavPoint::new(bp.at(4, 4), [0.6, 0.7])),
            (NavPoint::new(a.at(1, 5), [0.4, 0.6]), NavPoint::new(bp.at(1, 1), [0.35, 0.3])),
            (NavPoint::new(bp.at(3, 3), [0.5, 0.5]), NavPoint::new(a.at(0, 2), [0.3, 0.5])),
        ] {
            for smooth in [true, false] {
                let what = format!("link {to_edge} {flip} {dz}, smooth {smooth}, {start:?} -> {goal:?}");
                let opts = NavOptions::default().with_smooth(smooth);
                let path = find_path(&world, start, goal, AGENT, &opts, free).unwrap_or_else(|| panic!("{what}"));
                assert!(!path.partial, "{what}");
                assert_legs(&world, &path, AGENT);
                let (end, walked, other) = walk(&world, &path, AGENT, 4000);
                assert_eq!(other, [NavSteer::Arrived], "{what}");
                assert!(near(end, goal), "{what}: the agent ended at {end:?}");
                // Never sent another way than the path's own.
                assert!(along_the_path(walked, &path), "{what}: walked {walked} for {}", path.length);
            }
        }
    }
}

#[test]
fn a_follower_goes_the_paths_way_through_a_cell_linked_to_itself() {
    // One cell whose east side is its own west side: from x = 0.9 to x = 0.1 is 0.2 cells
    // east over the edge, 0.8 west inside the cell.
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 1, 1);
    b.link(p.base, 0, p.base, 2, EdgeKind::Open);
    let world = finish(b, p.base, GeometryMode::NonEuclidean);
    let (start, goal) = (NavPoint::new(p.base, [0.9, 0.5]), NavPoint::new(p.base, [0.1, 0.5]));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).expect("a path round the loop");
    assert_legs(&world, &path, AGENT);
    assert!(path.length < 0.25, "over the edge: {}", path.length);
    let (end, walked, other) = walk(&world, &path, AGENT, 200);
    assert_eq!(other, [NavSteer::Arrived]);
    assert!(near(end, goal), "{end:?}");
    assert!(walked < 0.25, "the follower took the long way inside the cell: {walked}");
}

#[test]
fn lost_when_carried_off_found_again_in_the_waypoints_cell_and_arrived_at_the_end() {
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 8, 3);
    let world = finish(b, p.base, GeometryMode::Euclidean);
    let (start, goal) = (mid(p.at(0, 1)), mid(p.at(6, 1)));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert_eq!(path.points.len(), 2);
    let mut f = PathFollower::new(&path);
    assert_eq!(f.next_index(), 1);
    assert_eq!(f.target(), [6.5, 0.5], "the goal in the start cell's chart");
    // Six cells away, straight east.
    match f.steer(&path, start, 0.05) {
        NavSteer::Toward { dir, dist } => {
            assert!((dir[0] - 1.0).abs() < 1e-6 && dir[1].abs() < 1e-6, "{dir:?}");
            assert!((dist - 6.0).abs() < 1e-5, "{dist}");
        }
        other => panic!("{other:?}"),
    }
    // Teleported to a cell the follower was not told about: plan again.
    let (mut carried, mut broken) = (f, f);
    assert_eq!(carried.steer(&path, mid(p.at(3, 2)), 0.05), NavSteer::Lost);
    assert_eq!(broken.steer(&path, NavPoint::new(start.cell, [f32::NAN, 0.5]), 0.05), NavSteer::Lost);
    // Turned up in the waypoint's own cell: steered at it there.
    let mut g = f;
    match g.steer(&path, NavPoint::new(goal.cell, [0.2, 0.5]), 0.05) {
        NavSteer::Toward { dir, dist } => assert!((dir[0] - 1.0).abs() < 1e-6 && (dist - 0.3).abs() < 1e-5),
        other => panic!("{other:?}"),
    }
    assert_eq!(g.steer(&path, NavPoint::new(goal.cell, [0.48, 0.5]), 0.05), NavSteer::Arrived);
    assert_eq!(g.next_index(), 2);
    assert_eq!(g.steer(&path, mid(p.at(1, 1)), 0.05), NavSteer::Arrived, "stays arrived");

    // Told about every move, it is never lost.
    let mut at = start;
    for _ in 0..400 {
        match f.steer(&path, at, 0.05) {
            NavSteer::Toward { dir, dist } => {
                let step = dist.min(0.05);
                let mv = try_move(&world, at.cell, at.pos, [dir[0] * step, dir[1] * step], AGENT);
                f.moved(mv.cell, mv.xf);
                at = NavPoint::new(mv.cell, mv.p);
            }
            NavSteer::Arrived => break,
            NavSteer::Lost => panic!("lost at {at:?}"),
        }
    }
    assert!(near(at, goal), "{at:?}");

    // A path from a place to itself is that place twice: arrived at once.
    let here = find_path(&world, start, start, AGENT, &NavOptions::default(), free).unwrap();
    assert_eq!(here.points, [start, start]);
    assert_eq!(here.legs, [[0.0, 0.0]]);
    assert_eq!(here.length, 0.0);
    assert_eq!(PathFollower::new(&here).steer(&here, start, 0.05), NavSteer::Arrived);
}

#[test]
fn no_two_neighbouring_points_are_the_same_place() {
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 6, 6);
    let world = finish(b, p.base, GeometryMode::Euclidean);
    // Start and goal on grid nodes (0.5 is a node centre at 5 per side), and a goal 0.02 off one.
    let cases = [
        (mid(p.at(0, 0)), mid(p.at(3, 2))),
        (mid(p.at(1, 4)), NavPoint::new(p.at(1, 4), [0.52, 0.5])),
        (NavPoint::new(p.at(2, 2), [0.1, 0.1]), NavPoint::new(p.at(4, 1), [0.9, 0.3])),
    ];
    for (start, goal) in cases {
        for smooth in [true, false] {
            let opts = NavOptions::default().with_smooth(smooth);
            let path = find_path(&world, start, goal, AGENT, &opts, free).unwrap();
            assert_eq!(path.points.first(), Some(&start));
            assert_eq!(path.points.last(), Some(&goal));
            for (k, leg) in path.legs.iter().enumerate() {
                assert!(leg[0].hypot(leg[1]) > 1e-4, "smooth {smooth}: points {k} and {} repeat: {path:?}", k + 1);
            }
            assert_legs(&world, &path, AGENT);
        }
    }
    // A goal 0.02 from the start is one short leg.
    let (start, goal) = (mid(p.at(1, 4)), NavPoint::new(p.at(1, 4), [0.52, 0.5]));
    let raw = find_path(&world, start, goal, AGENT, &NavOptions::default().with_smooth(false), free).unwrap();
    assert_eq!(raw.points, [start, goal]);
    assert!((raw.length - 0.02).abs() < 1e-5);
}
