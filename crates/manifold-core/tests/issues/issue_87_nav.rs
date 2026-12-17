//! Issue #87: a game that simulates its own agents had no path query to call (the engine's
//! routing helper was private and only went door centre to door centre). `manifold_core::nav`
//! gives a cell route (`cell_path`), the NPC step rule (`next_step_edge`, `door_point`) and a
//! sub-cell grid search (`find_path`) round obstacles and through portals.

use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::{BODY_H, BODY_R, flag, mat, prop};
use manifold_core::topo::{pass_crawl, unfold};
use manifold_core::world::{CellId, EdgeKind, GeometryMode, LevelMeta, Pose, World};
use manifold_core::{
    Body, NavOptions, NavPath, NavPoint, can_stand, cell_path, direction_to, door_point, find_path, next_step_edge,
    try_move, walk_clear, walk_distances_to,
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

fn open_field(w: u32, h: u32) -> (World, Patch) {
    let mut b = WorldBuilder::new();
    let p = room(&mut b, w, h);
    (finish(b, p.base, GeometryMode::Euclidean), p)
}

fn mid(cell: CellId) -> NavPoint {
    NavPoint::new(cell, [0.5, 0.5])
}

/// `to` in `from`'s chart, by the shortest way through walkable links.
fn seen_from(world: &World, from: NavPoint, to: NavPoint) -> [f32; 2] {
    let cells = unfold(world, from.cell, 12, 400, pass_crawl);
    let u = cells.iter().find(|u| u.cell == to.cell).expect("the next waypoint's cell is near");
    u.to_root.point(to.pos)
}

/// Every leg of `path` is a straight walk the agent can make, and it starts and ends right.
fn assert_walkable(world: &World, path: &NavPath, start: NavPoint, goal: NavPoint, agent: Body) {
    assert_eq!(path.points.first(), Some(&start));
    if !path.partial {
        assert_eq!(path.points.last(), Some(&goal));
    }
    let mut length = 0.0;
    for pair in path.points.windows(2) {
        let target = seen_from(world, pair[0], pair[1]);
        assert!(walk_clear(world, pair[0], target, agent), "leg {:?} -> {:?} is not a clear walk", pair[0], pair[1]);
        length += (target[0] - pair[0].pos[0]).hypot(target[1] - pair[0].pos[1]);
    }
    assert!((length - path.length).abs() < 1e-3, "length {} but the legs add up to {length}", path.length);
}

/// Walk an agent along `path` the way a game would: steer at the next waypoint with
/// `direction_to` and move with `try_move`. Returns where it ends up.
fn follow(world: &World, path: &NavPath, agent: Body) -> NavPoint {
    let mut at = path.points[0];
    let mut next = 1;
    for _ in 0..4000 {
        if next >= path.points.len() {
            break;
        }
        let target = path.points[next];
        let seen = seen_from(world, at, target);
        let left = (seen[0] - at.pos[0]).hypot(seen[1] - at.pos[1]);
        if left < 0.02 {
            next += 1;
            continue;
        }
        let dir = direction_to(world, at, target, 12).expect("a direction to the next waypoint");
        let step = left.min(0.04);
        let mv = try_move(world, at.cell, at.pos, [dir[0] * step, dir[1] * step], agent);
        at = NavPoint::new(mv.cell, mv.p);
    }
    at
}

fn near(a: NavPoint, b: NavPoint) -> bool {
    a.cell == b.cell && (a.pos[0] - b.pos[0]).hypot(a.pos[1] - b.pos[1]) < 0.03
}

#[test]
fn open_ground_gives_the_shortest_grid_path_and_a_straight_line_when_smoothed() {
    let (world, p) = open_field(6, 6);
    let (start, goal) = (mid(p.at(0, 0)), mid(p.at(5, 3)));
    // On the grid: 15 diagonal steps and 10 straight ones of 0.2 cells.
    let raw = find_path(&world, start, goal, AGENT, &NavOptions::default().with_smooth(false), free).unwrap();
    assert!(!raw.partial);
    assert!((raw.length - (15.0 * 0.2 * 2f32.sqrt() + 10.0 * 0.2)).abs() < 1e-3, "{}", raw.length);
    assert_walkable(&world, &raw, start, goal, AGENT);
    // Smoothed: one straight leg.
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert_eq!(path.points, [start, goal]);
    assert!((path.length - 5f32.hypot(3.0)).abs() < 1e-3);
    // Start and goal need not be on grid nodes.
    let (start, goal) = (NavPoint::new(p.at(1, 1), [0.33, 0.71]), NavPoint::new(p.at(4, 4), [0.87, 0.26]));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert_walkable(&world, &path, start, goal, AGENT);
    assert!(near(follow(&world, &path, AGENT), goal));
}

#[test]
fn a_path_goes_round_a_prop_a_pillar_and_a_game_obstacle() {
    // A server rack in the middle cell of a 3x1 corridor leaves no way past: no path.
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 3, 1);
    b.cell_mut(p.at(1, 0)).prop = prop::SERVER_RACK;
    let world = finish(b, p.base, GeometryMode::Euclidean);
    assert!(find_path(&world, mid(p.at(0, 0)), mid(p.at(2, 0)), AGENT, &NavOptions::default(), free).is_none());

    // In a 3x3 room the same prop is walked round.
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 3, 3);
    b.cell_mut(p.at(1, 1)).prop = prop::SERVER_RACK;
    b.pillar(p.at(0, 0), 1);
    let world = finish(b, p.base, GeometryMode::Euclidean);
    assert!(!can_stand(&world, p.at(1, 1), [0.5, 0.5], AGENT), "the prop fills the cell's middle");
    let (start, goal) = (mid(p.at(0, 1)), mid(p.at(2, 1)));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert!(path.points.len() > 2 && path.length > 2.05, "a detour, not a straight line: {path:?}");
    assert_walkable(&world, &path, start, goal, AGENT);
    assert!(near(follow(&world, &path, AGENT), goal));
    // Diagonally past the pillar at the corner the four south-west cells share.
    let (start, goal) = (NavPoint::new(p.at(0, 0), [0.6, 0.6]), NavPoint::new(p.at(1, 1), [0.12, 0.3]));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert!(path.points.len() >= 3, "not straight through the pillar: {path:?}");
    assert_walkable(&world, &path, start, goal, AGENT);

    // The game's own obstacle: a tree of radius 0.3 at the middle of an open field.
    let (world, p) = open_field(5, 5);
    let tree = |cell: CellId, pos: [f32; 2]| {
        let (x, y) = p.xy(cell);
        let d = [x as f32 + pos[0] - 2.5, y as f32 + pos[1] - 2.5];
        d[0].hypot(d[1]) < 0.3 + BODY_R
    };
    let (start, goal) = (mid(p.at(0, 2)), mid(p.at(4, 2)));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), tree).unwrap();
    assert!(path.length > 4.05 && path.length < 4.6, "{}", path.length);
    assert_walkable(&world, &path, start, goal, AGENT);
    // Walking it never enters the tree.
    let mut at = path.points[0];
    for target in &path.points[1..] {
        let seen = seen_from(&world, at, *target);
        for k in 1..=40 {
            let t = k as f32 / 40.0;
            let (x, y) = p.xy(at.cell);
            let g = [
                x as f32 + at.pos[0] + (seen[0] - at.pos[0]) * t,
                y as f32 + at.pos[1] + (seen[1] - at.pos[1]) * t,
            ];
            assert!((g[0] - 2.5).hypot(g[1] - 2.5) >= 0.3 + BODY_R - 1e-3, "the path cuts through the tree at {g:?}");
        }
        at = *target;
    }
    // A goal inside the obstacle: no path, or the nearest free spot when partial paths are allowed.
    let inside = mid(p.at(2, 2));
    assert!(find_path(&world, start, inside, AGENT, &NavOptions::default(), tree).is_none());
    let partial = find_path(&world, start, inside, AGENT, &NavOptions::default().with_partial(true), tree).unwrap();
    assert!(partial.partial);
    let end = *partial.points.last().unwrap();
    let (x, y) = p.xy(end.cell);
    let off = (x as f32 + end.pos[0] - 2.5).hypot(y as f32 + end.pos[1] - 2.5);
    assert!((0.3 + BODY_R..0.3 + BODY_R + 0.3).contains(&off), "ends beside the tree: {off}");
    assert_walkable(&world, &partial, start, inside, AGENT);
}

/// Two 3x3 rooms joined by one edge of the given kind (east of A's middle row to west of B's).
fn two_rooms(kind: EdgeKind) -> (World, Patch, Patch) {
    let mut b = WorldBuilder::new();
    let (a, bp) = (room(&mut b, 3, 3), room(&mut b, 3, 3));
    b.link(a.at(2, 1), 0, bp.at(0, 1), 2, kind);
    (finish(b, a.base, GeometryMode::NonEuclidean), a, bp)
}

#[test]
fn through_a_door_without_clipping_the_jambs() {
    let (world, a, bp) = two_rooms(EdgeKind::Door);
    // Between the north-west corner of A and the north-east corner of B: the straight line
    // goes through the wall, the door is in the middle row.
    let (start, goal) = (NavPoint::new(a.at(0, 2), [0.3, 0.7]), NavPoint::new(bp.at(2, 2), [0.7, 0.7]));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert!(path.points.len() >= 3);
    assert_walkable(&world, &path, start, goal, AGENT);
    assert!(near(follow(&world, &path, AGENT), goal));
    // The same without smoothing: every grid step is walkable too, and it is no shorter.
    let raw = find_path(&world, start, goal, AGENT, &NavOptions::default().with_smooth(false), free).unwrap();
    assert_walkable(&world, &raw, start, goal, AGENT);
    assert!(raw.length >= path.length - 1e-3 && raw.points.len() > path.points.len());
    // The same inputs give the same path.
    assert_eq!(find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap(), path);
}

#[test]
fn refused_through_a_vent_a_one_way_arrival_side_and_a_void_cell() {
    // A vent: a standing agent does not fit, a small one does.
    let (world, a, bp) = two_rooms(EdgeKind::Vent);
    let (start, goal) = (mid(a.at(1, 1)), mid(bp.at(1, 1)));
    assert!(find_path(&world, start, goal, AGENT, &NavOptions::default(), free).is_none());
    let rat = Body { radius: 0.1, height: 0.3 };
    let path = find_path(&world, start, goal, rat, &NavOptions::default(), free).expect("a rat fits through the vent");
    assert_walkable(&world, &path, start, goal, rat);

    // A one-way door: A -> B is walked, B -> A is not.
    let mut b = WorldBuilder::new();
    let (a, bp) = (room(&mut b, 2, 1), room(&mut b, 2, 1));
    b.link_one_way(a.at(1, 0), 0, bp.at(0, 0), 2, EdgeKind::Door, false, 0.0);
    let world = finish(b, a.base, GeometryMode::NonEuclidean);
    let (start, goal) = (mid(a.at(0, 0)), mid(bp.at(1, 0)));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert_walkable(&world, &path, start, goal, AGENT);
    assert!(find_path(&world, goal, start, AGENT, &NavOptions::default(), free).is_none());
    assert!(find_path(&world, goal, start, AGENT, &NavOptions::default().with_smooth(false), free).is_none());
    assert_eq!(cell_path(&world, a.at(0, 0), bp.at(1, 0), 64).map(|r| r.len()), Some(3));
    assert_eq!(cell_path(&world, bp.at(1, 0), a.at(0, 0), 64), None);

    // A void cell in the way: the path goes round it, and there is none when it fills the corridor.
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 3, 2);
    b.cell_mut(p.at(1, 0)).flags |= flag::VOID;
    let world = finish(b, p.base, GeometryMode::Euclidean);
    let (start, goal) = (mid(p.at(0, 0)), mid(p.at(2, 0)));
    let path = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert_walkable(&world, &path, start, goal, AGENT);
    assert!(path.length > 2.3, "round the void cell, not across it: {}", path.length);
    for pair in path.points.windows(2) {
        // No leg passes over the void cell: sample each leg.
        let seen = seen_from(&world, pair[0], pair[1]);
        let (x, y) = p.xy(pair[0].cell);
        for k in 0..=50 {
            let t = k as f32 / 50.0;
            let g = [
                x as f32 + pair[0].pos[0] + (seen[0] - pair[0].pos[0]) * t,
                y as f32 + pair[0].pos[1] + (seen[1] - pair[0].pos[1]) * t,
            ];
            assert!(!(g[0] > 1.0 && g[0] < 2.0 && g[1] < 1.0), "a leg crosses the void cell at {g:?}");
        }
    }
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 3, 1);
    b.cell_mut(p.at(1, 0)).flags |= flag::VOID;
    let world = finish(b, p.base, GeometryMode::Euclidean);
    assert!(find_path(&world, mid(p.at(0, 0)), mid(p.at(2, 0)), AGENT, &NavOptions::default(), free).is_none());
}

#[test]
fn across_turned_mirrored_and_lifted_links() {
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
        let mut b = WorldBuilder::new();
        let a = room(&mut b, 3, 3);
        let bp = b.euclidean_room(3, 3, dz, dz + 2.5, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
        // The middle cell of B's side `to_edge`.
        let b_cell = [bp.at(2, 1), bp.at(1, 2), bp.at(0, 1), bp.at(1, 0)][to_edge as usize];
        b.link_ex(a.at(2, 1), 0, b_cell, to_edge, EdgeKind::Door, flip, dz);
        let world = finish(b, a.base, GeometryMode::NonEuclidean);
        for (start, goal) in [
            (NavPoint::new(a.at(0, 0), [0.3, 0.3]), NavPoint::new(bp.at(2, 2), [0.6, 0.7])),
            (NavPoint::new(a.at(0, 2), [0.4, 0.6]), NavPoint::new(bp.at(0, 0), [0.35, 0.3])),
            // And back again through the same link.
            (NavPoint::new(bp.at(1, 1), [0.5, 0.5]), NavPoint::new(a.at(0, 1), [0.3, 0.5])),
        ] {
            for smooth in [true, false] {
                let opts = NavOptions::default().with_smooth(smooth);
                let path = find_path(&world, start, goal, AGENT, &opts, free)
                    .unwrap_or_else(|| panic!("no path across link {to_edge} {flip} {dz}"));
                assert!(!path.partial);
                assert_walkable(&world, &path, start, goal, AGENT);
                let end = follow(&world, &path, AGENT);
                assert!(near(end, goal), "link {to_edge} {flip} {dz}: the agent ended at {end:?}, not {goal:?}");
            }
        }
    }
}

/// An agent in the corner of a cell whose own nodes are all taken (a trunk beside it) starts
/// from a free node just over the cell edge, and a goal in such a corner is reached the same way.
#[test]
fn start_and_goal_in_a_crowded_cell_corner_use_nodes_over_the_edge() {
    let (world, p) = open_field(6, 6);
    // A trunk of radius 0.12 at (0.3, 0.3) of every cell: the nodes at 0.1 and 0.3 are taken.
    let trunks = |_: CellId, pos: [f32; 2]| (pos[0] - 0.3).hypot(pos[1] - 0.3) < 0.12 + BODY_R;
    let (start, goal) = (NavPoint::new(p.at(1, 1), [0.04, 0.04]), NavPoint::new(p.at(4, 3), [0.03, 0.05]));
    assert!(!trunks(start.cell, start.pos) && trunks(start.cell, [0.1, 0.1]) && trunks(start.cell, [0.3, 0.1]));
    for smooth in [true, false] {
        let opts = NavOptions::default().with_smooth(smooth);
        let path = find_path(&world, start, goal, AGENT, &opts, trunks).expect("a path from corner to corner");
        assert!(!path.partial);
        assert_walkable(&world, &path, start, goal, AGENT);
        assert_ne!(path.points[1].cell, start.cell, "the first node is over the edge: {:?}", path.points[1]);
        assert!(near(follow(&world, &path, AGENT), goal));
        for pt in &path.points[1..path.points.len() - 1] {
            assert!(!trunks(pt.cell, pt.pos), "waypoint {pt:?} is inside a trunk");
        }
    }
}

/// On a coarse grid two free nodes can have a pillar between them. Such a grid move is found
/// out by the walk test and the search goes another way, so the legs are still walkable.
#[test]
fn a_coarse_grid_next_to_pillars_still_gives_walkable_legs() {
    let mut b = WorldBuilder::new();
    let p = room(&mut b, 3, 3);
    b.pillar(p.at(0, 0), 1);
    b.pillar(p.at(1, 0), 1);
    let world = finish(b, p.base, GeometryMode::Euclidean);
    // At two nodes per cell side the nodes at 0.75 and 0.25 either side of a cell edge are
    // both free, and the pillar on the edge's end stands 0.25 from the line between them.
    let (from, over) = (NavPoint::new(p.at(0, 0), [0.75, 0.75]), [0.75, 1.25]);
    assert!(can_stand(&world, from.cell, from.pos, AGENT) && can_stand(&world, p.at(0, 1), [0.75, 0.25], AGENT));
    assert!(!walk_clear(&world, from, over, AGENT), "the pillar is in the way of that grid move");
    for res in [1u8, 2, 3, 4] {
        for (s, g) in [((0, 1), (2, 1)), ((0, 0), (2, 2)), ((1, 0), (1, 2)), ((0, 2), (2, 0))] {
            for smooth in [false, true] {
                let (start, goal) =
                    (NavPoint::new(p.at(s.0, s.1), [0.75, 0.25]), NavPoint::new(p.at(g.0, g.1), [0.25, 0.75]));
                let opts = NavOptions::default().with_resolution(res).with_smooth(smooth);
                let path = find_path(&world, start, goal, AGENT, &opts, free)
                    .unwrap_or_else(|| panic!("no path at resolution {res} from {s:?} to {g:?}"));
                assert_walkable(&world, &path, start, goal, AGENT);
            }
        }
    }
}

#[test]
fn the_node_budget_ends_the_search_and_partial_paths_stop_nearer_the_goal() {
    let (world, p) = open_field(12, 12);
    let (start, goal) = (mid(p.at(0, 0)), mid(p.at(8, 8)));
    let tight = NavOptions::default().with_max_nodes(30);
    assert!(find_path(&world, start, goal, AGENT, &tight, free).is_none());
    let partial = find_path(&world, start, goal, AGENT, &tight.with_partial(true), free).unwrap();
    assert!(partial.partial && partial.points.len() >= 2);
    assert_walkable(&world, &partial, start, goal, AGENT);
    let end = *partial.points.last().unwrap();
    let (x, y) = p.xy(end.cell);
    let left = (8.5 - (x as f32 + end.pos[0])).hypot(8.5 - (y as f32 + end.pos[1]));
    assert!(left < 8f32.hypot(8.0) - 2.0 && left > 1.0, "{left} cells left");
    // With the default budget the whole way is found.
    let full = find_path(&world, start, goal, AGENT, &NavOptions::default(), free).unwrap();
    assert!(!full.partial && (full.length - 8f32.hypot(8.0)).abs() < 1e-3);
    // A goal beyond the cell window is not searched for at all.
    let window = NavOptions::default().with_max_cells(5);
    assert!(find_path(&world, start, goal, AGENT, &window.with_partial(true), free).is_none());
    assert!(find_path(&world, start, mid(p.at(3, 2)), AGENT, &window, free).is_some());
    // A coarser and a finer grid both work.
    for res in [1u8, 2, 3, 8, 16, 200] {
        let path = find_path(&world, start, mid(p.at(4, 3)), AGENT, &NavOptions::default().with_resolution(res), free);
        let path = path.unwrap_or_else(|| panic!("no path at resolution {res}"));
        assert_walkable(&world, &path, start, mid(p.at(4, 3)), AGENT);
    }
}

#[test]
fn cell_path_agrees_with_the_walk_distance_field() {
    let (world, a, bp) = two_rooms(EdgeKind::Door);
    let to = bp.at(2, 2);
    let dist = walk_distances_to(&world, &[to]);
    for from in a.cells().chain(bp.cells()) {
        let route = cell_path(&world, from, to, 1000).expect("every cell reaches the far corner");
        assert_eq!(route.len() as u32, dist[from as usize], "from cell {from}");
        // The route is a chain of walkable edges that ends at `to`.
        let mut at = from;
        for &(cell, e) in &route {
            assert_eq!(cell, at);
            assert!(manifold_core::can_walk(&world, cell, e));
            at = world.cell(cell).edges[e as usize].to;
        }
        assert_eq!(at, to);
        // One step down the field is what the engine's NPCs take.
        if from != to {
            let e = next_step_edge(&world, from, &dist).unwrap();
            assert_eq!(dist[world.cell(from).edges[e as usize].to as usize], dist[from as usize] - 1);
        }
    }
    assert_eq!(cell_path(&world, to, to, 1000), Some(Vec::new()));
    assert_eq!(cell_path(&world, a.at(0, 0), to, 3), None, "the cell budget ends the search");
    assert_eq!(cell_path(&world, a.at(0, 0), world.len() as CellId, 1000), None);
    assert_eq!(cell_path(&world, world.len() as CellId + 4, to, 1000), None);
    assert_eq!(next_step_edge(&world, world.len() as CellId, &dist), None);
    assert_eq!(next_step_edge(&world, to, &[]), None, "a field that covers no neighbour gives no step");
    assert_eq!(
        [door_point(0), door_point(1), door_point(2), door_point(3)],
        [[1.05, 0.5], [0.5, 1.05], [-0.05, 0.5], [0.5, -0.05]]
    );
}

#[test]
fn bad_input_gives_none_never_a_panic() {
    let (world, p) = open_field(3, 3);
    let (start, goal) = (mid(p.at(0, 0)), mid(p.at(2, 2)));
    let opts = NavOptions::default();
    let outside = world.len() as CellId + 1;
    for bad in [f32::NAN, f32::INFINITY, -0.3, 1.4] {
        assert!(find_path(&world, NavPoint::new(start.cell, [bad, 0.5]), goal, AGENT, &opts, free).is_none());
        assert!(find_path(&world, start, NavPoint::new(goal.cell, [0.5, bad]), AGENT, &opts, free).is_none());
    }
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(find_path(&world, start, goal, Body { radius: bad, height: BODY_H }, &opts, free).is_none());
        assert!(find_path(&world, start, goal, Body { radius: BODY_R, height: bad }, &opts, free).is_none());
        assert!(!walk_clear(&world, start, [bad, 0.5], AGENT));
        assert!(direction_to(&world, start, NavPoint::new(goal.cell, [bad, 0.5]), 8).is_none());
    }
    assert!(find_path(&world, NavPoint::new(outside, [0.5, 0.5]), goal, AGENT, &opts, free).is_none());
    assert!(find_path(&world, start, NavPoint::new(outside, [0.5, 0.5]), AGENT, &opts, free).is_none());
    assert!(find_path(&World::default(), start, goal, AGENT, &opts, free).is_none());
    assert!(find_path(&world, start, goal, AGENT, &opts.with_max_nodes(0), free).is_none());
    assert!(find_path(&world, start, goal, AGENT, &opts.with_max_cells(0), free).is_none());
    // An agent too fat for the room, and one that is blocked everywhere.
    assert!(find_path(&world, start, goal, Body { radius: 2.0, height: BODY_H }, &opts, free).is_none());
    assert!(find_path(&world, start, goal, AGENT, &opts.with_partial(true), |_, _| true).is_none());
    assert!(!walk_clear(&world, NavPoint::new(outside, [0.5, 0.5]), [0.6, 0.5], AGENT));
    assert!(direction_to(&world, start, start, 8).is_none(), "no direction to where you are");
    assert!(direction_to(&world, start, NavPoint::new(outside, [0.5, 0.5]), 8).is_none());
    assert!(direction_to(&world, start, goal, 1).is_none(), "the goal's cell is four steps away");
    let d = direction_to(&world, start, goal, 8).unwrap();
    assert!((d[0] - 0.5f32.sqrt()).abs() < 1e-5 && (d[1] - 0.5f32.sqrt()).abs() < 1e-5);
    // Start and goal in one spot: a path of that one place.
    let here = find_path(&world, start, start, AGENT, &opts, free).unwrap();
    assert!(here.length < 1e-6 && here.points.first() == Some(&start) && here.points.last() == Some(&start));
    // A straight walk into a wall is not clear.
    assert!(walk_clear(&world, start, [1.5, 0.5], AGENT));
    assert!(!walk_clear(&world, start, [-0.5, 0.5], AGENT));
}
