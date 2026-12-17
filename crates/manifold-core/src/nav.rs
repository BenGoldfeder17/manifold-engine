//! Path queries for agents a game moves itself (its own zombies, animals, vehicles on foot).
//!
//! Two levels, both pure and deterministic:
//!
//! - **Cell level**: [`cell_path`] (the cells and edges of a shortest walkable route) and
//!   [`next_step_edge`] / [`door_point`] (one step down a distance field from
//!   [`crate::validate::walk_distances_to`], which is how the engine's own NPCs walk). Cheap
//!   and unlimited in range, but a route goes door centre to door centre and knows nothing of
//!   what stands inside a cell.
//! - **Sub-cell level**: [`find_path`], an A* search on a grid inside the cells around the
//!   agent (0.2 cells by default) that goes round walls, pillars, props and whatever the
//!   game's `blocked` test reports (trees, crates, other agents), through doors and across
//!   turned, mirrored and lifted links. It returns waypoints to steer at with
//!   [`crate::motion::try_move`]; a [`PathFollower`] gives the heading to the next waypoint
//!   every frame, however many cells away it is and along the path's own way through portals
//!   ([`direction_to`] is the one-off form, for a point a few cells away).
//!
//! What it is not: a nav mesh. Paths are shortest on the grid (8 directions, then straightened
//! where a straight walk is clear), agents are circles, routes never use jumps or drops beyond
//! what [`crate::motion::try_move`] walks, and nothing is cached between calls.

use crate::motion::{Body, can_stand, try_move};
use crate::topo::{Unfolded, V2, Xf, pass_crawl, unfold, xf_of};
use crate::validate::{can_walk, can_walk_past_props};
use crate::world::{CellId, World};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

/// The edge of `cell` to leave by on a shortest walkable route down `dist_map` (a field from
/// [`crate::validate::walk_distances_to`]): the walkable edge ([`can_walk`]) whose far cell has
/// the smallest distance, the lowest edge index on a tie. `None` when `cell` is outside the
/// world or has no walkable edge.
pub fn next_step_edge(world: &World, cell: CellId, dist_map: &[u32]) -> Option<u8> {
    if (cell as usize) >= world.len() {
        return None;
    }
    let mut best_edge = None;
    let mut best_d = u32::MAX;
    for e in 0..4u8 {
        let edge = &world.cell(cell).edges[e as usize];
        if can_walk(world, cell, e) {
            let nd = dist_map.get(edge.to as usize).copied().unwrap_or(u32::MAX);
            if nd < best_d {
                best_d = nd;
                best_edge = Some(e);
            }
        }
    }
    best_edge
}

/// The point to walk at to leave a cell through the middle of edge `e` (`0..4`): 0.05 cells
/// past the edge, in the cell's own chart.
pub fn door_point(e: u8) -> V2 {
    match e & 3 {
        0 => [1.05, 0.5],
        1 => [0.5, 1.05],
        2 => [-0.05, 0.5],
        _ => [0.5, -0.05],
    }
}

/// A shortest walkable route from cell `from` to cell `to` ([`can_walk`] edges, so one-way
/// doors, vents, steps and void cells are respected): each cell on the way with the edge to
/// leave it by, `from` first; `to` itself is not listed, so the route is as long as the number
/// of steps and empty when `from == to`. `None` when there is no route, when either cell is
/// outside the world, or when more than `max_cells` cells were looked at before `to` was found.
pub fn cell_path(world: &World, from: CellId, to: CellId, max_cells: usize) -> Option<Vec<(CellId, u8)>> {
    if (from as usize) >= world.len() || (to as usize) >= world.len() {
        return None;
    }
    if from == to {
        return Some(Vec::new());
    }
    // Cell -> (the cell it was reached from, the edge taken out of that cell). Lookups only.
    let mut came: HashMap<CellId, (CellId, u8)> = HashMap::new();
    let mut queue = VecDeque::from([from]);
    let mut seen = 1usize;
    'search: while let Some(c) = queue.pop_front() {
        for e in 0..4u8 {
            if !can_walk(world, c, e) {
                continue;
            }
            let next = world.cell(c).edges[e as usize].to;
            if next == from || came.contains_key(&next) {
                continue;
            }
            came.insert(next, (c, e));
            if next == to {
                break 'search;
            }
            seen += 1;
            if seen > max_cells {
                return None;
            }
            queue.push_back(next);
        }
    }
    let mut route = Vec::new();
    let mut at = to;
    while at != from {
        let &(prev, e) = came.get(&at)?;
        route.push((prev, e));
        at = prev;
    }
    route.reverse();
    Some(route)
}

/// A place in the world: `pos` in `cell`'s chart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavPoint {
    pub cell: CellId,
    pub pos: V2,
}

impl NavPoint {
    pub fn new(cell: CellId, pos: V2) -> Self {
        Self { cell, pos }
    }
}

/// Options of [`find_path`]. Start from `NavOptions::default()` and change it with the `with_*`
/// methods (or assign the fields).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NavOptions {
    /// Grid nodes per cell side (`1..=16`): 5 gives a node every 0.2 cells (0.4 m).
    pub resolution: u8,
    /// Most nodes the search expands before it gives up.
    pub max_nodes: usize,
    /// The search stays within this many walkable cell steps of the start cell (at most 90); a
    /// goal further away is not found (route there with [`cell_path`] and path to a cell on the
    /// way).
    pub max_cells: u32,
    /// Drop waypoints wherever the agent can walk straight to a later one. Off, the path lists
    /// every grid node it passes.
    pub smooth: bool,
    /// When the goal cannot be reached (it is walled off, the spot is occupied, or `max_nodes`
    /// ran out), return the path to the reachable node nearest the goal with
    /// [`NavPath::partial`] set instead of `None`.
    pub allow_partial: bool,
}

impl Default for NavOptions {
    fn default() -> Self {
        Self { resolution: 5, max_nodes: 4096, max_cells: 18, smooth: true, allow_partial: false }
    }
}

impl NavOptions {
    /// See [`NavOptions::resolution`].
    pub fn with_resolution(mut self, nodes_per_cell_side: u8) -> Self {
        self.resolution = nodes_per_cell_side;
        self
    }

    /// See [`NavOptions::max_nodes`].
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// See [`NavOptions::max_cells`].
    pub fn with_max_cells(mut self, max_cells: u32) -> Self {
        self.max_cells = max_cells;
        self
    }

    /// See [`NavOptions::smooth`].
    pub fn with_smooth(mut self, smooth: bool) -> Self {
        self.smooth = smooth;
        self
    }

    /// See [`NavOptions::allow_partial`].
    pub fn with_partial(mut self, allow_partial: bool) -> Self {
        self.allow_partial = allow_partial;
        self
    }
}

/// A path from [`find_path`]. Walk it with a [`PathFollower`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct NavPath {
    /// Waypoints from the start (first) to the goal or, for a partial path, to the reachable
    /// node nearest it (last), each in its own cell's chart. The agent can walk straight from
    /// each to the next ([`walk_clear`]). With [`NavOptions::smooth`] two neighbours can be many
    /// cells apart.
    pub points: Vec<NavPoint>,
    /// One per leg (`points.len() - 1` of them): `legs[k]` is the straight walk from
    /// `points[k]` to `points[k + 1]` as an offset in `points[k]`'s chart, along the way the
    /// path takes through the cell edges. So `points[k].pos + legs[k]` is where the next
    /// waypoint lies for an agent standing at `points[k]`, with no search for its cell.
    pub legs: Vec<V2>,
    /// Walking length of the path in cells.
    pub length: f32,
    /// True when the path stops short of the goal (only with [`NavOptions::allow_partial`]).
    pub partial: bool,
}

/// Walk `agent` in a straight line from `from` by `delta` (in `from`'s chart) with
/// [`try_move`]: where it arrives if nothing stopped or deflected it, it touched no exit
/// panel, entered no void cell and `blocked` was false all along; `None` otherwise.
fn walk_segment(
    world: &World,
    from: NavPoint,
    delta: V2,
    agent: Body,
    blocked: Option<&dyn Fn(CellId, V2) -> bool>,
) -> Option<NavPoint> {
    let finite = [from.pos[0], from.pos[1], delta[0], delta[1], agent.radius, agent.height];
    if finite.iter().any(|v| !v.is_finite()) || (from.cell as usize) >= world.len() {
        return None;
    }
    let len = delta[0].hypot(delta[1]);
    if len < 1.0e-9 {
        return Some(from);
    }
    // One `try_move` sub-step at a time, to see every cell the walk passes.
    let n = ((len / (agent.radius * 0.45).max(0.02)).ceil() as usize).clamp(1, 4096);
    let mut step = [delta[0] / n as f32, delta[1] / n as f32];
    let mut at = from;
    for _ in 0..n {
        let mv = try_move(world, at.cell, at.pos, step, agent);
        if mv.blocked || mv.touched_exit.is_some() {
            return None;
        }
        if mv.cell != at.cell && world.is_void_cell(mv.cell) {
            return None;
        }
        step = mv.xf.dir(step);
        at = NavPoint { cell: mv.cell, pos: mv.p };
        if blocked.is_some_and(|b| b(at.cell, at.pos)) {
            return None;
        }
    }
    Some(at)
}

/// Whether `agent` can walk in a straight line from `from` to the point `to_in_from_chart`
/// (given in `from`'s chart, so it may lie outside `0..1` when the walk crosses cell edges):
/// [`try_move`] carries it all the way without stopping or sliding, it touches no exit panel
/// and enters no void cell. This is the test every leg of a [`find_path`] path passes.
pub fn walk_clear(world: &World, from: NavPoint, to_in_from_chart: V2, agent: Body) -> bool {
    let delta = [to_in_from_chart[0] - from.pos[0], to_in_from_chart[1] - from.pos[1]];
    walk_segment(world, from, delta, agent, None).is_some()
}

/// Unit direction from `from` towards `to`, in `from.cell`'s chart: where to steer to walk at
/// a point that is in another cell. `to`'s cell is looked for within `max_depth` walkable
/// or crawlable cell steps of `from`'s cell and placed by the first (shortest) way there, so
/// across a portal the direction leads through the portal.
///
/// `None` means one of three things, and none of them is "arrived" unless you know the cells
/// are near: `to`'s cell is more than `max_depth` steps away (or not reachable at all), the
/// two points coincide, or an input is non-finite or outside the world. Every call floods the
/// cells within `max_depth` steps, so this is for a one-off heading to something a few cells
/// away.
///
/// To walk a [`find_path`] path use a [`PathFollower`] instead. A smoothed leg can span the
/// whole search window ([`NavOptions::max_cells`], 18 steps by default), so a small
/// `max_depth` gives `None` for it; and in an impossible space a cell several steps away can
/// be reachable two ways with different directions, of which this picks the one with fewer
/// steps, not necessarily the leg's own. The follower needs no flood and has neither problem.
pub fn direction_to(world: &World, from: NavPoint, to: NavPoint, max_depth: u32) -> Option<V2> {
    let finite = [from.pos[0], from.pos[1], to.pos[0], to.pos[1]];
    if finite.iter().any(|v| !v.is_finite()) || (from.cell as usize) >= world.len() || (to.cell as usize) >= world.len()
    {
        return None;
    }
    let to_from = if from.cell == to.cell {
        Xf::IDENTITY
    } else {
        let d = max_depth.min(MAX_WINDOW_STEPS) as usize;
        let cap = 2 * d * (d + 1) + 1;
        unfold(world, from.cell, max_depth, cap, pass_crawl).into_iter().find(|u| u.cell == to.cell)?.to_root
    };
    let p = to_from.point(to.pos);
    let d = [p[0] - from.pos[0], p[1] - from.pos[1]];
    let len = d[0].hypot(d[1]);
    (len > 1.0e-6).then(|| [d[0] / len, d[1] / len])
}

/// What [`PathFollower::steer`] says to do this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NavSteer {
    /// Walk along `dir` (a unit vector in the agent's own cell's chart); the waypoint aimed at
    /// is `dist` cells away, so move `min(speed * dt, dist)`.
    Toward { dir: V2, dist: f32 },
    /// The last waypoint is reached (or the path has no legs).
    Arrived,
    /// The agent is in a cell the follower was not told about ([`PathFollower::moved`]) and
    /// that is not the next waypoint's cell: it was teleported or carried off. Plan again.
    Lost,
}

/// Walks an agent along a [`NavPath`]: keeps the next waypoint in the agent's current chart,
/// carried through every cell edge the agent crosses, so steering is a subtraction whatever
/// the distance and follows the path's own way through portals.
///
/// Each frame: [`PathFollower::steer`], move the agent with [`try_move`] along the direction
/// it gives, then tell the follower with [`PathFollower::moved`]. It is `Copy` and holds no
/// reference to the path; pass the same path every time and make a new follower for a new path.
/// An agent pushed aside inside the path's cells is steered back at the waypoint. A follower
/// cannot see an agent that is stuck (something new in the way): watch for no progress and
/// plan again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathFollower {
    /// Index in `path.points` of the waypoint aimed at.
    next: usize,
    /// The cell the agent is believed to be in.
    cell: CellId,
    /// The waypoint aimed at, in `cell`'s chart.
    target: V2,
}

impl PathFollower {
    /// A follower for an agent standing at `path.points[0]`.
    pub fn new(path: &NavPath) -> Self {
        let (cell, target) = match (path.points.first(), path.legs.first()) {
            (Some(p), Some(leg)) => (p.cell, [p.pos[0] + leg[0], p.pos[1] + leg[1]]),
            (Some(p), None) => (p.cell, p.pos),
            (None, _) => (0, [0.0, 0.0]),
        };
        Self { next: 1, cell, target }
    }

    /// Index in `path.points` of the waypoint aimed at; `path.points.len()` once arrived.
    pub fn next_index(&self) -> usize {
        self.next
    }

    /// The waypoint aimed at, in the chart of the cell the agent is in (it can lie outside
    /// `0..1`: the waypoint is then in another cell).
    pub fn target(&self) -> V2 {
        self.target
    }

    /// Where to walk from `here` (the agent's cell and position now). A waypoint counts as
    /// reached within `arrive` cells of it (at least 0.0001; 0.05 is a good value for a
    /// walking agent), once the agent is in the waypoint's cell (the last waypoint: in any
    /// cell), and the follower then aims at the next one.
    pub fn steer(&mut self, path: &NavPath, here: NavPoint, arrive: f32) -> NavSteer {
        if !(here.pos[0].is_finite() && here.pos[1].is_finite()) {
            return NavSteer::Lost;
        }
        let arrive = if arrive.is_finite() { arrive.max(1.0e-4) } else { 1.0e-4 };
        loop {
            let Some(&aim) = path.points.get(self.next) else {
                return NavSteer::Arrived;
            };
            let in_cell = here.cell == aim.cell;
            if here.cell != self.cell {
                if !in_cell {
                    return NavSteer::Lost;
                }
                // Carried into the waypoint's own cell unseen: its place there is known exactly.
                // (Not otherwise: in a cell linked to itself the path's way to the waypoint can
                // go out over an edge, and the carried target keeps to that way.)
                (self.cell, self.target) = (aim.cell, aim.pos);
            }
            let d = [self.target[0] - here.pos[0], self.target[1] - here.pos[1]];
            let dist = d[0].hypot(d[1]);
            if dist <= arrive && (in_cell || self.next + 1 == path.points.len()) {
                self.next += 1;
                if let Some(leg) = path.legs.get(self.next - 1).filter(|_| in_cell) {
                    self.target = [aim.pos[0] + leg[0], aim.pos[1] + leg[1]];
                }
                continue;
            }
            if dist <= 1.0e-6 {
                // On the waypoint's spot but not in its cell: the charts no longer agree.
                return NavSteer::Lost;
            }
            return NavSteer::Toward { dir: [d[0] / dist, d[1] / dist], dist };
        }
    }

    /// Tell the follower the agent moved: `cell` is the cell it is in now and `xf` the chart
    /// transform of the move (`Moved::cell` and `Moved::xf` of [`try_move`]; the identity for a
    /// move inside one cell). Call it once after every move, or [`PathFollower::steer`] reports
    /// [`NavSteer::Lost`] when the agent turns up in a cell it was not followed into.
    pub fn moved(&mut self, cell: CellId, xf: Xf) {
        // Also within one cell: a move over an edge of a cell linked to itself changes the chart.
        self.target = xf.point(self.target);
        self.cell = cell;
    }
}

/// Most cell steps a search window or [`direction_to`] looks out (a flat grid has 16,381 cells
/// within 90 steps).
const MAX_WINDOW_STEPS: u32 = 90;

/// Cost of a straight and of a diagonal grid step.
const STRAIGHT: u32 = 10;
const DIAGONAL: u32 = 14;
/// Node id of the goal point itself (not a grid node).
const GOAL: u32 = u32::MAX - 1;
const NONE: u32 = u32::MAX;
const NO_EDGE: u8 = 4;
/// The eight grid moves: the four straight ones first.
const MOVES: [(i32, i32); 8] = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)];

/// The grid of one search: the cells within reach of the start, unfolded into the start
/// cell's chart, with `res * res` nodes each. Node id = `slot * res * res + iy * res + ix`.
struct Grid<'a, F: Fn(CellId, V2) -> bool> {
    world: &'a World,
    agent: Body,
    blocked: F,
    res: i32,
    cells: Vec<Unfolded>,
    /// Cell id -> index in `cells` (lookups only).
    slot_of: HashMap<CellId, u32>,
    /// Per node: 0 = not tested yet, 1 = the agent can stand there, 2 = it cannot.
    open: Vec<u8>,
    /// Per cell edge: 0 = not tested yet, 1 = walkable, 2 = not.
    edge_ok: Vec<u8>,
    /// Grid moves `(from, to)` walk-tested so far ([`Grid::move_walks`]) and the answer.
    walks: HashMap<(u32, u32), bool>,
}

impl<F: Fn(CellId, V2) -> bool> Grid<'_, F> {
    fn per_cell(&self) -> u32 {
        (self.res * self.res) as u32
    }

    fn node(&self, slot: u32, ix: i32, iy: i32) -> u32 {
        slot * self.per_cell() + (iy * self.res + ix) as u32
    }

    fn split(&self, node: u32) -> (u32, i32, i32) {
        let local = (node % self.per_cell()) as i32;
        (node / self.per_cell(), local % self.res, local / self.res)
    }

    fn point(&self, node: u32) -> NavPoint {
        let (slot, ix, iy) = self.split(node);
        let r = self.res as f32;
        NavPoint { cell: self.cells[slot as usize].cell, pos: [(ix as f32 + 0.5) / r, (iy as f32 + 0.5) / r] }
    }

    /// The node's position in the start cell's chart.
    fn unfolded(&self, node: u32) -> V2 {
        let p = self.point(node);
        self.cells[(node / self.per_cell()) as usize].to_root.point(p.pos)
    }

    fn is_open(&mut self, node: u32) -> bool {
        if self.open[node as usize] == 0 {
            let p = self.point(node);
            let free = can_stand(self.world, p.cell, p.pos, self.agent) && !(self.blocked)(p.cell, p.pos);
            self.open[node as usize] = if free { 1 } else { 2 };
        }
        self.open[node as usize] == 1
    }

    fn edge_walkable(&mut self, slot: u32, e: u8) -> bool {
        let at = slot as usize * 4 + e as usize;
        if self.edge_ok[at] == 0 {
            let ok = can_walk_past_props(self.world, self.cells[slot as usize].cell, e);
            self.edge_ok[at] = if ok { 1 } else { 2 };
        }
        self.edge_ok[at] == 1
    }

    /// The transform from node `from`'s chart into the chart of the node a grid move across
    /// `edge` ([`NO_EDGE`] inside a cell) leads to.
    fn move_xf(&self, from: u32, edge: u8) -> Xf {
        if edge == NO_EDGE {
            Xf::IDENTITY
        } else {
            xf_of(edge, &self.world.cell(self.point(from).cell).edges[edge as usize])
        }
    }

    /// The walk test of the grid move from `from` to `to` across `edge`: the agent walks
    /// straight from one node centre to the other ([`walk_segment`]) without being stopped or
    /// deflected and with `blocked` false at every sub-step, and arrives in `to`'s cell. The
    /// search asks it lazily (only for the move a node is about to be expanded through), and
    /// the answer is kept, so a move is walked at most once per [`find_path`] call.
    fn move_walks(&mut self, from: u32, to: u32, edge: u8) -> bool {
        if let Some(&ok) = self.walks.get(&(from, to)) {
            return ok;
        }
        let (prev, p) = (self.point(from), self.point(to));
        let target = self.move_xf(from, edge).inverse().point(p.pos);
        let delta = [target[0] - prev.pos[0], target[1] - prev.pos[1]];
        let ok =
            walk_segment(self.world, prev, delta, self.agent, Some(&self.blocked)).is_some_and(|a| a.cell == p.cell);
        self.walks.insert((from, to), ok);
        ok
    }

    /// The open node one grid move from `node` and the cell edge the move crosses
    /// ([`NO_EDGE`] inside a cell). A move may cross one edge, not a cell corner.
    fn neighbour(&mut self, node: u32, dx: i32, dy: i32) -> Option<(u32, u8)> {
        let (slot, ix, iy) = self.split(node);
        let (tx, ty) = (ix + dx, iy + dy);
        let (out_x, out_y) = (tx < 0 || tx >= self.res, ty < 0 || ty >= self.res);
        let (next, edge) = match (out_x, out_y) {
            (false, false) => (self.node(slot, tx, ty), NO_EDGE),
            (true, true) => return None,
            _ => {
                let e = if tx >= self.res {
                    0
                } else if ty >= self.res {
                    1
                } else if tx < 0 {
                    2
                } else {
                    3
                };
                if !self.edge_walkable(slot, e) {
                    return None;
                }
                let link = &self.world.cell(self.cells[slot as usize].cell).edges[e as usize];
                let &to_slot = self.slot_of.get(&link.to)?;
                let r = self.res as f32;
                let p = xf_of(e, link).point([(tx as f32 + 0.5) / r, (ty as f32 + 0.5) / r]);
                let (nx, ny) = ((p[0] * r).floor() as i32, (p[1] * r).floor() as i32);
                if nx < 0 || nx >= self.res || ny < 0 || ny >= self.res {
                    return None;
                }
                (self.node(to_slot, nx, ny), e)
            }
        };
        self.is_open(next).then_some((next, edge))
    }

    /// The moves out of `node`: `(neighbour, cost, edge crossed)`. A diagonal needs both
    /// straight moves beside it, so a path never cuts a corner.
    fn moves(&mut self, node: u32, out: &mut Vec<(u32, u32, u8)>) {
        out.clear();
        let mut straight = [false; 4];
        for (k, (dx, dy)) in MOVES.into_iter().enumerate() {
            if k >= 4 {
                // MOVES[4..] are (E,N), (W,N), (W,S), (E,S).
                let (a, b) = [(0, 1), (2, 1), (2, 3), (0, 3)][k - 4];
                if !(straight[a] && straight[b]) {
                    continue;
                }
            }
            if let Some((next, edge)) = self.neighbour(node, dx, dy) {
                if k < 4 {
                    straight[k] = true;
                }
                out.push((next, if k < 4 { STRAIGHT } else { DIAGONAL }, edge));
            }
        }
    }

    /// The open nodes within a step and a half of `at` (in its cell or just over one of its
    /// edges) that the agent can walk straight to (`to_node`) or from (`!to_node`): the node,
    /// the cost of that walk, and the transform from the chart the walk starts in to the chart
    /// it ends in.
    fn nodes_near(&mut self, at: NavPoint, to_node: bool) -> Vec<(u32, u32, Xf)> {
        let Some(&slot) = self.slot_of.get(&at.cell) else {
            return Vec::new();
        };
        let r = self.res as f32;
        let (cx, cy) = ((at.pos[0] * r).floor() as i32, (at.pos[1] * r).floor() as i32);
        let same =
            |a: NavPoint, b: NavPoint| a.cell == b.cell && (a.pos[0] - b.pos[0]).hypot(a.pos[1] - b.pos[1]) < 1.0e-3;
        let mut found = Vec::new();
        for iy in cy - 2..=cy + 2 {
            for ix in cx - 2..=cx + 2 {
                // The node's place in `at`'s chart, and how far it is in grid steps.
                let local = [(ix as f32 + 0.5) / r, (iy as f32 + 0.5) / r];
                let d = [local[0] - at.pos[0], local[1] - at.pos[1]];
                let dist = d[0].hypot(d[1]) * r;
                if dist > 1.5 {
                    continue;
                }
                let (out_x, out_y) = (ix < 0 || ix >= self.res, iy < 0 || iy >= self.res);
                // The node, and the transform from `at`'s chart into the node's.
                let (node, over) = match (out_x, out_y) {
                    (false, false) => (self.node(slot, ix, iy), Xf::IDENTITY),
                    (true, true) => continue,
                    _ => {
                        let e = if ix >= self.res {
                            0
                        } else if iy >= self.res {
                            1
                        } else if ix < 0 {
                            2
                        } else {
                            3
                        };
                        let link = self.world.cell(at.cell).edges[e as usize];
                        let Some(&to_slot) = self.slot_of.get(&link.to).filter(|_| link.linked()) else {
                            continue;
                        };
                        // Walked from `at` it is this edge; walked to `at`, the far cell's edge back.
                        let walkable = if to_node {
                            self.edge_walkable(slot, e)
                        } else {
                            self.world.cell(link.to).edges[(link.to_edge & 3) as usize].to == at.cell
                                && self.edge_walkable(to_slot, link.to_edge & 3)
                        };
                        if !walkable {
                            continue;
                        }
                        let over = xf_of(e, &link);
                        let p = over.point(local);
                        let (nx, ny) = ((p[0] * r).floor() as i32, (p[1] * r).floor() as i32);
                        if nx < 0 || nx >= self.res || ny < 0 || ny >= self.res {
                            continue;
                        }
                        (self.node(to_slot, nx, ny), over)
                    }
                };
                if !self.is_open(node) {
                    continue;
                }
                let p = self.point(node);
                let cost = (dist * STRAIGHT as f32).round() as u32;
                if to_node {
                    if walk_segment(self.world, at, d, self.agent, None).is_some_and(|a| same(a, p)) {
                        found.push((node, cost, over));
                    }
                } else {
                    let back = over.dir([-d[0], -d[1]]);
                    if walk_segment(self.world, p, back, self.agent, None).is_some_and(|a| same(a, at)) {
                        found.push((node, cost, over.inverse()));
                    }
                }
            }
        }
        found
    }
}

/// Octile distance between two points of one chart, in grid cost units.
fn octile(a: V2, b: V2, res: f32) -> u32 {
    let (dx, dy) = ((a[0] - b[0]).abs() * res, (a[1] - b[1]).abs() * res);
    let (long, short) = (dx.max(dy), dx.min(dy));
    (long * STRAIGHT as f32 + short * (DIAGONAL - STRAIGHT) as f32).floor() as u32
}

/// What one search found.
struct Found {
    /// The grid nodes from the first after the start to the last, each with the cell edge it
    /// was entered by ([`NO_EDGE`] inside a cell, and for the first).
    nodes: Vec<(u32, u8)>,
    /// Whether the last node is one the goal point is walked to from.
    reached: bool,
    /// The start's chart into the first node's.
    first: Xf,
    /// The last node's chart into the goal's (identity for a partial path).
    last: Xf,
}

/// One search over `grid`.
fn search<F: Fn(CellId, V2) -> bool>(
    grid: &mut Grid<'_, F>,
    start: NavPoint,
    goal: NavPoint,
    goal_unfolded: V2,
    opts: &NavOptions,
) -> Option<Found> {
    let total = grid.open.len();
    let res = grid.res as f32;
    let mut g = vec![NONE; total];
    let mut parent = vec![(NONE, NO_EDGE); total];
    let mut done = vec![false; total];
    // Goal point: reached from the nodes around it.
    let goal_links = grid.nodes_near(goal, false);
    let (mut goal_g, mut goal_parent) = (NONE, NONE);
    // Smallest (f, h, node) first: equal costs always come out in the same order.
    let mut heap: BinaryHeap<Reverse<(u32, u32, u32)>> = BinaryHeap::new();
    // Every way into a node offered so far: `(g through it, from, edge)`, `from` an expanded
    // node or NONE for the start. A grid move is walk-tested only when the node it leads to
    // comes up for expansion through it; if it fails, the node falls back on its best other
    // offer whose move walks, so the search itself routes round what the walk test meets.
    let mut offers: HashMap<u32, Vec<(u32, u32, u8)>> = HashMap::new();
    let start_links = grid.nodes_near(start, true);
    for &(node, cost, _) in &start_links {
        g[node as usize] = cost;
        offers.entry(node).or_default().push((cost, NONE, NO_EDGE));
        let h = octile(grid.unfolded(node), goal_unfolded, res);
        heap.push(Reverse((cost + h, h, node)));
    }
    let mut nearest: Option<(u32, u32, u32)> = None;
    let mut expanded = 0usize;
    let mut moves = Vec::with_capacity(8);
    let mut reached = false;
    while let Some(Reverse((f, h, node))) = heap.pop() {
        if node == GOAL {
            reached = true;
            break;
        }
        if done[node as usize] || f != g[node as usize].saturating_add(h) {
            continue;
        }
        let (from, edge) = parent[node as usize];
        if from != NONE && !grid.move_walks(from, node, edge) {
            // Cheapest other offer whose move walks (the start's need no test); ties go to the
            // smaller node id, so the same inputs give the same path.
            let list = offers.get_mut(&node).expect("a node in the heap was offered");
            list.sort_unstable();
            let mut next_best = None;
            for &(through, w, e) in list.iter() {
                if w == NONE || grid.move_walks(w, node, e) {
                    next_best = Some((through, w, e));
                    break;
                }
            }
            match next_best {
                Some((through, w, e)) => {
                    g[node as usize] = through;
                    parent[node as usize] = (w, e);
                    heap.push(Reverse((through + h, h, node)));
                }
                // Unreachable for now; a later expansion may still offer a way in.
                None => {
                    g[node as usize] = NONE;
                    parent[node as usize] = (NONE, NO_EDGE);
                }
            }
            continue;
        }
        done[node as usize] = true;
        if nearest.is_none_or(|(best_h, best_g, _)| (h, g[node as usize]) < (best_h, best_g)) {
            nearest = Some((h, g[node as usize], node));
        }
        expanded += 1;
        if expanded > opts.max_nodes {
            break;
        }
        if let Some(&(_, cost, _)) = goal_links.iter().find(|link| link.0 == node) {
            let through = g[node as usize] + cost;
            if through < goal_g {
                goal_g = through;
                goal_parent = node;
                heap.push(Reverse((through, 0, GOAL)));
            }
        }
        grid.moves(node, &mut moves);
        for &(next, cost, edge) in &moves {
            let through = g[node as usize] + cost;
            if done[next as usize] {
                continue;
            }
            offers.entry(next).or_default().push((through, node, edge));
            if through < g[next as usize] {
                g[next as usize] = through;
                parent[next as usize] = (node, edge);
                let h = octile(grid.unfolded(next), goal_unfolded, res);
                heap.push(Reverse((through + h, h, next)));
            }
        }
    }
    let last_node = if reached {
        goal_parent
    } else if opts.allow_partial {
        nearest?.2
    } else {
        return None;
    };
    let mut nodes = Vec::new();
    let mut at = last_node;
    while at != NONE {
        let (prev, edge) = parent[at as usize];
        nodes.push((at, edge));
        at = prev;
    }
    nodes.reverse();
    // The chain begins at a node walked to from the start, and ends (when the goal was
    // reached) at one the goal is walked to from.
    let first = start_links.iter().find(|link| link.0 == nodes[0].0)?.2;
    let last = if reached { goal_links.iter().find(|link| link.0 == last_node)?.2 } else { Xf::IDENTITY };
    Some(Found { nodes, reached, first, last })
}

/// A path for `agent` from `start` to `goal`, or `None`.
///
/// The search runs on a grid of [`NavOptions::resolution`] nodes per cell side over the cells
/// within [`NavOptions::max_cells`] steps of the start. A node is free when the agent can
/// stand there ([`can_stand`]: walls, door jambs, pillars, props, steps and low ceilings) and
/// `blocked(cell, pos)` is false: pass the game's own obstacle test (bodies, other agents;
/// `manifold_physics::PhysicsWorld::nav_blocker` tests the physics bodies), or `|_, _| false`.
/// Moves go to the eight neighbours, never across a corner, and across a cell edge only where
/// [`can_walk_past_props`] allows (not into void cells, not back through a one-way door, not
/// up a step or down a drop too high) with the far point placed by the edge's own transform,
/// so turned, mirrored and lifted links are followed. A move is used only if the agent can walk
/// it straight from node centre to node centre with `blocked` false all along (tested in the
/// search, so the path goes round an obstacle thinner than the node spacing rather than through
/// it, and is `None` only when no way of such moves exists). Every leg of the returned path passes
/// [`walk_clear`], and `blocked` is false along it, tested at the walk's sub-steps (at most
/// `max(0.45 * agent.radius, 0.02)` cells apart), with one exception: a leg straight from
/// `start` to the first grid node, or from the last grid node to `goal` (at most a step and a
/// half of the grid long), is tested only at that node, so an agent that starts against an
/// obstacle can still walk away. With [`NavOptions::smooth`] the legs are as long as such a
/// walk allows.
///
/// The first point is `start` and, for a complete path, the last is `goal` exactly; no two
/// neighbouring points are the same place (a path whose start is its goal is those two points
/// with a zero leg). Start and
/// goal must each be within a step and a half of a free node (in their cell or just over one
/// of its edges) with a clear walk between them and it; otherwise, and when
/// the goal is walled off or [`NavOptions::max_nodes`] runs out, the result is `None`, or with
/// [`NavOptions::allow_partial`] the path to the free node nearest the goal.
///
/// Walk the result with a [`PathFollower`]. With [`NavOptions::smooth`] a leg can cross many
/// cells, so do not look for the next waypoint's cell with a short [`direction_to`] flood.
///
/// The path is the shortest on the grid in ordinary (Euclidean) layouts. Across portals the
/// search is guided by where the goal lies along the first way found to its cell, which keeps
/// it valid but may make it longer than the best when a level offers two very different ways.
/// The same inputs always give the same path. `None` for a non-finite or out-of-world input,
/// a start the agent cannot walk away from, and a goal cell beyond `max_cells`.
pub fn find_path(
    world: &World,
    start: NavPoint,
    goal: NavPoint,
    agent: Body,
    opts: &NavOptions,
    blocked: impl Fn(CellId, V2) -> bool,
) -> Option<NavPath> {
    let numbers = [start.pos[0], start.pos[1], goal.pos[0], goal.pos[1], agent.radius, agent.height];
    let inside = |p: V2| (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]);
    if numbers.iter().any(|v| !v.is_finite())
        || (start.cell as usize) >= world.len()
        || (goal.cell as usize) >= world.len()
        || !inside(start.pos)
        || !inside(goal.pos)
    {
        return None;
    }
    let res = i32::from(opts.resolution.clamp(1, 16));
    let per_cell = (res * res) as usize;
    // No more cells than a flat grid has within `max_cells` steps.
    let d = opts.max_cells.min(MAX_WINDOW_STEPS) as usize;
    let cap = 2 * d * (d + 1) + 1;
    let cells = unfold(world, start.cell, opts.max_cells, cap, pass_crawl);
    let slot_of: HashMap<CellId, u32> = cells.iter().enumerate().map(|(i, u)| (u.cell, i as u32)).collect();
    let goal_unfolded = cells[*slot_of.get(&goal.cell)? as usize].to_root.point(goal.pos);
    let mut grid = Grid {
        world,
        agent,
        blocked,
        res,
        open: vec![0; cells.len() * per_cell],
        edge_ok: vec![0; cells.len() * 4],
        cells,
        slot_of,
        walks: HashMap::new(),
    };

    // Every grid move of the result passed the walk test (`Grid::move_walks`) in the search.
    let Found { nodes, reached, first, last } = search(&mut grid, start, goal, goal_unfolded, opts)?;
    // The raw path: every point with the transform from its chart into the next one's.
    let mut raw: Vec<(NavPoint, Xf)> = vec![(start, first)];
    for (k, &(node, edge)) in nodes.iter().enumerate() {
        if k > 0 {
            let (prev_node, _) = nodes[k - 1];
            debug_assert!(grid.walks.get(&(prev_node, node)) == Some(&true), "an untested move");
            raw.last_mut().expect("the start is in").1 = grid.move_xf(prev_node, edge);
        }
        raw.push((grid.point(node), Xf::IDENTITY));
    }
    if reached {
        raw.last_mut().expect("the start is in").1 = last;
        raw.push((goal, Xf::IDENTITY));
    }
    let points = without_repeats(if opts.smooth { straighten(&grid, &raw) } else { legs(&raw) });
    let length = points.iter().map(|(_, leg)| leg[0].hypot(leg[1])).sum();
    Some(NavPath {
        legs: points.iter().skip(1).map(|&(_, leg)| leg).collect(),
        points: points.into_iter().map(|(p, _)| p).collect(),
        length,
        partial: !reached,
    })
}

/// Drop the points that repeat the one before (a start or goal that is itself a grid node
/// centre), keeping the first and the last point as given. A path of nothing but one place
/// keeps its two ends.
fn without_repeats(points: Vec<(NavPoint, V2)>) -> Vec<(NavPoint, V2)> {
    let last = points.len().saturating_sub(1);
    let mut out: Vec<(NavPoint, V2)> = Vec::with_capacity(points.len());
    for (k, (p, leg)) in points.into_iter().enumerate() {
        let repeat = out.last().is_some_and(|(prev, _)| prev.cell == p.cell && leg[0].hypot(leg[1]) < 1.0e-6);
        if !repeat || (k == last && out.len() == 1) {
            out.push((p, leg));
        } else if out.len() > 1 {
            // The same place as the point before: keep this one (it may be the goal itself)
            // with the leg that led to that one.
            out.last_mut().expect("not empty").0 = p;
        }
    }
    out
}

/// Where the points after `raw[from]` lie in `raw[from]`'s chart, following the path's own
/// way through the cell edges.
fn unfolded_from(raw: &[(NavPoint, Xf)], from: usize) -> Vec<V2> {
    let mut to_anchor = Xf::IDENTITY;
    let mut out = Vec::with_capacity(raw.len() - from);
    out.push(raw[from].0.pos);
    for k in from + 1..raw.len() {
        to_anchor = raw[k - 1].1.inverse().then(&to_anchor);
        out.push(to_anchor.point(raw[k].0.pos));
    }
    out
}

/// Every raw point with the leg that leads to it (in the previous point's chart).
fn legs(raw: &[(NavPoint, Xf)]) -> Vec<(NavPoint, V2)> {
    let mut out = vec![(raw[0].0, [0.0, 0.0])];
    for k in 1..raw.len() {
        let here = raw[k - 1].1.inverse().point(raw[k].0.pos);
        let prev = raw[k - 1].0.pos;
        out.push((raw[k].0, [here[0] - prev[0], here[1] - prev[1]]));
    }
    out
}

/// String-pull the raw path: from each kept point go straight to the furthest later point the
/// agent can walk to (found by doubling, then halving), with the leg that leads to each.
fn straighten<F: Fn(CellId, V2) -> bool>(grid: &Grid<'_, F>, raw: &[(NavPoint, Xf)]) -> Vec<(NavPoint, V2)> {
    let mut out = vec![(raw[0].0, [0.0, 0.0])];
    let last = raw.len() - 1;
    let mut i = 0;
    while i < last {
        let seen = unfolded_from(raw, i);
        let leg = |j: usize| [seen[j - i][0] - seen[0][0], seen[j - i][1] - seen[0][1]];
        let clear = |j: usize| {
            j == i + 1
                || walk_segment(grid.world, raw[i].0, leg(j), grid.agent, Some(&grid.blocked)).is_some_and(|a| {
                    let want = raw[j].0;
                    a.cell == want.cell && (a.pos[0] - want.pos[0]).hypot(a.pos[1] - want.pos[1]) < 1.0e-3
                })
        };
        let mut good = i + 1;
        let mut jump = 1;
        loop {
            let probe = (good + jump).min(last);
            if probe == good {
                break;
            }
            if clear(probe) {
                good = probe;
                jump *= 2;
            } else {
                let (mut lo, mut hi) = (good, probe);
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if clear(mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                good = lo;
                break;
            }
        }
        out.push((raw[good].0, leg(good)));
        i = good;
    }
    out
}
