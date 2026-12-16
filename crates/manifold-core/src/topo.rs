//! Manifold gluing transformations, topological flooding, vertex rings, and Euclidean coordinate maps.

use crate::world::{CellId, Edge, NO_CELL, Pose, World};
use std::collections::{HashMap, HashSet, VecDeque};

pub type V2 = [f32; 2];

/// Outward unit normals of edges `0=East, 1=North, 2=West, 3=South`.
pub const EDGE_N: [V2; 4] = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];

/// Counter-clockwise unit tangents of edges `0=East, 1=North, 2=West, 3=South`.
pub const EDGE_T: [V2; 4] = [[0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]];

/// Start corners of edges `0..4` (`0=SE, 1=NE, 2=NW, 3=SW`).
pub const EDGE_A: [V2; 4] = [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]];

/// Local `(depth_from_edge, fraction_along_edge)` coordinates of point `p` relative to edge `e`.
pub fn edge_coords(e: u8, p: V2) -> (f32, f32) {
    let (n, t, a) = (EDGE_N[e as usize], EDGE_T[e as usize], EDGE_A[e as usize]);
    let r = [p[0] - a[0], p[1] - a[1]];
    (-(r[0] * n[0] + r[1] * n[1]), r[0] * t[0] + r[1] * t[1])
}

/// Inverse of [`edge_coords`].
pub fn edge_point(e: u8, d: f32, f: f32) -> V2 {
    let (n, t, a) = (EDGE_N[e as usize], EDGE_T[e as usize], EDGE_A[e as usize]);
    [a[0] + f * t[0] - d * n[0], a[1] + f * t[1] - d * n[1]]
}

/// Pose just in front of the visible wall surface of `edge` of `cell`, facing into the cell.
///
/// The visible surface of a wall is [`crate::consts::WALL_T`] (0.06 cells) inside the cell edge,
/// not on it, so something placed closer than that to the edge is inside the wall and invisible.
/// The pose is `WALL_T + standoff` cells from the edge (`standoff` = free space between the wall
/// surface and the placed object's back; `0.01..0.05` avoids z-fighting). `along` is the position
/// along the wall in `0..=1`, counted counter-clockwise seen from above like blueprint wall
/// offsets: East runs south to north, North east to west, West north to south, South west to
/// east. The yaw faces the cell (the inward normal). Height is left to `z_offset`.
///
/// No range checks here: see [`World::wall_mount_pose`] for the checked version.
pub fn wall_mount_pose(cell: CellId, edge: u8, along: f32, standoff: f32) -> Pose {
    let e = (edge & 3) as usize;
    let p = edge_point(edge & 3, crate::consts::WALL_T + standoff, along);
    let yaw = (-EDGE_N[e][1]).atan2(-EDGE_N[e][0]);
    Pose::new(cell, p[0], p[1], yaw)
}

/// Rigid 2D chart transition + vertical elevation shift `dz` + orientation parity `mirror`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xf {
    pub m: [[f32; 2]; 2],
    pub t: V2,
    pub dz: f32,
    pub mirror: bool,
}

impl Xf {
    pub const IDENTITY: Xf = Xf { m: [[1.0, 0.0], [0.0, 1.0]], t: [0.0, 0.0], dz: 0.0, mirror: false };

    pub fn point(&self, p: V2) -> V2 {
        [
            self.m[0][0] * p[0] + self.m[0][1] * p[1] + self.t[0],
            self.m[1][0] * p[0] + self.m[1][1] * p[1] + self.t[1],
        ]
    }

    pub fn point3(&self, p: [f32; 3]) -> [f32; 3] {
        let xy = self.point([p[0], p[1]]);
        [xy[0], xy[1], p[2] + self.dz]
    }

    pub fn dir(&self, d: V2) -> V2 {
        [
            self.m[0][0] * d[0] + self.m[0][1] * d[1],
            self.m[1][0] * d[0] + self.m[1][1] * d[1],
        ]
    }

    pub fn dir3(&self, d: [f32; 3]) -> [f32; 3] {
        let xy = self.dir([d[0], d[1]]);
        [xy[0], xy[1], d[2]]
    }

    pub fn yaw(&self, yaw: f32) -> f32 {
        let d = self.dir([yaw.cos(), yaw.sin()]);
        d[1].atan2(d[0])
    }

    /// Compose `self` followed by `next`.
    pub fn then(&self, next: &Xf) -> Xf {
        let (a, b) = (&self.m, &next.m);
        let m = [
            [b[0][0] * a[0][0] + b[0][1] * a[1][0], b[0][0] * a[0][1] + b[0][1] * a[1][1]],
            [b[1][0] * a[0][0] + b[1][1] * a[1][0], b[1][0] * a[0][1] + b[1][1] * a[1][1]],
        ];
        let t = next.point(self.t);
        Xf { m, t, dz: self.dz + next.dz, mirror: self.mirror ^ next.mirror }
    }

    /// Exact inverse transform (`m` is orthogonal so `m^-1 == m^T`).
    pub fn inverse(&self) -> Xf {
        let m = [[self.m[0][0], self.m[1][0]], [self.m[0][1], self.m[1][1]]];
        let t = [
            -(m[0][0] * self.t[0] + m[0][1] * self.t[1]),
            -(m[1][0] * self.t[0] + m[1][1] * self.t[1]),
        ];
        Xf { m, t, dz: -self.dz, mirror: self.mirror }
    }

    /// True if the linear matrix is the identity (pure Euclidean translation, no rotation or reflection).
    pub fn is_pure_translation(&self) -> bool {
        !self.mirror
            && (self.m[0][0] - 1.0).abs() < 1.0e-4
            && self.m[0][1].abs() < 1.0e-4
            && self.m[1][0].abs() < 1.0e-4
            && (self.m[1][1] - 1.0).abs() < 1.0e-4
    }
}

/// Frame transition when crossing edge `e` of a source cell into `to_edge` of the target cell.
pub fn edge_xf(e: u8, to_edge: u8, flip: bool, dz: f32) -> Xf {
    let (n, t, a) = (EDGE_N[e as usize], EDGE_T[e as usize], EDGE_A[e as usize]);
    let (n2, t2, a2) = (EDGE_N[to_edge as usize], EDGE_T[to_edge as usize], EDGE_A[to_edge as usize]);
    let s = if flip { 1.0 } else { -1.0 };
    let m = [
        [-n2[0] * n[0] + s * t2[0] * t[0], -n2[0] * n[1] + s * t2[0] * t[1]],
        [-n2[1] * n[0] + s * t2[1] * t[0], -n2[1] * n[1] + s * t2[1] * t[1]],
    ];
    let c = if flip { a2 } else { [a2[0] + t2[0], a2[1] + t2[1]] };
    let la = [m[0][0] * a[0] + m[0][1] * a[1], m[1][0] * a[0] + m[1][1] * a[1]];
    Xf { m, t: [c[0] - la[0], c[1] - la[1]], dz, mirror: flip }
}

pub fn xf_of(e: u8, edge: &Edge) -> Xf {
    edge_xf(e, edge.to_edge, edge.flip, edge.dz)
}

/// If `p` lies outside `[0, 1] x [0, 1]`, returns the cardinal edge with greatest overshoot.
pub fn exit_edge(p: V2) -> Option<u8> {
    let over = [p[0] - 1.0, p[1] - 1.0, -p[0], -p[1]];
    let mut best = None;
    let mut worst = 0.0;
    for (e, &o) in over.iter().enumerate() {
        if o > worst {
            worst = o;
            best = Some(e as u8);
        }
    }
    best
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Located {
    pub cell: CellId,
    pub p: V2,
    pub xf: Xf,
}

/// Follow portal gluings until `p` resolves inside a target cell's `[0, 1]^2` chart.
pub fn locate(world: &World, cell: CellId, p: V2) -> Option<Located> {
    if !p[0].is_finite() || !p[1].is_finite() || (cell as usize) >= world.len() {
        return None;
    }
    let max_steps = ((p[0].abs() + p[1].abs()).ceil() as usize).saturating_add(16).min(4096);
    let mut out = Located { cell, p, xf: Xf::IDENTITY };
    for _ in 0..max_steps {
        let Some(e) = exit_edge(out.p) else {
            return Some(out);
        };
        let edge = &world.cell(out.cell).edges[e as usize];
        if !edge.linked() {
            return None;
        }
        let x = xf_of(e, edge);
        out.p = x.point(out.p);
        out.xf = out.xf.then(&x);
        out.cell = edge.to;
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unfolded {
    pub cell: CellId,
    /// Transform mapping `cell`'s local coordinates into `root`'s coordinate chart.
    pub to_root: Xf,
    pub depth: u32,
    pub parent: u32,
    pub via_edge: u8,
}

pub fn pass_sight(e: &Edge) -> bool {
    e.linked() && e.kind.see_through()
}

pub fn pass_walk(e: &Edge) -> bool {
    e.linked() && e.kind.walkable()
}

pub fn pass_crawl(e: &Edge) -> bool {
    e.linked() && e.kind.crawlable()
}

pub fn pass_link(e: &Edge) -> bool {
    e.linked()
}

/// Breadth-first flood from `root`, visiting each cell at most once along a shortest path.
pub fn unfold(
    world: &World,
    root: CellId,
    max_depth: u32,
    max_cells: usize,
    pass: impl Fn(&Edge) -> bool,
) -> Vec<Unfolded> {
    if (root as usize) >= world.len() || max_cells == 0 {
        return Vec::new();
    }
    let mut out = vec![Unfolded { cell: root, to_root: Xf::IDENTITY, depth: 0, parent: u32::MAX, via_edge: 0 }];
    let mut seen = HashSet::new();
    seen.insert(root);
    let mut head = 0;
    while head < out.len() && out.len() < max_cells {
        let cur = out[head];
        head += 1;
        if cur.depth >= max_depth {
            continue;
        }
        for e in 0..4u8 {
            let edge = &world.cell(cur.cell).edges[e as usize];
            if !pass(edge) || !seen.insert(edge.to) {
                continue;
            }
            let to_root = xf_of(e, edge).inverse().then(&cur.to_root);
            out.push(Unfolded { cell: edge.to, to_root, depth: cur.depth + 1, parent: head as u32 - 1, via_edge: e });
            if out.len() >= max_cells {
                break;
            }
        }
    }
    out
}

/// Multi-sheet flood from `root` listing every distinct geometric appearance of each cell.
pub fn unfold_all(
    world: &World,
    root: CellId,
    max_depth: u32,
    max_cells: usize,
    pass: impl Fn(&Edge) -> bool,
) -> Vec<Unfolded> {
    if (root as usize) >= world.len() || max_cells == 0 {
        return Vec::new();
    }
    let key = |cell: CellId, x: &Xf| {
        let c = x.point([0.5, 0.5]);
        let u = x.dir([1.0, 0.0]);
        (
            cell,
            (c[0] * 100.0).round() as i64,
            (c[1] * 100.0).round() as i64,
            (x.dz * 100.0).round() as i64,
            (u[0] * 2.0).round() as i8,
            (u[1] * 2.0).round() as i8,
            x.mirror,
        )
    };
    let mut out = vec![Unfolded { cell: root, to_root: Xf::IDENTITY, depth: 0, parent: u32::MAX, via_edge: 0 }];
    let mut seen = HashSet::new();
    seen.insert(key(root, &Xf::IDENTITY));
    let mut head = 0;
    while head < out.len() && out.len() < max_cells {
        let cur = out[head];
        head += 1;
        if cur.depth >= max_depth {
            continue;
        }
        for e in 0..4u8 {
            let edge = &world.cell(cur.cell).edges[e as usize];
            if !pass(edge) {
                continue;
            }
            let to_root = xf_of(e, edge).inverse().then(&cur.to_root);
            if !seen.insert(key(edge.to, &to_root)) {
                continue;
            }
            out.push(Unfolded { cell: edge.to, to_root, depth: cur.depth + 1, parent: head as u32 - 1, via_edge: e });
            if out.len() >= max_cells {
                break;
            }
        }
    }
    out
}

/// Like [`unfold_all`], but a cell is expanded only while the closest point of its unit square,
/// in `root`'s chart, lies within `max_dist` of `from` (a point in `root`). At most `max_cells`
/// entries. Cost grows with the area within `max_dist`, not with portal steps.
///
/// Breadth-first by portal steps, so when `max_cells` truncates the flood the cells most steps
/// away are the ones left out. Empty when `root` is not a cell, `max_cells` is 0, `from` is not
/// finite, or `root`'s own square is farther than `max_dist` (a NaN or negative `max_dist`).
pub fn unfold_within(
    world: &World,
    root: CellId,
    from: [f32; 2],
    max_dist: f32,
    max_cells: usize,
    pass: impl Fn(&Edge) -> bool,
) -> Vec<Unfolded> {
    let square_dist = |x: &Xf| square_distance(x, from);
    if (root as usize) >= world.len()
        || max_cells == 0
        || !from[0].is_finite()
        || !from[1].is_finite()
        || max_dist.is_nan()
        || square_dist(&Xf::IDENTITY) > max_dist
    {
        return Vec::new();
    }
    let mut out = vec![Unfolded { cell: root, to_root: Xf::IDENTITY, depth: 0, parent: u32::MAX, via_edge: 0 }];
    let mut seen = HashSet::new();
    seen.insert(image_key(root, &Xf::IDENTITY));
    let mut head = 0;
    while head < out.len() && out.len() < max_cells {
        let cur = out[head];
        head += 1;
        for e in 0..4u8 {
            let edge = &world.cell(cur.cell).edges[e as usize];
            if !pass(edge) {
                continue;
            }
            let to_root = xf_of(e, edge).inverse().then(&cur.to_root);
            if square_dist(&to_root) > max_dist || !seen.insert(image_key(edge.to, &to_root)) {
                continue;
            }
            out.push(Unfolded { cell: edge.to, to_root, depth: cur.depth + 1, parent: head as u32 - 1, via_edge: e });
            if out.len() >= max_cells {
                break;
            }
        }
    }
    out
}

/// Distance from `from` to the cell square `[0, 1]^2` placed in a root chart by `x`. `x` is
/// rigid, so this is the distance from `from`, taken into the cell's own chart, to `[0, 1]^2`.
pub(crate) fn square_distance(x: &Xf, from: V2) -> f32 {
    let q = x.inverse().point(from);
    let dx = (-q[0]).max(q[0] - 1.0).max(0.0);
    let dy = (-q[1]).max(q[1] - 1.0).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

/// Dedupe key of one appearance of `cell` placed in a root chart by `x` (the same key as
/// [`unfold_all`]'s): the cell, its centre to 0.01 cells, its height shift, its orientation.
pub(crate) fn image_key(cell: CellId, x: &Xf) -> (CellId, i64, i64, i64, i8, i8, bool) {
    let c = x.point([0.5, 0.5]);
    let u = x.dir([1.0, 0.0]);
    (
        cell,
        (c[0] * 100.0).round() as i64,
        (c[1] * 100.0).round() as i64,
        (x.dz * 100.0).round() as i64,
        (u[0] * 2.0).round() as i8,
        (u[1] * 2.0).round() as i8,
        x.mirror,
    )
}

/// Graph step distance from `root` to every cell (`u32::MAX` if unreachable).
pub fn distances(world: &World, root: CellId, pass: impl Fn(&Edge) -> bool) -> Vec<u32> {
    let mut d = vec![u32::MAX; world.len()];
    if (root as usize) >= world.len() {
        return d;
    }
    let mut q = VecDeque::new();
    d[root as usize] = 0;
    q.push_back(root);
    while let Some(c) = q.pop_front() {
        let next_d = d[c as usize] + 1;
        for e in 0..4u8 {
            let edge = &world.cell(c).edges[e as usize];
            if pass(edge) && d[edge.to as usize] == u32::MAX {
                d[edge.to as usize] = next_d;
                q.push_back(edge.to);
            }
        }
    }
    d
}

/// Ring of `(CellId, corner_index)` around a cell corner (`0=SE, 1=NE, 2=NW, 3=SW`).
/// Returns `(ring, closed)` where `closed == true` when walking around the vertex returns to start.
/// In flat Euclidean space a closed interior corner always has `ring.len() == 4`.
/// In a cone singularity or hyperbolic tiling, `ring.len()` can be 3, 5, 6, 7, etc.!
pub fn vertex_ring(world: &World, start_cell: CellId, start_corner: u8) -> (Vec<(CellId, u8)>, bool) {
    let start = (start_cell, start_corner & 3);
    if (start_cell as usize) >= world.len() {
        return (Vec::new(), false);
    }
    let mut ring = Vec::new();
    let mut seen = Vec::new();
    let (mut cell, mut corner, mut rev) = (start.0, start.1, false);
    for _ in 0..64 {
        if !ring.contains(&(cell, corner)) {
            ring.push((cell, corner));
        }
        seen.push((cell, corner, rev));
        let Some((nc, nk, nrev)) = ring_step(world, cell, corner, rev) else {
            // Open on this side: rewind the other way so the full fan is collected.
            return (collect_open_fan(world, start.0, start.1), false);
        };
        if (nc, nk, nrev) == (start.0, start.1, false) {
            return (ring, true);
        }
        if seen.contains(&(nc, nk, nrev)) {
            return (ring, false);
        }
        (cell, corner, rev) = (nc, nk, nrev);
    }
    (ring, false)
}

/// One step around a vertex from `(cell, corner)`.
///
/// Corner `k` is the start (`f = 0`) of edge `k` and the end (`f = 1`) of edge `(k + 3) & 3`.
/// With `rev == false` the walk crosses edge `k`, otherwise edge `(k + 3) & 3`. Crossing a
/// `flip` gluing reverses the chart orientation, so the walk direction (`rev`) toggles to keep
/// turning the same way around the vertex.
fn ring_step(world: &World, cell: CellId, corner: u8, rev: bool) -> Option<(CellId, u8, bool)> {
    let e = if rev { (corner + 3) & 3 } else { corner };
    let edge = &world.cell(cell).edges[e as usize];
    if !edge.linked() || (edge.to as usize) >= world.len() {
        return None;
    }
    let f_src_is_end = rev;
    // Ordinary gluing maps `f -> 1 - f`; mirror gluing maps `f -> f`.
    let f_dst_is_end = if edge.flip { f_src_is_end } else { !f_src_is_end };
    let to_edge = edge.to_edge & 3;
    let next_corner = if f_dst_is_end { (to_edge + 1) & 3 } else { to_edge };
    Some((edge.to, next_corner, rev ^ edge.flip))
}

fn collect_open_fan(world: &World, start_cell: CellId, start_corner: u8) -> Vec<(CellId, u8)> {
    // Rewind in the reverse direction as far as possible, then walk forward from that end.
    let (mut c0, mut k0, mut r0) = (start_cell, start_corner, true);
    let mut visited = HashSet::new();
    visited.insert((c0, k0, r0));
    for _ in 0..64 {
        let Some((nc, nk, nr)) = ring_step(world, c0, k0, r0) else {
            break;
        };
        if !visited.insert((nc, nk, nr)) {
            break;
        }
        (c0, k0, r0) = (nc, nk, nr);
    }
    let mut fan = Vec::new();
    let mut seen = HashSet::new();
    let (mut c, mut k, mut r) = (c0, k0, !r0);
    for _ in 0..64 {
        if !fan.contains(&(c, k)) {
            fan.push((c, k));
        }
        seen.insert((c, k, r));
        let Some((nc, nk, nr)) = ring_step(world, c, k, r) else {
            break;
        };
        if seen.contains(&(nc, nk, nr)) {
            break;
        }
        (c, k, r) = (nc, nk, nr);
    }
    fan
}

/// Bijective global `(X, Y, Z)` Euclidean embedding for Euclidean worlds (or Euclidean sub-regions).
///
/// Allows LLMs and gameplay scripts to work in familiar world-space meters `(X, Y, Z)` while
/// targeting the unified Manifold cell-and-portal runtime.
#[derive(Clone, Debug)]
pub struct EuclideanEmbedding {
    pub root: CellId,
    pub unit_meters: f32,
    cell_to_root: Vec<Option<Xf>>,
    /// Embedded cells per global unit-square column `(floor(X), floor(Y))`, in BFS order.
    columns: HashMap<(i32, i32), Vec<CellId>>,
    pub is_strictly_euclidean: bool,
}

impl EuclideanEmbedding {
    /// Embed all connected cells reachable from `root` into `root`'s global Euclidean frame.
    pub fn from_world(world: &World, root: CellId) -> Self {
        let mut cell_to_root = vec![None; world.len()];
        let mut columns: HashMap<(i32, i32), Vec<CellId>> = HashMap::new();
        let mut is_strictly_euclidean = true;

        if (root as usize) < world.len() {
            let unfolded = unfold(world, root, 4096, world.len().max(1), pass_link);
            for u in &unfolded {
                cell_to_root[u.cell as usize] = Some(u.to_root);
                let center = u.to_root.point([0.5, 0.5]);
                let gx = center[0].floor() as i32;
                let gy = center[1].floor() as i32;
                columns.entry((gx, gy)).or_default().push(u.cell);
            }
            // Two cells overlap if they share a column and their floor..ceiling spans intersect.
            for col in columns.values() {
                let spans: Vec<(f32, f32)> = col
                    .iter()
                    .map(|&c| vertical_span(world, c, cell_to_root[c as usize].unwrap_or(Xf::IDENTITY)))
                    .collect();
                for i in 0..spans.len() {
                    for j in (i + 1)..spans.len() {
                        let (a, b) = (spans[i], spans[j]);
                        if a.0 < b.1 - 1.0e-3 && b.0 < a.1 - 1.0e-3 {
                            is_strictly_euclidean = false;
                        }
                    }
                }
            }
            // Verify every linked edge respects the global Euclidean embedding.
            for (cid, maybe_xf) in cell_to_root.iter().enumerate() {
                let Some(xf_a) = maybe_xf else { continue };
                for e in 0..4u8 {
                    let edge = &world.cell(cid as CellId).edges[e as usize];
                    if !edge.linked() {
                        continue;
                    }
                    let Some(xf_b) = cell_to_root[edge.to as usize] else {
                        continue;
                    };
                    let expected = xf_of(e, edge).inverse().then(xf_a);
                    let diff_t = (expected.t[0] - xf_b.t[0]).abs()
                        + (expected.t[1] - xf_b.t[1]).abs()
                        + (expected.dz - xf_b.dz).abs();
                    let diff_m = (0..2)
                        .flat_map(|r| (0..2).map(move |c| (r, c)))
                        .map(|(r, c)| (expected.m[r][c] - xf_b.m[r][c]).abs())
                        .sum::<f32>();
                    if diff_t > 1.0e-3 || diff_m > 1.0e-3 || expected.mirror != xf_b.mirror {
                        is_strictly_euclidean = false;
                    }
                }
            }
        }

        Self { root, unit_meters: world.meta.unit_meters.max(0.01), cell_to_root, columns, is_strictly_euclidean }
    }

    /// Convert a [`Pose`] + local height `z` into global Euclidean meters `[X, Y, Z]`.
    pub fn pose_to_meters(&self, pose: &Pose, local_z: f32) -> Option<[f32; 3]> {
        let xf = (*self.cell_to_root.get(pose.cell as usize)?)?;
        let p = xf.point3([pose.x, pose.y, local_z]);
        Some([p[0] * self.unit_meters, p[1] * self.unit_meters, p[2] * self.unit_meters])
    }

    /// Convert global Euclidean meters `[X, Y, Z]` + heading `yaw` into a Manifold [`Pose`].
    ///
    /// `Z` selects the storey: among the embedded cells covering `(X, Y)`, the one with the
    /// highest floor at or below `Z` (plus a small tolerance) is chosen; if `Z` is below every
    /// floor, the lowest cell is used. Points outside every embedded cell fall back to walking
    /// the portals from the root along the `(X, Y)` line.
    pub fn meters_to_pose(&self, world: &World, xyz_meters: [f32; 3], yaw: f32) -> Option<Pose> {
        let cx = xyz_meters[0] / self.unit_meters;
        let cy = xyz_meters[1] / self.unit_meters;
        let cz = xyz_meters[2] / self.unit_meters;
        if !cx.is_finite() || !cy.is_finite() {
            return None;
        }
        let column = self.columns.get(&(cx.floor() as i32, cy.floor() as i32));
        let mut best: Option<(CellId, Xf, f32)> = None;
        let mut lowest: Option<(CellId, Xf, f32)> = None;
        for &cell in column.into_iter().flatten() {
            let Some(to_root) = self.cell_transform_to_root(cell) else {
                continue;
            };
            let to_cell = to_root.inverse();
            let local = to_cell.point([cx, cy]);
            let floor = world.cell(cell).floor.at(local[0], local[1]) + to_root.dz;
            if floor <= cz + 0.05 && best.is_none_or(|b| floor > b.2) {
                best = Some((cell, to_cell, floor));
            }
            if lowest.is_none_or(|b| floor < b.2) {
                lowest = Some((cell, to_cell, floor));
            }
        }
        if let Some((cell, to_cell, _)) = best.or(lowest) {
            let local = to_cell.point([cx, cy]);
            return Some(Pose {
                cell,
                x: local[0].clamp(0.001, 0.999),
                y: local[1].clamp(0.001, 0.999),
                yaw: to_cell.yaw(yaw),
                mirror: to_cell.mirror,
            });
        }
        let loc = locate(world, self.root, [cx, cy])?;
        Some(Pose { cell: loc.cell, x: loc.p[0], y: loc.p[1], yaw: loc.xf.yaw(yaw), mirror: loc.xf.mirror })
    }

    pub fn cell_transform_to_root(&self, cell: CellId) -> Option<Xf> {
        self.cell_to_root.get(cell as usize).copied().flatten()
    }
}

/// Global `[lowest floor, highest ceiling]` of a cell embedded with `to_root` (corner samples).
fn vertical_span(world: &World, cell: CellId, to_root: Xf) -> (f32, f32) {
    let c = world.cell(cell);
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
        lo = lo.min(c.floor.at(x, y));
        hi = hi.max(c.ceil.at(x, y));
    }
    (lo + to_root.dz, hi.max(lo) + to_root.dz)
}

/// Find a relative transform mapping coordinates in `from_cell` into `to_cell` within `max_depth`.
pub fn find_relative_xf(world: &World, from_cell: CellId, to_cell: CellId, max_depth: u32) -> Option<Xf> {
    if from_cell == NO_CELL || to_cell == NO_CELL {
        return None;
    }
    if from_cell == to_cell {
        return Some(Xf::IDENTITY);
    }
    let unfolded = unfold(world, to_cell, max_depth, 512, pass_sight);
    unfolded.into_iter().find(|u| u.cell == from_cell).map(|u| u.to_root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::WorldBuilder;
    use crate::world::{EdgeKind, LevelMeta};

    #[test]
    fn vertex_ring_symmetric_across_self_mirrored_edge() {
        let mut b = WorldBuilder::new();
        let c0 = b.add_cell();
        let c1 = b.add_cell();
        b.link(c0, 3, c1, 1, EdgeKind::Open);
        b.link_ex(c0, 0, c0, 0, EdgeKind::Open, true, 0.0);
        let world = b.finish(LevelMeta::default());

        let (r0, closed0) = vertex_ring(&world, c0, 0);
        let (r1, closed1) = vertex_ring(&world, c1, 1);
        let s0: HashSet<(CellId, u8)> = r0.iter().copied().collect();
        let s1: HashSet<(CellId, u8)> = r1.iter().copied().collect();
        let expected: HashSet<(CellId, u8)> = [(c0, 0), (c1, 1)].into_iter().collect();

        assert!(!closed0);
        assert!(!closed1);
        assert_eq!(r0.len(), 2);
        assert_eq!(r1.len(), 2);
        assert_eq!(s0, expected);
        assert_eq!(s1, expected);
    }
}
