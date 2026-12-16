//! Portal-aware sliding cylinder collision and character movement across Euclidean & Non-Euclidean seams.

use crate::consts::{DROP_MAX, STEP_MAX, mat};
use crate::solid::{Tag, edge_blocks, solid_at};
use crate::topo::{V2, Xf, edge_coords, exit_edge, xf_of};
use crate::world::{CellId, EdgeKind, World};

/// Collision cylinder dimensions in cell units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub radius: f32,
    pub height: f32,
}

/// Result of sliding movement across the manifold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved {
    pub cell: CellId,
    pub p: V2,
    /// Cumulative chart transform from the starting cell to `cell` (apply to yaw, velocity, and mirror state).
    pub xf: Xf,
    pub blocked: bool,
    pub touched_exit: Option<(CellId, u8)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stop {
    Clear,
    Solid,
    Exit(CellId, u8),
}

const RIM: [V2; 8] = [
    [1.0, 0.0],
    [0.70710677, 0.70710677],
    [0.0, 1.0],
    [-0.70710677, 0.70710677],
    [-1.0, 0.0],
    [-0.70710677, -0.70710677],
    [0.0, -1.0],
    [0.70710677, -0.70710677],
];

fn probe(world: &World, cell: CellId, q: V2, feet: f32, body: Body) -> Stop {
    let (mut cell, mut q, mut feet) = (cell, q, feet);
    for _ in 0..4 {
        let c = world.cell(cell);
        let Some(e) = exit_edge(q) else {
            let floor = c.floor.at(q[0], q[1]);
            let ceil_room = if c.ceil_mat == mat::SKY { 1.0e3 } else { c.ceil.at(q[0], q[1]) - floor.max(feet) };
            if floor - feet > STEP_MAX || feet - floor > DROP_MAX || ceil_room < body.height {
                return Stop::Solid;
            }
            let base = floor.max(feet);
            return match solid_at(c, q, base + STEP_MAX, base + body.height) {
                None => Stop::Clear,
                Some(Tag::ExitPanel { edge }) => Stop::Exit(cell, edge),
                Some(_) => Stop::Solid,
            };
        };
        let edge = &c.edges[e as usize];
        let (_, f) = edge_coords(e, q);
        if edge.kind == EdgeKind::Exit {
            return Stop::Exit(cell, e);
        }
        if !edge.linked() || edge_blocks(c, e, f, feet + STEP_MAX, feet + body.height) {
            return Stop::Solid;
        }
        let x = xf_of(e, edge);
        q = x.point(q);
        feet += edge.dz;
        cell = edge.to;
    }
    Stop::Solid
}

fn body_stop(world: &World, cell: CellId, p: V2, body: Body) -> Stop {
    let c = world.cell(cell);
    let feet = c.floor.at(p[0], p[1]);
    let mut worst = Stop::Clear;
    match probe(world, cell, p, feet, body) {
        Stop::Clear => {}
        s => return s,
    }
    for r in RIM {
        match probe(world, cell, [p[0] + r[0] * body.radius, p[1] + r[1] * body.radius], feet, body) {
            Stop::Clear => {}
            Stop::Exit(c, e) => worst = Stop::Exit(c, e),
            Stop::Solid => {
                if worst == Stop::Clear {
                    worst = Stop::Solid;
                }
            }
        }
    }
    worst
}

/// True if moving a body's centre from `cell`'s chart to the point `q` of that chart (at most a
/// few cells away; four crossings are followed) would cross an edge whose
/// [`crate::world::Edge::no_return`] is set: the arrival side of a one-way portal, which rays,
/// light and sound cross but a walking body's centre may not. Used by [`try_move`], the character
/// controller and rigid bodies (`manifold-physics`).
///
/// A crossing of an unlinked edge (a wall) is not a no-return crossing and gives `false`, as does
/// a `cell` outside the world.
pub fn centre_crosses_no_return(world: &World, cell: CellId, q: V2) -> bool {
    let (mut cell, mut q) = (cell, q);
    for _ in 0..4 {
        let Some(e) = exit_edge(q) else {
            return false;
        };
        if (cell as usize) >= world.len() {
            return false;
        }
        let edge = &world.cell(cell).edges[e as usize];
        if !edge.linked() {
            return false;
        }
        if edge.no_return {
            return true;
        }
        q = xf_of(e, edge).point(q);
        cell = edge.to;
    }
    false
}

pub fn can_stand(world: &World, cell: CellId, p: V2, body: Body) -> bool {
    p[0].is_finite()
        && p[1].is_finite()
        && body.radius.is_finite()
        && body.height.is_finite()
        && (cell as usize) < world.len()
        && exit_edge(p).is_none()
        && body_stop(world, cell, p, body) == Stop::Clear
}

/// Move `body` from `(cell, p)` by `delta` with sliding wall response and seamless portal traversal.
pub fn try_move(world: &World, cell: CellId, p: V2, delta: V2, body: Body) -> Moved {
    let mut out = Moved { cell, p, xf: Xf::IDENTITY, blocked: false, touched_exit: None };
    if !p[0].is_finite()
        || !p[1].is_finite()
        || !delta[0].is_finite()
        || !delta[1].is_finite()
        || !body.radius.is_finite()
        || !body.height.is_finite()
    {
        out.blocked = true;
        return out;
    }
    let len = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
    if !len.is_finite() {
        out.blocked = true;
        return out;
    }
    if len < 1.0e-9 || (cell as usize) >= world.len() {
        return out;
    }
    let n = ((len / (body.radius * 0.45)).ceil() as usize).clamp(1, 64);
    let mut step = [delta[0] / n as f32, delta[1] / n as f32];
    for _ in 0..n {
        let tries = [[step[0], step[1]], [step[0], 0.0], [0.0, step[1]]];
        let mut moved = false;
        for (i, t) in tries.iter().enumerate() {
            if t[0] == 0.0 && t[1] == 0.0 {
                continue;
            }
            let q = [out.p[0] + t[0], out.p[1] + t[1]];
            if centre_crosses_no_return(world, out.cell, q) {
                out.blocked = true;
                continue;
            }
            match body_stop(world, out.cell, q, body) {
                Stop::Clear => {
                    out.p = q;
                    moved = true;
                    if i > 0 {
                        out.blocked = true;
                    }
                    break;
                }
                Stop::Exit(c, e) => {
                    out.touched_exit = Some((c, e));
                    out.blocked = true;
                }
                Stop::Solid => out.blocked = true,
            }
        }
        if !moved {
            continue;
        }
        while let Some(e) = exit_edge(out.p) {
            let edge = &world.cell(out.cell).edges[e as usize];
            if !edge.linked() {
                out.p = crate::march::snap_to_edge(out.p, e);
                break;
            }
            let x = xf_of(e, edge);
            out.p = x.point(out.p);
            step = x.dir(step);
            out.xf = out.xf.then(&x);
            out.cell = edge.to;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::WorldBuilder;
    use crate::consts::{BODY_H, BODY_R};
    use crate::world::LevelMeta;

    #[test]
    fn can_stand_and_try_move_reject_non_finite_inputs() {
        let mut b = WorldBuilder::new();
        let c = b.add_cell();
        let world = b.finish(LevelMeta::default());
        let body = Body { radius: BODY_R, height: BODY_H };

        assert!(can_stand(&world, c, [0.5, 0.5], body));
        assert!(!can_stand(&world, c, [f32::NAN, 0.5], body));
        assert!(!can_stand(&world, c, [0.5, f32::INFINITY], body));

        let m_nan_delta = try_move(&world, c, [0.5, 0.5], [f32::NAN, 0.0], body);
        assert!(m_nan_delta.blocked);
        assert_eq!(m_nan_delta.cell, c);
        assert_eq!(m_nan_delta.p, [0.5, 0.5]);

        let m_nan_pos = try_move(&world, c, [f32::NAN, 0.5], [0.1, 0.0], body);
        assert!(m_nan_pos.blocked);
        assert_eq!(m_nan_pos.cell, c);
        assert!(m_nan_pos.p[0].is_nan());
    }
}
