//! Deterministic CPU ray tracer through Euclidean and Non-Euclidean cell-and-portal worlds.
//!
//! Pixel-accurate mathematical twin of the GPU WGSL tracer (`manifold-render`). Used for AI
//! line-of-sight across portals, interactive raycast picking, and `manifold agree` parity verification.

use crate::consts::{EPS, TWIST_RISER_MAX, flag, mat};
use crate::solid::{
    SlabPart, Tag, cell_boxes, entry_floor_continues, open_boundary_edge, open_boundary_slab, ray_box, ray_solid_at,
};
use crate::topo::{EDGE_N, exit_edge, xf_of};
use crate::world::{Cell, CellId, World};

/// Surface class struck by a ray.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surf {
    Miss,
    Void,
    Floor,
    Ceil,
    Wall,
    Pillar,
    Riser,
    Soffit,
    ExitPanel,
    Prop,
    /// Open outdoor sky dome (`ceil_mat == mat::SKY`), or the world's edge of an open-sky area
    /// (`solid::open_boundary_edge`; hit on the edge plane, `index` = the edge).
    Sky,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub surf: Surf,
    pub cell: CellId,
    pub pos: [f32; 3],
    pub n: [f32; 3],
    pub dir: [f32; 3],
    pub t: f32,
    pub steps: u32,
    pub index: u8,
    pub part: SlabPart,
    pub mirrored: bool,
}

fn tag_hit(tag: Tag) -> (Surf, u8, SlabPart) {
    match tag {
        Tag::Slab { edge, part } => (Surf::Wall, edge, part),
        Tag::Pillar { corner } => (Surf::Pillar, corner, SlabPart::Whole),
        Tag::ExitPanel { edge } => (Surf::ExitPanel, edge, SlabPart::Whole),
        Tag::Prop { part } => (Surf::Prop, part, SlabPart::Whole),
    }
}

/// True when `cell` is open to the sky (sky ceiling or open world boundary flag), matching
/// `gbuffer.wgsl` and `sun_runout_lit` in physical mode.
pub fn is_open_sky_cell(cell: &Cell) -> bool {
    cell.ceil_mat == mat::SKY || (cell.flags & flag::OPEN_BOUNDARY) != 0
}

/// What a ray hits when it enters `cell` through its edge `e2` at a point `gap > EPS` cells below
/// the cell's floor plane: `(surface, normal, index)`. Normally the riser on the entry plane
/// (`Surf::Riser`, the edge's outward normal, `e2`). Where the floor continues across the edge
/// ([`entry_floor_continues`]) and the gap is at most [`TWIST_RISER_MAX`] it is the wedge between
/// two twisted terrain planes, which is drawn as the entered cell's floor (`Surf::Floor`, the floor
/// normal, 255) so that natural slopes show no riser slivers. Every tracer (this one, the G-buffer
/// twin, the reference tracer and `march.wgsl`) uses the same rule.
pub fn entry_below_floor(world: &World, cell: CellId, e2: u8, gap: f32) -> (Surf, [f32; 3], u8) {
    if gap <= TWIST_RISER_MAX && entry_floor_continues(world, cell, e2) {
        let f = &world.cell(cell).floor;
        (Surf::Floor, plane_normal(f.gx, f.gy, 1.0), 255)
    } else {
        (Surf::Riser, [EDGE_N[e2 as usize][0], EDGE_N[e2 as usize][1], 0.0], e2)
    }
}

/// The point secondary rays (sun and light shadow rays, reflections, bounce light) leave from for
/// a hit on `surf` at `pos` in `cell`'s chart, before the usual offset along the normal. A
/// [`Surf::Floor`] hit on a twist wedge ([`entry_below_floor`]) lies on the entry edge, up to
/// [`TWIST_RISER_MAX`] below the cell's floor plane; a ray started there and heading into the cell
/// can leave it still under the floor and stop on the next wedge or riser, so the floor would
/// shadow itself in specks along the wedges under a low sun. Such a hit is lifted onto the floor
/// plane it is drawn as. Every other hit, a floor hit on its plane included, is returned unchanged.
/// The GPU light passes do the same (`wedge_ray_base` in `march.wgsl`), as does the reference
/// path tracer.
pub fn secondary_ray_base(cell: &Cell, surf: Surf, pos: [f32; 3]) -> [f32; 3] {
    if surf != Surf::Floor {
        return pos;
    }
    [pos[0], pos[1], pos[2].max(cell.floor.at(pos[0], pos[1]))]
}

/// Trace a unit-length ray `(o, d)` starting in `cell` for up to `t_max` distance and `max_steps` portals.
pub fn march(world: &World, cell: CellId, o: [f32; 3], d: [f32; 3], t_max: f32, max_steps: u32) -> Hit {
    march_impl(world, cell, o, d, t_max, max_steps, RunOut::Plain)
}

/// Stylised-mode primary ray tracer (the twin of the stylised G-buffer pass): identical to
/// [`march`] except for one run-out case. A rising or level ray (`d[2] >= 0.0`) that runs out of
/// range (`t_max`) or portal steps (`max_steps`) inside an open-sky cell ([`is_open_sky_cell`])
/// is [`Surf::Sky`] at the current cell, the ray's position there and the distance walked, as in
/// [`march_physical`]: the sky over a world wider than the view range is sky, not a miss painted
/// in the fog colour. Every other run-out is exactly [`march`]'s [`Surf::Miss`]. Sight lines and
/// ray casts keep using [`march`].
pub fn march_primary(world: &World, cell: CellId, o: [f32; 3], d: [f32; 3], t_max: f32, max_steps: u32) -> Hit {
    march_impl(world, cell, o, d, t_max, max_steps, RunOut::StylisedPrimary)
}

/// Physical-mode primary ray tracer: identical to [`march`] except when a ray runs out of range
/// (`t_max`) or portal steps (`max_steps`) before hitting geometry. A level or rising ray (`d[2] >= 0.0`)
/// inside an open-sky cell ([`is_open_sky_cell`]) classifies as [`Surf::Sky`] at the current cell
/// and distance `t_total`; every other run-out classifies as [`Surf::Miss`] (far field) at the
/// current cell and distance `t_max`.
pub fn march_physical(world: &World, cell: CellId, o: [f32; 3], d: [f32; 3], t_max: f32, max_steps: u32) -> Hit {
    march_impl(world, cell, o, d, t_max, max_steps, RunOut::Physical)
}

/// What a ray that runs out of range or portal steps becomes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RunOut {
    /// Always a miss ([`march`]).
    Plain,
    /// Sky when level or rising under open sky, else [`march`]'s miss ([`march_primary`]).
    StylisedPrimary,
    /// Sky when level or rising under open sky, else a far-field miss at `t_max` ([`march_physical`]).
    Physical,
}

fn march_impl(
    world: &World,
    cell: CellId,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
    max_steps: u32,
    run_out: RunOut,
) -> Hit {
    let physical = run_out == RunOut::Physical;
    let (mut cell, mut o, mut d) = (cell, o, d);
    let mut t_total = 0.0f32;
    let mut mirrored = false;
    let mut steps = 0u32;
    let mk_hit = |surf, cell, pos, n, dir, t, steps, index, part, mirrored| Hit {
        surf,
        cell,
        pos,
        n,
        dir,
        t,
        steps,
        index,
        part,
        mirrored,
    };
    let phys_runout = |c: &Cell, cell, o, d: [f32; 3], t_total, steps, mirrored| {
        if d[2] >= 0.0 && is_open_sky_cell(c) {
            mk_hit(Surf::Sky, cell, o, [0.0, 0.0, -1.0], d, t_total, steps, 255, SlabPart::Whole, mirrored)
        } else {
            mk_hit(Surf::Miss, cell, o, [0.0; 3], d, t_max, steps, 255, SlabPart::Whole, mirrored)
        }
    };

    if (cell as usize) >= world.len() {
        let t = if physical { t_max } else { 0.0 };
        return mk_hit(Surf::Miss, cell, o, [0.0; 3], d, t, 0, 255, SlabPart::Whole, false);
    }

    loop {
        let c = world.cell(cell);

        let tx = if d[0] > 0.0 {
            (1.0 - o[0]) / d[0]
        } else if d[0] < 0.0 {
            -o[0] / d[0]
        } else {
            f32::INFINITY
        };
        let ty = if d[1] > 0.0 {
            (1.0 - o[1]) / d[1]
        } else if d[1] < 0.0 {
            -o[1] / d[1]
        } else {
            f32::INFINITY
        };
        let (t_exit, e) = if tx < ty {
            (tx.max(0.0), if d[0] > 0.0 { 0u8 } else { 2 })
        } else {
            (ty.max(0.0), if d[1] > 0.0 { 1u8 } else { 3 })
        };

        let mut best_t = t_exit;
        let mut best: Option<(Surf, [f32; 3], u8, SlabPart)> = None;

        let f_den = d[2] - c.floor.gx * d[0] - c.floor.gy * d[1];
        if f_den < 0.0 {
            let t = ((c.floor.at(o[0], o[1]) - o[2]) / f_den).max(0.0);
            if t < best_t {
                best_t = t;
                best = Some((Surf::Floor, plane_normal(c.floor.gx, c.floor.gy, 1.0), 255, SlabPart::Whole));
            }
        }

        let c_den = d[2] - c.ceil.gx * d[0] - c.ceil.gy * d[1];
        if c_den > 0.0 {
            // A ray at or above the ceiling plane and rising relative to it hits at t = 0: an
            // ordinary ceiling, or the sky of a sky lid (a rising ray that enters a sky-ceiling
            // cell above its lid becomes sky right there). `c_den > 0` means rising *relative to the
            // plane*: under a flat lid that is every rising ray and no level or falling one, but a
            // lid that slopes down along the ray (`c_den = d.z - gx dx - gy dy`) also stops level
            // and falling rays, and one that slopes up can let a slightly rising ray go on.
            let t = ((c.ceil.at(o[0], o[1]) - o[2]) / c_den).max(0.0);
            if t < best_t {
                best_t = t;
                let ceil_surf = if c.ceil_mat == mat::SKY { Surf::Sky } else { Surf::Ceil };
                best = Some((ceil_surf, plane_normal(c.ceil.gx, c.ceil.gy, -1.0), 255, SlabPart::Whole));
            }
        }

        let boxes = cell_boxes(c);
        for b in boxes.as_slice() {
            // Open world boundary: the edge's slab is not there for rays.
            if let Tag::Slab { edge, .. } = b.tag
                && open_boundary_slab(c, edge)
            {
                continue;
            }
            if let Some((t, n)) = ray_box(o, d, b)
                && t < best_t
            {
                best_t = t;
                let (surf, index, part) = tag_hit(b.tag);
                best = Some((surf, n, index, part));
            }
        }

        if let Some((surf, n, index, part)) = best {
            if t_total + best_t > t_max {
                if physical || (run_out == RunOut::StylisedPrimary && d[2] >= 0.0 && is_open_sky_cell(c)) {
                    return phys_runout(c, cell, o, d, t_total, steps, mirrored);
                }
                return mk_hit(Surf::Miss, cell, o, [0.0; 3], d, t_max, steps, 255, SlabPart::Whole, mirrored);
            }
            let pos = [o[0] + d[0] * best_t, o[1] + d[1] * best_t, o[2] + d[2] * best_t];
            return mk_hit(surf, cell, pos, n, d, t_total + best_t, steps, index, part, mirrored);
        }

        if !t_exit.is_finite() || t_total + t_exit > t_max || steps >= max_steps {
            if physical || (run_out == RunOut::StylisedPrimary && d[2] >= 0.0 && is_open_sky_cell(c)) {
                return phys_runout(c, cell, o, d, t_total, steps, mirrored);
            }
            let clamped = t_max.min(t_total + if t_exit.is_finite() { t_exit } else { 0.0 });
            return mk_hit(Surf::Miss, cell, o, [0.0; 3], d, clamped, steps, 255, SlabPart::Whole, mirrored);
        }

        t_total += t_exit;
        o = [o[0] + d[0] * t_exit, o[1] + d[1] * t_exit, o[2] + d[2] * t_exit];
        let edge = &c.edges[e as usize];
        if !edge.linked() {
            // Leaving an open-sky area through the world's edge reaches the sky.
            let surf = if open_boundary_edge(c, e) { Surf::Sky } else { Surf::Void };
            return mk_hit(
                surf,
                cell,
                o,
                [-EDGE_N[e as usize][0], -EDGE_N[e as usize][1], 0.0],
                d,
                t_total,
                steps,
                e,
                SlabPart::Whole,
                mirrored,
            );
        }
        let x = xf_of(e, edge);
        let p = x.point([o[0], o[1]]);
        let v = x.dir([d[0], d[1]]);
        let e2 = edge.to_edge;
        let p = snap_to_edge(p, e2);
        o = [p[0], p[1], o[2] + edge.dz];
        d = [v[0], v[1], d[2]];
        mirrored ^= edge.flip;
        cell = edge.to;
        steps += 1;

        let nc = world.cell(cell);
        let back = [EDGE_N[e2 as usize][0], EDGE_N[e2 as usize][1], 0.0];
        let gap = nc.floor.at(o[0], o[1]) - o[2];
        if gap > EPS {
            let (surf, n, index) = entry_below_floor(world, cell, e2, gap);
            return mk_hit(surf, cell, o, n, d, t_total, steps, index, SlabPart::Whole, mirrored);
        }
        if nc.ceil_mat != mat::SKY && o[2] > nc.ceil.at(o[0], o[1]) + EPS {
            return mk_hit(Surf::Soffit, cell, o, back, d, t_total, steps, e2, SlabPart::Whole, mirrored);
        }
        let inside = [o[0] - back[0] * EPS, o[1] - back[1] * EPS];
        if let Some(tag) = ray_solid_at(nc, inside, o[2], o[2]) {
            let (surf, index, part) = tag_hit(tag);
            return mk_hit(surf, cell, o, back, d, t_total, steps, index, part, mirrored);
        }
    }
}

fn plane_normal(gx: f32, gy: f32, up: f32) -> [f32; 3] {
    let [nx, ny, nz] = [-gx * up, -gy * up, up];
    let m = nx.abs().max(ny.abs()).max(nz.abs()).max(1.0);
    let n = [nx / m, ny / m, nz / m];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    [n[0] / l, n[1] / l, n[2] / l]
}

pub fn snap_to_edge(p: [f32; 2], e: u8) -> [f32; 2] {
    match e {
        0 => [1.0, p[1].clamp(0.0, 1.0)],
        1 => [p[0].clamp(0.0, 1.0), 1.0],
        2 => [0.0, p[1].clamp(0.0, 1.0)],
        _ => [p[0].clamp(0.0, 1.0), 0.0],
    }
}

/// True if an unobstructed straight ray reaches from `from` to `to` (where `to` is unfolded in `cell`'s chart).
pub fn clear_line(world: &World, cell: CellId, from: [f32; 3], to: [f32; 3]) -> bool {
    let v = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() {
        return false;
    }
    if len < 1.0e-6 {
        return true;
    }
    let d = [v[0] / len, v[1] / len, v[2] / len];
    // `len` is finite here; cap the portal budget so the integer maths cannot overflow.
    let max_steps = (len.ceil().min(1.0e6) as u32 + 2) * 4;
    let h = march(world, cell, from, d, len, max_steps);
    h.surf == Surf::Miss
}

pub fn in_cell(p: [f32; 2]) -> bool {
    p[0].is_finite() && p[1].is_finite() && exit_edge(p).is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_normal_large_slope_stays_unit_length() {
        let n = plane_normal(1.0e20, 0.0, 1.0);
        assert!(n.iter().all(|v| v.is_finite()), "non-finite normal: {n:?}");
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1.0e-5, "expected unit normal, got len={len} ({n:?})");
        assert!((n[0] + 1.0).abs() < 1.0e-5, "expected -x normal, got {n:?}");
    }

    #[test]
    fn in_cell_rejects_non_finite() {
        assert!(in_cell([0.5, 0.5]));
        assert!(!in_cell([f32::NAN, 0.5]));
        assert!(!in_cell([0.5, f32::NAN]));
        assert!(!in_cell([f32::INFINITY, 0.5]));
    }
}
