//! Deterministic CPU ray tracer through Euclidean and Non-Euclidean cell-and-portal worlds.
//!
//! Pixel-accurate mathematical twin of the GPU WGSL tracer (`manifold-render`). Used for AI
//! line-of-sight across portals, interactive raycast picking, and `manifold agree` parity verification.

use crate::consts::{EPS, flag, mat};
use crate::solid::{SlabPart, Tag, cell_boxes, open_boundary_edge, open_boundary_slab, ray_box, ray_solid_at};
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

/// Trace a unit-length ray `(o, d)` starting in `cell` for up to `t_max` distance and `max_steps` portals.
pub fn march(world: &World, cell: CellId, o: [f32; 3], d: [f32; 3], t_max: f32, max_steps: u32) -> Hit {
    march_impl(world, cell, o, d, t_max, max_steps, false)
}

/// Physical-mode primary ray tracer: identical to [`march`] except when a ray runs out of range
/// (`t_max`) or portal steps (`max_steps`) before hitting geometry. A rising ray (`d[2] >= 0.0`)
/// inside an open-sky cell ([`is_open_sky_cell`]) classifies as [`Surf::Sky`] at the current cell
/// and distance `t_total`; every other run-out classifies as [`Surf::Miss`] (far field) at the
/// current cell and distance `t_max`.
pub fn march_physical(world: &World, cell: CellId, o: [f32; 3], d: [f32; 3], t_max: f32, max_steps: u32) -> Hit {
    march_impl(world, cell, o, d, t_max, max_steps, true)
}

fn march_impl(
    world: &World,
    cell: CellId,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
    max_steps: u32,
    physical: bool,
) -> Hit {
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
            let dz_c = c.ceil.at(o[0], o[1]) - o[2];
            if c.ceil_mat != mat::SKY || dz_c >= 0.0 {
                let t = (dz_c / c_den).max(0.0);
                if t < best_t {
                    best_t = t;
                    let ceil_surf = if c.ceil_mat == mat::SKY { Surf::Sky } else { Surf::Ceil };
                    best = Some((ceil_surf, plane_normal(c.ceil.gx, c.ceil.gy, -1.0), 255, SlabPart::Whole));
                }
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
                if physical {
                    return phys_runout(c, cell, o, d, t_total, steps, mirrored);
                }
                return mk_hit(Surf::Miss, cell, o, [0.0; 3], d, t_max, steps, 255, SlabPart::Whole, mirrored);
            }
            let pos = [o[0] + d[0] * best_t, o[1] + d[1] * best_t, o[2] + d[2] * best_t];
            return mk_hit(surf, cell, pos, n, d, t_total + best_t, steps, index, part, mirrored);
        }

        if !t_exit.is_finite() || t_total + t_exit > t_max || steps >= max_steps {
            if physical {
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
        if o[2] < nc.floor.at(o[0], o[1]) - EPS {
            return mk_hit(Surf::Riser, cell, o, back, d, t_total, steps, e2, SlabPart::Whole, mirrored);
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
    use crate::builder::WorldBuilder;
    use crate::world::{EdgeKind, LevelMeta, Plane};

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

    #[test]
    fn open_sky_ray_above_ceiling_does_not_hit_sky_at_zero() {
        let mut b = WorldBuilder::new();
        let c0 = b.add_cell();
        let c1 = b.add_cell();
        b.cell_mut(c0).ceil_mat = mat::SKY;
        b.cell_mut(c0).ceil = Plane::flat(1.4);
        b.cell_mut(c1).ceil_mat = mat::CEIL_TILE;
        b.cell_mut(c1).ceil = Plane::flat(3.0);
        b.link(c0, 0, c1, 2, EdgeKind::Open);
        let world = b.finish(LevelMeta::default());

        let l = (10.0_f32 * 10.0 + 1.0).sqrt();
        let d = [10.0 / l, 0.0, 1.0 / l];
        let hit = march(&world, c0, [0.5, 0.5, 2.0], d, 10.0, 16);
        assert!(hit.t > 0.5, "ray above open sky ceiling should not hit at t=0: {hit:?}");
        assert_eq!(hit.surf, Surf::Wall);
        assert_eq!(hit.cell, c1);
    }
}
