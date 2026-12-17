//! Axis-aligned solid collision and ray-intersection primitives inside a cell chart.

use crate::consts::{EXIT_PANEL_T, PILLAR_R, WALL_T, prop};
use crate::topo::{EDGE_A, V2, edge_point};
use crate::world::{Cell, EdgeKind};

pub const Z_FAR: f32 = 1.0e3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Slab { edge: u8, part: SlabPart },
    Pillar { corner: u8 },
    ExitPanel { edge: u8 },
    Prop { part: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SlabPart {
    Whole = 0,
    JambA = 1,
    JambB = 2,
    Sill = 3,
    Lintel = 4,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidBox {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub tag: Tag,
}

#[derive(Clone, Copy, Debug)]
pub struct Boxes {
    pub n: usize,
    pub b: [SolidBox; Boxes::CAP],
}

impl Boxes {
    pub const CAP: usize = 28;

    pub fn as_slice(&self) -> &[SolidBox] {
        &self.b[..self.n]
    }

    fn push(&mut self, b: SolidBox) {
        if self.n < Self::CAP {
            self.b[self.n] = b;
            self.n += 1;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "positional box helper; the edge-slab decomposition calls it with literal spans"
)]
fn edge_box(e: u8, d0: f32, d1: f32, f0: f32, f1: f32, z0: f32, z1: f32, tag: Tag) -> SolidBox {
    let p = edge_point(e, d0, f0);
    let q = edge_point(e, d1, f1);
    SolidBox { lo: [p[0].min(q[0]), p[1].min(q[1]), z0], hi: [p[0].max(q[0]), p[1].max(q[1]), z1], tag }
}

/// Built-in architectural prop box decomposition: `(half_w, half_d, z0, z1, ox, oy)` before rotation.
pub fn prop_shape(kind: u8) -> &'static [[f32; 6]] {
    match kind {
        prop::CABINET => &[[0.14, 0.11, 0.0, 0.68, 0.0, 0.0]],
        prop::CRATES => &[[0.19, 0.19, 0.0, 0.36, 0.0, 0.0], [0.13, 0.13, 0.36, 0.60, 0.03, -0.02]],
        prop::DESK => &[
            [0.36, 0.18, 0.35, 0.39, 0.0, 0.0],
            [0.02, 0.17, 0.0, 0.35, -0.33, 0.0],
            [0.02, 0.17, 0.0, 0.35, 0.33, 0.0],
        ],
        prop::COLUMN => &[[0.12, 0.12, 0.0, Z_FAR, 0.0, 0.0]],
        prop::SHELF => &[[0.34, 0.10, 0.0, 0.95, 0.0, 0.0]],
        prop::TERMINAL => &[[0.16, 0.14, 0.0, 0.48, 0.0, 0.0], [0.14, 0.06, 0.48, 0.72, 0.0, -0.04]],
        prop::PEDESTAL => &[[0.18, 0.18, 0.0, 0.10, 0.0, 0.0], [0.12, 0.12, 0.10, 0.46, 0.0, 0.0]],
        prop::BARREL_CLUSTER => &[
            [0.11, 0.11, 0.0, 0.44, -0.10, -0.06],
            [0.11, 0.11, 0.0, 0.44, 0.12, -0.04],
            [0.11, 0.11, 0.0, 0.44, 0.01, 0.13],
        ],
        prop::BENCH => &[
            [0.34, 0.11, 0.20, 0.24, 0.0, 0.0],
            [0.03, 0.10, 0.0, 0.20, -0.28, 0.0],
            [0.03, 0.10, 0.0, 0.20, 0.28, 0.0],
        ],
        prop::WORKBENCH => &[[0.38, 0.18, 0.38, 0.43, 0.0, 0.0], [0.35, 0.15, 0.0, 0.38, 0.0, 0.0]],
        prop::SERVER_RACK => &[[0.18, 0.22, 0.0, 1.05, 0.0, 0.0]],
        prop::ALTAR_BLOCK => &[[0.30, 0.18, 0.0, 0.12, 0.0, 0.0], [0.24, 0.14, 0.12, 0.48, 0.0, 0.0]],
        prop::PLANTER_BOX => &[[0.24, 0.24, 0.0, 0.26, 0.0, 0.0], [0.16, 0.16, 0.26, 0.56, 0.0, 0.0]],
        prop::BARRICADE => &[[0.40, 0.08, 0.0, 0.46, 0.0, 0.0]],
        prop::LOCKER_BANK => &[[0.36, 0.13, 0.0, 0.98, 0.0, 0.0]],
        prop::COUNTER => &[[0.42, 0.16, 0.0, 0.46, 0.0, 0.0], [0.44, 0.18, 0.46, 0.50, 0.0, 0.0]],
        prop::DISPLAY_CASE => &[[0.24, 0.24, 0.0, 0.36, 0.0, 0.0], [0.20, 0.20, 0.36, 0.84, 0.0, 0.0]],
        prop::CONVEYOR => &[
            [0.44, 0.20, 0.26, 0.34, 0.0, 0.0],
            [0.05, 0.18, 0.0, 0.26, -0.34, 0.0],
            [0.05, 0.18, 0.0, 0.26, 0.34, 0.0],
        ],
        prop::STORAGE_TANK => &[[0.24, 0.24, 0.0, 0.12, 0.0, 0.0], [0.21, 0.21, 0.12, 1.04, 0.0, 0.0]],
        prop::BOOKCASE => &[[0.38, 0.12, 0.0, 1.06, 0.0, 0.0]],
        prop::PILLAR_BASE => &[[0.26, 0.26, 0.0, 0.16, 0.0, 0.0], [0.20, 0.20, 0.16, 0.30, 0.0, 0.0]],
        prop::STAIR_STEP => &[[0.42, 0.22, 0.0, 0.16, 0.0, -0.18], [0.42, 0.22, 0.0, 0.32, 0.0, 0.18]],
        prop::KIOSK_BOOTH => &[[0.32, 0.22, 0.0, 0.46, 0.0, 0.0], [0.32, 0.06, 0.46, 1.08, 0.0, -0.16]],
        prop::FOUNTAIN_BLOCK => &[[0.36, 0.36, 0.0, 0.24, 0.0, 0.0], [0.14, 0.14, 0.24, 0.62, 0.0, 0.0]],
        prop::WELL_HEAD => &[[0.26, 0.26, 0.0, 0.36, 0.0, 0.0], [0.28, 0.28, 0.88, 0.98, 0.0, 0.0]],
        prop::BRIDGE_ARCH => &[
            [0.44, 0.32, 0.0, 0.14, 0.0, 0.0],
            [0.44, 0.05, 0.14, 0.44, 0.0, -0.27],
            [0.44, 0.05, 0.14, 0.44, 0.0, 0.27],
        ],
        prop::CONTROL_DESK => &[[0.42, 0.20, 0.0, 0.42, 0.0, 0.0], [0.38, 0.08, 0.42, 0.66, 0.0, -0.10]],
        prop::BOILER_UNIT => &[[0.28, 0.24, 0.0, 0.96, 0.0, 0.0], [0.12, 0.12, 0.96, 1.24, 0.08, 0.0]],
        prop::CAULDRON_STAND => &[[0.22, 0.22, 0.0, 0.14, 0.0, 0.0], [0.19, 0.19, 0.14, 0.48, 0.0, 0.0]],
        prop::ANVIL_BLOCK => &[[0.20, 0.20, 0.0, 0.28, 0.0, 0.0], [0.28, 0.12, 0.28, 0.44, 0.0, 0.0]],
        prop::TELEPORT_DAIS => &[[0.40, 0.40, 0.0, 0.08, 0.0, 0.0], [0.28, 0.28, 0.08, 0.14, 0.0, 0.0]],
        _ => &[],
    }
}

pub fn prop_blocks(kind: u8) -> bool {
    kind != prop::NONE
}

/// Floor height at the midpoint of edge `e`.
pub fn edge_floor_z(cell: &Cell, e: u8) -> f32 {
    let m = edge_point(e, 0.0, 0.5);
    cell.floor.at(m[0], m[1])
}

/// True when the floor continues across edge `e2` of `cell`: the edge is `Open`, linked, the
/// neighbour links back through the same edge pair, and the two floor planes agree at the shared
/// edge's midpoint (the edge lift `dz` included) within
/// [`FLOOR_CONTINUES_MAX_STEP`](crate::consts::FLOOR_CONTINUES_MAX_STEP). A real step fails the
/// midpoint test; two twisted terrain planes (`WorldBuilder::set_floor_heights`) pass it and
/// differ only towards the edge's ends. Twin of `entry_floor_continues` in `march.wgsl`.
pub fn entry_floor_continues(world: &crate::world::World, cell: crate::world::CellId, e2: u8) -> bool {
    use crate::world::EdgeKind;
    if (cell as usize) >= world.len() || e2 > 3 {
        return false;
    }
    let b = world.cell(cell);
    let be = &b.edges[e2 as usize];
    if !be.linked() || be.kind != EdgeKind::Open || (be.to as usize) >= world.len() || be.to_edge > 3 {
        return false;
    }
    let a = world.cell(be.to);
    let ae = &a.edges[be.to_edge as usize];
    if ae.to != cell || ae.kind != EdgeKind::Open || ae.to_edge != e2 || ae.flip != be.flip {
        return false;
    }
    (edge_floor_z(b, e2) + be.dz - edge_floor_z(a, be.to_edge)).abs() <= crate::consts::FLOOR_CONTINUES_MAX_STEP
}

/// Enumerate all solid AABBs inside `cell` (wall slabs, jambs, sills, lintels, exit doors, pillars, props).
pub fn cell_boxes(cell: &Cell) -> Boxes {
    let dummy = SolidBox { lo: [0.0; 3], hi: [0.0; 3], tag: Tag::Prop { part: 0 } };
    let mut out = Boxes { n: 0, b: [dummy; Boxes::CAP] };
    let fz = cell.floor.z;
    for e in 0..4u8 {
        let kind = cell.edges[e as usize].kind;
        if !kind.has_slab() {
            continue;
        }
        let efz = edge_floor_z(cell, e);
        match kind.opening() {
            None => out.push(edge_box(
                e,
                0.0,
                WALL_T,
                0.0,
                1.0,
                -Z_FAR,
                Z_FAR,
                Tag::Slab { edge: e, part: SlabPart::Whole },
            )),
            Some(o) => {
                out.push(edge_box(
                    e,
                    0.0,
                    WALL_T,
                    0.0,
                    o.f0,
                    -Z_FAR,
                    Z_FAR,
                    Tag::Slab { edge: e, part: SlabPart::JambA },
                ));
                out.push(edge_box(
                    e,
                    0.0,
                    WALL_T,
                    o.f1,
                    1.0,
                    -Z_FAR,
                    Z_FAR,
                    Tag::Slab { edge: e, part: SlabPart::JambB },
                ));
                if o.z0 > 0.0 {
                    out.push(edge_box(
                        e,
                        0.0,
                        WALL_T,
                        o.f0,
                        o.f1,
                        -Z_FAR,
                        efz + o.z0,
                        Tag::Slab { edge: e, part: SlabPart::Sill },
                    ));
                }
                out.push(edge_box(
                    e,
                    0.0,
                    WALL_T,
                    o.f0,
                    o.f1,
                    efz + o.z1,
                    Z_FAR,
                    Tag::Slab { edge: e, part: SlabPart::Lintel },
                ));
                if kind == EdgeKind::Exit {
                    out.push(edge_box(
                        e,
                        0.0,
                        EXIT_PANEL_T,
                        o.f0,
                        o.f1,
                        -Z_FAR,
                        efz + o.z1,
                        Tag::ExitPanel { edge: e },
                    ));
                }
            }
        }
    }
    for corner in 0..4u8 {
        if cell.pillars & (1 << corner) != 0 {
            let a = EDGE_A[corner as usize];
            out.push(SolidBox {
                lo: [(a[0] - PILLAR_R).max(0.0), (a[1] - PILLAR_R).max(0.0), -Z_FAR],
                hi: [(a[0] + PILLAR_R).min(1.0), (a[1] + PILLAR_R).min(1.0), Z_FAR],
                tag: Tag::Pillar { corner },
            });
        }
    }
    let turns = cell.prop_seed & 3;
    for (i, s) in prop_shape(cell.prop).iter().enumerate() {
        let (hw, hd, ox, oy) = match turns {
            0 => (s[0], s[1], s[4], s[5]),
            1 => (s[1], s[0], -s[5], s[4]),
            2 => (s[0], s[1], -s[4], -s[5]),
            _ => (s[1], s[0], s[5], -s[4]),
        };
        out.push(SolidBox {
            lo: [0.5 + ox - hw, 0.5 + oy - hd, fz + s[2]],
            hi: [0.5 + ox + hw, 0.5 + oy + hd, fz + s[3]],
            tag: Tag::Prop { part: i as u8 },
        });
    }
    out
}

pub fn solid_at(cell: &Cell, p: V2, zlo: f32, zhi: f32) -> Option<Tag> {
    let boxes = cell_boxes(cell);
    for b in boxes.as_slice() {
        if p[0] >= b.lo[0] && p[0] <= b.hi[0] && p[1] >= b.lo[1] && p[1] <= b.hi[1] && zlo <= b.hi[2] && zhi >= b.lo[2]
        {
            return Some(b.tag);
        }
    }
    None
}

/// True when a ray leaving `cell` through edge `e` ends in open sky: the cell has
/// `flag::OPEN_BOUNDARY`, the edge is marked as the world's edge (`flag::OPEN_BOUNDARY_EDGE0 << e`)
/// and it is unlinked.
pub fn open_boundary_edge(cell: &Cell, e: u8) -> bool {
    use crate::consts::flag::{OPEN_BOUNDARY, OPEN_BOUNDARY_EDGE0};
    let Some(edge) = cell.edges.get(e as usize) else { return false };
    let mask = OPEN_BOUNDARY | (OPEN_BOUNDARY_EDGE0 << e);
    cell.flags & mask == mask && !edge.linked()
}

/// True when edge `e`'s wall slab is left out for rays: `open_boundary_edge` and kind `Wall`.
pub fn open_boundary_slab(cell: &Cell, e: u8) -> bool {
    open_boundary_edge(cell, e) && cell.edges[e as usize].kind == EdgeKind::Wall
}

/// `solid_at` for rays: the same test, ignoring the slabs `open_boundary_slab` removes.
/// Bodies keep using `solid_at`.
pub fn ray_solid_at(cell: &Cell, p: V2, zlo: f32, zhi: f32) -> Option<Tag> {
    let boxes = cell_boxes(cell);
    for b in boxes.as_slice() {
        if let Tag::Slab { edge, .. } = b.tag
            && open_boundary_slab(cell, edge)
        {
            continue;
        }
        if p[0] >= b.lo[0] && p[0] <= b.hi[0] && p[1] >= b.lo[1] && p[1] <= b.hi[1] && zlo <= b.hi[2] && zhi >= b.lo[2]
        {
            return Some(b.tag);
        }
    }
    None
}

pub fn edge_blocks(cell: &Cell, e: u8, f: f32, zlo: f32, zhi: f32) -> bool {
    let kind = cell.edges[e as usize].kind;
    if !kind.has_slab() {
        return false;
    }
    if kind == EdgeKind::Exit {
        return true;
    }
    let efz = edge_floor_z(cell, e);
    match kind.opening() {
        None => true,
        Some(o) => !(f > o.f0 && f < o.f1 && zlo >= efz + o.z0 && zhi <= efz + o.z1),
    }
}

/// Slab intersection returning `(t_near, outward_normal)` when `t_near >= 0`.
pub fn ray_box(o: [f32; 3], d: [f32; 3], b: &SolidBox) -> Option<(f32, [f32; 3])> {
    if !o.iter().all(|v| v.is_finite()) || !d.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut t_near = f32::NEG_INFINITY;
    let mut t_far = f32::INFINITY;
    let mut axis = 0usize;
    for i in 0..3 {
        if d[i].abs() < 1.0e-9 {
            if o[i] < b.lo[i] || o[i] > b.hi[i] {
                return None;
            }
        } else {
            let inv = 1.0 / d[i];
            let (mut t1, mut t2) = ((b.lo[i] - o[i]) * inv, (b.hi[i] - o[i]) * inv);
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            if t1 > t_near {
                t_near = t1;
                axis = i;
            }
            t_far = t_far.min(t2);
        }
    }
    if t_near > t_far || t_near < 0.0 {
        return None;
    }
    let mut n = [0.0; 3];
    n[axis] = if d[axis] > 0.0 { -1.0 } else { 1.0 };
    Some((t_near, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_box_rejects_non_finite_origin_or_direction() {
        let b = SolidBox { lo: [0.2, 0.2, 0.0], hi: [0.8, 0.8, 1.0], tag: Tag::Prop { part: 0 } };
        assert!(ray_box([0.0, 0.5, 0.5], [1.0, 0.0, 0.0], &b).is_some());
        assert!(ray_box([f32::NAN, 0.5, 0.5], [1.0, 0.0, 0.0], &b).is_none());
        assert!(ray_box([0.0, 0.5, 0.5], [f32::NAN, 1.0, 0.0], &b).is_none());
        assert!(ray_box([0.0, 0.5, 0.5], [1.0, f32::INFINITY, 0.0], &b).is_none());
    }
}
