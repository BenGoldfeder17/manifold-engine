//! Portal-aware follow (chase / third-person) cameras: place a camera behind and above a point by
//! walking straight segments through the cell graph, so it follows portals, rotated and mirrored
//! charts and height seams, and stops short of walls, closed doors, floors and ceilings.
//!
//! [`walk_segment`] walks one straight segment and stops [`CAMERA_CLEARANCE`] short of the first
//! surface; [`follow_camera`] uses it twice to place a camera for a view direction: from the anchor
//! (an eye) to a pivot above it and beside it, then back from the pivot against the view.
//!
//! What stops a walk is what [`march`] hits, so the camera agrees with what the GPU draws: **cell
//! geometry only** (wall slabs, closed doors, jambs, sills and lintels, exit panels, pillars, cell
//! props, floors, ceilings, sky lids, risers and soffits at height seams, unlinked openings, and
//! the world's edge of an open-sky area). Sprites, meshes, physics bodies and the anchor's own
//! body do not stop it: a camera can end inside a large mesh actor.
//!
//! Limits, by design:
//! - A camera may stand beyond a window, vent, slit or one-way opening that a ray passes through:
//!   that is free space, not a wall.
//! - An anchor inside a solid box (a wall slab, pillar or prop) or below the floor is not detected:
//!   the walks start from it and ignore the box they start in (a ray from inside a box does not hit
//!   that box, and the floor stops only rays going down). A player's eye is never there in play.
//! - The clearance is kept from the surface a walk runs into, measured along that surface's normal.
//!   A side surface the walk only passes at a grazing angle can be closer than the clearance (the
//!   camera is still in free space).
//! - A pivot farther to the side than the opening of a door behind the anchor makes the walk back
//!   meet the wall beside the opening (a standard door is 0.48 cells wide, so a shoulder above
//!   0.24 cells misses it from the door's centre line): the camera then rests against that wall.
//!   Call again with a smaller `shoulder` to see through the doorway.

use crate::march::{Surf, march, snap_to_edge};
use crate::topo::{Xf, xf_of};
use crate::view::Camera;
use crate::world::{CellId, World};
use serde::{Deserialize, Serialize};

/// Distance a follow camera keeps from the surfaces its legs run into, in cells, measured along
/// the surface normal (0.08 = 16 cm).
pub const CAMERA_CLEARANCE: f32 = 0.08;
/// Longest leg (cells) `walk_segment` and `follow_camera` walk; longer requests are capped.
pub const MAX_FOLLOW_LEG: f32 = 16.0;

/// Where a straight walk through the cell graph ended ([`walk_segment`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentEnd {
    /// Cell the walk ended in.
    pub cell: CellId,
    /// End point in `cell`'s chart (`x`, `y` in `0..=1`).
    pub pos: [f32; 3],
    /// Unit direction of the walk at its end, in `cell`'s chart.
    pub dir: [f32; 3],
    /// Start chart -> `cell`'s chart along the walk: the crossed edges' transforms composed in
    /// order (`dir3` for directions, `yaw` for headings, `mirror` = an odd number of mirrored
    /// gluings crossed, `dz` = summed height shifts).
    pub xf: Xf,
    /// Distance walked, `0..=len` (exactly `len` when nothing stopped the walk).
    pub reach: f32,
    /// A surface stopped the walk short of `len`.
    pub blocked: bool,
}

/// Walk from `pos` in `cell` along `dir` for up to `len` cells through portals, stopping
/// `clearance` cells (along the surface normal) before the first surface a ray would hit.
///
/// - `None` when `cell` is outside the world, any input is not finite, or `|dir| < 1e-6`. `dir`
///   is normalised; `len` is clamped to `0..=MAX_FOLLOW_LEG`, `clearance` to `0..=1`.
/// - What stops the walk is what [`march`] hits along the same line (see the module docs): a
///   surface at distance `t` whose normal makes angle `a` with the walk stops it at
///   `t - clearance / max(|cos a|, 0.25)`, so it ends `clearance` from the surface's plane (at
///   most `4 * clearance` back along the line at grazing angles), and at 0 when the start is
///   closer than that.
/// - The walk crosses portals exactly as `march` does: positions, directions, yaw, mirror state
///   and height shifts (`dz`) are carried into each cell's chart. `xf` maps the start chart to
///   the end cell's chart.
/// - An unblocked walk reports `reach == len` exactly, so placements can be compared for equality.
pub fn walk_segment(
    world: &World,
    cell: CellId,
    pos: [f32; 3],
    dir: [f32; 3],
    len: f32,
    clearance: f32,
) -> Option<SegmentEnd> {
    if (cell as usize) >= world.len()
        || !finite3(pos)
        || !finite3(dir)
        || !len.is_finite()
        || !clearance.is_finite()
    {
        return None;
    }
    // Also refuses a length that overflows (a finite but huge `dir`).
    let l = norm3(dir);
    if !(1.0e-6..=f32::MAX).contains(&l) {
        return None;
    }
    let d = [dir[0] / l, dir[1] / l, dir[2] / l];
    let len = len.clamp(0.0, MAX_FOLLOW_LEG);
    let clearance = clearance.clamp(0.0, 1.0);

    // Blocking is march's: the first surface within the leg plus the largest clearance step back.
    let probe = len + 4.0 * clearance;
    let max_steps = 4 * (probe.ceil() as u32 + 2);
    let h = march(world, cell, pos, d, probe, max_steps);
    let (reach, blocked) = if h.surf != Surf::Miss {
        let cos = (h.n[0] * h.dir[0] + h.n[1] * h.dir[1] + h.n[2] * h.dir[2]).abs();
        let free = h.t - clearance / cos.max(0.25);
        (free.clamp(0.0, len), free < len)
    } else {
        (len, false)
    };

    let a = advance(world, cell, pos, d, reach, max_steps);
    let reach = if !blocked && !a.stopped { len } else { a.walked };
    Some(SegmentEnd {
        cell: a.cell,
        pos: a.pos,
        dir: a.dir,
        xf: a.xf,
        reach,
        blocked,
    })
}

/// End of [`advance`]: where a surface-free walk of a given length ended.
struct Advanced {
    cell: CellId,
    pos: [f32; 3],
    dir: [f32; 3],
    xf: Xf,
    walked: f32,
    /// An unlinked edge or the step budget ended the walk early.
    stopped: bool,
}

/// Walk `reach` cells from `o` in `cell` along unit `d`, crossing edges with `march`'s crossing
/// code (no surface tests: the caller has already found the free length with `march`).
fn advance(world: &World, cell: CellId, o: [f32; 3], d: [f32; 3], reach: f32, max_steps: u32) -> Advanced {
    let (mut cell, mut o, mut d) = (cell, o, d);
    let mut xf = Xf::IDENTITY;
    let mut t_total = 0.0f32;
    let mut steps = 0u32;
    let end = |o: [f32; 3], d: [f32; 3], t: f32| {
        [
            (o[0] + d[0] * t).clamp(0.0, 1.0),
            (o[1] + d[1] * t).clamp(0.0, 1.0),
            o[2] + d[2] * t,
        ]
    };
    loop {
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

        // The walk ends inside this cell (also when the exit is infinitely far: a vertical walk).
        // A walk that reaches an edge exactly stays on this side of it.
        if t_total + t_exit >= reach {
            let t = (reach - t_total).max(0.0);
            return Advanced {
                cell,
                pos: end(o, d, t),
                dir: d,
                xf,
                walked: t_total + t,
                stopped: false,
            };
        }
        let edge = &world.cell(cell).edges[e as usize];
        if !edge.linked() || steps >= max_steps {
            return Advanced {
                cell,
                pos: end(o, d, t_exit),
                dir: d,
                xf,
                walked: t_total + t_exit,
                stopped: true,
            };
        }

        t_total += t_exit;
        o = [
            o[0] + d[0] * t_exit,
            o[1] + d[1] * t_exit,
            o[2] + d[2] * t_exit,
        ];
        let x = xf_of(e, edge);
        let p = x.point([o[0], o[1]]);
        let v = x.dir([d[0], d[1]]);
        let p = snap_to_edge(p, edge.to_edge);
        o = [p[0], p[1], o[2] + edge.dz];
        d = [v[0], v[1], d[2]];
        xf = xf.then(&x);
        cell = edge.to;
        steps += 1;
    }
}

/// Offsets of a follow camera, in cells.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FollowOffsets {
    /// From the pivot back to the camera, against the view direction (`>= 0`).
    pub distance: f32,
    /// From the anchor up to the pivot (world up; negative = down).
    pub height: f32,
    /// From the anchor to the pivot along the view's horizontal right (negative = left). The
    /// right is mirrored in a mirrored chart, as `Camera::basis` does, so the pivot is on the
    /// right of the screen in every chart.
    pub shoulder: f32,
}

/// A placed follow camera ([`follow_camera`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowCamera {
    /// The camera to draw (hand it to the session's camera override). It is in `camera.cell`, at a
    /// point inside that cell.
    pub camera: Camera,
    /// Anchor chart -> camera chart along the camera's path (anchor -> pivot -> camera).
    pub xf: Xf,
    /// The pivot and the view direction in its chart: the camera's centre ray reaches the pivot
    /// after `boom` cells and continues along `pivot_dir`.
    pub pivot_cell: CellId,
    pub pivot_pos: [f32; 3],
    pub pivot_dir: [f32; 3],
    /// Anchor-to-pivot vector actually used, in the anchor's chart (unfolded: valid when the pivot
    /// is across a portal).
    pub pivot_offset: [f32; 3],
    /// Pivot-to-camera distance actually used (`<= offsets.distance`).
    pub boom: f32,
}

/// Place a follow camera for a view from `anchor` (a point of `anchor_cell`'s chart) looking along
/// `yaw` / `pitch` (radians, in that chart; `mirror` = that chart's mirror state as in
/// `Pose::mirror`). `None` when the cell is outside the world or an input is not finite.
///
/// `offsets.distance` is clamped to `0..=MAX_FOLLOW_LEG`, `fov_y` to `0.05..=3.0`, `pitch` to
/// `-1.5..=1.5`. The camera is placed in two legs, each a [`walk_segment`] with
/// [`CAMERA_CLEARANCE`]:
/// 1. from the anchor to the **pivot**, `height` up and `shoulder` along the view's horizontal
///    right (the vector is capped at `MAX_FOLLOW_LEG`); a surface on the way (a low ceiling, a
///    wall beside the anchor) brings the pivot in along that line;
/// 2. from the pivot back against the view direction for up to `distance` (the **boom**); a
///    surface behind pulls the camera in.
///
/// Both legs follow portals, rotated and mirrored charts and height seams. The camera looks along
/// the view direction carried into its own chart (its yaw is `yaw` carried by the crossings, its
/// mirror state is `mirror` toggled by each mirrored gluing crossed, roll 0), so its centre ray
/// runs back through the pivot: the anchor appears left of the screen centre when `shoulder` is
/// positive, in mirrored charts too. Zero offsets give the anchor's own view.
///
/// What stops a leg is cell geometry only (see the [module docs](self) for the limits: windows
/// and vents are free space, an anchor inside a box is not detected, a door narrower than twice
/// the shoulder behind the anchor rests the camera against the wall beside it).
///
/// A fixed-angle (side-on) follow camera is one call per frame with a fixed yaw and pitch; the
/// game then shows `fc.camera` with its session's `set_camera_override(view, Some(fc.camera))`.
/// A fixed yaw is a heading in the player's current chart: worlds laid out on one grid have
/// aligned charts, but across a rotated or mirrored seam the game turns its heading with the
/// crossing's transform (`Xf::yaw`).
///
/// ```
/// use manifold_core::builder::WorldBuilder;
/// use manifold_core::consts::{EYE, mat};
/// use manifold_core::follow::{FollowOffsets, follow_camera};
/// use manifold_core::world::{LevelMeta, Pose};
///
/// let mut b = WorldBuilder::new();
/// let hall = b.euclidean_room(12, 6, 0.0, 3.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
/// let world = b.finish(LevelMeta::default());
/// let player = Pose::new(hall.at(5, 4), 0.5, 0.5, 0.0);
///
/// // Side-on: look north at the player from 4 cells south, half a cell up, tilted down a little.
/// let fixed_yaw = std::f32::consts::FRAC_PI_2;
/// let offsets = FollowOffsets { distance: 4.0, height: 0.5, shoulder: 0.0 };
/// let eye = [player.x, player.y, EYE];
/// let fc = follow_camera(&world, player.cell, eye, fixed_yaw, -0.25, player.mirror, offsets, 1.1)
///     .expect("the player's cell is in the world");
/// // In the game: session.set_camera_override(view, Some(fc.camera));
/// assert_eq!(fc.camera.cell, hall.at(5, 0));
/// assert_eq!(fc.boom, 4.0);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn follow_camera(
    world: &World,
    anchor_cell: CellId,
    anchor: [f32; 3],
    yaw: f32,
    pitch: f32,
    mirror: bool,
    offsets: FollowOffsets,
    fov_y: f32,
) -> Option<FollowCamera> {
    if (anchor_cell as usize) >= world.len()
        || !finite3(anchor)
        || !yaw.is_finite()
        || !pitch.is_finite()
        || !finite3([offsets.distance, offsets.height, offsets.shoulder])
        || !fov_y.is_finite()
    {
        return None;
    }
    let distance = offsets.distance.clamp(0.0, MAX_FOLLOW_LEG);
    let fov_y = fov_y.clamp(0.05, 3.0);
    let pitch = pitch.clamp(-1.5, 1.5);

    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let f = [cy * cp, sy * cp, sp];
    let s = if mirror { -1.0 } else { 1.0 };
    let right = [sy * s, -cy * s, 0.0];
    let mut o = [
        right[0] * offsets.shoulder,
        right[1] * offsets.shoulder,
        offsets.height,
    ];
    let mut ol = norm3(o);
    if ol > MAX_FOLLOW_LEG {
        let k = MAX_FOLLOW_LEG / ol;
        o = [o[0] * k, o[1] * k, o[2] * k];
        ol = MAX_FOLLOW_LEG;
    }

    // Leg 1: anchor -> pivot.
    let (p1, pivot_offset) = if ol > 1.0e-5 {
        let u = [o[0] / ol, o[1] / ol, o[2] / ol];
        let p1 = walk_segment(world, anchor_cell, anchor, u, ol, CAMERA_CLEARANCE)?;
        let r = p1.reach;
        (p1, [u[0] * r, u[1] * r, u[2] * r])
    } else {
        let p1 = SegmentEnd {
            cell: anchor_cell,
            pos: anchor,
            dir: f,
            xf: Xf::IDENTITY,
            reach: 0.0,
            blocked: false,
        };
        (p1, [0.0; 3])
    };

    // Leg 2: pivot -> camera, against the view direction carried into the pivot's chart.
    let pivot_dir = p1.xf.dir3(f);
    let back = [-pivot_dir[0], -pivot_dir[1], -pivot_dir[2]];
    let p2 = walk_segment(world, p1.cell, p1.pos, back, distance, CAMERA_CLEARANCE)?;

    let xf = p1.xf.then(&p2.xf);
    let camera = Camera {
        cell: p2.cell,
        pos: p2.pos,
        yaw: xf.yaw(yaw),
        pitch,
        roll: 0.0,
        mirror: mirror ^ xf.mirror,
        fov_y,
    };
    Some(FollowCamera {
        camera,
        xf,
        pivot_cell: p1.cell,
        pivot_pos: p1.pos,
        pivot_dir,
        pivot_offset,
        boom: p2.reach,
    })
}

fn finite3(v: [f32; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn norm3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
