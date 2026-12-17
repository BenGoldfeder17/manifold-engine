//! Cellular (Worley) noise: distances to the nearest scattered feature points.
//!
//! One feature point per lattice cell. The search grows ring by ring until no unvisited cell can
//! hold a closer point, so `f1` and `f2` are exact for every jitter and the fields have no creases
//! from missed neighbours. Only `+`, `*`, `floor` and `sqrt` are used, like the rest of the kit.

use manifold_core::rng::{hash2, hash3};

/// Largest lattice period the periodic noises accept (larger values are clamped).
pub(super) const MAX_PERIOD: u32 = 1 << 24;

/// One cellular-noise sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Worley {
    /// Distance to the nearest feature point, in lattice units (`0` on a point, at most `sqrt(2)`
    /// in 2-D and `sqrt(3)` in 3-D).
    pub f1: f32,
    /// Distance to the second-nearest feature point, in lattice units (`f2 >= f1`).
    pub f2: f32,
    /// Hash of the cell that owns the nearest point: constant over one cell of the pattern, and the
    /// same on both sides of a tiling seam. Use it for a per-stone colour or roughness.
    pub cell_id: u32,
}

impl Worley {
    /// `f2 - f1`: `0` on the border between two cells and growing towards a cell's point. Threshold
    /// it for cracks, mortar lines and bark furrows.
    pub fn edge(&self) -> f32 {
        self.f2 - self.f1
    }
}

/// A non-finite coordinate (NaN or an infinity) samples as `0.0`, so the noises always return
/// finite values inside their documented ranges.
#[inline]
pub(super) fn finite_or_zero(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline]
fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.0
}

struct Nearest {
    d1: f32,
    d2: f32,
    id: u32,
}

impl Nearest {
    fn new() -> Self {
        Self { d1: f32::INFINITY, d2: f32::INFINITY, id: 0 }
    }

    #[inline]
    fn offer(&mut self, d_sq: f32, id: u32) {
        if d_sq < self.d1 {
            self.d2 = self.d1;
            self.d1 = d_sq;
            self.id = id;
        } else if d_sq < self.d2 {
            self.d2 = d_sq;
        }
    }

    /// True once every cell outside the rings searched so far (`ring` of them, `margin` = distance
    /// from the sample to the nearest face of its own cell) is too far to change `f1` or `f2`.
    #[inline]
    fn settled(&self, ring: i32, margin: f32) -> bool {
        let reach = ring as f32 + margin;
        self.d2 <= reach * reach
    }

    fn finish(self) -> Worley {
        Worley { f1: self.d1.sqrt(), f2: self.d2.sqrt(), cell_id: self.id }
    }
}

/// Tileable 2-D cellular noise over `u, v in [0, 1)` on a `period_u x period_v` lattice (that many
/// cells, so that many feature points, per tile along each axis).
///
/// `jitter` in `0..=1` (clamped) moves each point away from its cell centre: `0` gives a regular
/// grid of square cells, `1` a fully irregular pattern. Distances are in lattice units, so a tile
/// with unequal periods has stretched cells; divide `u` and `v` to taste. A non-finite `u` or `v`
/// samples as `0.0`.
pub fn worley2_periodic(u: f32, v: f32, period_u: u32, period_v: u32, jitter: f32, seed: u32) -> Worley {
    let per_u = period_u.clamp(1, MAX_PERIOD) as i32;
    let per_v = period_v.clamp(1, MAX_PERIOD) as i32;
    let jitter = if jitter.is_finite() { jitter.clamp(0.0, 1.0) } else { 0.0 };
    let pu = finite_or_zero(u).rem_euclid(1.0) * per_u as f32;
    let pv = finite_or_zero(v).rem_euclid(1.0) * per_v as f32;
    let x0 = pu.floor() as i32;
    let y0 = pv.floor() as i32;
    let fx = pu - x0 as f32;
    let fy = pv - y0 as f32;
    let margin = fx.min(1.0 - fx).min(fy).min(1.0 - fy).max(0.0);
    let tag = (per_u as u32) ^ (per_v as u32).rotate_left(16) ^ 0x57A1_1E55;

    let mut near = Nearest::new();
    for ring in 0..=3i32 {
        for dy in -ring..=ring {
            for dx in -ring..=ring {
                if dx.abs().max(dy.abs()) != ring {
                    continue;
                }
                let wx = (x0 + dx).rem_euclid(per_u) as u32;
                let wy = (y0 + dy).rem_euclid(per_v) as u32;
                let id = hash2(hash3(wx, wy, tag), seed);
                let ox = 0.5 + jitter * (unit(id) - 0.5);
                let oy = 0.5 + jitter * (unit(hash2(id, 0x68E3_1DA4)) - 0.5);
                let ex = dx as f32 + ox - fx;
                let ey = dy as f32 + oy - fy;
                near.offer(ex * ex + ey * ey, id);
            }
        }
        if ring >= 1 && near.settled(ring, margin) {
            break;
        }
    }
    near.finish()
}

/// 3-D cellular noise on the unit lattice (not periodic), for mesh-space bakes: sample it at
/// `position * frequency`. `jitter` as in [`worley2_periodic`]. A non-finite coordinate samples as
/// `0.0`.
pub fn worley3(p: [f32; 3], jitter: f32, seed: u32) -> Worley {
    let p = p.map(finite_or_zero);
    let jitter = if jitter.is_finite() { jitter.clamp(0.0, 1.0) } else { 0.0 };
    let c = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let ci = [c[0] as i32, c[1] as i32, c[2] as i32];
    let margin = f.iter().fold(1.0f32, |m, &t| m.min(t).min(1.0 - t)).max(0.0);

    let mut near = Nearest::new();
    for ring in 0..=3i32 {
        for dz in -ring..=ring {
            for dy in -ring..=ring {
                for dx in -ring..=ring {
                    if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                        continue;
                    }
                    let cell = [ci[0].wrapping_add(dx), ci[1].wrapping_add(dy), ci[2].wrapping_add(dz)];
                    let id = hash2(hash3(cell[0] as u32, cell[1] as u32, cell[2] as u32), seed ^ 0x57A1_1E55);
                    let ox = 0.5 + jitter * (unit(id) - 0.5);
                    let oy = 0.5 + jitter * (unit(hash2(id, 0x68E3_1DA4)) - 0.5);
                    let oz = 0.5 + jitter * (unit(hash2(id, 0xB529_7A4D)) - 0.5);
                    let ex = dx as f32 + ox - f[0];
                    let ey = dy as f32 + oy - f[1];
                    let ez = dz as f32 + oz - f[2];
                    near.offer(ex * ex + ey * ey + ez * ez, id);
                }
            }
        }
        if ring >= 1 && near.settled(ring, margin) {
            break;
        }
    }
    near.finish()
}
