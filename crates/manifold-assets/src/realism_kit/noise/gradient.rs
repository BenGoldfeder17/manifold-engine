//! Gradient (Perlin) noise and anisotropic tileable fBm.
//!
//! Gradient noise is zero on every lattice point and has no value-noise "blobs on a grid" look,
//! which suits bark, leather, moss and stone. Gradients come from small fixed tables picked by the
//! kit's integer hashes, so nothing here calls a transcendental function.

use super::cellular::{MAX_PERIOD, finite_or_zero};
use super::{fade, lerp, value_noise2_periodic_xy};
use manifold_core::rng::{hash2, hash3};

const DIAG: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Eight unit gradients, 45 degrees apart.
const GRAD2: [[f32; 2]; 8] = [
    [1.0, 0.0],
    [DIAG, DIAG],
    [0.0, 1.0],
    [-DIAG, DIAG],
    [-1.0, 0.0],
    [-DIAG, -DIAG],
    [0.0, -1.0],
    [DIAG, -DIAG],
];

/// The twelve cube-edge gradients of improved Perlin noise.
const GRAD3: [[f32; 3]; 12] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
];

/// Unit 2-D gradients reach `sqrt(1/2)` at a cell centre; this brings the range to `-1..=1`.
const SCALE2: f32 = std::f32::consts::SQRT_2;
/// Keeps 3-D noise with the cube-edge gradients inside `-1..=1`.
const SCALE3: f32 = 0.96;

#[inline]
fn corner2(cell: [i32; 2], per: [i32; 2], key: [u32; 2], d: [f32; 2]) -> f32 {
    let x = cell[0].rem_euclid(per[0]) as u32;
    let y = cell[1].rem_euclid(per[1]) as u32;
    let g = GRAD2[(hash2(hash3(x, y, key[0]), key[1]) >> 29) as usize];
    g[0] * d[0] + g[1] * d[1]
}

/// Tileable 2-D gradient noise over `u, v in [0, 1)` with separate lattice periods along `u` and
/// `v`, in `-1..=1` and exactly `0` on every lattice point. A non-finite `u` or `v` samples as
/// `0.0`.
pub fn gradient_noise2_periodic_xy(u: f32, v: f32, period_u: u32, period_v: u32, seed: u32) -> f32 {
    let per_u = period_u.clamp(1, MAX_PERIOD) as i32;
    let per_v = period_v.clamp(1, MAX_PERIOD) as i32;
    let pu = finite_or_zero(u).rem_euclid(1.0) * per_u as f32;
    let pv = finite_or_zero(v).rem_euclid(1.0) * per_v as f32;
    let x0 = pu.floor() as i32;
    let y0 = pv.floor() as i32;
    let dx = pu - x0 as f32;
    let dy = pv - y0 as f32;
    let tag = (per_u as u32) ^ (per_v as u32).rotate_left(16) ^ 0x6AAD_1E47;

    let (per, key) = ([per_u, per_v], [tag, seed]);
    let c00 = corner2([x0, y0], per, key, [dx, dy]);
    let c10 = corner2([x0 + 1, y0], per, key, [dx - 1.0, dy]);
    let c01 = corner2([x0, y0 + 1], per, key, [dx, dy - 1.0]);
    let c11 = corner2([x0 + 1, y0 + 1], per, key, [dx - 1.0, dy - 1.0]);

    let fx = fade(dx);
    let fy = fade(dy);
    SCALE2 * lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy)
}

#[inline]
fn corner3(ci: [i32; 3], o: [i32; 3], d: [f32; 3], seed: u32) -> f32 {
    let x = ci[0].wrapping_add(o[0]) as u32;
    let y = ci[1].wrapping_add(o[1]) as u32;
    let z = ci[2].wrapping_add(o[2]) as u32;
    let h = hash2(hash3(x, y, z), seed ^ 0x6AAD_1E47);
    // Top 16 bits scaled to 0..12 without a modulo bias worth caring about.
    let g = GRAD3[(((h >> 16) * 12) >> 16) as usize];
    g[0] * (d[0] - o[0] as f32) + g[1] * (d[1] - o[1] as f32) + g[2] * (d[2] - o[2] as f32)
}

/// 3-D gradient noise on the unit lattice (not periodic), in `-1..=1` and exactly `0` on every
/// lattice point. Sample it at `position * frequency` for mesh-space bakes. A non-finite
/// coordinate samples as `0.0`.
pub fn gradient_noise3(p: [f32; 3], seed: u32) -> f32 {
    let p = p.map(finite_or_zero);
    let c = [p[0].floor(), p[1].floor(), p[2].floor()];
    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let ci = [c[0] as i32, c[1] as i32, c[2] as i32];
    let (fx, fy, fz) = (fade(d[0]), fade(d[1]), fade(d[2]));

    let x00 = lerp(corner3(ci, [0, 0, 0], d, seed), corner3(ci, [1, 0, 0], d, seed), fx);
    let x10 = lerp(corner3(ci, [0, 1, 0], d, seed), corner3(ci, [1, 1, 0], d, seed), fx);
    let x01 = lerp(corner3(ci, [0, 0, 1], d, seed), corner3(ci, [1, 0, 1], d, seed), fx);
    let x11 = lerp(corner3(ci, [0, 1, 1], d, seed), corner3(ci, [1, 1, 1], d, seed), fx);
    SCALE3 * lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz)
}

#[inline]
fn octave_period(period0: u32, scale: u32) -> u32 {
    period0.clamp(1, MAX_PERIOD).saturating_mul(scale).min(MAX_PERIOD)
}

fn fbm_xy(
    octaves: u32,
    lacunarity: u32,
    gain: f32,
    seed: u32,
    period_u: u32,
    period_v: u32,
    mut octave: impl FnMut(u32, u32, u32) -> f32,
) -> f32 {
    let lacunarity = lacunarity.max(1);
    let mut sum = 0.0f32;
    let mut amp = 1.0f32;
    let mut scale = 1u32;
    for k in 0..octaves {
        sum += amp * octave(octave_period(period_u, scale), octave_period(period_v, scale), seed.wrapping_add(k));
        amp *= gain;
        scale = scale.saturating_mul(lacunarity);
    }
    sum
}

/// Tileable signed 2-D fractal Brownian motion over value noise with separate periods along `u`
/// and `v` (for grain, strata and anything else that is stretched one way) and a chosen
/// `lacunarity`.
///
/// Octave `k` has periods `period_u * lacunarity^k` and `period_v * lacunarity^k` and amplitude
/// `gain^k`; `lacunarity` is a whole number (at least 1) so every octave still tiles. The sum is
/// not normalised: it lies within `+/- (1 + gain + gain^2 + ...)`, like
/// [`fbm2_periodic`](super::fbm2_periodic). Its values differ from `fbm2_periodic` for equal
/// periods because the two lattices are hashed differently.
#[allow(clippy::too_many_arguments)]
pub fn fbm2_periodic_xy(
    u: f32,
    v: f32,
    period_u: u32,
    period_v: u32,
    octaves: u32,
    lacunarity: u32,
    gain: f32,
    seed: u32,
) -> f32 {
    fbm_xy(octaves, lacunarity, gain, seed, period_u, period_v, |pu, pv, s| {
        2.0 * value_noise2_periodic_xy(u, v, pu, pv, s) - 1.0
    })
}

/// [`fbm2_periodic_xy`] over [`gradient_noise2_periodic_xy`] instead of value noise.
#[allow(clippy::too_many_arguments)]
pub fn fbm2_gradient_periodic_xy(
    u: f32,
    v: f32,
    period_u: u32,
    period_v: u32,
    octaves: u32,
    lacunarity: u32,
    gain: f32,
    seed: u32,
) -> f32 {
    fbm_xy(octaves, lacunarity, gain, seed, period_u, period_v, |pu, pv, s| {
        gradient_noise2_periodic_xy(u, v, pu, pv, s)
    })
}
