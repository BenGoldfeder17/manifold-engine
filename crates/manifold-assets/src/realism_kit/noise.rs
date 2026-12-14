//! Deterministic seeded value noise, fBm (3-D and periodic 2-D), and orthonormal tangent bases.

use crate::math::{cross3, normalize3};
use manifold_core::rng::{hash2, hash3};

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lattice3(xi: i32, yi: i32, zi: i32, seed: u32) -> f32 {
    let h = hash2(hash3(xi as u32, yi as u32, zi as u32), seed);
    (h >> 8) as f32 / 16_777_216.0
}

/// 3-D value noise in `[0, 1)` with quintic fade and trilinear interpolation.
pub fn value_noise3(p: [f32; 3], seed: u32) -> f32 {
    let x0 = p[0].floor() as i32;
    let y0 = p[1].floor() as i32;
    let z0 = p[2].floor() as i32;
    let fx = fade(p[0] - x0 as f32);
    let fy = fade(p[1] - y0 as f32);
    let fz = fade(p[2] - z0 as f32);

    let c000 = lattice3(x0, y0, z0, seed);
    let c100 = lattice3(x0 + 1, y0, z0, seed);
    let c010 = lattice3(x0, y0 + 1, z0, seed);
    let c110 = lattice3(x0 + 1, y0 + 1, z0, seed);
    let c001 = lattice3(x0, y0, z0 + 1, seed);
    let c101 = lattice3(x0 + 1, y0, z0 + 1, seed);
    let c011 = lattice3(x0, y0 + 1, z0 + 1, seed);
    let c111 = lattice3(x0 + 1, y0 + 1, z0 + 1, seed);

    let x00 = lerp(c000, c100, fx);
    let x10 = lerp(c010, c110, fx);
    let x01 = lerp(c001, c101, fx);
    let x11 = lerp(c011, c111, fx);
    let y0v = lerp(x00, x10, fy);
    let y1v = lerp(x01, x11, fy);
    lerp(y0v, y1v, fz)
}

/// Signed 3-D fractal Brownian motion over octaves `k0..k1`.
pub fn fbm3(p: [f32; 3], f0: f32, k0: u32, k1: u32, gain: f32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    for k in k0..k1 {
        let freq = f0 * (1u32 << k) as f32;
        let amp = gain.powi(k as i32);
        let n = 2.0 * value_noise3([p[0] * freq, p[1] * freq, p[2] * freq], seed.wrapping_add(k)) - 1.0;
        sum += amp * n;
    }
    sum
}

#[inline]
fn lattice2_periodic(xi: i32, yi: i32, period: i32, seed: u32) -> f32 {
    let x = xi.rem_euclid(period) as u32;
    let y = yi.rem_euclid(period) as u32;
    let h = hash2(hash3(x, y, period as u32), seed);
    (h >> 8) as f32 / 16_777_216.0
}

/// Tileable 2-D value noise on a `period x period` lattice over `u, v in [0, 1)`, in `[0, 1)`.
pub fn value_noise2_periodic(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let per = period.max(1) as i32;
    let pu = u.rem_euclid(1.0) * per as f32;
    let pv = v.rem_euclid(1.0) * per as f32;
    let x0 = pu.floor() as i32;
    let y0 = pv.floor() as i32;
    let fx = fade(pu - x0 as f32);
    let fy = fade(pv - y0 as f32);

    let c00 = lattice2_periodic(x0, y0, per, seed);
    let c10 = lattice2_periodic(x0 + 1, y0, per, seed);
    let c01 = lattice2_periodic(x0, y0 + 1, per, seed);
    let c11 = lattice2_periodic(x0 + 1, y0 + 1, per, seed);

    lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy)
}

/// Tileable 2-D fractal Brownian motion over `0..octaves`.
pub fn fbm2_periodic(u: f32, v: f32, period0: u32, octaves: u32, gain: f32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 1.0f32;
    for k in 0..octaves {
        let period = period0.max(1).saturating_mul(1u32.checked_shl(k).unwrap_or(1));
        let n = 2.0 * value_noise2_periodic(u, v, period, seed.wrapping_add(k)) - 1.0;
        sum += amp * n;
        amp *= gain;
    }
    sum
}

/// Deterministic orthonormal pair `(t1, t2)` perpendicular to unit direction `d`.
pub fn tangent_basis(d: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let d = normalize3(d);
    let ref_axis = if d[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let t1 = normalize3(cross3(d, ref_axis));
    let t2 = cross3(d, t1);
    (t1, t2)
}
