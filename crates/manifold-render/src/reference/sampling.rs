//! Deterministic Monte Carlo sampling primitives: orthonormal frames, cosine hemisphere,
//! GGX visible-normal sampling (Heitz 2018), uniform cone sampling, and MIS power heuristic.

use std::f32::consts::TAU;

/// Dot product of two 3-vectors.
#[inline]
pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product of two 3-vectors.
#[inline]
pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Normalise a 3-vector, falling back to `+z` when degenerate.
#[inline]
pub(crate) fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1.0e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
}

/// Reflect outgoing view vector `v` across half-vector `h`: `l = 2 * (v . h) * h - v`.
#[inline]
pub(crate) fn reflect_about(v: [f32; 3], h: [f32; 3]) -> [f32; 3] {
    let k = 2.0 * dot3(v, h);
    [k * h[0] - v[0], k * h[1] - v[1], k * h[2] - v[2]]
}

/// Branchless orthonormal basis `(t, b)` around unit normal `n` (Duff et al. 2017).
#[inline]
pub(crate) fn onb(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let sign = if n[2] >= 0.0 { 1.0f32 } else { -1.0f32 };
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let t = [1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]];
    let bt = [b, sign + n[1] * n[1] * a, -n[1]];
    (t, bt)
}

/// Transform a local-frame vector `(x, y, z)` into world coordinates given `(t, b, n)`.
#[inline]
pub(crate) fn local_to_world(v: [f32; 3], t: [f32; 3], b: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    [
        v[0] * t[0] + v[1] * b[0] + v[2] * n[0],
        v[0] * t[1] + v[1] * b[1] + v[2] * n[1],
        v[0] * t[2] + v[1] * b[2] + v[2] * n[2],
    ]
}

/// Transform a world vector into local coordinates `(dot(w, t), dot(w, b), dot(w, n))`.
#[inline]
pub(crate) fn world_to_local(w: [f32; 3], t: [f32; 3], b: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    [dot3(w, t), dot3(w, b), dot3(w, n)]
}

/// Cosine-weighted hemisphere direction in local tangent space (`+z` = normal) from uniforms `u1, u2`.
#[inline]
pub(crate) fn cosine_hemisphere(u1: f32, u2: f32) -> [f32; 3] {
    let u1 = u1.clamp(0.0, 1.0);
    let r = u1.sqrt();
    let phi = TAU * u2;
    let (s, c) = phi.sin_cos();
    let z = (1.0 - u1).max(0.0).sqrt();
    [r * c, r * s, z]
}

/// Sample a GGX visible microfacet normal in local tangent space (`+z` = normal) using Heitz (2018)
/// for isotropic roughness `alpha` and local view direction `ve` (`ve[2] > 0`).
pub(crate) fn sample_ggx_vndf(ve: [f32; 3], alpha: f32, u1: f32, u2: f32) -> [f32; 3] {
    // 1. Transform view direction to the hemisphere configuration.
    let vh = normalize3([alpha * ve[0], alpha * ve[1], ve[2]]);
    // 2. Orthonormal basis around vh.
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 0.0 {
        let inv = 1.0 / lensq.sqrt();
        [-vh[1] * inv, vh[0] * inv, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t2 = cross3(vh, t1);
    // 3. Parameterize projected area of the hemisphere.
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = TAU * u2;
    let (sin_p, cos_p) = phi.sin_cos();
    let p1 = r * cos_p;
    let mut p2 = r * sin_p;
    let s = 0.5 * (1.0 + vh[2]);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;
    // 4. Reproject onto hemisphere.
    let pz = (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let nh = [
        p1 * t1[0] + p2 * t2[0] + pz * vh[0],
        p1 * t1[1] + p2 * t2[1] + pz * vh[1],
        p1 * t1[2] + p2 * t2[2] + pz * vh[2],
    ];
    // 5. Transform normal back to ellipsoid configuration.
    normalize3([alpha * nh[0], alpha * nh[1], nh[2].max(0.0)])
}

/// Sample a unit direction uniformly inside the cone of half-angle `radius` around unit `axis`
/// using `f64` trigonometry to avoid cancellation at small solar angles. Returns `(dir, pdf)`.
pub(crate) fn sample_cone_f64(axis: [f32; 3], radius: f32, u1: f32, u2: f32) -> ([f32; 3], f32) {
    let sh = (0.5 * f64::from(radius)).sin();
    let h = 2.0 * sh * sh; // 1 - cos(radius)
    let u1h = f64::from(u1.clamp(0.0, 1.0)) * h;
    let cos_t = 1.0 - u1h;
    let sin_t = (u1h * (2.0 - u1h)).max(0.0).sqrt();
    let phi = std::f64::consts::TAU * f64::from(u2);
    let (sin_p, cos_p) = phi.sin_cos();

    let ax = [f64::from(axis[0]), f64::from(axis[1]), f64::from(axis[2])];
    let ax_len = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    let n = if ax_len > 1.0e-12 { [ax[0] / ax_len, ax[1] / ax_len, ax[2] / ax_len] } else { [0.0, 0.0, 1.0] };
    let sign = if n[2] >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n[2]);
    let b = n[0] * n[1] * a;
    let t = [1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]];
    let bt = [b, sign + n[1] * n[1] * a, -n[1]];

    let sx = sin_t * cos_p;
    let sy = sin_t * sin_p;
    let d = [
        sx * t[0] + sy * bt[0] + cos_t * n[0],
        sx * t[1] + sy * bt[1] + cos_t * n[1],
        sx * t[2] + sy * bt[2] + cos_t * n[2],
    ];
    let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let dir = if dl > 1.0e-12 { [(d[0] / dl) as f32, (d[1] / dl) as f32, (d[2] / dl) as f32] } else { axis };
    let pdf = (1.0 / (std::f64::consts::TAU * h)) as f32;
    (dir, pdf)
}

/// Two-strategy MIS power heuristic (beta = 2), computed in `f64` to avoid overflow on sharp lobes.
#[inline]
pub(crate) fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a = f64::from(pdf_a);
    let b = f64::from(pdf_b);
    let a2 = a * a;
    let b2 = b * b;
    let sum = a2 + b2;
    if sum > 0.0 { (a2 / sum) as f32 } else { 0.0 }
}
