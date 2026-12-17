//! Physical surface BRDF (energy-conserving Lambert + GGX with height-correlated Smith visibility
//! and Karis multiple-scattering compensation) plus pure Lambert mode for analytic tests.

use super::sampling::{
    cosine_hemisphere, dot3, local_to_world, normalize3, onb, reflect_about, sample_ggx_vndf, world_to_local,
};
use super::scene::{BsdfModel, luminance};
use std::f32::consts::{FRAC_1_PI, PI};

/// Lower clamp on perceptual roughness so GGX remains finite and non-singular.
pub const ROUGHNESS_MIN: f32 = 0.045;

/// Default normal-incidence reflectance of dielectrics (`IOR ~= 1.5`).
pub const F0_DIELECTRIC: f32 = 0.04;

/// Denominator floor for GGX `D` (`PI * (ROUGHNESS_MIN^4)^2 ~= 5.28e-11`, so `1e-12` protects
/// against division by zero without clipping any valid roughness in `[ROUGHNESS_MIN, 1]`).
const GGX_D_DENOM_MIN: f32 = 1.0e-12;

/// Denominator floor for height-correlated Smith visibility `V`.
const SMITH_V_DENOM_MIN: f32 = 1.0e-7;

/// Surface parameters passed to [`eval`], [`pdf`], and [`sample`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrdfInput {
    /// Linear base colour (albedo for dielectrics, `F0` for metals), each channel in `0..=1`.
    pub base: [f32; 3],
    /// Perceptual roughness in `0..=1`.
    pub roughness: f32,
    /// Metallic factor in `0..=1`.
    pub metallic: f32,
    /// Physical GGX + Lambert or pure Lambert.
    pub model: BsdfModel,
}

/// One sampled outgoing direction from [`sample`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrdfSample {
    /// Sampled unit light/bounce direction in the same chart as `n` and `v`.
    pub l: [f32; 3],
    /// Throughput weight `f(v, l) * (n . l) / pdf(l)`.
    pub weight: [f32; 3],
    /// Mixture sampling probability density `pdf(l)` with respect to solid angle.
    pub pdf: f32,
}

/// Analytic split-sum DFG approximation `(A, B)` fitted to height-correlated Smith GGX
/// (`alpha = r^2`), so `F0 * A + B` approximates the single-scattering directional albedo for
/// Fresnel base reflectance `F0` and `A + B` gives `E_ss` (within ~1.5% across `r in [0.045, 1]`,
/// `n_dot_v in [0.05, 1]`).
pub fn karis_ab(roughness: f32, n_dot_v: f32) -> (f32, f32) {
    let r = roughness.clamp(ROUGHNESS_MIN, 1.0);
    let nv = n_dot_v.clamp(0.0, 1.0);
    let a = r * r;
    let a2 = a * a;
    let u = a / (a + nv);
    let u2 = u * u;
    let inv_e_minus_1 =
        -2.334_653 * a - 0.381_639_3 * a2 - 0.108_439_5 * a * a2 + 0.189_038_3 * a * nv + 2.944_453 * a2 * nv
            - 0.730_963_9 * a * nv * nv
            - 0.037_294_14 * u
            + 1.534_879 * u2
            - 1.882_206 * u * u2
            + 1.311_699 * u * a
            + 1.888_81 * u2 * a
            + 2.643_497 * u * nv;
    let e_ss = 1.0 / (1.0 + inv_e_minus_1.max(0.0));

    let om = 1.0 - nv;
    let f5 = om * om * om * om * om;
    let g_b = 40.023_04 * a + 4.245_918 * a2 - 21.751_72 * a * nv + 0.141_769_2 * u + 2.963_738 * u2
        - 11.481_37 * u * a
        - 28.477_89 * u * nv
        - 11.085_63 * r * u;
    let b = (f5 / (1.0 + g_b.max(0.0))).clamp(0.0, e_ss);
    ((e_ss - b).max(0.0), b)
}

#[inline]
fn f0_of(base: [f32; 3], metallic: f32) -> [f32; 3] {
    let m = metallic.clamp(0.0, 1.0);
    [
        F0_DIELECTRIC + (base[0] - F0_DIELECTRIC) * m,
        F0_DIELECTRIC + (base[1] - F0_DIELECTRIC) * m,
        F0_DIELECTRIC + (base[2] - F0_DIELECTRIC) * m,
    ]
}

#[inline]
fn fresnel_schlick(f0: [f32; 3], cos_theta: f32) -> [f32; 3] {
    let t = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    [f0[0] + (1.0 - f0[0]) * t, f0[1] + (1.0 - f0[1]) * t, f0[2] + (1.0 - f0[2]) * t]
}

#[inline]
fn fresnel_avg(f0: [f32; 3]) -> [f32; 3] {
    const INV_21: f32 = 1.0 / 21.0;
    [
        f0[0] + (1.0 - f0[0]) * INV_21,
        f0[1] + (1.0 - f0[1]) * INV_21,
        f0[2] + (1.0 - f0[2]) * INV_21,
    ]
}

#[inline]
fn ggx_d(ndh: f32, a2: f32) -> f32 {
    let ndh2 = ndh * ndh;
    // Algebraically equal to `ndh2 * (a2 - 1) + 1`, avoiding cancellation near `ndh = 1`.
    let d = (1.0 - ndh2) + ndh2 * a2;
    a2 / (PI * d * d).max(GGX_D_DENOM_MIN)
}

#[inline]
fn smith_vis(ndv: f32, ndl: f32, a2: f32) -> f32 {
    let gv = ndl * (ndv * ndv * (1.0 - a2) + a2).sqrt();
    let gl = ndv * (ndl * ndl * (1.0 - a2) + a2).sqrt();
    0.5 / (gv + gl).max(SMITH_V_DENOM_MIN)
}

#[inline]
fn smith_g1(ndv: f32, a2: f32) -> f32 {
    2.0 * ndv / (ndv + (a2 + (1.0 - a2) * ndv * ndv).sqrt())
}

#[inline]
fn specular_lobe_prob(m: &BrdfInput, f0: [f32; 3], f_avg: [f32; 3], ndv: f32) -> f32 {
    let w_s = luminance(fresnel_schlick(f0, ndv)).max(0.0);
    let w_d = (luminance(m.base) * (1.0 - m.metallic.clamp(0.0, 1.0)) * (1.0 - luminance(f_avg))).max(0.0);
    if w_d == 0.0 {
        1.0
    } else if w_s == 0.0 {
        0.0
    } else {
        (w_s / (w_s + w_d)).clamp(0.1, 0.9)
    }
}

/// Evaluate the BRDF `f(v, l)` (without the `n . l` cosine factor) for unit vectors in the same chart.
pub fn eval(m: &BrdfInput, n: [f32; 3], v: [f32; 3], l: [f32; 3]) -> [f32; 3] {
    let ndv = dot3(n, v);
    let ndl = dot3(n, l);
    if ndv <= 0.0 || ndl <= 0.0 {
        return [0.0; 3];
    }
    if m.model == BsdfModel::Lambert {
        return [m.base[0] * FRAC_1_PI, m.base[1] * FRAC_1_PI, m.base[2] * FRAC_1_PI];
    }
    let r = m.roughness.clamp(ROUGHNESS_MIN, 1.0);
    let alpha = r * r;
    let a2 = alpha * alpha;
    let metallic = m.metallic.clamp(0.0, 1.0);
    let f0 = f0_of(m.base, metallic);
    let f_avg = fresnel_avg(f0);

    let f_diff = [
        m.base[0] * (1.0 - metallic) * (1.0 - f_avg[0]) * FRAC_1_PI,
        m.base[1] * (1.0 - metallic) * (1.0 - f_avg[1]) * FRAC_1_PI,
        m.base[2] * (1.0 - metallic) * (1.0 - f_avg[2]) * FRAC_1_PI,
    ];

    let h_raw = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
    let h_len = dot3(h_raw, h_raw).sqrt();
    if h_len <= 1.0e-8 {
        return f_diff;
    }
    let h = [h_raw[0] / h_len, h_raw[1] / h_len, h_raw[2] / h_len];
    let ndh = dot3(n, h).clamp(0.0, 1.0);
    let vdh = dot3(v, h).clamp(0.0, 1.0);

    let d = ggx_d(ndh, a2);
    let vis = smith_vis(ndv, ndl, a2);
    let f = fresnel_schlick(f0, vdh);
    let (ka, kb) = karis_ab(r, ndv);
    let e_ss = (ka + kb).max(1.0e-3);
    let comp_scale = 1.0 / e_ss - 1.0;

    let dv = d * vis;
    [
        f_diff[0] + dv * f[0] * (1.0 + f0[0] * comp_scale),
        f_diff[1] + dv * f[1] * (1.0 + f0[1] * comp_scale),
        f_diff[2] + dv * f[2] * (1.0 + f0[2] * comp_scale),
    ]
}

/// The diffuse (Lambert) part of [`eval`], which does not depend on the directions: what a
/// subsurface class reweights by its response (`SubsurfaceClass::diffuse_ratio`).
pub fn diffuse(m: &BrdfInput) -> [f32; 3] {
    if m.model == BsdfModel::Lambert {
        return [m.base[0] * FRAC_1_PI, m.base[1] * FRAC_1_PI, m.base[2] * FRAC_1_PI];
    }
    let metallic = m.metallic.clamp(0.0, 1.0);
    let f_avg = fresnel_avg(f0_of(m.base, metallic));
    [
        m.base[0] * (1.0 - metallic) * (1.0 - f_avg[0]) * FRAC_1_PI,
        m.base[1] * (1.0 - metallic) * (1.0 - f_avg[1]) * FRAC_1_PI,
        m.base[2] * (1.0 - metallic) * (1.0 - f_avg[2]) * FRAC_1_PI,
    ]
}

/// Evaluate the sampling PDF `pdf(l)` (solid-angle measure) of [`sample`] for unit `n`, `v`, `l`.
pub fn pdf(m: &BrdfInput, n: [f32; 3], v: [f32; 3], l: [f32; 3]) -> f32 {
    let ndv = dot3(n, v);
    let ndl = dot3(n, l);
    if ndv <= 0.0 || ndl <= 0.0 {
        return 0.0;
    }
    if m.model == BsdfModel::Lambert {
        return ndl * FRAC_1_PI;
    }
    let r = m.roughness.clamp(ROUGHNESS_MIN, 1.0);
    let alpha = r * r;
    let a2 = alpha * alpha;
    let f0 = f0_of(m.base, m.metallic);
    let f_avg = fresnel_avg(f0);
    let p_spec = specular_lobe_prob(m, f0, f_avg, ndv);

    let h_raw = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
    let h_len = dot3(h_raw, h_raw).sqrt();
    let pdf_spec = if h_len > 1.0e-8 {
        let h = [h_raw[0] / h_len, h_raw[1] / h_len, h_raw[2] / h_len];
        let ndh = dot3(n, h).clamp(0.0, 1.0);
        let d = ggx_d(ndh, a2);
        let g1 = smith_g1(ndv, a2);
        g1 * d / (4.0 * ndv)
    } else {
        0.0
    };
    let pdf_diff = ndl * FRAC_1_PI;
    p_spec * pdf_spec + (1.0 - p_spec) * pdf_diff
}

/// Draw one importance-sampled direction from the BRDF using three uniforms `u` in `[0, 1)`.
///
/// `u[0]` selects the specular or diffuse lobe; `u[1]` and `u[2]` sample the chosen lobe.
/// Returns `None` when `n . v <= 0`, when the sampled direction falls below the hemisphere
/// (`n . l <= 0`), or when `pdf <= 0`.
pub fn sample(m: &BrdfInput, n: [f32; 3], v: [f32; 3], u: [f32; 3]) -> Option<BrdfSample> {
    let ndv = dot3(n, v);
    if ndv <= 0.0 {
        return None;
    }
    let (t, b) = onb(n);
    if m.model == BsdfModel::Lambert {
        let local_l = cosine_hemisphere(u[1], u[2]);
        let l = normalize3(local_to_world(local_l, t, b, n));
        let ndl = dot3(n, l);
        if ndl <= 0.0 {
            return None;
        }
        return Some(BrdfSample { l, weight: m.base, pdf: ndl * FRAC_1_PI });
    }

    let r = m.roughness.clamp(ROUGHNESS_MIN, 1.0);
    let alpha = r * r;
    let f0 = f0_of(m.base, m.metallic);
    let f_avg = fresnel_avg(f0);
    let p_spec = specular_lobe_prob(m, f0, f_avg, ndv);

    let l = if u[0] < p_spec {
        let ve = world_to_local(v, t, b, n);
        let h_local = sample_ggx_vndf(ve, alpha, u[1], u[2]);
        let l_local = reflect_about(ve, h_local);
        if l_local[2] <= 0.0 {
            return None;
        }
        normalize3(local_to_world(l_local, t, b, n))
    } else {
        let l_local = cosine_hemisphere(u[1], u[2]);
        normalize3(local_to_world(l_local, t, b, n))
    };

    let ndl = dot3(n, l);
    if ndl <= 0.0 {
        return None;
    }
    let p = pdf(m, n, v, l);
    if p <= 0.0 || !p.is_finite() {
        return None;
    }
    let f = eval(m, n, v, l);
    let scale = ndl / p;
    Some(BrdfSample { l, weight: [f[0] * scale, f[1] * scale, f[2] * scale], pdf: p })
}
