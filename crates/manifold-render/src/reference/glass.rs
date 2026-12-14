//! Smooth thin and solid dielectric glass optics (exact dielectric Fresnel, Schlick Fresnel,
//! Snell refraction with total internal reflection, and Beer-Lambert volume absorption).

use super::sampling::{dot3, normalize3};
use manifold_core::consts::CELL_METERS;

/// Decoded glass parameters on a transmissive mesh material.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GlassParams {
    /// True for a single thin pane (`MESH_MAT_THIN`), false for a solid refractive volume.
    pub thin: bool,
    /// Transmission weight `T` in `(0, 1]`.
    pub transmission: f32,
    /// Index of refraction (`>= 1.0001`, default `1.5`).
    pub ior: f32,
    /// Volumetric absorption coefficient `sigma` in `1/m` (`None` when absorption is disabled).
    pub sigma: Option<[f32; 3]>,
}

/// Normal-incidence dielectric reflectance `((ior - 1) / (ior + 1))^2`.
#[inline]
pub(crate) fn ior_to_f0(ior: f32) -> f32 {
    let k = (ior - 1.0) / (ior + 1.0);
    k * k
}

/// Scalar Schlick Fresnel approximation for normal-incidence reflectance `f0`.
#[inline]
pub(crate) fn schlick_scalar(f0: f32, cos_i: f32) -> f32 {
    let t = (1.0 - cos_i.clamp(0.0, 1.0)).powi(5);
    f0 + (1.0 - f0) * t
}

/// Exact unpolarized dielectric Fresnel reflectance for incident cosine `cos_i >= 0` and relative
/// index of refraction `eta = n_incident / n_transmitted`. Returns `1.0` on total internal reflection.
pub(crate) fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let ci = cos_i.clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - ci * ci).max(0.0);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let ct = (1.0 - sin2_t).sqrt();
    let r_perp = (eta * ci - ct) / (eta * ci + ct);
    let r_par = (ci - eta * ct) / (ci + eta * ct);
    0.5 * (r_perp * r_perp + r_par * r_par)
}

/// Snell refraction of outgoing view vector `v` (pointing toward the incident side of facing normal
/// `n`, with `dot(v, n) >= 0`) for `eta = n_incident / n_transmitted`. Returns `None` on TIR.
pub(crate) fn refract(v: [f32; 3], n: [f32; 3], eta: f32) -> Option<[f32; 3]> {
    let ci = dot3(v, n).clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - ci * ci).max(0.0);
    if sin2_t >= 1.0 {
        return None;
    }
    let ct = (1.0 - sin2_t).sqrt();
    let k = eta * ci - ct;
    Some(normalize3([-eta * v[0] + k * n[0], -eta * v[1] + k * n[1], -eta * v[2] + k * n[2]]))
}

/// Beer-Lambert transmittance `exp(-sigma * dist_cells * CELL_METERS)` over a segment inside glass.
#[inline]
pub(crate) fn beer_lambert(sigma: [f32; 3], dist_cells: f32) -> [f32; 3] {
    let d_m = dist_cells.max(0.0) * CELL_METERS;
    [(-sigma[0] * d_m).exp(), (-sigma[1] * d_m).exp(), (-sigma[2] * d_m).exp()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refraction_and_tir() {
        let n = [0.0, 0.0, 1.0];

        // Normal incidence Fresnel for IOR 1.5 is exact 0.04; grazing is 1.0.
        assert!((fresnel_dielectric(1.0, 1.0 / 1.5) - 0.04).abs() < 1.0e-6);
        assert!((fresnel_dielectric(1.0, 1.5) - 0.04).abs() < 1.0e-6);
        assert!((fresnel_dielectric(0.0, 1.0 / 1.5) - 1.0).abs() < 1.0e-6);

        // Entering glass (eta = 1 / 1.5) at 30 deg: sin(theta_t) = sin(30 deg) / 1.5 = 1/3.
        let th_i = 30.0_f32.to_radians();
        let v = [th_i.sin(), 0.0, th_i.cos()];
        let t_in = refract(v, n, 1.0 / 1.5).expect("entering glass must refract");
        assert!(t_in[2] < 0.0);
        let sin_t_in = t_in[0].hypot(t_in[1]);
        assert!((sin_t_in - th_i.sin() / 1.5).abs() < 1.0e-6, "sin_t={sin_t_in}");

        // Leaving glass (eta = 1.5) at 30 deg (< critical angle 41.81 deg): sin(theta_t) = 0.75.
        let t_out = refract(v, n, 1.5).expect("below critical angle must refract");
        let sin_t_out = t_out[0].hypot(t_out[1]);
        assert!((sin_t_out - th_i.sin() * 1.5).abs() < 1.0e-6, "sin_t={sin_t_out}");

        // Leaving glass at 50 deg (> critical angle asin(1/1.5) = 41.81 deg): total internal reflection.
        let th_tir = 50.0_f32.to_radians();
        let v_tir = [th_tir.sin(), 0.0, th_tir.cos()];
        assert!(refract(v_tir, n, 1.5).is_none(), "expected TIR above critical angle");
        assert!((fresnel_dielectric(th_tir.cos(), 1.5) - 1.0).abs() < 1.0e-6);
    }
}
