//! Analytic area and directional lights (`Point`, `Spot`, `Rect`, `Disc`, `Sphere`): portal-image
//! bounds, ray intersection for visible shapes, NEE sampling, and solid-angle PDFs for MIS.

use super::sampling::{cross3, dot3, normalize3, onb};
use super::scene::RefLight;
use manifold_core::consts::CELL_METERS;
use manifold_core::topo::Xf;
use manifold_core::world::CellId;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Minimum ray distance for visible light intersection (matches mesh `RAY_T_MIN`).
const LIGHT_RAY_T_MIN: f32 = 1.0e-5;

/// One portal-unfolded image of a scene light in a cell's chart.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LightImage {
    /// Index into `RefScene::lights`.
    pub light: u32,
    /// Rigid transform mapping the light's source cell chart into this cell's chart.
    pub xf: Xf,
}

/// Result of sampling a single light image from a shading point.
pub(crate) enum SampledLight {
    /// Valid light sample with ray direction, distance, target in light chart, and `L / pdf`.
    Sample(LightSample),
    /// Zero contribution (back-facing one-sided light, outside spot cone, degenerate distance).
    Skip,
    /// Shading point lies inside a sphere light (counted in `RefStats::inside_light`).
    InsideLight,
}

/// One NEE light sample in the hit cell's chart.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LightSample {
    pub l: [f32; 3],
    pub dist: f32,
    /// Target point in the light's own source cell chart (for shadow-ray arrival verification).
    pub target_light_chart: [f32; 3],
    /// Radiance/irradiance divided by solid-angle PDF (`I / d_m^2` for delta lights, `L / pdf_omega` for area lights).
    pub li_over_pdf: [f32; 3],
    /// Solid-angle PDF for area lights (`0.0` for delta lights).
    pub pdf_omega: f32,
    /// True when the light can be intersected by BSDF rays (so MIS applies).
    pub is_visible_area: bool,
}

/// Return `(source_cell, centre_in_source_chart, reach)` for portal unfolding.
pub(crate) fn light_unfold_origin(light: &RefLight) -> (CellId, [f32; 3], f32) {
    match *light {
        RefLight::Point { cell, pos, reach, .. } | RefLight::Spot { cell, pos, reach, .. } => (cell, pos, reach),
        RefLight::Rect { cell, centre, reach, .. }
        | RefLight::Disc { cell, centre, reach, .. }
        | RefLight::Sphere { cell, centre, reach, .. } => (cell, centre, reach),
    }
}

/// Source cell of a light.
#[inline]
pub(crate) fn light_source_cell(light: &RefLight) -> CellId {
    light_unfold_origin(light).0
}

/// Centre point of a light in its own source chart.
#[inline]
pub(crate) fn light_centre_local(light: &RefLight) -> [f32; 3] {
    light_unfold_origin(light).1
}

/// Return `(radiance, two_sided)` if this light is a visible area shape.
pub(crate) fn visible_light_emission(light: &RefLight) -> Option<([f32; 3], bool)> {
    match *light {
        RefLight::Rect { radiance, two_sided, visible: true, .. }
        | RefLight::Disc { radiance, two_sided, visible: true, .. } => Some((radiance, two_sided)),
        RefLight::Sphere { radiance, visible: true, .. } => Some((radiance, true)),
        _ => None,
    }
}

/// True if this light is a visible area shape whose image XY bounds overlap `[0, 1]^2` (widened by `1e-4`).
pub(crate) fn image_overlaps_cell_column(light: &RefLight, xf: &Xf) -> bool {
    const PAD: f32 = 1.0e-4;
    let lo = -PAD;
    let hi = 1.0 + PAD;
    match *light {
        RefLight::Rect { centre, half_u, half_v, visible: true, .. } => {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for su in [-1.0f32, 1.0] {
                for sv in [-1.0f32, 1.0] {
                    let p = xf.point3([
                        centre[0] + su * half_u[0] + sv * half_v[0],
                        centre[1] + su * half_u[1] + sv * half_v[1],
                        centre[2] + su * half_u[2] + sv * half_v[2],
                    ]);
                    min_x = min_x.min(p[0]);
                    max_x = max_x.max(p[0]);
                    min_y = min_y.min(p[1]);
                    max_y = max_y.max(p[1]);
                }
            }
            max_x >= lo && min_x <= hi && max_y >= lo && min_y <= hi
        }
        RefLight::Disc { centre, radius, visible: true, .. }
        | RefLight::Sphere { centre, radius, visible: true, .. } => {
            let c = xf.point3(centre);
            c[0] + radius >= lo && c[0] - radius <= hi && c[1] + radius >= lo && c[1] - radius <= hi
        }
        _ => false,
    }
}

/// Intersect ray `(o, d)` in the image cell's chart with a visible area light up to `t_max`.
/// Returns `(t, front_hit, image_centre)` when hit.
pub(crate) fn intersect_visible_light(
    light: &RefLight,
    xf: &Xf,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
) -> Option<(f32, bool, [f32; 3])> {
    match *light {
        RefLight::Rect { centre, half_u, half_v, visible: true, .. } => {
            let c = xf.point3(centre);
            let hu = xf.dir3(half_u);
            let hv = xf.dir3(half_v);
            // Keep "front" as the side the untransformed front maps to (even under mirrored xf).
            let front_n = xf.dir3(normalize3(cross3(half_u, half_v)));
            let denom = dot3(d, front_n);
            if denom.abs() < 1.0e-9 {
                return None;
            }
            let t = dot3([c[0] - o[0], c[1] - o[1], c[2] - o[2]], front_n) / denom;
            if t < LIGHT_RAY_T_MIN || t >= t_max {
                return None;
            }
            let rel = [o[0] + d[0] * t - c[0], o[1] + d[1] * t - c[1], o[2] + d[2] * t - c[2]];
            let uu = dot3(hu, hu);
            let uv = dot3(hu, hv);
            let vv = dot3(hv, hv);
            let det = uu * vv - uv * uv;
            if det.abs() < 1.0e-12 {
                return None;
            }
            let ru = dot3(rel, hu);
            let rv = dot3(rel, hv);
            let s = (ru * vv - rv * uv) / det;
            let q = (uu * rv - uv * ru) / det;
            if s.abs() <= 1.0 && q.abs() <= 1.0 { Some((t, denom < 0.0, c)) } else { None }
        }
        RefLight::Disc { centre, normal, radius, visible: true, .. } => {
            let c = xf.point3(centre);
            let n = xf.dir3(normal);
            let denom = dot3(d, n);
            if denom.abs() < 1.0e-9 {
                return None;
            }
            let t = dot3([c[0] - o[0], c[1] - o[1], c[2] - o[2]], n) / denom;
            if t < LIGHT_RAY_T_MIN || t >= t_max {
                return None;
            }
            let rel = [o[0] + d[0] * t - c[0], o[1] + d[1] * t - c[1], o[2] + d[2] * t - c[2]];
            if dot3(rel, rel) <= radius * radius { Some((t, denom < 0.0, c)) } else { None }
        }
        RefLight::Sphere { centre, radius, visible: true, .. } => {
            let c = xf.point3(centre);
            let oc = [o[0] - c[0], o[1] - c[1], o[2] - c[2]];
            let b = dot3(oc, d);
            let c_val = dot3(oc, oc) - radius * radius;
            let disc = b * b - c_val;
            if disc < 0.0 {
                return None;
            }
            let sq = disc.sqrt();
            let t0 = -b - sq;
            if t0 >= LIGHT_RAY_T_MIN && t0 < t_max {
                return Some((t0, true, c));
            }
            let t1 = -b + sq;
            if t1 >= LIGHT_RAY_T_MIN && t1 < t_max {
                return Some((t1, true, c));
            }
            None
        }
        _ => None,
    }
}

/// Shirley-Chiu concentric mapping from `[0, 1]^2` to the unit disk.
fn concentric_disk(u1: f32, u2: f32) -> [f32; 2] {
    let sx = 2.0 * u1 - 1.0;
    let sy = 2.0 * u2 - 1.0;
    if sx == 0.0 && sy == 0.0 {
        return [0.0, 0.0];
    }
    let (r, theta) =
        if sx.abs() > sy.abs() { (sx, FRAC_PI_4 * (sy / sx)) } else { (sy, FRAC_PI_2 - FRAC_PI_4 * (sx / sy)) };
    let (s, c) = theta.sin_cos();
    [r * c, r * s]
}

/// Draw one NEE sample from light image `(light, xf)` as seen from `x_off` in the hit cell's chart.
pub(crate) fn sample_light_image(light: &RefLight, xf: &Xf, x_off: [f32; 3], u1: f32, u2: f32) -> SampledLight {
    match *light {
        RefLight::Point { pos, intensity, .. } => {
            let p_img = xf.point3(pos);
            let w = [p_img[0] - x_off[0], p_img[1] - x_off[1], p_img[2] - x_off[2]];
            let d2 = dot3(w, w);
            if d2 <= 1.0e-12 {
                return SampledLight::Skip;
            }
            let dist = d2.sqrt();
            let l = [w[0] / dist, w[1] / dist, w[2] / dist];
            let dist_m = dist * CELL_METERS;
            let inv = 1.0 / (dist_m * dist_m);
            SampledLight::Sample(LightSample {
                l,
                dist,
                target_light_chart: pos,
                li_over_pdf: [intensity[0] * inv, intensity[1] * inv, intensity[2] * inv],
                pdf_omega: 0.0,
                is_visible_area: false,
            })
        }
        RefLight::Spot { pos, dir, intensity, cos_inner, cos_outer, .. } => {
            let p_img = xf.point3(pos);
            let w = [p_img[0] - x_off[0], p_img[1] - x_off[1], p_img[2] - x_off[2]];
            let d2 = dot3(w, w);
            if d2 <= 1.0e-12 {
                return SampledLight::Skip;
            }
            let dist = d2.sqrt();
            let l = [w[0] / dist, w[1] / dist, w[2] / dist];
            let d_img = xf.dir3(dir);
            let cos_t = dot3([-l[0], -l[1], -l[2]], d_img);
            let t = ((cos_t - cos_outer) / (cos_inner - cos_outer)).clamp(0.0, 1.0);
            let cone = t * t * (3.0 - 2.0 * t);
            if cone <= 0.0 {
                return SampledLight::Skip;
            }
            let dist_m = dist * CELL_METERS;
            let inv = cone / (dist_m * dist_m);
            SampledLight::Sample(LightSample {
                l,
                dist,
                target_light_chart: pos,
                li_over_pdf: [intensity[0] * inv, intensity[1] * inv, intensity[2] * inv],
                pdf_omega: 0.0,
                is_visible_area: false,
            })
        }
        RefLight::Rect { centre, half_u, half_v, radiance, two_sided, visible, .. } => {
            let su = 2.0 * u1 - 1.0;
            let sv = 2.0 * u2 - 1.0;
            let p_light = [
                centre[0] + su * half_u[0] + sv * half_v[0],
                centre[1] + su * half_u[1] + sv * half_v[1],
                centre[2] + su * half_u[2] + sv * half_v[2],
            ];
            let p_img = xf.point3(p_light);
            let w = [p_img[0] - x_off[0], p_img[1] - x_off[1], p_img[2] - x_off[2]];
            let d2 = dot3(w, w);
            if d2 <= 1.0e-12 {
                return SampledLight::Skip;
            }
            let dist = d2.sqrt();
            let l = [w[0] / dist, w[1] / dist, w[2] / dist];
            let cross = cross3(half_u, half_v);
            let cross_len = dot3(cross, cross).sqrt();
            let area = 4.0 * cross_len;
            if area <= 1.0e-12 {
                return SampledLight::Skip;
            }
            let front_img = xf.dir3([cross[0] / cross_len, cross[1] / cross_len, cross[2] / cross_len]);
            let cos_l = dot3([-l[0], -l[1], -l[2]], front_img);
            let abs_cos = if two_sided { cos_l.abs() } else { cos_l };
            if abs_cos <= 1.0e-7 {
                return SampledLight::Skip;
            }
            let pdf_omega = d2 / (area * abs_cos);
            let inv_pdf = 1.0 / pdf_omega;
            SampledLight::Sample(LightSample {
                l,
                dist,
                target_light_chart: p_light,
                li_over_pdf: [radiance[0] * inv_pdf, radiance[1] * inv_pdf, radiance[2] * inv_pdf],
                pdf_omega,
                is_visible_area: visible,
            })
        }
        RefLight::Disc { centre, normal, radius, radiance, two_sided, visible, .. } => {
            let [du, dv] = concentric_disk(u1, u2);
            let (tu, tv) = onb(normal);
            let p_light = [
                centre[0] + radius * (du * tu[0] + dv * tv[0]),
                centre[1] + radius * (du * tu[1] + dv * tv[1]),
                centre[2] + radius * (du * tu[2] + dv * tv[2]),
            ];
            let p_img = xf.point3(p_light);
            let w = [p_img[0] - x_off[0], p_img[1] - x_off[1], p_img[2] - x_off[2]];
            let d2 = dot3(w, w);
            if d2 <= 1.0e-12 {
                return SampledLight::Skip;
            }
            let dist = d2.sqrt();
            let l = [w[0] / dist, w[1] / dist, w[2] / dist];
            let n_img = xf.dir3(normal);
            let cos_l = dot3([-l[0], -l[1], -l[2]], n_img);
            let abs_cos = if two_sided { cos_l.abs() } else { cos_l };
            if abs_cos <= 1.0e-7 {
                return SampledLight::Skip;
            }
            let area = PI * radius * radius;
            let pdf_omega = d2 / (area * abs_cos);
            let inv_pdf = 1.0 / pdf_omega;
            SampledLight::Sample(LightSample {
                l,
                dist,
                target_light_chart: p_light,
                li_over_pdf: [radiance[0] * inv_pdf, radiance[1] * inv_pdf, radiance[2] * inv_pdf],
                pdf_omega,
                is_visible_area: visible,
            })
        }
        RefLight::Sphere { centre, radius, radiance, visible, .. } => {
            let c_img = xf.point3(centre);
            let to_c = [
                f64::from(c_img[0]) - f64::from(x_off[0]),
                f64::from(c_img[1]) - f64::from(x_off[1]),
                f64::from(c_img[2]) - f64::from(x_off[2]),
            ];
            let d2 = to_c[0] * to_c[0] + to_c[1] * to_c[1] + to_c[2] * to_c[2];
            let r = f64::from(radius);
            let r2 = r * r;
            if d2 <= r2 * (1.0 + 1.0e-7) {
                return SampledLight::InsideLight;
            }
            let d_len = d2.sqrt();
            let sin2_max = r2 / d2;
            let cos_max = (1.0 - sin2_max).max(0.0).sqrt();
            let h = if sin2_max < 1.0e-4 { sin2_max / (1.0 + cos_max) } else { 1.0 - cos_max };
            if h <= 0.0 {
                return SampledLight::Skip;
            }
            let u1h = f64::from(u1.clamp(0.0, 1.0)) * h;
            let cos_t = 1.0 - u1h;
            let sin_t = (u1h * (2.0 - u1h)).max(0.0).sqrt();
            let phi = std::f64::consts::TAU * f64::from(u2);
            let (sin_p, cos_p) = phi.sin_cos();

            let ax = [to_c[0] / d_len, to_c[1] / d_len, to_c[2] / d_len];
            let sign = if ax[2] >= 0.0 { 1.0 } else { -1.0 };
            let a = -1.0 / (sign + ax[2]);
            let b = ax[0] * ax[1] * a;
            let t = [1.0 + sign * ax[0] * ax[0] * a, sign * b, -sign * ax[0]];
            let bt = [b, sign + ax[1] * ax[1] * a, -ax[1]];
            let sx = sin_t * cos_p;
            let sy = sin_t * sin_p;
            let dir = [
                sx * t[0] + sy * bt[0] + cos_t * ax[0],
                sx * t[1] + sy * bt[1] + cos_t * ax[1],
                sx * t[2] + sy * bt[2] + cos_t * ax[2],
            ];
            let dl = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            let l_f64 = [dir[0] / dl, dir[1] / dl, dir[2] / dl];

            // Distance to the sphere surface along `l_f64`.
            let ds = d_len * cos_t - (r2 - d2 * (sin_t * sin_t)).max(0.0).sqrt();
            let dist = (ds.max(1.0e-6)) as f32;
            let l = [l_f64[0] as f32, l_f64[1] as f32, l_f64[2] as f32];
            let p_img = [x_off[0] + l[0] * dist, x_off[1] + l[1] * dist, x_off[2] + l[2] * dist];
            let target_light_chart = xf.inverse().point3(p_img);
            let pdf_omega = (1.0 / (std::f64::consts::TAU * h)) as f32;
            let inv_pdf = 1.0 / pdf_omega;
            SampledLight::Sample(LightSample {
                l,
                dist,
                target_light_chart,
                li_over_pdf: [radiance[0] * inv_pdf, radiance[1] * inv_pdf, radiance[2] * inv_pdf],
                pdf_omega,
                is_visible_area: visible,
            })
        }
    }
}

/// Solid-angle NEE PDF of `light` image `(light, xf)` from `prev_x_off` along direction `l` at distance `dist`.
pub(crate) fn light_image_pdf_omega(light: &RefLight, xf: &Xf, prev_x_off: [f32; 3], l: [f32; 3], dist: f32) -> f32 {
    match *light {
        RefLight::Rect { half_u, half_v, two_sided, .. } => {
            let cross = cross3(half_u, half_v);
            let cross_len = dot3(cross, cross).sqrt();
            let area = 4.0 * cross_len;
            if area <= 1.0e-12 {
                return 0.0;
            }
            let front_img = xf.dir3([cross[0] / cross_len, cross[1] / cross_len, cross[2] / cross_len]);
            let cos_l = dot3([-l[0], -l[1], -l[2]], front_img);
            let abs_cos = if two_sided { cos_l.abs() } else { cos_l };
            if abs_cos <= 1.0e-7 { 0.0 } else { (dist * dist) / (area * abs_cos) }
        }
        RefLight::Disc { normal, radius, two_sided, .. } => {
            let n_img = xf.dir3(normal);
            let cos_l = dot3([-l[0], -l[1], -l[2]], n_img);
            let abs_cos = if two_sided { cos_l.abs() } else { cos_l };
            let area = PI * radius * radius;
            if abs_cos <= 1.0e-7 || area <= 1.0e-12 { 0.0 } else { (dist * dist) / (area * abs_cos) }
        }
        RefLight::Sphere { centre, radius, .. } => {
            let c_img = xf.point3(centre);
            let dx = f64::from(c_img[0]) - f64::from(prev_x_off[0]);
            let dy = f64::from(c_img[1]) - f64::from(prev_x_off[1]);
            let dz = f64::from(c_img[2]) - f64::from(prev_x_off[2]);
            let d2 = dx * dx + dy * dy + dz * dz;
            let r2 = f64::from(radius) * f64::from(radius);
            if d2 <= r2 {
                return 0.0;
            }
            let sin2_max = r2 / d2;
            let cos_max = (1.0 - sin2_max).max(0.0).sqrt();
            let h = if sin2_max < 1.0e-4 { sin2_max / (1.0 + cos_max) } else { 1.0 - cos_max };
            if h > 0.0 { (1.0 / (std::f64::consts::TAU * h)) as f32 } else { 0.0 }
        }
        RefLight::Point { .. } | RefLight::Spot { .. } => 0.0,
    }
}
