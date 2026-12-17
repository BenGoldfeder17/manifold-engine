// Physical energy-conserving GGX + Lambert BRDF in cd/m2 and lux (light and probe modules).
// Pure functions only: depends solely on `manifold_core::wgsl::prelude()`.

const METRES_PER_CELL: f32 = 2.0;
// Middle grey after pre-exposure: L_avg = 2^EV * 12.5 / 100 times P = 1 / (1.2 * 2^EV).
const PRE_EXPOSED_GREY: f32 = 0.10416667;
// Firefly clamp on one stochastic sample, in pre-exposed luminance.
const FIREFLY_GREYS: f32 = 64.0;
const ROUGH_MIN: f32 = 0.045;
const DIELECTRIC_F0: f32 = 0.04;
const MIRROR_GLOSS: f32 = 0.92;
// Denominator floor for GGX D (`PI * (ROUGH_MIN^4)^2 ~= 5.28e-11`), matching `reference/brdf.rs`.
const GGX_D_DENOM_MIN: f32 = 1.0e-12;
const SMITH_V_DENOM_MIN: f32 = 1.0e-7;

struct PhysMat {
  base: vec3<f32>,
  rough: f32,
  f0: vec3<f32>,
  metallic: f32,
  kd: vec3<f32>,
}

fn phys_luminance(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn fresnel_schlick(f0: vec3<f32>, vdh: f32) -> vec3<f32> {
  let om = 1.0 - clamp(vdh, 0.0, 1.0);
  let om2 = om * om;
  return f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);
}

fn fresnel_avg(f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * (1.0 / 21.0);
}

fn ggx_d(ndh: f32, a2: f32) -> f32 {
  let ndh2 = ndh * ndh;
  // Algebraically equal to `ndh2 * (a2 - 1) + 1`, avoiding cancellation near `ndh = 1`.
  let d = (1.0 - ndh2) + ndh2 * a2;
  return a2 / max(PI * d * d, GGX_D_DENOM_MIN);
}

// Height-correlated Smith visibility G2 / (4 * ndl * ndv).
fn smith_vis(ndv: f32, ndl: f32, a2: f32) -> f32 {
  let gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
  let gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
  return 0.5 / max(gv + gl, SMITH_V_DENOM_MIN);
}

// Height-correlated Smith G2(v, l) / G1(v) for VNDF importance sampling.
fn smith_g2_over_g1(ndv: f32, ndl: f32, a2: f32) -> f32 {
  let nv = max(ndv, 1.0e-5);
  let nl = max(ndl, 0.0);
  if (nl <= 0.0) {
    return 0.0;
  }
  let lv = sqrt(nv * nv * (1.0 - a2) + a2);
  let ll = sqrt(nl * nl * (1.0 - a2) + a2);
  return nl * (nv + lv) / max(nl * lv + nv * ll, SMITH_V_DENOM_MIN);
}

// Orthonormal tangent basis (t, b) around unit normal `n` (Duff et al. 2017).
struct BrdfOnb {
  t: vec3<f32>,
  b: vec3<f32>,
}

fn brdf_onb(n: vec3<f32>) -> BrdfOnb {
  let sign_z = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (sign_z + n.z);
  let b = n.x * n.y * a;
  let t = vec3<f32>(1.0 + sign_z * n.x * n.x * a, sign_z * b, -sign_z * n.x);
  let bt = vec3<f32>(b, sign_z + n.y * n.y * a, -n.y);
  return BrdfOnb(t, bt);
}

// Sample a GGX visible microfacet normal in local tangent space (+z = normal) via Heitz (2018).
fn sample_ggx_vndf(v_local: vec3<f32>, alpha: f32, xi: vec2<f32>) -> vec3<f32> {
  let a = max(alpha, ROUGH_MIN * ROUGH_MIN);
  let vh = normalize(vec3<f32>(a * v_local.x, a * v_local.y, max(v_local.z, 1.0e-5)));
  let lensq = vh.x * vh.x + vh.y * vh.y;
  let t1 = select(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(max(lensq, 1.0e-12)),
    lensq > 1.0e-10,
  );
  let t2 = cross(vh, t1);
  let r = sqrt(clamp(xi.x, 0.0, 0.999999));
  let phi = TAU * xi.y;
  let p1 = r * cos(phi);
  var p2 = r * sin(phi);
  let s = 0.5 * (1.0 + vh.z);
  p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
  let pz = sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
  let nh = p1 * t1 + p2 * t2 + pz * vh;
  return normalize(vec3<f32>(a * nh.x, a * nh.y, max(nh.z, 0.0)));
}

// Analytic split-sum DFG fit to height-correlated Smith GGX (`alpha = r^2`), matching
// `reference/brdf.rs::karis_ab` so single-scatter albedo and multiple-scattering compensation agree.
fn env_brdf_approx(f0: vec3<f32>, rough: f32, ndv: f32) -> vec3<f32> {
  let r = clamp(rough, ROUGH_MIN, 1.0);
  let nv = clamp(ndv, 0.0, 1.0);
  let a = r * r;
  let a2 = a * a;
  let u_s = a / (a + nv);
  let u2 = u_s * u_s;
  let inv_e_minus_1 =
    -2.334653 * a - 0.3816393 * a2 - 0.1084395 * a * a2
    + 0.1890383 * a * nv + 2.944453 * a2 * nv - 0.7309639 * a * nv * nv
    - 0.03729414 * u_s + 1.534879 * u2 - 1.882206 * u_s * u2
    + 1.311699 * u_s * a + 1.88881 * u2 * a + 2.643497 * u_s * nv;
  let e_ss = 1.0 / (1.0 + max(inv_e_minus_1, 0.0));

  let om = 1.0 - nv;
  let om2 = om * om;
  let f5 = om2 * om2 * om;
  let g_b =
    40.02304 * a + 4.245918 * a2 - 21.75172 * a * nv
    + 0.1417692 * u_s + 2.963738 * u2 - 11.48137 * u_s * a
    - 28.47789 * u_s * nv - 11.08563 * r * u_s;
  let b = clamp(f5 / (1.0 + max(g_b, 0.0)), 0.0, e_ss);
  let a_term = max(e_ss - b, 0.0);
  return f0 * a_term + vec3<f32>(b);
}

fn spec_energy_comp(f0: vec3<f32>, rough: f32, ndv: f32) -> vec3<f32> {
  let e_ss = max(env_brdf_approx(vec3<f32>(1.0), rough, ndv).x, 1.0e-3);
  return vec3<f32>(1.0) + f0 * (1.0 / e_ss - 1.0);
}

// Exact GGX VNDF importance weight: F(v.h) * comp * G2(v, l) / G1(v).
fn vndf_spec_weight(
  f0: vec3<f32>,
  rough: f32,
  ndv: f32,
  ndl: f32,
  vdh: f32,
) -> vec3<f32> {
  let r = clamp(rough, ROUGH_MIN, 1.0);
  let a = r * r;
  let a2 = a * a;
  let f = fresnel_schlick(f0, vdh);
  let comp = spec_energy_comp(f0, r, ndv);
  return f * comp * smith_g2_over_g1(ndv, ndl, a2);
}

// Lagarde & de Rousiers (2014) specular occlusion from ambient occlusion and roughness.
fn lagarde_spec_occlusion(ndv: f32, ao: f32, rough: f32) -> f32 {
  let r = clamp(rough, ROUGH_MIN, 1.0);
  let a = clamp(ao, 0.0, 1.0);
  let nv = clamp(ndv, 0.0, 1.0);
  return clamp(pow(max(nv + a, 1.0e-5), exp2(-16.0 * r - 1.0)) - 1.0 + a, 0.0, 1.0);
}

// Cosine-weighted GGX specular BRDF: D * Vis * F * comp * ndl.
fn brdf_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
  let ndl = dot(n, l);
  let ndv = dot(n, v);
  if (ndl <= 0.0 || ndv <= 0.0) {
    return vec3<f32>(0.0);
  }
  let h_raw = v + l;
  let h_len = length(h_raw);
  if (h_len <= 1.0e-8) {
    return vec3<f32>(0.0);
  }
  let h = h_raw / h_len;
  let ndh = clamp(dot(n, h), 0.0, 1.0);
  let vdh = clamp(dot(v, h), 0.0, 1.0);
  let r = clamp(rough, ROUGH_MIN, 1.0);
  let a = r * r;
  let a2 = a * a;
  let d = ggx_d(ndh, a2);
  let vis = smith_vis(ndv, ndl, a2);
  let f = fresnel_schlick(f0, vdh);
  let comp = spec_energy_comp(f0, r, ndv);
  return f * comp * (d * vis * ndl);
}

fn diffuse_factor(f0: vec3<f32>, metallic: f32) -> vec3<f32> {
  return (vec3<f32>(1.0) - fresnel_avg(f0)) * (1.0 - clamp(metallic, 0.0, 1.0));
}

// Subsurface classes (`manifold_assets::SubsurfaceClass`, `GpuMeshMaterial.flags.x` bits 8-10:
// 1 skin, 2 wax, 3 marble) and their per-channel wraps (`manifold_assets::SUBSURFACE_WRAP_*`).
const SUBSURFACE_WRAP_SKIN: vec3<f32> = vec3<f32>(0.35, 1.0, 1.6);
const SUBSURFACE_WRAP_WAX: vec3<f32> = vec3<f32>(0.2, 0.3, 0.45);
const SUBSURFACE_WRAP_MARBLE: vec3<f32> = vec3<f32>(0.5, 0.55, 0.6);

fn subsurface_wrap(sss: u32) -> vec3<f32> {
  if (sss == 1u) { return SUBSURFACE_WRAP_SKIN; }
  if (sss == 2u) { return SUBSURFACE_WRAP_WAX; }
  return SUBSURFACE_WRAP_MARBLE;
}

// `N(w) = 2 (1 + w) (1 - w ln((1 + w) / w))`, the energy of `x (1 + w) / (x + w)` over Lambert's.
fn subsurface_norm(w: vec3<f32>) -> vec3<f32> {
  return 2.0 * (vec3<f32>(1.0) + w) * (vec3<f32>(1.0) - w * log((vec3<f32>(1.0) + w) / w));
}

// Diffuse response to light at cosine `ndl`: what replaces Lambert's `ndl` (per channel). Class 0
// (none) is the cosine itself. CPU twin: `SubsurfaceClass::diffuse_response`.
fn subsurface_response(ndl: f32, sss: u32) -> vec3<f32> {
  let x = clamp(ndl, 0.0, 1.0);
  if (sss == 0u || sss > 3u) {
    return vec3<f32>(x);
  }
  let w = subsurface_wrap(sss);
  return x * (vec3<f32>(1.0) + w) / ((vec3<f32>(x) + w) * subsurface_norm(w));
}

// `subsurface_response / ndl` (finite at 0): the weight of a cosine-distributed diffuse sample.
// CPU twin: `SubsurfaceClass::diffuse_ratio`.
fn subsurface_ratio(ndl: f32, sss: u32) -> vec3<f32> {
  if (sss == 0u || sss > 3u) {
    return vec3<f32>(1.0);
  }
  let x = clamp(ndl, 0.0, 1.0);
  let w = subsurface_wrap(sss);
  return (vec3<f32>(1.0) + w) / ((vec3<f32>(x) + w) * subsurface_norm(w));
}

// Irradiance of an L1 field softened by the class: `e_n` = E(n), `e_back` = E(-n); the directional
// half is scaled by the response's band-1 factor (`SubsurfaceClass::irradiance_band1`).
fn subsurface_irradiance(e_n: vec3<f32>, e_back: vec3<f32>, sss: u32) -> vec3<f32> {
  if (sss == 0u || sss > 3u) {
    return e_n;
  }
  let w = subsurface_wrap(sss);
  let lg = log((vec3<f32>(1.0) + w) / w);
  let band1 = 3.0 * (vec3<f32>(1.0) + w) * (vec3<f32>(0.5) - w + w * w * lg) / subsurface_norm(w);
  let avg = 0.5 * (e_n + e_back);
  return max(avg + band1 * (e_n - avg), vec3<f32>(0.0));
}

fn phys_mat_from(albedo_srgb: vec3<f32>, rough: f32, metallic: f32, gloss: f32) -> PhysMat {
  // Exact sRGB EOTF inline so `light_phys_brdf.wgsl` stays standalone with `prelude()` alone.
  let x = max(albedo_srgb, vec3<f32>(0.0));
  let base = select(
    pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)),
    x / 12.92,
    x <= vec3<f32>(0.04045),
  );
  let m = select(clamp(metallic, 0.0, 1.0), 1.0, gloss > MIRROR_GLOSS);
  let r = clamp(rough, ROUGH_MIN, 1.0);
  let f0 = mix(vec3<f32>(DIELECTRIC_F0), base, m);
  let kd = diffuse_factor(f0, m);
  return PhysMat(base, r, f0, m, kd);
}

fn firefly_clamp(c: vec3<f32>, pre_exposure: f32) -> vec3<f32> {
  let bad_x = (bitcast<u32>(c.x) & 0x7F800000u) == 0x7F800000u;
  let bad_y = (bitcast<u32>(c.y) & 0x7F800000u) == 0x7F800000u;
  let bad_z = (bitcast<u32>(c.z) & 0x7F800000u) == 0x7F800000u;
  if (bad_x || bad_y || bad_z) {
    return vec3<f32>(0.0);
  }
  let pos = max(c, vec3<f32>(0.0));
  let limit = FIREFLY_GREYS * PRE_EXPOSED_GREY;
  let pre_lum = phys_luminance(pos) * max(pre_exposure, 0.0);
  if (pre_lum > limit) {
    return pos * (limit / pre_lum);
  }
  return pos;
}

fn point_window(d: f32, radius: f32) -> f32 {
  if (radius <= 0.0) {
    return 1.0;
  }
  let r = d / radius;
  let r2 = r * r;
  let w = clamp(1.0 - r2 * r2, 0.0, 1.0);
  return w * w;
}

// Coloured sun irradiance (lux at normal incidence) from `EnvUniforms.sun_radiance`.
fn sun_irradiance_rgb(sun_radiance: vec4<f32>) -> vec3<f32> {
  let lum = max(phys_luminance(sun_radiance.rgb), 1.0e-6);
  return (sun_radiance.rgb / lum) * sun_radiance.w;
}

// Normal-incidence dielectric reflectance `((ior - 1) / (ior + 1))^2`.
fn ior_to_f0(ior: f32) -> f32 {
  let k = (ior - 1.0) / (ior + 1.0);
  return k * k;
}

// Exact unpolarized dielectric Fresnel reflectance for incident cosine `cos_i >= 0` and
// relative index of refraction `eta = n_incident / n_transmitted`. Returns `1.0` on TIR.
fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
  let ci = clamp(cos_i, 0.0, 1.0);
  let sin2_t = eta * eta * max(1.0 - ci * ci, 0.0);
  if (sin2_t >= 1.0) {
    return 1.0;
  }
  let ct = sqrt(1.0 - sin2_t);
  let r_perp = (eta * ci - ct) / max(eta * ci + ct, 1.0e-7);
  let r_par = (ci - eta * ct) / max(ci + eta * ct, 1.0e-7);
  return 0.5 * (r_perp * r_perp + r_par * r_par);
}

// Snell refraction of outgoing view vector `v` (on the incident side of facing normal `n`,
// `dot(v, n) >= 0`) for `eta = n_incident / n_transmitted`. `.w > 0.5` on refraction, `0` on TIR.
fn refract_dir(v: vec3<f32>, n: vec3<f32>, eta: f32) -> vec4<f32> {
  let ci = clamp(dot(v, n), 0.0, 1.0);
  let sin2_t = eta * eta * max(1.0 - ci * ci, 0.0);
  if (sin2_t >= 1.0) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  let ct = sqrt(1.0 - sin2_t);
  let k = eta * ci - ct;
  return vec4<f32>(normalize(-eta * v + k * n), 1.0);
}

// Beer-Lambert volume transmittance `exp(-sigma * dist_cells * METRES_PER_CELL)`.
fn beer_lambert(sigma: vec3<f32>, dist_cells: f32) -> vec3<f32> {
  let d_m = max(dist_cells, 0.0) * METRES_PER_CELL;
  return exp(-sigma * d_m);
}
