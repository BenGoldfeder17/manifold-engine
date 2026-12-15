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
