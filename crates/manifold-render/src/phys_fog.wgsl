// Physical fog: sky-tinted in-scattering, closed-form exponential height profile, open-sky
// openness, and optional Henyey-Greenstein sun glow.
// Included by physical light, resolve, and probe modules; references only `env`, `cells`,
// `sky_radiance`, `sky_irradiance_sh`, and prelude symbols (`Cell`, `cell_ceil_mat`, `MAT_SKY`, `PI`).

// Trilinear blend between mip 0 and mip 1 (~0.4 deg blur): softens high-frequency HDRI noise
// without pulling dark below-horizon ground into the horizon cusp.
const FOG_SKY_LEVEL: f32 = 0.5;
const FOG_MAX_T: f32 = 1.0e4;
const FOG_EXP_LIMIT: f32 = 80.0;
const FOG_EXP_SAFE_HIGH: f32 = 40.0;

// 1 when `cell` is under open sky (its ceiling is `MAT_SKY`), else 0; 0 for an invalid index.
fn fog_cell_open(cell: u32) -> f32 {
  if (cell >= arrayLength(&cells)) {
    return 0.0;
  }
  return select(0.0, 1.0, (cell_ceil_mat(cells[cell]) == MAT_SKY));
}

// Openness of a ray between two cells: sky light reaches the fog if either end is under open sky.
fn fog_openness(from_cell: u32, to_cell: u32) -> f32 {
  return max(fog_cell_open(from_cell), fog_cell_open(to_cell));
}

// Optical depth of the fog along a straight ray from height `z0` with unit-direction z component
// `dz` over `t` cells: closed form of the exponential height profile.
fn fog_optical_depth(z0: f32, dz: f32, t: f32) -> f32 {
  let density = max(env.fog.w, 0.0);
  if (!(density > 0.0) || !(t > 0.0)) {
    return 0.0;
  }
  let tc = min(t, FOG_MAX_T);
  let falloff = max(env.fog_height.x, 0.0);
  if (falloff <= 0.0) {
    return min(density * tc, FOG_EXP_LIMIT);
  }
  let z_rel = z0 - env.fog_height.y;
  let a_unclamped = -falloff * z_rel;
  let k_unclamped = falloff * dz * tc;
  let a_bad = (bitcast<u32>(a_unclamped) & 0x7F800000u) == 0x7F800000u;
  let k_bad = (bitcast<u32>(k_unclamped) & 0x7F800000u) == 0x7F800000u;
  if (a_bad || k_bad) {
    let z1_rel = z_rel + dz * tc;
    return select(0.0, FOG_EXP_LIMIT, z_rel < 0.0 || z1_rel < 0.0);
  }
  let a_raw = clamp(a_unclamped, -1.0e4, 1.0e4);
  let k = clamp(k_unclamped, -1.0e4, 1.0e4);
  if (abs(k) <= 1.0e-3) {
    let e0 = exp(clamp(a_raw, -FOG_EXP_LIMIT, FOG_EXP_SAFE_HIGH));
    let g = 1.0 - 0.5 * k + k * k / 6.0;
    return min(density * e0 * tc * g, FOG_EXP_LIMIT);
  }
  let b_raw = a_raw - k;
  if (min(a_raw, b_raw) > FOG_EXP_SAFE_HIGH) {
    return min(density * tc * exp(FOG_EXP_SAFE_HIGH), FOG_EXP_LIMIT);
  }
  let ea = exp(clamp(a_raw, -FOG_EXP_LIMIT, FOG_EXP_SAFE_HIGH));
  let eb = exp(clamp(b_raw, -FOG_EXP_LIMIT, FOG_EXP_SAFE_HIGH));
  return min(density * max((ea - eb) / (falloff * dz), 0.0), FOG_EXP_LIMIT);
}

// Sun illuminance per channel at normal incidence (lux): the disc radiance's colour scaled to
// `sun_radiance.w`.
fn fog_sun_lux_rgb() -> vec3<f32> {
  let c = max(env.sun_radiance.rgb, vec3<f32>(0.0));
  let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  return c * (max(env.sun_radiance.w, 0.0) / max(y, 1.0e-6));
}

// In-scattered radiance (cd/m2) of fully opaque fog under open sky along unit direction `d`:
// the sky at or above the horizon in that azimuth, optional sun glow, tinted by fog albedo.
fn fog_inscatter(d: vec3<f32>) -> vec3<f32> {
  var ins = vec3<f32>(0.0);
  let hz = max(d.z, 0.0);
  if (dot(d.xy, d.xy) < 1.0e-8 && hz <= 0.0) {
    ins = sky_irradiance_sh(vec3<f32>(0.0, 0.0, 1.0)) / PI;
  } else {
    ins = sky_radiance(vec3<f32>(d.xy, hz), FOG_SKY_LEVEL);
  }
  let gg = env.fog_height.z;
  if (gg != 0.0 && env.sun_radiance.w > 0.0) {
    let e_sun = fog_sun_lux_rgb();
    let s_len2 = dot(env.sun_dir_radius.xyz, env.sun_dir_radius.xyz);
    if (s_len2 > 1.0e-12) {
      let s_dir = env.sun_dir_radius.xyz * inverseSqrt(s_len2);
      let den = max(1.0 + gg * gg - 2.0 * gg * dot(d, s_dir), 1.0e-4);
      ins = ins + e_sun * ((1.0 - gg * gg) / (4.0 * PI * den * sqrt(den)));
    }
  }
  return ins * max(env.fog.rgb, vec3<f32>(0.0));
}

// The sun-glow part of `fog_inscatter` alone (zero without a glow), tinted by fog albedo.
fn fog_inscatter_sun(d: vec3<f32>) -> vec3<f32> {
  let gg = env.fog_height.z;
  if (gg == 0.0 || !(env.sun_radiance.w > 0.0)) {
    return vec3<f32>(0.0);
  }
  let s_len2 = dot(env.sun_dir_radius.xyz, env.sun_dir_radius.xyz);
  if (!(s_len2 > 1.0e-12)) {
    return vec3<f32>(0.0);
  }
  let s_dir = env.sun_dir_radius.xyz * inverseSqrt(s_len2);
  let den = max(1.0 + gg * gg - 2.0 * gg * dot(d, s_dir), 1.0e-4);
  let glow = fog_sun_lux_rgb() * ((1.0 - gg * gg) / (4.0 * PI * den * sqrt(den)));
  return glow * max(env.fog.rgb, vec3<f32>(0.0));
}

// The colour of a ray fully lost in fog under open sky (used by primary and secondary misses).
fn fog_colour(dir_root: vec3<f32>) -> vec3<f32> {
  let len2 = dot(dir_root, dir_root);
  if (!(len2 > 1.0e-12)) {
    return vec3<f32>(0.0);
  }
  return fog_inscatter(dir_root * inverseSqrt(len2));
}

// Apply physical height fog to absolute `lit` (cd/m2) along `dir_root` over `t` cells starting
// at root height `cam_z` with sky openness in [0, 1]. Returns `lit` unchanged when density == 0.
fn fog_apply(lit: vec3<f32>, dir_root: vec3<f32>, t: f32, cam_z: f32, openness: f32) -> vec3<f32> {
  if (!(t > 0.0)) {
    return lit;
  }
  let len2 = dot(dir_root, dir_root);
  if (!(len2 > 1.0e-12)) {
    return lit;
  }
  let d = dir_root * inverseSqrt(len2);
  let z0 = select(0.0, cam_z, (cam_z == cam_z));
  let tau = fog_optical_depth(z0, d.z, t);
  let max_op = select(1.0, clamp(env.fog_height.w, 0.0, 1.0), (env.fog_height.w > 0.0));
  let opacity = min(1.0 - exp(-min(tau, FOG_EXP_LIMIT)), max_op);
  if (!(opacity > 0.0)) {
    return lit;
  }
  let open = clamp(select(0.0, openness, (openness == openness)), 0.0, 1.0);
  var ins = vec3<f32>(0.0);
  if (open > 0.0) {
    ins = fog_inscatter(d) * open;
  }
  return lit * (1.0 - opacity) + ins * opacity;
}

// `fog_apply` with the sun glow of the in-scatter scaled by `sun_vis` in [0, 1], the fraction of
// the fog along the ray that the sun reaches (the fog-shafts pass). `sun_vis = 1` is `fog_apply`
// up to rounding; the sky part of the in-scatter is not shadowed.
fn fog_apply_vis(
  lit: vec3<f32>,
  dir_root: vec3<f32>,
  t: f32,
  cam_z: f32,
  openness: f32,
  sun_vis: f32,
) -> vec3<f32> {
  if (!(t > 0.0)) {
    return lit;
  }
  let len2 = dot(dir_root, dir_root);
  if (!(len2 > 1.0e-12)) {
    return lit;
  }
  let d = dir_root * inverseSqrt(len2);
  let z0 = select(0.0, cam_z, (cam_z == cam_z));
  let tau = fog_optical_depth(z0, d.z, t);
  let max_op = select(1.0, clamp(env.fog_height.w, 0.0, 1.0), (env.fog_height.w > 0.0));
  let opacity = min(1.0 - exp(-min(tau, FOG_EXP_LIMIT)), max_op);
  if (!(opacity > 0.0)) {
    return lit;
  }
  let open = clamp(select(0.0, openness, (openness == openness)), 0.0, 1.0);
  var ins = vec3<f32>(0.0);
  if (open > 0.0) {
    let shadowed = fog_inscatter_sun(d) * (1.0 - clamp(sun_vis, 0.0, 1.0));
    ins = max(fog_inscatter(d) - shadowed, vec3<f32>(0.0)) * open;
  }
  return lit * (1.0 - opacity) + ins * opacity;
}

// The sun-glow part of what `fog_apply(lit, dir_root, t, cam_z, 1.0)` adds (zero without a
// glow): the fog-shafts correction of pixels the light pass fogs itself (far misses and sky
// below the horizon).
fn fog_sun_glow_added(dir_root: vec3<f32>, t: f32, cam_z: f32) -> vec3<f32> {
  let len2 = dot(dir_root, dir_root);
  if (!(t > 0.0) || !(len2 > 1.0e-12)) {
    return vec3<f32>(0.0);
  }
  let d = dir_root * inverseSqrt(len2);
  let z0 = select(0.0, cam_z, (cam_z == cam_z));
  let tau = fog_optical_depth(z0, d.z, t);
  let max_op = select(1.0, clamp(env.fog_height.w, 0.0, 1.0), (env.fog_height.w > 0.0));
  let opacity = min(1.0 - exp(-min(tau, FOG_EXP_LIMIT)), max_op);
  if (!(opacity > 0.0)) {
    return vec3<f32>(0.0);
  }
  return fog_inscatter_sun(d) * opacity;
}

// Whether the light pass fogs a far-field miss (`SURF_MISS`) of a ray from `cam_cell` that ran
// out in `hit_cell`, and how far: the distance (`env.ranges.x`, else `hit_t`), or 0 when it is
// not fogged. Must match `phys_miss_pixel` (sun on, and either cell under open sky or flagged
// open boundary).
fn fog_far_miss_t(cam_cell: u32, hit_cell: u32, hit_t: f32) -> f32 {
  if ((env.flags.y & 4u) == 0u || !(env.fog.w > 0.0)) {
    return 0.0;
  }
  var open = fog_openness(cam_cell, hit_cell) > 0.0;
  let n = arrayLength(&cells);
  if (cam_cell < n) {
    open = open || (cell_flags(cells[cam_cell]) & FLAG_OPEN_BOUNDARY) != 0u;
  }
  if (hit_cell < n) {
    open = open || (cell_flags(cells[hit_cell]) & FLAG_OPEN_BOUNDARY) != 0u;
  }
  return select(0.0, select(hit_t, env.ranges.x, env.ranges.x > 0.0), open);
}

// How far the light pass fogs sky seen below the horizon (`phys_sky_pixel`), 0 when it does not.
fn fog_low_sky_t(dir_root: vec3<f32>) -> f32 {
  if (!(dir_root.z < 0.0) || !(env.fog.w > 0.0)) {
    return 0.0;
  }
  return select(160.0, env.ranges.x, env.ranges.x > 0.0);
}
