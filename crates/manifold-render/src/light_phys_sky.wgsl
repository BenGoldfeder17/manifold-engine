// Physical sky radiance, L2 SH irradiance, and prefilter mip-level selectors.
// Included by the physical light, resolve, and probe modules; references only `env`, `t_env_map`,
// `s_env`, and prelude constants (`PI`, `TAU`).

const ENV_ALPHA_PER_TEXEL: f32 = 0.006135923;
const SKY_LEVEL_GGX_MAX: f32 = 8.0;
const SKY_LEVEL_DIFFUSE: f32 = 9.0;
const SKY_LEVEL_MAX: f32 = 11.0;

// Root-frame direction to equirectangular UV (u = fract(0.5 - phi / TAU), v = theta / PI).
fn env_dir_to_uv(d: vec3<f32>) -> vec2<f32> {
  let phi = atan2(d.y, d.x);
  return vec2<f32>(fract(0.5 - phi / TAU), acos(clamp(d.z, -1.0, 1.0)) / PI);
}

// Mip level of the environment map whose GGX lobe matches perceptual roughness `rough`.
fn sky_level_for_roughness(rough: f32) -> f32 {
  return clamp(log2(max(rough * rough, 1.0e-6) / ENV_ALPHA_PER_TEXEL), 0.0, SKY_LEVEL_GGX_MAX);
}

// Mip level whose blur matches a cone of `angle` radians (full width); past level 8 the box levels.
fn sky_level_for_cone(angle: f32) -> f32 {
  let a = select(0.0, angle, (angle == angle));
  return clamp(log2(max(a, 1.0e-6) / ENV_ALPHA_PER_TEXEL), 0.0, SKY_LEVEL_MAX);
}

// Sky radiance (cd/m2, sun disc excluded) toward root-frame `dir_root`; `level` is a mip level
// (0 sharp, `sky_level_for_roughness(r)` for a GGX lobe, `SKY_LEVEL_DIFFUSE` for diffuse lookups).
fn sky_radiance(dir_root: vec3<f32>, level: f32) -> vec3<f32> {
  let len2 = dot(dir_root, dir_root);
  if (!(len2 > 1.0e-12)) {
    return vec3<f32>(0.0);
  }
  let d = dir_root * inverseSqrt(len2);
  let lvl = clamp(select(0.0, level, (level == level)), 0.0, SKY_LEVEL_MAX);
  return textureSampleLevel(t_env_map, s_env, env_dir_to_uv(d), lvl).rgb * env.ground.w;
}

// Sky irradiance (lux, sun disc excluded, unoccluded) on a surface facing root-frame `n_root`.
fn sky_irradiance_sh(n_root: vec3<f32>) -> vec3<f32> {
  let len2 = dot(n_root, n_root);
  if (!(len2 > 1.0e-12)) {
    return vec3<f32>(0.0);
  }
  let n = n_root * inverseSqrt(len2);
  let x = n.x;
  let y = n.y;
  let z = n.z;
  let a0 = PI;
  let a1 = 2.0 * PI / 3.0;
  let a2 = PI * 0.25;
  var irr = env.sky_sh[0].rgb * (a0 * 0.282095);
  irr = irr + env.sky_sh[1].rgb * (a1 * 0.488603 * y);
  irr = irr + env.sky_sh[2].rgb * (a1 * 0.488603 * z);
  irr = irr + env.sky_sh[3].rgb * (a1 * 0.488603 * x);
  irr = irr + env.sky_sh[4].rgb * (a2 * 1.092548 * x * y);
  irr = irr + env.sky_sh[5].rgb * (a2 * 1.092548 * y * z);
  irr = irr + env.sky_sh[6].rgb * (a2 * 0.315392 * (3.0 * z * z - 1.0));
  irr = irr + env.sky_sh[7].rgb * (a2 * 1.092548 * x * z);
  irr = irr + env.sky_sh[8].rgb * (a2 * 0.546274 * (x * x - y * y));
  return max(irr, vec3<f32>(0.0));
}
