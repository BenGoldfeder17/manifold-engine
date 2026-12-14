// Physical sky radiance, L2 SH irradiance, and prefilter mip-level selectors (stage-0 bodies; R21a/R21b replace).

const SKY_LEVEL_DIFFUSE: f32 = 9.0;

fn sky_level_for_roughness(rough: f32) -> f32 {
  return 0.0;
}

fn sky_level_for_cone(angle: f32) -> f32 {
  return 0.0;
}

// Stage-0 body delegates to `eval_sky_radiance` (includes gradient Mie halo/disc until R21b).
fn sky_radiance(dir_root: vec3<f32>, level: f32) -> vec3<f32> {
  return eval_sky_radiance(dir_root);
}

// L2 cosine-lobe irradiance from `env.sky_sh` (real SH basis matching `env.rs::gradient_sky_sh`).
fn sky_irradiance_sh(n_root: vec3<f32>) -> vec3<f32> {
  let n = normalize(n_root);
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
