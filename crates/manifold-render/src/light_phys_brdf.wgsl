// Physical BRDF and falloff helpers (stage-0 ports of stylised terms; R5 replaces with physical BRDF/units).

fn phys_light_terms(
  n: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  f0: vec3<f32>,
  rough: f32,
  diff_energy: f32,
  radiance: vec3<f32>,
) -> LightAcc {
  let ndl = max(dot(n, l), 0.0);
  let diff = radiance * (ndl * diff_energy);
  let spec = radiance * ggx_specular(n, v, l, f0, rough);
  return LightAcc(diff, spec);
}

fn falloff_luminaire_styl(d: f32) -> f32 {
  return 1.95 / (0.65 + 0.52 * d * d);
}

fn falloff_dynamic_styl(dist: f32, rad: f32) -> f32 {
  let win = clamp(1.0 - (dist / rad) * (dist / rad), 0.0, 1.0);
  return (win * win * 1.15) / (0.28 + 0.65 * dist * dist);
}

fn falloff_flashlight_styl(t: f32, range: f32) -> f32 {
  return clamp(1.0 - t / max(range, 1.0), 0.0, 1.0) / (1.0 + 0.18 * t * t);
}
