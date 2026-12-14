// Binding-free shading helpers shared by light, probe, and physical resolve modules.
// Frozen after stage 0.

fn srgb_to_lin(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// Exact sRGB EOTF per channel, input clamped at 0:
// c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055)^2.4.
fn srgb_eotf(c: vec3<f32>) -> vec3<f32> {
  let x = max(c, vec3<f32>(0.0));
  let lo = x / 12.92;
  let hi = pow((x + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn sky_noise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash_f32(u32(i32(i.x) & 1023) + u32(i32(i.y) & 1023) * 1031u, 19u);
  let b = hash_f32(u32(i32(i.x + 1.0) & 1023) + u32(i32(i.y) & 1023) * 1031u, 19u);
  let c = hash_f32(u32(i32(i.x) & 1023) + u32(i32(i.y + 1.0) & 1023) * 1031u, 19u);
  let d = hash_f32(u32(i32(i.x + 1.0) & 1023) + u32(i32(i.y + 1.0) & 1023) * 1031u, 19u);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
