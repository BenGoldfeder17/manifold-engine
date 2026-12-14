// Binding-free shading helpers shared by light, probe, and physical resolve modules.
// Frozen after stage 0.

// Maximum finite radiance storable in Rgba16Float targets.
const F16_SAFE_MAX: f32 = 65000.0;
// cd/m2 per stylised intensity unit (and per unit of glTF emission): 1.2 * 2^DEFAULT_PHYSICAL_EV100,
// so a stylised value displays alike at the default physical EV.
const STYL_TO_NITS: f32 = 614.4;

fn f16_safe_ch(v: f32) -> f32 {
  var x = v;
  let b = bitcast<u32>(x);
  if ((b & 0x7F800000u) == 0x7F800000u) {
    x = select(0.0, F16_SAFE_MAX, (b & 0x007FFFFFu) == 0u && (b & 0x80000000u) == 0u);
  }
  return clamp(x, 0.0, F16_SAFE_MAX);
}

// Finite, non-negative and storable in f16: NaN -> 0, +Inf and > F16_SAFE_MAX -> F16_SAFE_MAX,
// negative -> 0. Tests the exponent bits, so fast-math cannot remove it.
fn f16_safe(v: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(f16_safe_ch(v.x), f16_safe_ch(v.y), f16_safe_ch(v.z));
}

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
