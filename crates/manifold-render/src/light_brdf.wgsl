// Stylised Cook-Torrance GGX specular BRDF (shared by light and probe modules).
// Frozen after stage 0.

// Physically-based Cook-Torrance GGX + Schlick Fresnel specular BRDF term (returns specular radiance)
fn ggx_specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
  let ndl = max(dot(n, l), 0.0);
  let ndv = max(dot(n, v), 0.001);
  if (ndl <= 0.0) { return vec3<f32>(0.0); }
  let h = normalize(l + v);
  let ndh = max(dot(n, h), 0.0);
  let vdh = max(dot(v, h), 0.0);
  let r = clamp(rough, 0.045, 1.0);
  let a = r * r;
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let d = a2 / max(PI * denom * denom, 1.0e-5);
  let k = (r + 1.0) * (r + 1.0) * 0.125;
  let gv = ndv / (ndv * (1.0 - k) + k);
  let gl = ndl / (ndl * (1.0 - k) + k);
  let g = gv * gl;
  let f = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);
  return min((d * g * f) / max(4.0 * ndv * ndl, 0.001), vec3<f32>(16.0)) * ndl;
}
