// Physical declarations (bindings 20, 21, 24-28, 30, 31; PendingHit, job constants: R3b1b, R3b2, R3c1, R4).
// Frozen after stage 0.

struct LightProfiles {
  placeholder: vec4<f32>,
}

// Physical environment uniforms (R4).
@group(0) @binding(20) var<uniform> env: EnvUniforms;
// Blue-noise sample table (R6a).
@group(0) @binding(21) var t_blue_noise: texture_2d<f32>;
// Prefiltered environment map (R21b).
@group(0) @binding(24) var t_env_map: texture_2d<f32>;
// Environment map sampler (R21b).
@group(0) @binding(25) var s_env: sampler;
// Diffuse irradiance probe atlas (R24a2/R24b/R30a).
@group(0) @binding(26) var t_probe_atlas: texture_2d<f32>;
// Light photometric profiles (R33b).
@group(0) @binding(27) var<uniform> light_profiles: LightProfiles;
// Anisotropic filtering sampler (R47).
@group(0) @binding(28) var s_aniso: sampler;
// Decal / splat texture binding (R49).
@group(0) @binding(30) var t_splat: texture_2d<f32>;
// Sun radiance toward the eye (unshadowed, full-resolution normal and maps), pre-exposed;
// a = this frame's visibility (0..1, -1 = unknown). Written once per pixel by the physical light pass.
@group(0) @binding(31) var sun_term: texture_storage_2d<rgba16float, write>;

// Physical light-pass outputs. Member names are the stylised ones (fs_light is shared);
// meanings are physical.
struct LightOut {
  @location(0) diff_irrad: vec4<f32>,    // diffuse w/o sun, / pi, pre-exposed; a = pack_diff_alpha
  @location(1) spec_emissive: vec4<f32>, // specular w/o sun, pre-exposed; a = reflection hit distance (cells), -1 = none (valid), -2 = invalid sample
  @location(2) albedo_rough: vec4<f32>,  // unchanged
  @location(3) aux: vec4<f32>,           // unfiltered radiance, pre-exposed; a = pack_aux_alpha
}

struct DiffAlpha {
  n: vec3<f32>,
  indirect_valid: bool,
}

struct AuxAlpha {
  direct_valid: bool,
  surf_class: u32,
}

fn oct_encode_n(n: vec3<f32>) -> vec2<f32> {
  let inv = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-6);
  var p = n.xy * inv;
  if (n.z < 0.0) {
    p = (1.0 - abs(p.yx)) * vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
  }
  return p;
}

// Octahedral normal quantised to 5 + 5 bits in bits 0-9, indirect-valid in bit 10, as an exact
// small integer in f16 (0..2047).
fn pack_diff_alpha(n_shade: vec3<f32>, indirect_valid: bool) -> f32 {
  let p = oct_encode_n(n_shade);
  let qx = u32(clamp(round((p.x * 0.5 + 0.5) * 31.0), 0.0, 31.0));
  let qy = u32(clamp(round((p.y * 0.5 + 0.5) * 31.0), 0.0, 31.0));
  let bits = qx | (qy << 5u) | (select(0u, 1u, indirect_valid) << 10u);
  return f32(bits);
}

fn unpack_diff_alpha(a: f32) -> DiffAlpha {
  let b = select(u32(clamp(round(a), 0.0, 2047.0)), 0u, a != a);
  let p = (vec2<f32>(f32(b & 31u), f32((b >> 5u) & 31u)) / 31.0) * 2.0 - vec2<f32>(1.0);
  return DiffAlpha(decode_oct_normal(p), (b & 1024u) != 0u);
}

// bit 0 direct-valid, bits 1-3 class (PrimarySurface flags bits 4-6), bits 4-10 reserved (0).
fn pack_aux_alpha(direct_valid: bool, surf_class: u32) -> f32 {
  let bits = select(0u, 1u, direct_valid) | ((surf_class & 7u) << 1u);
  return f32(bits);
}

fn unpack_aux_alpha(a: f32) -> AuxAlpha {
  let b = select(u32(clamp(round(a), 0.0, 2047.0)), 0u, a != a);
  return AuxAlpha((b & 1u) != 0u, (b >> 1u) & 7u);
}
