// Physical declarations (bindings 20, 21, 24-28, 30, 31; PendingHit, job constants, chart helpers).
// Pre-exposure rule: radiance passed between functions is never pre-exposed (absolute cd/m2);
// pre-exposure by `env.exposure.x` and `f16_safe` apply only at target stores.
// Frozen after stage 0.

const LIGHT_PROFILE_COUNT: u32 = 64u;
const LIGHT_PROFILE_FLAG_TWO_SIDED: u32 = 1u;
const LIGHT_PROFILE_FLAG_SCENE_TINT: u32 = 2u;

// 64-byte photometric luminaire profile (`manifold_render::light_profiles::GpuLightProfile`).
struct GpuLightProfile {
  // rgb = linear emitted radiance (cd/m2), w = total luminous flux (lm)
  radiance_lumens: vec4<f32>,
  // x = panel width (cells), y = panel height (cells), z = spot outer cos (<= 0 = none), w = area (m2)
  geom: vec4<f32>,
  // rgb = linear colour tint, w = axial candela scalar (lumens / (PI * sides))
  color_cd: vec4<f32>,
  // x = LIGHT_PROFILE_FLAG_*, yzw = reserved
  flags: vec4<u32>,
}

struct LightProfiles {
  p: array<GpuLightProfile, 64>,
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

// Walk-cost view: encode counters in place of the light pass's outputs.
fn walk_cost_light_out(c: WalkCostCounts) -> LightOut {
  var o: LightOut;
  o.diff_irrad = vec4<f32>(
    walk_cost_half(c.job[0]),
    walk_cost_half(c.job[1]),
    walk_cost_half(c.job[2]),
    walk_cost_half(c.job[3]),
  );
  o.spec_emissive = vec4<f32>(
    walk_cost_half(c.job[4]),
    walk_cost_half(c.job[5]),
    walk_cost_half(c.job[6]),
    walk_cost_half(c.job[7]),
  );
  let total = min(c.total, 65535u);
  o.albedo_rough = vec4<f32>(
    walk_cost_byte(c.cut),
    walk_cost_byte(((c.cut >> 8u) & 3u) | (c.exhausted << 2u)),
    walk_cost_byte(total),
    walk_cost_byte(total >> 8u),
  );
  o.aux = vec4<f32>(walk_cost_half(c.job[8]), walk_cost_half(c.job[9]), 0.0, 0.0);
  return o;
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

// bit 0 direct-valid, bits 1-3 class (PrimarySurface flags bits 4-6),
// bit 4 AUX_FLAG_REACTIVE, bits 5-10 reserved (0). Exact integer in f16 (0..2047).
const AUX_FLAG_REACTIVE: u32 = 16u;

fn pack_aux_alpha_flags(direct_valid: bool, surf_class: u32, extra_flags: u32) -> f32 {
  let bits = select(0u, 1u, direct_valid) | ((surf_class & 7u) << 1u) | (extra_flags & 0x7F0u);
  return f32(bits);
}

fn pack_aux_alpha(direct_valid: bool, surf_class: u32) -> f32 {
  return pack_aux_alpha_flags(direct_valid, surf_class, 0u);
}

fn unpack_aux_alpha(a: f32) -> AuxAlpha {
  let b = select(u32(clamp(round(a), 0.0, 2047.0)), 0u, a != a);
  return AuxAlpha((b & 1u) != 0u, (b >> 1u) & 7u);
}

fn aux_alpha_flags(a: f32) -> u32 {
  let b = select(u32(clamp(round(a), 0.0, 2047.0)), 0u, a != a);
  return b & 0x7F0u;
}

// Physical light-pass job ids, iteration caps, and loop bound.
const JOB_LIGHT0: u32 = 0u;
const JOB_LIGHT1: u32 = 1u;
const JOB_SUN: u32 = 4u;
const JOB_REFLECT: u32 = 5u;
const JOB_SLOT_B: u32 = 6u;
const JOB_SUN_A: u32 = 7u;
const JOB_TRANSMIT: u32 = 8u;
const JOB_SUN_B: u32 = 9u;
const JOB_NONE: u32 = 0xFFFFFFFFu;

const CAP_SUN: u32 = 264u;
const CAP_LIGHT: u32 = 112u;
const CAP_REFL: u32 = 144u;
const CAP_SLOT_B: u32 = 128u;
const CAP_SLOT_SUN: u32 = 136u;
const PHYS_LOOP_BOUND: i32 = 1032; // 264 + 2*112 + 144 + 128 + 2*136
const PHYS_ORDER_LEN: u32 = 7u;    // 4, 0, 1, 5, 6|8, 7, 9

const EMITTER_SPEC_SPLIT: f32 = 0.2;
const REFLECT_MAX_ROUGHNESS: f32 = 0.6;
const PROBE_SCALE: f32 = 0.015625;

fn phys_job_is_shadow(job: u32) -> bool {
  return job == JOB_LIGHT0 || job == JOB_LIGHT1 || job == JOB_SUN || job == JOB_SUN_A || job == JOB_SUN_B;
}

fn phys_job_cap(job: u32) -> u32 {
  switch job {
    case 0u, 1u { return CAP_LIGHT; }
    case 4u { return CAP_SUN; }
    case 5u { return CAP_REFL; }
    case 6u, 8u { return CAP_SLOT_B; }
    case 7u, 9u { return CAP_SLOT_SUN; }
    default { return 0u; }
  }
}

fn phys_order(i: u32) -> u32 {
  switch i {
    case 0u { return JOB_SUN; }
    case 1u { return JOB_LIGHT0; }
    case 2u { return JOB_LIGHT1; }
    case 3u { return JOB_REFLECT; }
    case 4u { return JOB_SLOT_B; }
    case 5u { return JOB_SUN_A; }
    case 6u { return JOB_SUN_B; }
    default { return JOB_NONE; }
  }
}

const SLOT_EMPTY: u32 = 0u;
const SLOT_HIT: u32 = 1u;
const SLOT_ESCAPED: u32 = 2u;
const SLOT_UNKNOWN: u32 = 3u;
// Set in `PendingHit.mirrored` bit 3 for opaque diffuse GI bounces (`JOB_SLOT_B`) so cell
// secondary shading uses the radiometric mean table instead of the full procedural material switch.
const PENDING_FLAG_DIFFUSE_GI: u32 = 8u;

struct PendingHit {
  pos: vec3<f32>,
  t: f32,
  n: vec3<f32>,
  cell: u32,
  dir: vec3<f32>,
  surf: u32,
  throughput: vec3<f32>,
  index: u32,
  extra: u32,
  state: u32,    // bits 0-15 SLOT_*; bits 16-31 ray-cone width (f16), 0 here
  mirrored: u32, // bit 0 mirrored, bits 1-2 quarter-turn code relative to camera chart
  sun_vis: f32,  // -1 unknown, else 0..1
}

const LLS_FLAG_SAMPLED_EMITTER: u32 = 1u;
const LLS_FLAG_STOCHASTIC: u32 = 2u;
const LLS_FLAG_REACTIVE: u32 = 4u;

// cell = luminaire source cell (emitter with visible geometry) or NO_CELL (no geometry);
// flags = LLS_FLAG_* bits.
struct LocalLightSample {
  pos: vec3<f32>,
  cell: u32,
  weight: vec3<f32>,
  valid: bool,
  flags: u32,
}

struct SurfaceSample {
  albedo: vec3<f32>,
  rough: f32,
  emission: vec3<f32>,
  metallic: f32,
}

fn empty_pending_hit() -> PendingHit {
  var h: PendingHit;
  h.state = SLOT_EMPTY;
  h.sun_vis = -1.0;
  return h;
}

fn is_sampled_emitter(flags: u32) -> bool {
  return (flags & PS_FLAG_SAMPLED_EMITTER) != 0u;
}

fn pending_chart(hit: PendingHit) -> vec2<u32> {
  return vec2<u32>(hit.mirrored & 1u, (hit.mirrored >> 1u) & 3u);
}

fn pack_pending_chart(mirrored: bool, code: u32) -> u32 {
  return select(0u, 1u, mirrored) | ((code & 3u) << 1u);
}

// Same quarter-turn code convention as `gbuffer.wgsl`.
fn chart_code(basis_e1: vec2<f32>, mirrored: bool, start_mirrored: bool) -> u32 {
  let rot_vec = select(basis_e1, -basis_e1, mirrored != start_mirrored);
  var rot_code: u32 = 0u;
  if (rot_vec.y > 0.5) { rot_code = 1u; }
  else if (rot_vec.x < -0.5) { rot_code = 2u; }
  else if (rot_vec.y < -0.5) { rot_code = 3u; }
  return rot_code;
}

fn chart_basis(code: u32, flip: bool) -> vec2<f32> {
  var r = vec2<f32>(1.0, 0.0);
  if (code == 1u) { r = vec2<f32>(0.0, 1.0); }
  else if (code == 2u) { r = vec2<f32>(-1.0, 0.0); }
  else if (code == 3u) { r = vec2<f32>(0.0, -1.0); }
  return select(r, -r, flip);
}

// Inverse of `dir_in_hit_chart`, then camera-mirror undo to the root frame of SkySettings.
fn dir_hit_to_root(d: vec3<f32>, rot_code: u32, flip_x: bool) -> vec3<f32> {
  var xy = d.xy;
  if (rot_code == 1u) {
    xy = vec2<f32>(xy.y, -xy.x);
  } else if (rot_code == 2u) {
    xy = -xy;
  } else if (rot_code == 3u) {
    xy = vec2<f32>(-xy.y, xy.x);
  }
  if (flip_x) { xy.x = -xy.x; }
  if ((u.mode_flags.w & 1u) != 0u) { xy.x = -xy.x; }
  return vec3<f32>(xy, d.z);
}
