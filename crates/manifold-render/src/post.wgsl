// Pass 5: HDR Bloom, Tone Mapping Profiles (CleanModern, CinematicFilmic, RetroCamcorder, HighContrastSciFi) & HUD Overlay.

struct PostUniforms {
  // xy = viewport_size, z = time_secs, w = exposure
  size_time_exp: vec4<f32>,
  // x = bloom_intensity, y = glitch, z = threat, w = snow
  effects: vec4<f32>,
  // x = profile (0=CleanModern, 1=CinematicFilmic, 2=RetroCamcorder, 3=HighContrastSciFi),
  // y = output_is_srgb_surface (0 = encode sRGB manually, 1 = hardware sRGB surface),
  // z = vignette, w = 1 in debug views: no grading, no dither
  flags: vec4<f32>,
  // x = tone mapper (TONE_*), y = flag bits (POST_FLAG_*), z = dither seed (frame index), w = 0
  tone: vec4<u32>,
  // White-balance matrix rows (xyz; w = 0). Identity rows when POST_FLAG_WHITE_BALANCE is off.
  wb0: vec4<f32>,
  wb1: vec4<f32>,
  wb2: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: PostUniforms;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_bloom: texture_2d<f32>;
@group(0) @binding(3) var t_hud: texture_2d<f32>;
@group(0) @binding(4) var s_linear: sampler;
@group(0) @binding(5) var<uniform> env: EnvUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_post(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  o.uv = vec2<f32>(0.5 * (x + 1.0), 0.5 * (1.0 - y));
  return o;
}

@fragment
fn fs_bloom_downsample(in: VsOut) -> @location(0) vec4<f32> {
  let texel = 1.0 / max(u.size_time_exp.xy, vec2<f32>(1.0));
  let c0 = textureSampleLevel(t_hdr, s_linear, in.uv, 0.0).rgb;
  let c1 = textureSampleLevel(t_hdr, s_linear, in.uv + vec2<f32>(-1.5, -1.5) * texel, 0.0).rgb;
  let c2 = textureSampleLevel(t_hdr, s_linear, in.uv + vec2<f32>(1.5, -1.5) * texel, 0.0).rgb;
  let c3 = textureSampleLevel(t_hdr, s_linear, in.uv + vec2<f32>(-1.5, 1.5) * texel, 0.0).rgb;
  let c4 = textureSampleLevel(t_hdr, s_linear, in.uv + vec2<f32>(1.5, 1.5) * texel, 0.0).rgb;
  let avg = (c0 * 2.0 + c1 + c2 + c3 + c4) / 6.0;
  let luma = dot(avg, vec3<f32>(0.2126, 0.7152, 0.0722));
  let knee = smoothstep(0.75, 1.85, luma);
  return vec4<f32>(max(avg * knee, vec3<f32>(0.0)), 1.0);
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(lo, hi, c > vec3<f32>(0.0031308));
}

// Exact inverse of `linear_to_srgb` (IEC 61966-2-1), so a hardware sRGB surface re-encodes to the same value.
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((max(c, vec3<f32>(0.0)) + 0.055) / 1.055, vec3<f32>(2.4));
  return select(lo, hi, c > vec3<f32>(0.04045));
}

const TONE_ACES: u32 = 0u;
const TONE_AGX: u32 = 1u;
const TONE_AGX_PUNCHY: u32 = 2u;
const TONE_NEUTRAL: u32 = 3u;
const POST_FLAG_DITHER: u32 = 1u;
const POST_FLAG_WHITE_BALANCE: u32 = 2u;
const POST_FLAG_AUTO_EXPOSURE: u32 = 4u;
const POST_FLAG_PHYSICAL_BLOOM: u32 = 8u;

// AgX (Sobotka), minimal fit after Wrensch (2023). Input: exposed linear Rec.709.
// Output: display-encoded (treated as sRGB-encoded by the rest of fs_post_present).
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_display(c: vec3<f32>, punchy: bool) -> vec3<f32> {
  // Column-major: each vec3 is a COLUMN (same numbers and order as GLSL mat3(...)).
  let inset = mat3x3<f32>(
    vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
  let outset = mat3x3<f32>(
    vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
    vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
    vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
  let min_ev = -12.47393;
  let max_ev = 4.026069;
  var v = inset * max(c, vec3<f32>(0.0));
  v = clamp(log2(max(v, vec3<f32>(1.0e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
  v = agx_contrast((v - min_ev) / (max_ev - min_ev));
  if (punchy) {
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.35));
    v = vec3<f32>(luma) + 1.4 * (v - vec3<f32>(luma));
  }
  return clamp(outset * v, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Khronos PBR Neutral (2024). Output linear, 0..1.
fn khronos_neutral(c_in: vec3<f32>) -> vec3<f32> {
  let start = 0.76;
  let desat = 0.15;
  var c = max(c_in, vec3<f32>(0.0));
  let x = min(c.r, min(c.g, c.b));
  let offset = select(0.04, x - 6.25 * x * x, (x < 0.08));
  c = c - vec3<f32>(offset);
  let peak = max(c.r, max(c.g, c.b));
  if (peak < start) { return c; }
  let d = 1.0 - start;
  let new_peak = 1.0 - d * d / (peak + d - start);
  c = c * (new_peak / peak);
  let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
  return mix(c, vec3<f32>(new_peak), g);
}

// Exposed scene-linear -> display-encoded (sRGB-encoded) 0..1.
fn tone_map_display(x: vec3<f32>, mapper: u32) -> vec3<f32> {
  switch mapper {
    case 1u: { return agx_display(x, false); }
    case 2u: { return agx_display(x, true); }
    case 3u: { return linear_to_srgb(clamp(khronos_neutral(x), vec3<f32>(0.0), vec3<f32>(1.0))); }
    default: { return linear_to_srgb(aces_filmic(x)); }
  }
}

fn apply_white_balance(c: vec3<f32>, r0: vec3<f32>, r1: vec3<f32>, r2: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(dot(r0, c), dot(r1, c), dot(r2, c));
}

// PCG hash (Jarzynski and Olano 2020).
fn post_pcg(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

// Triangular-PDF dither, peak +-1 LSB of 8 bits (two +-0.5 LSB uniforms), same value on r, g, b.
// Values at exactly 0 or 1 are left alone, so black and white stay exact.
fn post_dither(c: vec3<f32>, pixel: vec2<u32>, frame: u32) -> vec3<f32> {
  let h = post_pcg(post_pcg(pixel.x + post_pcg(pixel.y)) + frame);
  let u1 = f32(h & 0xFFFFu) * (1.0 / 65536.0);
  let u2 = f32(h >> 16u) * (1.0 / 65536.0);
  let n = (u1 + u2 - 1.0) * (1.0 / 255.0);
  let inside = (c > vec3<f32>(0.0)) & (c < vec3<f32>(1.0));
  return select(c, clamp(c + vec3<f32>(n), vec3<f32>(0.0), vec3<f32>(1.0)), inside);
}

fn post_hash(p: vec2<f32>, t: f32) -> f32 {
  return fract(sin(dot(p, vec2<f32>(12.9898, 78.233)) + t * 43.17) * 43758.5453);
}

@fragment
fn fs_post_present(in: VsOut) -> @location(0) vec4<f32> {
  let profile = u32(u.flags.x + 0.5);
  let time = u.size_time_exp.z;
  var exp_scale = max(u.size_time_exp.w, 0.05);
  if ((env.flags.y & 1u) != 0u) {
    exp_scale = u.size_time_exp.w / max(env.exposure.x, 1.0e-12);
  }
  if ((u.tone.y & POST_FLAG_AUTO_EXPOSURE) != 0u) {
    // Auto exposure: CPU wrote w = post.exposure; publish copied (E, ev, P, E / P) into bytes 0-15.
    exp_scale = u.size_time_exp.w * env.exposure.x / max(env.exposure.z, 1.0e-30);
  }
  let bloom_amt = u.effects.x;
  let glitch = u.effects.y;
  let threat = u.effects.z;
  let snow = u.effects.w;

  var uv = in.uv;
  if (profile == 2u) {
    // RetroCamcorder horizontal line tracking wobble
    let line = floor(uv.y * 360.0);
    let tear = (post_hash(vec2<f32>(line, floor(time * 30.0)), 0.0) - 0.5) * (0.0018 + glitch * 0.025);
    let band = smoothstep(0.06, 0.0, abs(fract(uv.y + time * 0.18) - 0.5)) * (0.003 + glitch * 0.03);
    uv.x = clamp(uv.x + tear + band, 0.0, 1.0);
  }

  var hdr = textureSampleLevel(t_hdr, s_linear, uv, 0.0).rgb;
  if (profile == 2u || profile == 3u) {
    // Subtle chromatic fringe
    let shift = select(0.0012, 0.0030 + glitch * 0.006, profile == 2u);
    let r = textureSampleLevel(t_hdr, s_linear, clamp(uv + vec2<f32>(shift, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
    let b = textureSampleLevel(t_hdr, s_linear, clamp(uv - vec2<f32>(shift, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).b;
    hdr = vec3<f32>(r, hdr.g, b);
  }

  let bloom = textureSampleLevel(t_bloom, s_linear, uv, 0.0).rgb;
  let is_debug = u.flags.w > 0.5;
  let phys_bloom = (u.tone.y & POST_FLAG_PHYSICAL_BLOOM) != 0u;
  var lit = select(hdr + bloom * bloom_amt, mix(hdr, bloom, clamp(bloom_amt, 0.0, 1.0)), phys_bloom);
  if ((u.tone.y & POST_FLAG_WHITE_BALANCE) != 0u) {
    lit = apply_white_balance(lit, u.wb0.xyz, u.wb1.xyz, u.wb2.xyz);
  }
  var mapped = select(
    tone_map_display(lit * exp_scale, u.tone.x),
    clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0)),
    is_debug
  );

  if (!is_debug && profile == 1u) {
    // CinematicFilmic: subtle warm-highlight / cool-shadow split tone & fine 35mm grain
    let luma_c = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    let grade = mix(vec3<f32>(0.97, 0.99, 1.04), vec3<f32>(1.03, 1.00, 0.96), smoothstep(0.15, 0.85, luma_c));
    mapped = clamp(mapped * grade, vec3<f32>(0.0), vec3<f32>(1.0));
    let grain = (post_hash(in.pos.xy, time) - 0.5) * 0.016;
    mapped = clamp(mapped + vec3<f32>(grain), vec3<f32>(0.0), vec3<f32>(1.0));
  } else if (!is_debug && profile == 2u) {
    // RetroCamcorder: composite OSD UNDER tape scanlines & grain!
    let hud_tape = textureSampleLevel(t_hud, s_linear, uv, 0.0);
    mapped = mix(mapped, hud_tape.rgb, hud_tape.a);
    let luma = dot(mapped, vec3<f32>(0.299, 0.587, 0.114));
    mapped = mix(mapped, vec3<f32>(luma), 0.15 + threat * 0.40);
    let scan = 0.96 + 0.04 * sin(in.pos.y * 3.14159);
    let grain = (post_hash(in.pos.xy, time) - 0.5) * (0.036 + threat * 0.08);
    mapped = clamp(mapped * scan + vec3<f32>(grain), vec3<f32>(0.0), vec3<f32>(1.0));
  } else if (!is_debug && profile == 3u) {
    // HighContrastSciFi: rich filmic S-curve & crisp cyan-white highlight balance
    mapped = smoothstep(vec3<f32>(0.015), vec3<f32>(0.985), mapped) * vec3<f32>(0.97, 1.0, 1.03);
    mapped = clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0));
  }

  // Subtle lens vignette (disabled for diagnostic G-buffer views)
  if (!is_debug) {
    let centered = in.uv - vec2<f32>(0.5);
    let vig = clamp(1.0 - dot(centered, centered) * u.flags.z * 1.45, 0.30, 1.0);
    mapped = mapped * vig;
  }

  if (snow > 0.001) {
    let n = post_hash(in.pos.xy * 1.7, time * 3.1);
    mapped = mix(mapped, vec3<f32>(n), clamp(snow, 0.0, 1.0));
  }

  // Crisp HUD overlay on top for non-camcorder profiles
  if (profile != 2u) {
    let hud = textureSampleLevel(t_hud, s_linear, in.uv, 0.0);
    mapped = mix(mapped, hud.rgb, hud.a);
  }

  // `mapped` after the tone curve, grades, vignette and HUD is sRGB-encoded display space [0..1].
  // A hardware `Bgra8UnormSrgb`/`Rgba8UnormSrgb` surface encodes on store, so hand it the exact
  // linear value (a `pow 2.2` approximation here crushed dark tones on sRGB swapchains).
  if (!is_debug && (u.tone.y & POST_FLAG_DITHER) != 0u) {
    mapped = post_dither(mapped, vec2<u32>(in.pos.xy), u.tone.z);
  }
  var final_rgb = mapped;
  if (u.flags.y > 0.5) {
    final_rgb = srgb_to_linear(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)));
  }
  return vec4<f32>(final_rgb, 1.0);
}
