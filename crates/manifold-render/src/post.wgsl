// Pass 5: HDR Bloom, Tone Mapping Profiles (CleanModern, CinematicFilmic, RetroCamcorder, HighContrastSciFi) & HUD Overlay.

struct PostUniforms {
  // xy = viewport_size, z = time_secs, w = exposure
  size_time_exp: vec4<f32>,
  // x = bloom_intensity, y = glitch, z = threat, w = snow
  effects: vec4<f32>,
  // x = profile (0=CleanModern, 1=CinematicFilmic, 2=RetroCamcorder, 3=HighContrastSciFi),
  // y = output_is_srgb_surface (0 = encode sRGB manually, 1 = hardware sRGB surface),
  // z = vignette, w = unused
  flags: vec4<f32>,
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
  var mapped = select(
    linear_to_srgb(aces_filmic((hdr + bloom * bloom_amt) * exp_scale)),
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

  // `mapped` after ACES + HUD blend is sRGB-encoded display space [0..1]. A hardware
  // `Bgra8UnormSrgb`/`Rgba8UnormSrgb` surface encodes on store, so hand it the exact linear
  // value (a `pow 2.2` approximation here crushed dark tones on sRGB swapchains).
  var final_rgb = mapped;
  if (u.flags.y > 0.5) {
    final_rgb = srgb_to_linear(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)));
  }
  return vec4<f32>(final_rgb, 1.0);
}
