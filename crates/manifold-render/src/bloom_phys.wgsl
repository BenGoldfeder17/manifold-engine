// Physical six-level energy-conserving bloom chain:
// Jimenez (2014) 13-tap downsample (Karis average on the first level) + 3x3 tent upsample with
// hardware running-mean blending.

struct BloomPass {
  // xy = 1 / source size in texels, zw = 0
  src_texel: vec4<f32>,
  // x = weight of the upsampled source (up passes; 0 for down passes), yzw = 0
  params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> bp: BloomPass;
@group(0) @binding(1) var t_src: texture_2d<f32>;
@group(0) @binding(2) var s_bloom: sampler;

const BLOOM_F16_MAX: f32 = 65000.0;

struct BloomVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_bloom(@builtin(vertex_index) vi: u32) -> BloomVsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: BloomVsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  o.uv = vec2<f32>(0.5 * (x + 1.0), 0.5 * (1.0 - y));
  return o;
}

fn bloom_clean_ch(v: f32) -> f32 {
  let b = bitcast<u32>(v);
  let abs_b = b & 0x7FFFFFFFu;
  if (abs_b > 0x7F800000u) {
    return 0.0;
  }
  if (abs_b == 0x7F800000u) {
    return select(BLOOM_F16_MAX, 0.0, ((b & 0x80000000u) != 0u));
  }
  return clamp(v, 0.0, BLOOM_F16_MAX);
}

fn bloom_clean(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(bloom_clean_ch(c.r), bloom_clean_ch(c.g), bloom_clean_ch(c.b));
}

// One bilinear tap; NaN becomes 0 and anything above BLOOM_F16_MAX (Inf included) clamps to it.
fn bloom_tap(uv: vec2<f32>, o: vec2<f32>) -> vec3<f32> {
  let t = textureSampleLevel(t_src, s_bloom, uv + o * bp.src_texel.xy, 0.0).rgb;
  return bloom_clean(t);
}

fn bloom_luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn bloom_box(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, karis: bool) -> vec3<f32> {
  if (!karis) {
    return (a + b + c + d) * 0.25;
  }
  let wa = 1.0 / (1.0 + bloom_luma(a));
  let wb = 1.0 / (1.0 + bloom_luma(b));
  let wc = 1.0 / (1.0 + bloom_luma(c));
  let wd = 1.0 / (1.0 + bloom_luma(d));
  return (a * wa + b * wb + c * wc + d * wd) / max(wa + wb + wc + wd, 1.0e-30);
}

// Jimenez (2014) 13-tap downsample: five overlapping 2x2 boxes (centre 0.5, corners 0.125 each).
fn bloom_down13(uv: vec2<f32>, karis: bool) -> vec3<f32> {
  let a = bloom_tap(uv, vec2<f32>(-2.0, -2.0));
  let b = bloom_tap(uv, vec2<f32>( 0.0, -2.0));
  let c = bloom_tap(uv, vec2<f32>( 2.0, -2.0));
  let d = bloom_tap(uv, vec2<f32>(-2.0,  0.0));
  let e = bloom_tap(uv, vec2<f32>( 0.0,  0.0));
  let f = bloom_tap(uv, vec2<f32>( 2.0,  0.0));
  let g = bloom_tap(uv, vec2<f32>(-2.0,  2.0));
  let h = bloom_tap(uv, vec2<f32>( 0.0,  2.0));
  let i = bloom_tap(uv, vec2<f32>( 2.0,  2.0));

  let j = bloom_tap(uv, vec2<f32>(-1.0, -1.0));
  let k = bloom_tap(uv, vec2<f32>( 1.0, -1.0));
  let l = bloom_tap(uv, vec2<f32>(-1.0,  1.0));
  let m = bloom_tap(uv, vec2<f32>( 1.0,  1.0));

  let centre = bloom_box(j, k, l, m, karis);
  let tl = bloom_box(a, b, d, e, karis);
  let tr = bloom_box(b, c, e, f, karis);
  let bl = bloom_box(d, e, g, h, karis);
  let br = bloom_box(e, f, h, i, karis);
  return centre * 0.5 + (tl + tr + bl + br) * 0.125;
}

@fragment
fn fs_bloom_down_first(in: BloomVsOut) -> @location(0) vec4<f32> {
  return vec4<f32>(bloom_clean(bloom_down13(in.uv, true)), 1.0);
}

@fragment
fn fs_bloom_down(in: BloomVsOut) -> @location(0) vec4<f32> {
  return vec4<f32>(bloom_clean(bloom_down13(in.uv, false)), 1.0);
}

// 3x3 tent filter (weights 1 2 1 / 2 4 2 / 1 2 1, sum 16) scaled by bp.params.x; hardware blend
// adds the destination mip weighted by 1 / (L - i).
@fragment
fn fs_bloom_up(in: BloomVsOut) -> @location(0) vec4<f32> {
  let tl = bloom_tap(in.uv, vec2<f32>(-1.0, -1.0));
  let tc = bloom_tap(in.uv, vec2<f32>( 0.0, -1.0));
  let tr = bloom_tap(in.uv, vec2<f32>( 1.0, -1.0));
  let ml = bloom_tap(in.uv, vec2<f32>(-1.0,  0.0));
  let mc = bloom_tap(in.uv, vec2<f32>( 0.0,  0.0));
  let mr = bloom_tap(in.uv, vec2<f32>( 1.0,  0.0));
  let bl = bloom_tap(in.uv, vec2<f32>(-1.0,  1.0));
  let bc = bloom_tap(in.uv, vec2<f32>( 0.0,  1.0));
  let br = bloom_tap(in.uv, vec2<f32>( 1.0,  1.0));
  let tent = (tl + tr + bl + br + 2.0 * (tc + ml + mr + bc) + 4.0 * mc) * (1.0 / 16.0);
  return vec4<f32>(bloom_clean(tent * bp.params.x), 1.0);
}
