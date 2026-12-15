// Environment-map upload passes: `fs_env_resample` writes level 0 from the CPU source with yaw and
// storage scaling; `fs_env_prefilter` writes level m from level m - 1 (GGX convolution for levels
// 1..=8, solid-angle-weighted 2x2 reduction for levels 9..=11).

const PI: f32 = 3.14159265358979323846;
const TAU: f32 = 6.28318530717958647692;
const F16_SAFE_MAX: f32 = 65000.0;

struct EnvPassParams {
  // resample: x = map_yaw / TAU, y = storage scale; prefilter: x = alpha_inc (0 = 2x2 box)
  a: vec4<f32>,
  // resample: x, y = source size; prefilter: x = sample count; both: z, w = target size
  b: vec4<u32>,
}

@group(0) @binding(0) var<uniform> p: EnvPassParams;
@group(0) @binding(1) var t_source: texture_2d<f32>;
@group(0) @binding(2) var t_prev: texture_2d<f32>;
@group(0) @binding(3) var s_prev: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_env(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

fn env_dir_to_uv(d: vec3<f32>) -> vec2<f32> {
  let phi = atan2(d.y, d.x);
  return vec2<f32>(fract(0.5 - phi / TAU), acos(clamp(d.z, -1.0, 1.0)) / PI);
}

fn env_uv_to_dir(uv: vec2<f32>) -> vec3<f32> {
  let phi = (0.5 - uv.x) * TAU;
  let theta = clamp(uv.y, 0.0, 1.0) * PI;
  let sin_t = sin(theta);
  return vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos(theta));
}

fn clean_rgb(v: vec3<f32>) -> vec3<f32> {
  let no_nan = select(v, vec3<f32>(0.0), (v != v));
  return clamp(no_nan, vec3<f32>(0.0), vec3<f32>(F16_SAFE_MAX));
}

@fragment
fn fs_env_resample(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
  let target_sz = vec2<f32>(f32(p.b.z), f32(p.b.w));
  let uv = frag.xy / target_sz;
  let ws = i32(p.b.x);
  let hs = i32(p.b.y);

  let su = fract(uv.x + p.a.x) * f32(ws) - 0.5;
  let sv = clamp(uv.y * f32(hs) - 0.5, 0.0, f32(hs - 1));

  let x0_f = floor(su);
  let tx = su - x0_f;
  let x0 = ((i32(x0_f) % ws) + ws) % ws;
  let x1 = (x0 + 1) % ws;

  let y0_f = floor(sv);
  let ty = sv - y0_f;
  let y0 = clamp(i32(y0_f), 0, hs - 1);
  let y1 = min(y0 + 1, hs - 1);

  let c00 = textureLoad(t_source, vec2<i32>(x0, y0), 0).rgb;
  let c10 = textureLoad(t_source, vec2<i32>(x1, y0), 0).rgb;
  let c01 = textureLoad(t_source, vec2<i32>(x0, y1), 0).rgb;
  let c11 = textureLoad(t_source, vec2<i32>(x1, y1), 0).rgb;

  let top = mix(c00, c10, tx);
  let bot = mix(c01, c11, tx);
  let c = mix(top, bot, ty) * p.a.y;
  return vec4<f32>(clean_rgb(c), 1.0);
}

@fragment
fn fs_env_prefilter(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
  let alpha = p.a.x;
  if (alpha <= 0.0) {
    // Levels 9..=11: solid-angle-weighted 2x2 reduction from level m - 1.
    let dims = textureDimensions(t_prev);
    let wp = dims.x;
    let hp = dims.y;
    let xy = vec2<u32>(frag.xy);
    let hf = f32(hp);

    let s0 = textureLoad(t_prev, vec2<i32>(i32(min(xy.x * 2u, wp - 1u)), i32(min(xy.y * 2u, hp - 1u))), 0).rgb;
    var diff_sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
      let r = xy.y * 2u + dy;
      if (r < hp) {
        let wr = cos(PI * f32(r) / hf) - cos(PI * f32(r + 1u) / hf);
        for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
          let col = xy.x * 2u + dx;
          if (col < wp) {
            let s = textureLoad(t_prev, vec2<i32>(i32(col), i32(r)), 0).rgb;
            diff_sum = diff_sum + (s - s0) * wr;
            w_sum = w_sum + wr;
          }
        }
      }
    }
    let out_col = select(vec3<f32>(0.0), s0 + diff_sum / max(w_sum, 1.0e-12), (w_sum > 0.0));
    return vec4<f32>(clean_rgb(out_col), 1.0);
  }

  // Levels 1..=8: GGX importance-sampled convolution from level m - 1.
  let target_sz = vec2<f32>(f32(p.b.z), f32(p.b.w));
  let uv = frag.xy / target_sz;
  let n = env_uv_to_dir(uv);
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (abs(n.z) < 0.999));
  let tangent = normalize(cross(up, n));
  let bitangent = cross(n, tangent);

  let a2 = alpha * alpha;
  let count = max(p.b.x, 1u);
  let inv_count = 1.0 / f32(count);

  // Sample i = 0 has xi = (0, 0) -> h = n, l = n, ndl = 1. Accumulating deltas from s0 is
  // algebraically identical to sum(s * ndl) / sum(ndl) and preserves constant maps bit-for-bit
  // across all mip levels without f16 RTZ drift.
  let s0 = textureSampleLevel(t_prev, s_prev, env_dir_to_uv(n), 0.0).rgb;
  var diff_sum = vec3<f32>(0.0);
  var w_sum = 1.0;
  for (var i: u32 = 1u; i < count; i = i + 1u) {
    let xi = vec2<f32>(f32(i) * inv_count, f32(reverseBits(i)) * 2.3283064365386963e-10);
    let cos_t = sqrt(max((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1.0e-7), 0.0));
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let phi = TAU * xi.x;
    let h_local = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
    let h = normalize(tangent * h_local.x + bitangent * h_local.y + n * h_local.z);
    let ndh = dot(n, h);
    let l = 2.0 * ndh * h - n;
    let ndl = dot(n, l);
    if (ndl > 0.0) {
      let s = textureSampleLevel(t_prev, s_prev, env_dir_to_uv(l), 0.0).rgb;
      diff_sum = diff_sum + (s - s0) * ndl;
      w_sum = w_sum + ndl;
    }
  }

  let out_col = s0 + diff_sum / max(w_sum, 1.0e-12);
  return vec4<f32>(clean_rgb(out_col), 1.0);
}
