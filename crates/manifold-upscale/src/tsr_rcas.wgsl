// Cross-Vendor Temporal Super Resolution (FSR/TSR-class) + AMD FidelityFX RCAS Sharpening.
// Runs natively on AMD (Vulkan/DX12), NVIDIA (Vulkan/DX12), Apple Silicon (Metal), and Intel.

struct UpscaleUniforms {
  // xy = output size, zw = render size
  sizes: vec4<f32>,
  // x = history_valid (0 or 1), y = sharpness (0..1), z = blend_base (0.90 stylised / 0.95 physical), w = reset (0 or 1)
  params: vec4<f32>,
  // xy = this frame's sub-pixel jitter in render pixels (sample = pixel centre + jitter, y down),
  // z = physical reconstructor mode (0 = stylised, 1 = physical), w = unused
  jitter: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: UpscaleUniforms;
@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: texture_2d<f32>;
@group(0) @binding(3) var t_motion: texture_2d<f32>;
@group(0) @binding(4) var t_history: texture_2d<f32>;
@group(0) @binding(5) var s_linear: sampler;
// EnvUniforms.exposure of this frame: x = pre-exposure, w = history scale (this frame's pre-exposure
// over the previous frame's). (1, 1, 1, 1) in stylised mode.
@group(0) @binding(6) var<uniform> u_exposure: vec4<f32>;

fn tsr_history_scale() -> f32 {
  let s = u_exposure.w;
  let bits = bitcast<u32>(s);
  let valid = ((bits & 0x7FFFFFFFu) < 0x7F800000u) && ((bits & 0x80000000u) == 0u) && (s > 0.0) && (s < 3.0e38);
  return select(1.0, clamp(s, 1.0 / 65536.0, 65536.0), valid);
}

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  o.uv = vec2<f32>(0.5 * (x + 1.0), 0.5 * (1.0 - y));
  return o;
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
  let y = 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
  let co = 0.5 * c.r - 0.5 * c.b;
  let cg = -0.25 * c.r + 0.5 * c.g - 0.25 * c.b;
  return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
  let tmp = c.x - c.z;
  return max(vec3<f32>(tmp + c.y, c.x + c.z, tmp - c.y), vec3<f32>(0.0));
}

fn karis_weight(c: vec3<f32>) -> f32 {
  let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  return 1.0 / (1.0 + max(luma, 0.0));
}

// 5-tap Catmull-Rom bicubic history fetch for crisp temporal reconstruction.
fn sample_history_catmull_rom(uv: vec2<f32>, tex_size: vec2<f32>) -> vec3<f32> {
  let sample_pos = uv * tex_size;
  let tc1 = floor(sample_pos - 0.5) + 0.5;
  let f = sample_pos - tc1;
  let f2 = f * f;
  let f3 = f2 * f;

  let w0 = f2 - 0.5 * (f3 + f);
  let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  let w3 = 0.5 * (f3 - f2);
  let w2 = 1.0 - w0 - w1 - w3;

  let w12 = w1 + w2;
  let offset12 = w2 / max(w12, vec2<f32>(1.0e-5));

  let tc0 = (tc1 - 1.0) / tex_size;
  let tc3 = (tc1 + 2.0) / tex_size;
  let tc12 = (tc1 + offset12) / tex_size;

  var sum = vec3<f32>(0.0);
  var wsum = 0.0;

  let s0 = textureSampleLevel(t_history, s_linear, vec2<f32>(tc12.x, tc0.y), 0.0).rgb;
  let s1 = textureSampleLevel(t_history, s_linear, vec2<f32>(tc0.x, tc12.y), 0.0).rgb;
  let s2 = textureSampleLevel(t_history, s_linear, vec2<f32>(tc12.x, tc12.y), 0.0).rgb;
  let s3 = textureSampleLevel(t_history, s_linear, vec2<f32>(tc3.x, tc12.y), 0.0).rgb;
  let s4 = textureSampleLevel(t_history, s_linear, vec2<f32>(tc12.x, tc3.y), 0.0).rgb;

  let cw0 = w12.x * w0.y;
  let cw1 = w0.x * w12.y;
  let cw2 = w12.x * w12.y;
  let cw3 = w3.x * w12.y;
  let cw4 = w12.x * w3.y;

  sum = s0 * cw0 + s1 * cw1 + s2 * cw2 + s3 * cw3 + s4 * cw4;
  wsum = cw0 + cw1 + cw2 + cw3 + cw4;
  return max(sum / max(wsum, 1.0e-5), vec3<f32>(0.0));
}

@fragment
fn fs_bilinear(in: VsOut) -> @location(0) vec4<f32> {
  let col = textureSampleLevel(t_color, s_linear, in.uv, 0.0).rgb;
  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}

// Weight of a jittered render sample at `d_out` output pixels from the output pixel centre.
const TSR_KERNEL_SIGMA: f32 = 0.47;

// History stores the colour in rgb and the accumulated sample weight in alpha.
@fragment
fn fs_tsr_accumulate(in: VsOut) -> @location(0) vec4<f32> {
  let rsize = max(u.sizes.zw, vec2<f32>(1.0));
  let osize = max(u.sizes.xy, vec2<f32>(1.0));
  let jitter = u.jitter.xy;
  // Render texel `c` holds the scene at `c + 0.5 + jitter`; undo the jitter before any lookup.
  let p_render = in.uv * rsize;
  let unjittered_uv = (p_render - jitter) / rsize;
  let cur_bilinear = max(textureSampleLevel(t_color, s_linear, unjittered_uv, 0.0).rgb, vec3<f32>(0.0));

  if (u.params.x < 0.5 || u.params.w > 0.5) {
    return vec4<f32>(cur_bilinear, 1.0);
  }

  let rdim = vec2<i32>(i32(rsize.x), i32(rsize.y));
  let center_i = clamp(vec2<i32>(floor(p_render - jitter)), vec2<i32>(0), rdim - vec2<i32>(1));
  let out_per_render = osize / rsize;

  // 3x3: jitter-aware reconstruction kernel, closest-depth velocity dilation,
  // and YCoCg 1st/2nd moment neighbourhood statistics.
  var best_depth = 2.0;
  var best_ip = center_i;
  // Depth 0 marks a first-person view model (nothing else is handed over at 0). Dilate only
  // among samples of the centre's kind, so the view model's zero motion does not spread onto the
  // world around it and the world's motion does not reach the view model's edge.
  let center_vm = textureLoad(t_depth, center_i, 0).r == 0.0;
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  var m_cnt = 0.0;
  var c_min = vec3<f32>(1.0e9);
  var c_max = vec3<f32>(-1.0e9);
  var k_sum = vec3<f32>(0.0);
  var k_w = 0.0;

  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let ip = clamp(center_i + vec2<i32>(dx, dy), vec2<i32>(0), rdim - vec2<i32>(1));
      let d = textureLoad(t_depth, ip, 0).r;
      let same_kind = (d == 0.0) == center_vm;
      if (d < best_depth && same_kind) {
        best_depth = d;
        best_ip = ip;
      }
      let s_rgb = max(textureLoad(t_color, ip, 0).rgb, vec3<f32>(0.0));
      let s_ycg = rgb_to_ycocg(s_rgb);
      // The history clamp's bounds and moments come from the centre's kind too, so history
      // uncovered from behind a view model cannot keep its colour or invert the clamp box.
      if (same_kind) {
        m1 = m1 + s_ycg;
        m2 = m2 + s_ycg * s_ycg;
        m_cnt = m_cnt + 1.0;
        c_min = min(c_min, s_ycg);
        c_max = max(c_max, s_ycg);
      }

      let d_out = (vec2<f32>(ip) + vec2<f32>(0.5) + jitter - p_render) * out_per_render;
      let kw = exp(-dot(d_out, d_out) / (2.0 * TSR_KERNEL_SIGMA * TSR_KERNEL_SIGMA));
      k_sum = k_sum + s_rgb * kw;
      k_w = k_w + kw;
    }
  }

  // Motion vectors are jitter-free (`prev_uv - cur_uv` of the sampled surface point).
  let mv = textureLoad(t_motion, best_ip, 0).rg;
  let prev_uv = in.uv + mv;
  if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 || abs(mv.x) > 1.0 || abs(mv.y) > 1.0) {
    return vec4<f32>(cur_bilinear, 1.0);
  }

  let inv_cnt = 1.0 / max(m_cnt, 1.0);
  let mean = m1 * inv_cnt;
  let variance = max(m2 * inv_cnt - mean * mean, vec3<f32>(0.0));
  let sigma = sqrt(variance);
  let gamma = 1.25;
  let box_min = max(mean - gamma * sigma, c_min);
  let box_max = max(min(mean + gamma * sigma, c_max), box_min);

  let hist_rgb = sample_history_catmull_rom(prev_uv, osize) * tsr_history_scale();
  let hist_weight_in = textureSampleLevel(t_history, s_linear, prev_uv, 0.0).a;
  let hist_clamped_ycg = clamp(rgb_to_ycocg(hist_rgb), box_min, box_max);
  let hist_clamped = ycocg_to_rgb(hist_clamped_ycg);

  let physical = u.jitter.z > 0.5;
  // Velocity-responsive history cap: a blend of `b` keeps at most `b / (1 - b)` samples of history.
  let mv_px = length(mv * osize);
  let motion_drop = clamp(mv_px / 48.0, 0.0, 0.30);
  var history_blend = clamp(u.params.z - motion_drop, 0.65, 0.94);
  var cur_w = min(k_w, 1.0);
  if (physical) {
    let reactive_raw = textureLoad(t_color, center_i, 0).a;
    let reactive_valid = (bitcast<u32>(reactive_raw) & 0x7F800000u) < 0x7F800000u;
    let reactive = select(0.0, clamp(reactive_raw, 0.0, 1.0), reactive_valid);
    let base_blend = clamp(u.params.z - motion_drop, 0.65, 0.95);
    history_blend = mix(base_blend, 0.15, reactive);
    cur_w = mix(cur_w, 1.0, reactive);
  }
  let hist_cap = history_blend / (1.0 - history_blend);
  let hist_w = clamp(hist_weight_in, 0.0, hist_cap);

  // Current frame: kernel-weighted samples (a sample far from this output pixel counts for little).
  let cur = k_sum / max(k_w, 1.0e-6);

  // Karis HDR anti-flicker weighting on both terms.
  let wc = karis_weight(cur) * cur_w;
  let wh = karis_weight(hist_clamped) * hist_w;
  let resolved = (cur * wc + hist_clamped * wh) / max(wc + wh, 1.0e-6);
  return vec4<f32>(clamp(resolved, vec3<f32>(0.0), vec3<f32>(65000.0)), hist_w + cur_w);
}

// AMD FidelityFX RCAS (Robust Contrast-Adaptive Sharpening) pass on `t_history` -> HDR output.
@fragment
fn fs_rcas_sharpen(in: VsOut) -> @location(0) vec4<f32> {
  let dim = vec2<i32>(textureDimensions(t_history));
  let ip = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
  let e = max(textureLoad(t_history, ip, 0).rgb, vec3<f32>(0.0));
  let sharp = clamp(u.params.y, 0.0, 1.0);
  if (sharp <= 0.001) {
    return vec4<f32>(e, 1.0);
  }

  let n = max(textureLoad(t_history, clamp(ip + vec2<i32>(0, -1), vec2<i32>(0), dim - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));
  let s = max(textureLoad(t_history, clamp(ip + vec2<i32>(0, 1), vec2<i32>(0), dim - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));
  let w = max(textureLoad(t_history, clamp(ip + vec2<i32>(-1, 0), vec2<i32>(0), dim - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));
  let ea = max(textureLoad(t_history, clamp(ip + vec2<i32>(1, 0), vec2<i32>(0), dim - vec2<i32>(1)), 0).rgb, vec3<f32>(0.0));

  let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
  let le = dot(e, luma_w);
  let ln = dot(n, luma_w);
  let ls = dot(s, luma_w);
  let lw = dot(w, luma_w);
  let lea = dot(ea, luma_w);

  let mn = min(le, min(min(ln, ls), min(lw, lea)));
  let mx = max(le, max(max(ln, ls), max(lw, lea)));
  let contrast = (mx - mn) / max(mx, 1.0e-4);

  // Negative lobe weight attenuated at high contrast edges to prevent ringing halos.
  let lobe = -0.18 * sharp * (1.0 - clamp(contrast, 0.0, 0.85));
  let sharpened = (e + lobe * (n + s + w + ea)) / (1.0 + 4.0 * lobe);
  // Clamp per channel to the 5-tap neighbourhood (a luma-only clamp would desaturate colour).
  let cmin = min(e, min(min(n, s), min(w, ea)));
  let cmax = max(e, max(max(n, s), max(w, ea)));
  var out_c = clamp(sharpened, cmin * 0.9, cmax * 1.1 + vec3<f32>(0.02));
  if (u.jitter.z > 0.5) {
    // Physical mode: strict neighbourhood clamp eliminates sky-silhouette ringing overshoot.
    out_c = clamp(sharpened, cmin, cmax);
  }
  return vec4<f32>(max(out_c, vec3<f32>(0.0)), 1.0);
}
