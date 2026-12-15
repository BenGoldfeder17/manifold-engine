// Physical auto-exposure metering (16x16 log2 luminance tiles) and temporal adaptation (1x1).
// Prepended with `env.wgsl` by `exposure::exposure_shader_source()`.

struct ExposureParams {
  // x = min_ev100, y = max_ev100, z = compensation_ev, w = dt (seconds)
  ev_range: vec4<f32>,
  // x = speed_up, y = speed_down, z = low_cut, w = high_cut
  speed_cut: vec4<f32>,
  // x: bit 0 snap, bit 1 take previous EV from env.exposure.y; yzw = 0
  flags: vec4<u32>,
}

@group(0) @binding(0) var<uniform> xp: ExposureParams;
@group(0) @binding(1) var<uniform> env: EnvUniforms;
@group(0) @binding(2) var t_source: texture_2d<f32>;
@group(0) @binding(3) var t_meter: texture_2d<f32>;
@group(0) @binding(4) var t_prev: texture_2d<f32>;

const METER_TILES: u32 = 16u;
const METER_SAMPLES: u32 = 8u;
const HIST_BINS: u32 = 64u;
const LOG2_MIN: f32 = -16.0;
const LOG2_MAX: f32 = 24.0;

@vertex
fn vs_exposure(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_exposure_meter(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let tx = min(u32(pos.x), METER_TILES - 1u);
  let ty = min(u32(pos.y), METER_TILES - 1u);
  let dims = textureDimensions(t_source);
  let p_scale = max(env.exposure.x, 1.0e-30);
  let lo_l = exp2(LOG2_MIN);
  let hi_l = exp2(LOG2_MAX);

  var sum = 0.0;
  var count = 0u;
  for (var sy: u32 = 0u; sy < METER_SAMPLES; sy = sy + 1u) {
    let gy = ty * METER_SAMPLES + sy;
    let py = min(((2u * gy + 1u) * dims.y) / 256u, dims.y - 1u);
    for (var sx: u32 = 0u; sx < METER_SAMPLES; sx = sx + 1u) {
      let gx = tx * METER_SAMPLES + sx;
      let px = min(((2u * gx + 1u) * dims.x) / 256u, dims.x - 1u);
      let rgb = textureLoad(t_source, vec2<i32>(i32(px), i32(py)), 0).rgb;
      let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
      let l_abs = luma / p_scale;
      let bits = bitcast<u32>(l_abs);
      let abs_bits = bits & 0x7FFFFFFFu;
      if (abs_bits > 0x7F800000u) {
        continue;
      }
      var clamped_l = clamp(l_abs, lo_l, hi_l);
      if (abs_bits == 0x7F800000u) {
        clamped_l = select(hi_l, lo_l, ((bits & 0x80000000u) != 0u));
      }
      sum = sum + log2(clamped_l);
      count = count + 1u;
    }
  }

  let c = (vec2<f32>(f32(tx), f32(ty)) + vec2<f32>(0.5)) / f32(METER_TILES);
  let d = c - vec2<f32>(0.5);
  let r2 = dot(d, d) / 0.5;
  let mean = select(0.0, sum / f32(max(count, 1u)), (count > 0u));
  let weight = select(0.0, 1.0 - 0.5 * r2, (count > 0u));
  return vec4<f32>(mean, weight, 0.0, 0.0);
}

@fragment
fn fs_exposure_adapt(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let _unused = pos;
  var w_bin: array<f32, 64>;
  var s_bin: array<f32, 64>;
  for (var i: u32 = 0u; i < HIST_BINS; i = i + 1u) {
    w_bin[i] = 0.0;
    s_bin[i] = 0.0;
  }

  var total_w = 0.0;
  var total_s = 0.0;
  let inv_span = 1.0 / (LOG2_MAX - LOG2_MIN);
  for (var ty: u32 = 0u; ty < METER_TILES; ty = ty + 1u) {
    for (var tx: u32 = 0u; tx < METER_TILES; tx = tx + 1u) {
      let tile = textureLoad(t_meter, vec2<i32>(i32(tx), i32(ty)), 0);
      let m = tile.x;
      let w = tile.y;
      let m_ok = (bitcast<u32>(m) & 0x7FFFFFFFu) < 0x7F800000u;
      let w_ok = (bitcast<u32>(w) & 0x7FFFFFFFu) < 0x7F800000u;
      if (!m_ok || !w_ok || w <= 0.0) {
        continue;
      }
      let bf = clamp(floor((m - LOG2_MIN) * inv_span * f32(HIST_BINS)), 0.0, f32(HIST_BINS - 1u));
      let b = u32(bf);
      w_bin[b] = w_bin[b] + w;
      s_bin[b] = s_bin[b] + w * m;
      total_w = total_w + w;
      total_s = total_s + w * m;
    }
  }

  let prev_raw = select(
    textureLoad(t_prev, vec2<i32>(0, 0), 0).y,
    env.exposure.y,
    ((xp.flags.x & 2u) != 0u)
  );
  let prev_finite = (bitcast<u32>(prev_raw) & 0x7FFFFFFFu) < 0x7F800000u;
  let snap = ((xp.flags.x & 1u) != 0u) || !prev_finite;

  var ev = select(9.0, prev_raw, prev_finite);
  if (total_w > 0.0) {
    let lo = xp.speed_cut.z * total_w;
    let hi = xp.speed_cut.w * total_w;
    var cum = 0.0;
    var sum = 0.0;
    var wsum = 0.0;
    for (var b: u32 = 0u; b < HIST_BINS; b = b + 1u) {
      let wb = w_bin[b];
      if (wb <= 0.0) {
        continue;
      }
      let c0 = cum;
      let c1 = cum + wb;
      cum = c1;
      let inc = max(0.0, min(c1, hi) - max(c0, lo));
      if (inc > 0.0) {
        sum = sum + inc * (s_bin[b] / wb);
        wsum = wsum + inc;
      }
    }
    let mean = select(total_s / total_w, sum / max(wsum, 1.0e-30), (wsum > 0.0));
    let target_ev = clamp(mean + 3.0, xp.ev_range.x, xp.ev_range.y) - xp.ev_range.z;
    if (snap) {
      ev = target_ev;
    } else {
      let dt = max(xp.ev_range.w, 0.0);
      let speed = select(xp.speed_cut.y, xp.speed_cut.x, (target_ev > prev_raw));
      let k = 1.0 - exp(-dt * speed);
      ev = prev_raw + (target_ev - prev_raw) * k;
    }
  }

  let e_new = 1.0 / (1.2 * exp2(ev));
  let p_cur = env.exposure.x;
  let ratio = e_new / max(p_cur, 1.0e-30);
  return vec4<f32>(e_new, ev, p_cur, ratio);
}
