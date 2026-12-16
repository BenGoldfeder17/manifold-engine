// Spatial-temporal physical denoiser passes.
// Preceded by `const PHYSICAL: bool = true;`, `manifold_core::wgsl::prelude()`, and `env.wgsl`.

// Prefix of `RenderUniforms` (first 11 vec4 members).
struct DnFrame {
  cam_pos_tan: vec4<f32>,
  cam_fwd_aspect: vec4<f32>,
  cam_right_jx: vec4<f32>,
  cam_up_jy: vec4<f32>,
  prev_pos_tan: vec4<f32>,
  prev_fwd_aspect: vec4<f32>,
  prev_right: vec4<f32>,
  prev_up_valid: vec4<f32>,
  res_info: vec4<f32>,
  counts: vec4<u32>,
  mode_flags: vec4<u32>,
}

struct DnParams {
  sizes: vec4<f32>,
  flags: vec4<u32>,
  prev_own_pos_tan: vec4<f32>,
  prev_own_fwd_aspect: vec4<f32>,
  prev_own_right: vec4<f32>,
  prev_own_up: vec4<f32>,
  hist: vec4<f32>,
  spec: vec4<f32>,
  filter1: vec4<f32>,
  filter2: vec4<f32>,
}

struct DnPass {
  step: vec4<u32>,
}

@group(0) @binding(0) var<uniform> dn_frame: DnFrame;
@group(0) @binding(1) var<uniform> dn: DnParams;
@group(0) @binding(2) var<uniform> dn_env: EnvUniforms;
@group(0) @binding(3) var t_cur_pos_t: texture_2d<f32>;
@group(0) @binding(4) var t_cur_ids: texture_2d<u32>;
@group(0) @binding(5) var t_cur_norm_mot: texture_2d<f32>;
@group(0) @binding(6) var t_prev_pos_t: texture_2d<f32>;
@group(0) @binding(7) var t_prev_ids: texture_2d<u32>;
@group(0) @binding(8) var t_prev_norm_mot: texture_2d<f32>;
@group(0) @binding(9) var t_raw_diff: texture_2d<f32>;
@group(0) @binding(10) var t_raw_spec: texture_2d<f32>;
@group(0) @binding(11) var t_aux: texture_2d<f32>;
@group(0) @binding(12) var t_sun_term: texture_2d<f32>;
@group(0) @binding(13) var t_hist_diff: texture_2d<f32>;
@group(0) @binding(14) var t_hist_moments: texture_2d<f32>;
@group(0) @binding(15) var t_hist_spec: texture_2d<f32>;
@group(0) @binding(16) var t_albedo_rough: texture_2d<f32>;

@group(0) @binding(17) var<uniform> dn_pass: DnPass;
@group(0) @binding(18) var t_key: texture_2d<u32>;
@group(0) @binding(19) var t_in_diff: texture_2d<f32>;
@group(0) @binding(20) var t_in_spec: texture_2d<f32>;
@group(0) @binding(21) var t_in_var: texture_2d<f32>;
@group(0) @binding(22) var t_moments: texture_2d<f32>;

const DN_VIEW_MODEL_MOTION: f32 = -16.0;
const DN_NORMAL_COS: f32 = 0.9;
const DN_PLANE_TOL_PX: f32 = 2.0;
const DN_PLANE_TOL_ABS: f32 = 0.002;
const DN_MIN_WEIGHT: f32 = 1.0e-3;
const DN_LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const DN_F16_MAX: f32 = 65000.0;
const DN_MOMENT_LUMA_MAX: f32 = 250.0;
const DN_ANTILAG_REL: f32 = 0.1;
const DN_SPEC_ANTILAG_REL: f32 = 0.25;
const DN_ANTILAG_RESET_RATIO: f32 = 3.0;
const DN_SPEC_GLASS_LEN: f32 = 2.0;
const DN_SPEC_INVALID_BELOW: f32 = -1.5;
const DN_SPEC_ROUGH_SIGMA: f32 = 0.1;
const DN_SPEC_FULL_ROUGH: f32 = 0.6;
const DN_LOG2_E: f32 = 1.4426950408889634;

fn dn_finite(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

fn dn_finite3(v: vec3<f32>) -> bool {
  return dn_finite(v.x) && dn_finite(v.y) && dn_finite(v.z);
}

fn dn_alpha_bits(a: f32) -> u32 {
  return select(0u, u32(clamp(round(a), 0.0, 2047.0)), dn_finite(a));
}

fn dn_diff_indirect_valid(a: f32) -> bool {
  return ((dn_alpha_bits(a) >> 10u) & 1u) != 0u;
}

fn dn_aux_direct_valid(a: f32) -> bool {
  return (dn_alpha_bits(a) & 1u) != 0u;
}

fn dn_aux_class(a: f32) -> u32 {
  return (dn_alpha_bits(a) >> 1u) & 7u;
}

fn dn_spec_max_len(rough: f32) -> f32 {
  return mix(dn.spec.x, dn.spec.y, clamp((rough - 0.1) / 0.7, 0.0, 1.0));
}

fn dn_spec_max_step(rough: f32) -> f32 {
  let min_r = dn.filter2.x;
  return 1.0 + 3.0 * clamp((rough - min_r) / max(DN_SPEC_FULL_ROUGH - min_r, 1.0e-4), 0.0, 1.0);
}

fn dn_oct_encode(n: vec3<f32>) -> vec2<f32> {
  let inv = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-6);
  var p = n.xy * inv;
  if (n.z < 0.0) {
    p = (1.0 - abs(p.yx)) * vec2<f32>(select(-1.0, 1.0, (p.x >= 0.0)), select(-1.0, 1.0, (p.y >= 0.0)));
  }
  return p;
}

fn dn_oct_decode(p: vec2<f32>) -> vec3<f32> {
  let nz = 1.0 - abs(p.x) - abs(p.y);
  var n = vec3<f32>(p.x, p.y, nz);
  if (nz < 0.0) {
    n.x = (1.0 - abs(p.y)) * select(-1.0, 1.0, (p.x >= 0.0));
    n.y = (1.0 - abs(p.x)) * select(-1.0, 1.0, (p.y >= 0.0));
  }
  return normalize(n);
}

fn dn_pack_oct8(n: vec3<f32>) -> u32 {
  let o = dn_oct_encode(n);
  let qx = u32(round(clamp(o.x * 0.5 + 0.5, 0.0, 1.0) * 255.0));
  let qy = u32(round(clamp(o.y * 0.5 + 0.5, 0.0, 1.0) * 255.0));
  return qx | (qy << 8u);
}

fn dn_unpack_oct8(packed: u32) -> vec3<f32> {
  let px = (f32(packed & 255u) / 255.0) * 2.0 - 1.0;
  let py = (f32((packed >> 8u) & 255u) / 255.0) * 2.0 - 1.0;
  return dn_oct_decode(vec2<f32>(px, py));
}

// Pure integer-bit f16 packing for non-negative distances (avoids pack2x16float capability).
fn dn_pack_f16(v: f32) -> u32 {
  let x = clamp(v, 0.0, DN_F16_MAX);
  let b = bitcast<u32>(x);
  let exp = i32((b >> 23u) & 0xFFu) - 127;
  let mant = b & 0x007FFFFFu;
  if (exp < -24) {
    return 0u;
  }
  if (exp < -14) {
    let full = 0x00800000u | mant;
    let shift = u32(-14 - exp) + 13u;
    return full >> shift;
  }
  let h_exp = u32(exp + 15) << 10u;
  let h_mant = (mant + 0x00001000u) >> 13u;
  return h_exp + h_mant;
}

fn dn_unpack_f16(h: u32) -> f32 {
  let e = (h >> 10u) & 0x1Fu;
  let m = h & 0x3FFu;
  if (e == 0u) {
    return f32(m) * exp2(-24.0);
  }
  if (e == 31u) {
    return DN_F16_MAX;
  }
  let f_bits = ((e + 112u) << 23u) | (m << 13u);
  return bitcast<f32>(f_bits);
}

// Inverse of `dir_in_hit_chart`: undo the quarter-turn rotation, then negate x when `flip_x`.
// Maps a direction from the hit cell's chart back to the camera's unfolded chart.
fn dn_dir_hit_to_cam(d: vec3<f32>, rot_code: u32, flip_x: bool) -> vec3<f32> {
  var xy = d.xy;
  if (rot_code == 1u) {
    xy = vec2<f32>(xy.y, -xy.x);
  } else if (rot_code == 2u) {
    xy = -xy;
  } else if (rot_code == 3u) {
    xy = vec2<f32>(-xy.y, xy.x);
  }
  if (flip_x) {
    xy.x = -xy.x;
  }
  return vec3<f32>(xy, d.z);
}

fn dn_is_lit_surface(surf: u32) -> bool {
  return surf >= 2u && surf != 12u;
}

fn dn_footprint(t: f32) -> f32 {
  return t * 2.0 * dn_frame.cam_pos_tan.w / max(dn_frame.res_info.y, 1.0);
}

fn dn_primary_dir_fast(
  px: vec2<f32>,
  inv_sz: vec2<f32>,
  cam_fwd: vec3<f32>,
  cam_r_s: vec3<f32>,
  cam_u_s: vec3<f32>,
  jit: vec2<f32>,
) -> vec3<f32> {
  let sample_uv = (px + jit) * inv_sz;
  let ndc_x = sample_uv.x * 2.0 - 1.0;
  let ndc_y = 1.0 - sample_uv.y * 2.0;
  return normalize(cam_fwd + cam_r_s * ndc_x + cam_u_s * ndc_y);
}

fn dn_primary_dir(px: vec2<f32>) -> vec3<f32> {
  let inv_sz = vec2<f32>(1.0 / max(dn_frame.res_info.x, 1.0), 1.0 / max(dn_frame.res_info.y, 1.0));
  let cam_r_s = dn_frame.cam_right_jx.xyz * (dn_frame.cam_fwd_aspect.w * dn_frame.cam_pos_tan.w);
  let cam_u_s = dn_frame.cam_up_jy.xyz * dn_frame.cam_pos_tan.w;
  return dn_primary_dir_fast(
    px,
    inv_sz,
    dn_frame.cam_fwd_aspect.xyz,
    cam_r_s,
    cam_u_s,
    vec2<f32>(dn_frame.cam_right_jx.w, dn_frame.cam_up_jy.w),
  );
}

struct DnSurface {
  x: vec3<f32>,
  n: vec3<f32>,
  t: f32,
  lit: bool,
  vm: bool,
  nl: vec3<f32>,
  rot: u32,
  flip: bool,
}

fn dn_current_surface(ip: vec2<i32>) -> DnSurface {
  let pos_t = textureLoad(t_cur_pos_t, ip, 0);
  let ids = textureLoad(t_cur_ids, ip, 0);
  let nm = textureLoad(t_cur_norm_mot, ip, 0);

  let t = pos_t.w;
  let surf = ids.y & 0xFu;
  let rot = (ids.x >> 22u) & 3u;
  let flip = (((ids.y >> 12u) & 1u) != 0u) != ((dn_frame.mode_flags.w & 1u) != 0u);
  let vm = nm.z == DN_VIEW_MODEL_MOTION;

  let dir = dn_primary_dir(vec2<f32>(ip) + vec2<f32>(0.5));
  let x = dn_frame.cam_pos_tan.xyz + dir * t;
  let n = dn_dir_hit_to_cam(dn_oct_decode(nm.xy), rot, flip);
  let nl = vec3<f32>(
    dot(n, dn_frame.cam_right_jx.xyz),
    dot(n, dn_frame.cam_up_jy.xyz),
    dot(n, dn_frame.cam_fwd_aspect.xyz),
  );

  var s: DnSurface;
  s.x = x;
  s.n = n;
  s.t = t;
  s.lit = dn_is_lit_surface(surf);
  s.vm = vm;
  s.nl = nl;
  s.rot = rot;
  s.flip = flip;
  return s;
}

struct DnCamera {
  pos: vec3<f32>,
  fwd: vec3<f32>,
  right: vec3<f32>,
  up: vec3<f32>,
  tan_half: f32,
  aspect: f32,
  ok: bool,
}

fn dn_prev_camera() -> DnCamera {
  var c: DnCamera;
  let hist_ok = (dn.flags.x & 1u) != 0u;
  if (dn.flags.y == 0u) {
    c.pos = dn_frame.prev_pos_tan.xyz;
    c.fwd = dn_frame.prev_fwd_aspect.xyz;
    c.right = dn_frame.prev_right.xyz;
    c.up = dn_frame.prev_up_valid.xyz;
    c.tan_half = max(dn_frame.prev_pos_tan.w, 1.0e-4);
    c.aspect = max(dn_frame.prev_fwd_aspect.w, 1.0e-4);
    c.ok = hist_ok && (dn_frame.prev_up_valid.w > 0.5);
  } else {
    c.pos = dn.prev_own_pos_tan.xyz;
    c.fwd = dn.prev_own_fwd_aspect.xyz;
    c.right = dn.prev_own_right.xyz;
    c.up = dn.prev_own_up.xyz;
    c.tan_half = max(dn.prev_own_pos_tan.w, 1.0e-4);
    c.aspect = max(dn.prev_own_fwd_aspect.w, 1.0e-4);
    c.ok = hist_ok;
  }
  return c;
}

struct DnReproj {
  prev_px: vec2<f32>,
  base: vec2<i32>,
  w: vec4<f32>,
  mask: u32,
  ok: bool,
}

fn dn_reproject(ip: vec2<i32>, s: DnSurface, x_proj: vec3<f32>) -> DnReproj {
  var out: DnReproj;
  out.prev_px = vec2<f32>(-1.0, -1.0);
  out.base = vec2<i32>(0, 0);
  out.w = vec4<f32>(0.0);
  out.mask = 0u;
  out.ok = false;

  let cam = dn_prev_camera();
  if (!s.lit || !cam.ok) {
    return out;
  }

  let cur_sz = max(dn.sizes.xy, vec2<f32>(1.0));
  let prev_sz = max(dn.sizes.zw, vec2<f32>(1.0));
  let jit = vec2<f32>(dn_frame.cam_right_jx.w, dn_frame.cam_up_jy.w);
  let jit_scaled = jit * (prev_sz / cur_sz);

  var prev_px = vec2<f32>(0.0);
  if (s.vm) {
    prev_px = (vec2<f32>(ip) + vec2<f32>(0.5)) * (prev_sz / cur_sz);
  } else {
    let rel = x_proj - cam.pos;
    let pz = dot(rel, cam.fwd);
    if (pz <= 1.0e-3) {
      return out;
    }
    let ndc_x = dot(rel, cam.right) / (pz * cam.tan_half * cam.aspect);
    let ndc_y = dot(rel, cam.up) / (pz * cam.tan_half);
    let prev_uv = vec2<f32>(0.5 * (ndc_x + 1.0), 0.5 * (1.0 - ndc_y));
    prev_px = prev_uv * prev_sz - jit_scaled;
  }

  let p_shifted_raw = prev_px - vec2<f32>(0.5);
  let p_nearest = round(p_shifted_raw);
  let p_shifted = vec2<f32>(
    select(p_shifted_raw.x, p_nearest.x, (abs(p_shifted_raw.x - p_nearest.x) < 5.0e-4)),
    select(p_shifted_raw.y, p_nearest.y, (abs(p_shifted_raw.y - p_nearest.y) < 5.0e-4)),
  );
  out.prev_px = p_shifted + vec2<f32>(0.5);
  let base_f = floor(p_shifted);
  let base = vec2<i32>(base_f);
  let f = p_shifted - base_f;
  out.base = base;

  let bw = vec4<f32>(
    (1.0 - f.x) * (1.0 - f.y),
    f.x * (1.0 - f.y),
    (1.0 - f.x) * f.y,
    f.x * f.y,
  );

  let prev_w = i32(dn.sizes.z);
  let prev_h = i32(dn.sizes.w);
  let prev_cam_mir = dn.flags.z == 1u;
  let plane_tol = DN_PLANE_TOL_PX * dn_footprint(s.t) + DN_PLANE_TOL_ABS;

  let rp = dn.prev_own_right.xyz;
  let up_p = dn.prev_own_up.xyz;
  let fp = dn.prev_own_fwd_aspect.xyz;
  let prev_own_tan = max(dn.prev_own_pos_tan.w, 1.0e-4);
  let prev_own_aspect = max(dn.prev_own_fwd_aspect.w, 1.0e-4);

  let rel_cur = s.x - dn_frame.cam_pos_tan.xyz;
  let xl_cur = vec3<f32>(
    dot(rel_cur, dn_frame.cam_right_jx.xyz),
    dot(rel_cur, dn_frame.cam_up_jy.xyz),
    dot(rel_cur, dn_frame.cam_fwd_aspect.xyz),
  );

  var acc_w = vec4<f32>(0.0);
  var mask = 0u;
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    var wk = bw.x;
    if (k == 1u) {
      wk = bw.y;
    } else if (k == 2u) {
      wk = bw.z;
    } else if (k == 3u) {
      wk = bw.w;
    }
    if (wk <= 0.0) {
      continue;
    }
    let off = vec2<i32>(i32(k & 1u), i32((k >> 1u) & 1u));
    let q = base + off;
    if (q.x < 0 || q.y < 0 || q.x >= prev_w || q.y >= prev_h) {
      continue;
    }
    let p_ids = textureLoad(t_prev_ids, q, 0);
    let p_surf = p_ids.y & 0xFu;
    if (!dn_is_lit_surface(p_surf)) {
      continue;
    }
    let p_nm = textureLoad(t_prev_norm_mot, q, 0);
    let p_vm = p_nm.z == DN_VIEW_MODEL_MOTION;
    if (p_vm != s.vm) {
      continue;
    }
    let p_pos_t = textureLoad(t_prev_pos_t, q, 0);
    let p_t = p_pos_t.w;
    let p_rot = (p_ids.x >> 22u) & 3u;
    let p_flip = (((p_ids.y >> 12u) & 1u) != 0u) != prev_cam_mir;
    let np = dn_dir_hit_to_cam(dn_oct_decode(p_nm.xy), p_rot, p_flip);
    let a = vec3<f32>(dot(np, rp), dot(np, up_p), dot(np, fp));

    let uv_q = (vec2<f32>(q) + vec2<f32>(0.5) + jit_scaled) / prev_sz;
    let ndc_q = vec2<f32>(uv_q.x * 2.0 - 1.0, 1.0 - uv_q.y * 2.0);

    var pass_tap = false;
    if (s.vm) {
      let dqo = normalize(fp + (rp * (ndc_q.x * prev_own_aspect) + up_p * ndc_q.y) * prev_own_tan);
      let xl_prev = vec3<f32>(dot(dqo, rp), dot(dqo, up_p), dot(dqo, fp)) * p_t;
      pass_tap = dot(a, s.nl) >= DN_NORMAL_COS && abs(dot(xl_prev - xl_cur, s.nl)) <= plane_tol;
    } else {
      let n_prev = a.x * cam.right + a.y * cam.up + a.z * cam.fwd;
      let dq = normalize(cam.fwd + (cam.right * (ndc_q.x * cam.aspect) + cam.up * ndc_q.y) * cam.tan_half);
      let x_prev = cam.pos + dq * p_t;
      pass_tap = dot(n_prev, s.n) >= DN_NORMAL_COS && abs(dot(x_prev - s.x, s.n)) <= plane_tol;
    }

    if (pass_tap) {
      mask = mask | (1u << k);
      if (k == 0u) {
        acc_w.x = wk;
      } else if (k == 1u) {
        acc_w.y = wk;
      } else if (k == 2u) {
        acc_w.z = wk;
      } else {
        acc_w.w = wk;
      }
    }
  }

  let w_sum = dot(acc_w, vec4<f32>(1.0));
  if (w_sum >= DN_MIN_WEIGHT) {
    out.w = acc_w;
    out.mask = mask;
    out.ok = true;
  }
  return out;
}

struct DnVsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_dn_fullscreen(@builtin(vertex_index) vi: u32) -> DnVsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: DnVsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

struct DnCaptureOut {
  @location(0) reproj: vec4<f32>,
  @location(1) raw_diff: vec4<f32>,
  @location(2) raw_spec: vec4<f32>,
}

@fragment
fn fs_dn_capture(@builtin(position) frag: vec4<f32>) -> DnCaptureOut {
  let ip = vec2<i32>(frag.xy);
  var out: DnCaptureOut;
  if (dn.flags.w == 2u) {
    out.reproj = textureLoad(t_albedo_rough, ip, 0);
    out.raw_diff = textureLoad(t_aux, ip, 0);
    out.raw_spec = textureLoad(t_sun_term, ip, 0);
    return out;
  }

  let s = dn_current_surface(ip);
  let r = dn_reproject(ip, s, s.x);

  let raw_diff = textureLoad(t_raw_diff, ip, 0);
  let sun_term = textureLoad(t_sun_term, ip, 0);
  let raw_spec = textureLoad(t_raw_spec, ip, 0);

  let w_sum = select(0.0, dot(r.w, vec4<f32>(1.0)), r.ok);
  let mask_f = select(0.0, f32(r.mask), r.ok);

  out.reproj = vec4<f32>(r.prev_px, w_sum, mask_f);
  out.raw_diff = vec4<f32>(raw_diff.rgb, sun_term.a);
  out.raw_spec = raw_spec;
  return out;
}

struct DnAccumOut {
  @location(0) hist_diff: vec4<f32>,
  @location(1) moments: vec4<f32>,
  @location(2) hist_spec: vec4<f32>,
  @location(3) key: vec4<u32>,
}

@fragment
fn fs_dn_accumulate(@builtin(position) frag: vec4<f32>) -> DnAccumOut {
  let ip = vec2<i32>(frag.xy);
  let s = dn_current_surface(ip);
  var out: DnAccumOut;
  if (!s.lit) {
    out.hist_diff = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.moments = vec4<f32>(0.0, 0.0, -1.0, 0.0);
    out.hist_spec = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.key = vec4<u32>(0u, 0u, 0u, 0u);
    return out;
  }

  let c = textureLoad(t_raw_diff, ip, 0);
  let aux = textureLoad(t_aux, ip, 0);
  let sun = textureLoad(t_sun_term, ip, 0);
  let sp = textureLoad(t_raw_spec, ip, 0);
  let rough = textureLoad(t_albedo_rough, ip, 0).a;

  let diff_ok = dn_finite3(c.rgb) && dn_diff_indirect_valid(c.a) && dn_aux_direct_valid(aux.a);
  let vis = sun.a;
  let vis_ok = dn_finite(vis) && vis >= 0.0;
  let luma = select(0.0, clamp(dot(c.rgb, DN_LUMA), 0.0, DN_MOMENT_LUMA_MAX), diff_ok);

  let surf_class = dn_aux_class(aux.a);
  let spec_invalid_marker = dn_finite(sp.a) && sp.a < DN_SPEC_INVALID_BELOW;
  let spec_ok = dn_finite3(sp.rgb) && dn_aux_direct_valid(aux.a) && !spec_invalid_marker;
  var len_max_s = dn_spec_max_len(rough);
  if (surf_class == 1u || surf_class == 2u || surf_class == 3u) {
    len_max_s = min(len_max_s, DN_SPEC_GLASS_LEN);
  }

  let e_raw = dn_env.exposure.w;
  let e = select(1.0, e_raw, dn_finite(e_raw) && (e_raw > 0.0));

  var h = vec4<f32>(0.0);
  var m = vec4<f32>(0.0, 0.0, -1.0, 0.0);
  var hist_len = 0.0;
  var hist_vis_known = false;

  var hs = vec4<f32>(0.0);
  var hist_len_s = 0.0;

  if ((dn.flags.x & 2u) != 0u) {
    let r = dn_reproject(ip, s, s.x);
    if (r.ok) {
      let ws = dot(r.w, vec4<f32>(1.0));
      var h_acc = vec4<f32>(0.0);
      var m_xy_acc = vec2<f32>(0.0);
      var m_zw_acc = vec2<f32>(0.0);
      var wv = 0.0;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var wk = r.w.x;
        if (k == 1u) {
          wk = r.w.y;
        } else if (k == 2u) {
          wk = r.w.z;
        } else if (k == 3u) {
          wk = r.w.w;
        }
        if (wk <= 0.0) {
          continue;
        }
        let q = r.base + vec2<i32>(i32(k & 1u), i32((k >> 1u) & 1u));
        let hd = textureLoad(t_hist_diff, q, 0);
        let hm = textureLoad(t_hist_moments, q, 0);
        h_acc = h_acc + hd * wk;
        m_xy_acc = m_xy_acc + hm.xy * wk;
        if (dn_finite(hm.z) && hm.z >= 0.0 && dn_finite(hm.w)) {
          m_zw_acc = m_zw_acc + hm.zw * wk;
          wv = wv + wk;
        }
      }
      let h_avg = h_acc / ws;
      let m_xy_avg = m_xy_acc / ws;
      let h_rgb = h_avg.rgb * e;
      let m_x = m_xy_avg.x * e;
      let m_y = m_xy_avg.y * (e * e);
      if (dn_finite3(h_rgb) && dn_finite(h_avg.a) && dn_finite(m_x) && dn_finite(m_y)) {
        h = vec4<f32>(h_rgb, max(h_avg.a, 0.0));
        hist_len = h.a;
        m.x = m_x;
        m.y = m_y;
        if (wv >= DN_MIN_WEIGHT) {
          m.z = m_zw_acc.x / wv;
          m.w = m_zw_acc.y / wv;
          hist_vis_known = true;
        }
      }
    }

    var rs = r;
    let prev_cam_s = dn_prev_camera();
    let cam_delta = dn_frame.cam_pos_tan.xyz - prev_cam_s.pos;
    let cam_translated = dot(cam_delta, cam_delta) > 1.0e-10;
    if (cam_translated && !s.vm && rough < dn.spec.z && dn_finite(sp.a) && sp.a > 0.0) {
      let dir_s = (s.x - dn_frame.cam_pos_tan.xyz) / max(s.t, 1.0e-4);
      let xv = s.x + dir_s * sp.a;
      let rv = dn_reproject(ip, s, xv);
      if (rv.ok) {
        rs = rv;
      }
    }
    if (rs.ok) {
      let ws_s = dot(rs.w, vec4<f32>(1.0));
      var hs_acc = vec4<f32>(0.0);
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var wk = rs.w.x;
        if (k == 1u) {
          wk = rs.w.y;
        } else if (k == 2u) {
          wk = rs.w.z;
        } else if (k == 3u) {
          wk = rs.w.w;
        }
        if (wk <= 0.0) {
          continue;
        }
        let q = rs.base + vec2<i32>(i32(k & 1u), i32((k >> 1u) & 1u));
        hs_acc = hs_acc + textureLoad(t_hist_spec, q, 0) * wk;
      }
      let hs_avg = hs_acc / ws_s;
      let hs_rgb = hs_avg.rgb * e;
      if (dn_finite3(hs_rgb) && dn_finite(hs_avg.a)) {
        hs = vec4<f32>(hs_rgb, clamp(hs_avg.a, 0.0, len_max_s));
        hist_len_s = hs.a;
      }
    }
  }

  let run_diff_al = hist_len > 0.0 && dn.hist.z > 0.0;
  let run_spec_al = hist_len_s > 0.0 && dn.spec.w > 0.0;
  if (run_diff_al || run_spec_al) {
    let cur_w = i32(dn.sizes.x);
    let cur_h = i32(dn.sizes.y);
    var n_d = 0.0;
    var sum_l = 0.0;
    var sum_l2 = 0.0;
    var n_v = 0.0;
    var sum_v = 0.0;
    var sum_v2 = 0.0;
    var n_s = 0.0;
    var sum_s = 0.0;
    var sum_s2 = 0.0;

    // Seed with the already-loaded centre pixel so the 3x3 loop skips (0, 0).
    if (run_diff_al) {
      if (diff_ok) {
        sum_l = luma;
        sum_l2 = luma * luma;
        n_d = 1.0;
      }
      if (hist_vis_known && vis_ok) {
        sum_v = vis;
        sum_v2 = vis * vis;
        n_v = 1.0;
      }
    }
    if (run_spec_al && spec_ok) {
      let csl = max(dot(sp.rgb, DN_LUMA), 0.0);
      sum_s = csl;
      sum_s2 = csl * csl;
      n_s = 1.0;
    }

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        if (dx == 0 && dy == 0) {
          continue;
        }
        let np = ip + vec2<i32>(dx, dy);
        if (np.x < 0 || np.y < 0 || np.x >= cur_w || np.y >= cur_h) {
          continue;
        }
        let n_ids = textureLoad(t_cur_ids, np, 0);
        if (!dn_is_lit_surface(n_ids.y & 0xFu)) {
          continue;
        }
        let n_aux = textureLoad(t_aux, np, 0);
        let n_direct_ok = dn_aux_direct_valid(n_aux.a);
        if (run_diff_al) {
          if (n_direct_ok) {
            let n_diff = textureLoad(t_raw_diff, np, 0);
            if (dn_finite3(n_diff.rgb) && dn_diff_indirect_valid(n_diff.a)) {
              let nl = clamp(dot(n_diff.rgb, DN_LUMA), 0.0, DN_MOMENT_LUMA_MAX);
              sum_l = sum_l + nl;
              sum_l2 = sum_l2 + nl * nl;
              n_d = n_d + 1.0;
            }
          }
          if (hist_vis_known) {
            let n_sun = textureLoad(t_sun_term, np, 0);
            if (dn_finite(n_sun.a) && n_sun.a >= 0.0) {
              let nv = n_sun.a;
              sum_v = sum_v + nv;
              sum_v2 = sum_v2 + nv * nv;
              n_v = n_v + 1.0;
            }
          }
        }
        if (run_spec_al && n_direct_ok) {
          let n_sp = textureLoad(t_raw_spec, np, 0);
          let n_sp_bad = dn_finite(n_sp.a) && n_sp.a < DN_SPEC_INVALID_BELOW;
          if (dn_finite3(n_sp.rgb) && !n_sp_bad) {
            let nsl = max(dot(n_sp.rgb, DN_LUMA), 0.0);
            sum_s = sum_s + nsl;
            sum_s2 = sum_s2 + nsl * nsl;
            n_s = n_s + 1.0;
          }
        }
      }
    }

    if (run_diff_al) {
      let lh = min(max(dot(h.rgb, DN_LUMA), 0.0), DN_MOMENT_LUMA_MAX);
      let sd_h = sqrt(max(m.y - m.x * m.x, 0.0));
      var mu = 0.0;
      var fired_d = false;
      if (n_d > 0.0) {
        mu = sum_l / n_d;
        let sd = sqrt(max(sum_l2 / n_d - mu * mu, 0.0));
        fired_d = abs(lh - mu) > dn.hist.z * (sd + sd_h) + DN_ANTILAG_REL * max(mu, lh);
      }
      var fired_v = false;
      if (hist_vis_known && n_v > 0.0) {
        let mu_v = sum_v / n_v;
        let sd_v = sqrt(max(sum_v2 / n_v - mu_v * mu_v, 0.0));
        let sd_vh = sqrt(max(m.w - m.z * m.z, 0.0));
        fired_v = abs(m.z - mu_v) > dn.hist.z * (sd_v + sd_vh) + DN_ANTILAG_REL;
      }
      if (fired_d || fired_v) {
        hist_len = min(hist_len, dn.hist.w);
      }
      if (fired_d && max(lh, mu) > DN_ANTILAG_RESET_RATIO * min(lh, mu)) {
        hist_len = 0.0;
        hist_vis_known = false;
      }
    }

    if (run_spec_al && n_s > 0.0) {
      let ls = max(dot(hs.rgb, DN_LUMA), 0.0);
      let mu_s = sum_s / n_s;
      let sd_s = sqrt(max(sum_s2 / n_s - mu_s * mu_s, 0.0));
      let fired_s = abs(ls - mu_s) > dn.spec.w * sd_s + DN_SPEC_ANTILAG_REL * max(mu_s, ls);
      if (fired_s) {
        hist_len_s = min(hist_len_s, dn.hist.w);
        // Only hard-reset specular history when the neighbourhood is spatially coherent and non-empty
        // (avoids single-frame history wipes on bimodal 1-spp rough VNDF reflections).
        if (max(ls, mu_s) > DN_ANTILAG_RESET_RATIO * min(ls, mu_s) && mu_s >= 0.05 * ls && sd_s <= 0.25 * mu_s) {
          hist_len_s = 0.0;
        }
      }
    }
  }

  var out_rgb = vec3<f32>(0.0);
  var out_len = 0.0;
  var out_mx = 0.0;
  var out_my = 0.0;
  if (diff_ok) {
    out_len = min(hist_len + 1.0, dn.hist.x);
    let a = 1.0 / out_len;
    let fresh = hist_len == 0.0;
    out_rgb = select(mix(h.rgb, c.rgb, a), c.rgb, fresh);
    let am = max(a, dn.hist.y);
    let cur_m = vec2<f32>(luma, luma * luma);
    let blended_m = select(mix(m.xy, cur_m, am), cur_m, fresh);
    out_mx = blended_m.x;
    out_my = blended_m.y;
  } else if (hist_len > 0.0) {
    out_rgb = h.rgb;
    out_len = hist_len;
    out_mx = m.x;
    out_my = m.y;
  } else {
    out_rgb = select(c.rgb, vec3<f32>(0.0), !dn_finite3(c.rgb));
    out_len = 0.0;
    out_mx = 0.0;
    out_my = 0.0;
  }

  var out_mz = -1.0;
  var out_mw = 0.0;
  if (vis_ok) {
    if (hist_vis_known) {
      let av = 1.0 / min(hist_len + 1.0, dn.hist.x);
      out_mz = mix(m.z, vis, av);
      out_mw = mix(m.w, vis * vis, max(av, dn.hist.y));
    } else {
      out_mz = vis;
      out_mw = vis * vis;
    }
  } else if (hist_vis_known) {
    out_mz = m.z;
    out_mw = m.w;
  }

  var out_s_rgb = vec3<f32>(0.0);
  var out_s_len = 0.0;
  if (spec_ok) {
    out_s_len = min(hist_len_s + 1.0, len_max_s);
    let a_s = 1.0 / out_s_len;
    let fresh_s = hist_len_s == 0.0;
    out_s_rgb = select(mix(hs.rgb, sp.rgb, a_s), sp.rgb, fresh_s);
  } else if (hist_len_s > 0.0) {
    out_s_rgb = hs.rgb;
    out_s_len = hist_len_s;
  } else {
    out_s_rgb = select(sp.rgb, vec3<f32>(0.0), !dn_finite3(sp.rgb));
    out_s_len = 0.0;
  }

  // Edge-stop key (camera chart): x = geom normal 8+8, y = shading normal 8+8, z = f16 hit t,
  // w = bit 0 lit | bit 1 view model | bits 8-15 roughness u8.
  let b_diff = dn_alpha_bits(c.a);
  let shade_oct = (vec2<f32>(f32(b_diff & 31u), f32((b_diff >> 5u) & 31u)) / 31.0) * 2.0 - vec2<f32>(1.0);
  let n_shade = dn_dir_hit_to_cam(dn_oct_decode(shade_oct), s.rot, s.flip);
  let rough_u8 = u32(round(clamp(rough, 0.0, 1.0) * 255.0));
  let kw = 1u | select(0u, 2u, s.vm) | (rough_u8 << 8u);

  out.hist_diff = vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(DN_F16_MAX)), out_len);
  out.moments = vec4<f32>(clamp(out_mx, 0.0, DN_MOMENT_LUMA_MAX), min(max(out_my, 0.0), DN_F16_MAX), out_mz, out_mw);
  out.hist_spec = vec4<f32>(clamp(out_s_rgb, vec3<f32>(0.0), vec3<f32>(DN_F16_MAX)), out_s_len);
  out.key = vec4<u32>(dn_pack_oct8(s.n), dn_pack_oct8(n_shade), dn_pack_f16(s.t), kw);
  return out;
}

struct DnAtrousOut {
  @location(0) diff: vec4<f32>,
  @location(1) spec: vec4<f32>,
  @location(2) var_lv: vec2<f32>,
}

struct DnAtrousFirstOut {
  @location(0) diff: vec4<f32>,
  @location(1) spec: vec4<f32>,
  @location(2) var_lv: vec2<f32>,
  @location(3) feedback: vec4<f32>,
}

// Iteration 0 a-trous pass: extracts f16-cancellation-safe variance from temporal moments,
// fills short-history pixels from spatial variance, pre-filters stop variance across the 3x3
// geometric footprint, filters diffuse/visibility/rough-specular, and emits history feedback.
@fragment
fn fs_dn_atrous_first(@builtin(position) frag: vec4<f32>) -> DnAtrousFirstOut {
  let ip = vec2<i32>(frag.xy);
  var o: DnAtrousFirstOut;
  o.diff = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  o.spec = vec4<f32>(0.0);
  o.var_lv = vec2<f32>(0.0);
  o.feedback = vec4<f32>(0.0);

  let kp = textureLoad(t_key, ip, 0);
  if ((kp.w & 1u) == 0u) {
    return o;
  }

  let step = i32(dn_pass.step.x);
  let cur_w = i32(dn.sizes.x);
  let cur_h = i32(dn.sizes.y);

  let inv_sz = vec2<f32>(1.0 / max(dn_frame.res_info.x, 1.0), 1.0 / max(dn_frame.res_info.y, 1.0));
  let cam_fwd = dn_frame.cam_fwd_aspect.xyz;
  let cam_r_s = dn_frame.cam_right_jx.xyz * (dn_frame.cam_fwd_aspect.w * dn_frame.cam_pos_tan.w);
  let cam_u_s = dn_frame.cam_up_jy.xyz * dn_frame.cam_pos_tan.w;
  let jit = vec2<f32>(dn_frame.cam_right_jx.w, dn_frame.cam_up_jy.w);

  let np = dn_unpack_oct8(kp.x);
  let nsp = dn_unpack_oct8(kp.y);
  let tp = dn_unpack_f16(kp.z);
  let vmp = (kp.w & 2u) != 0u;
  let rp = f32((kp.w >> 8u) & 255u) / 255.0;
  let dir_p = dn_primary_dir_fast(vec2<f32>(ip) + vec2<f32>(0.5), inv_sz, cam_fwd, cam_r_s, cam_u_s, jit);
  let dp_dot_np = dot(dir_p, np) * tp;
  let fp = dn_footprint(tp);
  let inv_plane_ln2 = DN_LOG2_E / (dn.filter1.w * fp * f32(step) + 1.0e-4);

  let in_d_p = textureLoad(t_in_diff, ip, 0);
  let dp = in_d_p.rgb;
  let lenp = in_d_p.a;
  let lp = dot(dp, DN_LUMA);
  let sp_in = textureLoad(t_in_spec, ip, 0);
  let lsp = dot(sp_in.rgb, DN_LUMA);
  let spec_min_r = dn.filter2.x;
  let filter_spec = rp >= spec_min_r && f32(step) <= dn_spec_max_step(rp);

  let mp = textureLoad(t_moments, ip, 0);
  let vp = mp.z;

  // Store the 8 neighbour geometric weights in two vec4 registers (zero local arrays).
  var gw0 = vec4<f32>(0.0);
  var gw1 = vec4<f32>(0.0);

  let h_c = 0.25;
  let c_short = lenp < dn.filter2.w;
  var c_vl = 0.0;
  var c_vv = 0.0;
  if (!c_short) {
    let f16_floor_l = 2.0e-3 * mp.x * mp.x;
    let f16_floor_v = 2.0e-3 * mp.z * mp.z;
    c_vl = max(mp.y - mp.x * mp.x - f16_floor_l, 0.0);
    c_vv = select(0.0, max(mp.w - mp.z * mp.z - f16_floor_v, 0.0), (vp >= 0.0));
  }

  var pf_l_long = select(h_c * c_vl, 0.0, c_short);
  var pf_v_long = select(select(0.0, h_c * c_vv, (vp >= 0.0)), 0.0, c_short);
  var sum_gw_short = select(0.0, h_c, c_short);
  var sum_gw_v_short = select(0.0, select(0.0, h_c, (vp >= 0.0)), c_short);
  var any_short = c_short;

  var sum_gw = h_c;
  var sum_gl = h_c * lp;
  var sum_gl2 = h_c * lp * lp;
  var sum_gw_v = select(0.0, h_c, (vp >= 0.0));
  var sum_gv = select(0.0, h_c * vp, (vp >= 0.0));
  var sum_gv2 = select(0.0, h_c * vp * vp, (vp >= 0.0));
  var sum_s_delta = vec3<f32>(0.0);
  var sum_ws = h_c;

  for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
    let hy = select(0.25, 0.5, (oy == 0));
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
      if (ox == 0 && oy == 0) {
        continue;
      }
      let q = ip + vec2<i32>(ox * step, oy * step);
      if (q.x < 0 || q.y < 0 || q.x >= cur_w || q.y >= cur_h) {
        continue;
      }

      let kq = textureLoad(t_key, q, 0);
      if ((kq.w & 1u) == 0u || ((kq.w & 2u) != 0u) != vmp) {
        continue;
      }

      let nq = dn_unpack_oct8(kq.x);
      let nsq = dn_unpack_oct8(kq.y);
      let dg = dot(nq, np);
      let ds = dot(nsq, nsp);
      if (dg <= 0.0 || ds <= 0.0) {
        continue;
      }

      let tq = dn_unpack_f16(kq.z);
      let dq = dn_primary_dir_fast(vec2<f32>(q) + vec2<f32>(0.5), inv_sz, cam_fwd, cam_r_s, cam_u_s, jit);
      let plane_dist = abs(dot(dq, np) * tq - dp_dot_np);
      let geom_log2 = -plane_dist * inv_plane_ln2 + log2(dg) * dn.filter1.y + log2(ds) * dn.filter1.z;
      if (geom_log2 < -24.0) {
        continue;
      }

      let hx = select(0.25, 0.5, (ox == 0));
      let gw = hx * hy * exp2(geom_log2);
      let idx = u32((oy + 1) * 3 + (ox + 1));
      let s_idx = select(idx, idx - 1u, idx > 4u);
      switch s_idx {
        case 0u: { gw0.x = gw; }
        case 1u: { gw0.y = gw; }
        case 2u: { gw0.z = gw; }
        case 3u: { gw0.w = gw; }
        case 4u: { gw1.x = gw; }
        case 5u: { gw1.y = gw; }
        case 6u: { gw1.z = gw; }
        default: { gw1.w = gw; }
      }

      if (filter_spec) {
        let rq = f32((kq.w >> 8u) & 255u) / 255.0;
        if (rq >= spec_min_r) {
          let sq = textureLoad(t_in_spec, q, 0).rgb;
          let lsq = dot(sq, DN_LUMA);
          let w_r = exp(-abs(rq - rp) / DN_SPEC_ROUGH_SIGMA);
          let w_ls = exp(-abs(lsq - lsp) / (dn.filter2.z * max(max(lsq, lsp), 1.0e-4)));
          let ws = gw * w_r * w_ls;
          sum_s_delta = sum_s_delta + ws * (sq - sp_in.rgb);
          sum_ws = sum_ws + ws;
        }
      }

      let dq_raw = textureLoad(t_in_diff, q, 0);
      let mq = textureLoad(t_moments, q, 0);
      let lq = dot(dq_raw.rgb, DN_LUMA);
      let q_vis = mq.z >= 0.0;

      if (dq_raw.a >= dn.filter2.w) {
        let f16_floor_l = 2.0e-3 * mq.x * mq.x;
        let f16_floor_v = 2.0e-3 * mq.z * mq.z;
        let vl = max(mq.y - mq.x * mq.x - f16_floor_l, 0.0);
        pf_l_long = pf_l_long + gw * vl;
        if (q_vis) {
          let vv = max(mq.w - mq.z * mq.z - f16_floor_v, 0.0);
          pf_v_long = pf_v_long + gw * vv;
        }
      } else {
        any_short = true;
        sum_gw_short = sum_gw_short + gw;
        if (q_vis) {
          sum_gw_v_short = sum_gw_v_short + gw;
        }
      }

      sum_gw = sum_gw + gw;
      sum_gl = sum_gl + gw * lq;
      sum_gl2 = sum_gl2 + gw * lq * lq;
      if (q_vis) {
        sum_gw_v = sum_gw_v + gw;
        sum_gv = sum_gv + gw * mq.z;
        sum_gv2 = sum_gv2 + gw * mq.z * mq.z;
      }
    }
  }

  var sp_var_l = 0.0;
  var sp_var_v = 0.0;
  if (any_short) {
    let inv_gw = 1.0 / max(sum_gw, 1.0e-6);
    let mean_l = sum_gl * inv_gw;
    let boost = max(dn.filter2.w / max(lenp, 1.0), 1.0);
    sp_var_l = max(sum_gl2 * inv_gw - mean_l * mean_l, 0.0) * boost;
    if (sum_gw_v > 0.0) {
      let inv_gw_v = 1.0 / sum_gw_v;
      let mean_v = sum_gv * inv_gw_v;
      sp_var_v = max(sum_gv2 * inv_gw_v - mean_v * mean_v, 0.0) * boost;
    }
  }

  let stop_var_l = (pf_l_long + sum_gw_short * sp_var_l) / max(sum_gw, 1.0e-6);
  let stop_var_v = select(0.0, (pf_v_long + sum_gw_v_short * sp_var_v) / max(sum_gw_v, 1.0e-6), (sum_gw_v > 0.0));

  let sl = dn.filter1.x * sqrt(max(stop_var_l, 0.0)) + 1.0e-6;
  let sv = dn.filter2.y * sqrt(max(stop_var_v, 0.0)) + 1.0e-4;

  let vp_known = vp >= 0.0;
  let c_var_l = select(c_vl, sp_var_l, c_short);
  let c_var_v = select(c_vv, sp_var_v, c_short);
  var sum_d_delta = vec3<f32>(0.0);
  var sum_wd = h_c;
  var sum_wd2_v = h_c * h_c * c_var_l;
  var sum_v = 0.0;
  var sum_wv = select(0.0, h_c, vp_known);
  var sum_wv2_v = select(0.0, h_c * h_c * c_var_v, vp_known);

  for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
      if (ox == 0 && oy == 0) {
        continue;
      }
      let idx = u32((oy + 1) * 3 + (ox + 1));
      let s_idx = select(idx, idx - 1u, idx > 4u);
      var gw = 0.0;
      switch s_idx {
        case 0u: { gw = gw0.x; }
        case 1u: { gw = gw0.y; }
        case 2u: { gw = gw0.z; }
        case 3u: { gw = gw0.w; }
        case 4u: { gw = gw1.x; }
        case 5u: { gw = gw1.y; }
        case 6u: { gw = gw1.z; }
        default: { gw = gw1.w; }
      }
      if (gw <= 0.0) {
        continue;
      }

      let q = ip + vec2<i32>(ox * step, oy * step);
      let dq_raw = textureLoad(t_in_diff, q, 0);
      let mq = textureLoad(t_moments, q, 0);
      var vl = sp_var_l;
      var vv = sp_var_v;
      if (dq_raw.a >= dn.filter2.w) {
        let f16_floor_l = 2.0e-3 * mq.x * mq.x;
        let f16_floor_v = 2.0e-3 * mq.z * mq.z;
        vl = max(mq.y - mq.x * mq.x - f16_floor_l, 0.0);
        vv = select(0.0, max(mq.w - mq.z * mq.z - f16_floor_v, 0.0), (mq.z >= 0.0));
      }

      let lq = dot(dq_raw.rgb, DN_LUMA);
      let wd = gw * exp(-abs(lq - lp) / sl);
      sum_d_delta = sum_d_delta + wd * (dq_raw.rgb - dp);
      sum_wd = sum_wd + wd;
      sum_wd2_v = sum_wd2_v + wd * wd * vl;

      let vq = mq.z;
      if (vq >= 0.0) {
        let wv_stop = select(1.0, exp(-abs(vq - vp) / sv), vp_known);
        let wv = gw * wv_stop;
        sum_v = sum_v + wv * select(vq, vq - vp, vp_known);
        sum_wv = sum_wv + wv;
        sum_wv2_v = sum_wv2_v + wv * wv * vv;
      }
    }
  }

  let out_d_rgb = clamp(dp + sum_d_delta / max(sum_wd, 1.0e-6), vec3<f32>(0.0), vec3<f32>(DN_F16_MAX));
  let v_filtered = select(sum_v / max(sum_wv, 1.0e-6), vp + sum_v / max(sum_wv, 1.0e-6), vp_known);
  let out_d_a = select(clamp(v_filtered, 0.0, 1.0), -1.0, (sum_wv <= 0.0));
  let out_var_l = min(sum_wd2_v / max(sum_wd * sum_wd, 1.0e-12), DN_F16_MAX);
  let out_var_v = select(min(sum_wv2_v / max(sum_wv * sum_wv, 1.0e-12), DN_F16_MAX), 0.0, (sum_wv <= 0.0));

  o.diff = vec4<f32>(out_d_rgb, out_d_a);
  if (filter_spec) {
    let out_s_rgb = clamp(sp_in.rgb + sum_s_delta / max(sum_ws, 1.0e-6), vec3<f32>(0.0), vec3<f32>(DN_F16_MAX));
    o.spec = vec4<f32>(out_s_rgb, sp_in.a);
  } else {
    o.spec = sp_in;
  }
  o.var_lv = vec2<f32>(out_var_l, out_var_v);
  o.feedback = vec4<f32>(out_d_rgb, lenp);
  return o;
}

// Subsequent a-trous passes (step 2, 4): variance stop comes directly from `t_in_var[ip]`,
// so the entire 3x3 filter streams in one pass with zero local private arrays.
@fragment
fn fs_dn_atrous(@builtin(position) frag: vec4<f32>) -> DnAtrousOut {
  let ip = vec2<i32>(frag.xy);
  var o: DnAtrousOut;
  o.diff = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  o.spec = vec4<f32>(0.0);
  o.var_lv = vec2<f32>(0.0);

  let kp = textureLoad(t_key, ip, 0);
  if ((kp.w & 1u) == 0u) {
    return o;
  }

  let step = i32(dn_pass.step.x);
  let cur_w = i32(dn.sizes.x);
  let cur_h = i32(dn.sizes.y);

  let inv_sz = vec2<f32>(1.0 / max(dn_frame.res_info.x, 1.0), 1.0 / max(dn_frame.res_info.y, 1.0));
  let cam_fwd = dn_frame.cam_fwd_aspect.xyz;
  let cam_r_s = dn_frame.cam_right_jx.xyz * (dn_frame.cam_fwd_aspect.w * dn_frame.cam_pos_tan.w);
  let cam_u_s = dn_frame.cam_up_jy.xyz * dn_frame.cam_pos_tan.w;
  let jit = vec2<f32>(dn_frame.cam_right_jx.w, dn_frame.cam_up_jy.w);

  let np = dn_unpack_oct8(kp.x);
  let nsp = dn_unpack_oct8(kp.y);
  let tp = dn_unpack_f16(kp.z);
  let vmp = (kp.w & 2u) != 0u;
  let rp = f32((kp.w >> 8u) & 255u) / 255.0;
  let dir_p = dn_primary_dir_fast(vec2<f32>(ip) + vec2<f32>(0.5), inv_sz, cam_fwd, cam_r_s, cam_u_s, jit);
  let dp_dot_np = dot(dir_p, np) * tp;
  let fp = dn_footprint(tp);
  let inv_plane_ln2 = DN_LOG2_E / (dn.filter1.w * fp * f32(step) + 1.0e-4);

  let in_d_p = textureLoad(t_in_diff, ip, 0);
  let dp = in_d_p.rgb;
  let vp = in_d_p.a;
  let vp_known = vp >= 0.0;
  let lp = dot(dp, DN_LUMA);
  let sp_in = textureLoad(t_in_spec, ip, 0);
  let lsp = dot(sp_in.rgb, DN_LUMA);
  let spec_min_r = dn.filter2.x;
  let filter_spec = rp >= spec_min_r && f32(step) <= dn_spec_max_step(rp);

  let var_p = max(textureLoad(t_in_var, ip, 0).xy, vec2<f32>(0.0));
  let sl = dn.filter1.x * sqrt(var_p.x) + 1.0e-6;
  let sv = dn.filter2.y * sqrt(var_p.y) + 1.0e-4;

  let h_c = 0.25;
  var sum_d_delta = vec3<f32>(0.0);
  var sum_wd = h_c;
  var sum_wd2_v = h_c * h_c * var_p.x;
  var sum_v = 0.0;
  var sum_wv = select(0.0, h_c, vp_known);
  var sum_wv2_v = select(0.0, h_c * h_c * var_p.y, vp_known);
  var sum_s_delta = vec3<f32>(0.0);
  var sum_ws = h_c;

  for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
    let hy = select(0.25, 0.5, (oy == 0));
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
      if (ox == 0 && oy == 0) {
        continue;
      }
      let q = ip + vec2<i32>(ox * step, oy * step);
      if (q.x < 0 || q.y < 0 || q.x >= cur_w || q.y >= cur_h) {
        continue;
      }

      let kq = textureLoad(t_key, q, 0);
      if ((kq.w & 1u) == 0u || ((kq.w & 2u) != 0u) != vmp) {
        continue;
      }

      let nq = dn_unpack_oct8(kq.x);
      let nsq = dn_unpack_oct8(kq.y);
      let dg = dot(nq, np);
      let ds = dot(nsq, nsp);
      if (dg <= 0.0 || ds <= 0.0) {
        continue;
      }

      let tq = dn_unpack_f16(kq.z);
      let dq = dn_primary_dir_fast(vec2<f32>(q) + vec2<f32>(0.5), inv_sz, cam_fwd, cam_r_s, cam_u_s, jit);
      let plane_dist = abs(dot(dq, np) * tq - dp_dot_np);
      let geom_log2 = -plane_dist * inv_plane_ln2 + log2(dg) * dn.filter1.y + log2(ds) * dn.filter1.z;
      if (geom_log2 < -24.0) {
        continue;
      }

      let hx = select(0.25, 0.5, (ox == 0));
      let gw = hx * hy * exp2(geom_log2);

      if (filter_spec) {
        let rq = f32((kq.w >> 8u) & 255u) / 255.0;
        if (rq >= spec_min_r) {
          let sq = textureLoad(t_in_spec, q, 0).rgb;
          let lsq = dot(sq, DN_LUMA);
          let w_r = exp(-abs(rq - rp) / DN_SPEC_ROUGH_SIGMA);
          let w_ls = exp(-abs(lsq - lsp) / (dn.filter2.z * max(max(lsq, lsp), 1.0e-4)));
          let ws = gw * w_r * w_ls;
          sum_s_delta = sum_s_delta + ws * (sq - sp_in.rgb);
          sum_ws = sum_ws + ws;
        }
      }

      let dq_raw = textureLoad(t_in_diff, q, 0);
      let vq_var = max(textureLoad(t_in_var, q, 0).xy, vec2<f32>(0.0));
      let lq = dot(dq_raw.rgb, DN_LUMA);
      let wd = gw * exp(-abs(lq - lp) / sl);
      sum_d_delta = sum_d_delta + wd * (dq_raw.rgb - dp);
      sum_wd = sum_wd + wd;
      sum_wd2_v = sum_wd2_v + wd * wd * vq_var.x;

      let vq = dq_raw.a;
      if (vq >= 0.0) {
        let wv_stop = select(1.0, exp(-abs(vq - vp) / sv), vp_known);
        let wv = gw * wv_stop;
        sum_v = sum_v + wv * select(vq, vq - vp, vp_known);
        sum_wv = sum_wv + wv;
        sum_wv2_v = sum_wv2_v + wv * wv * vq_var.y;
      }
    }
  }

  let out_d_rgb = clamp(dp + sum_d_delta / max(sum_wd, 1.0e-6), vec3<f32>(0.0), vec3<f32>(DN_F16_MAX));
  let v_filtered = select(sum_v / max(sum_wv, 1.0e-6), vp + sum_v / max(sum_wv, 1.0e-6), vp_known);
  let out_d_a = select(clamp(v_filtered, 0.0, 1.0), -1.0, (sum_wv <= 0.0));
  let out_var_l = min(sum_wd2_v / max(sum_wd * sum_wd, 1.0e-12), DN_F16_MAX);
  let out_var_v = select(min(sum_wv2_v / max(sum_wv * sum_wv, 1.0e-12), DN_F16_MAX), 0.0, (sum_wv <= 0.0));

  o.diff = vec4<f32>(out_d_rgb, out_d_a);
  if (filter_spec) {
    let out_s_rgb = clamp(sp_in.rgb + sum_s_delta / max(sum_ws, 1.0e-6), vec3<f32>(0.0), vec3<f32>(DN_F16_MAX));
    o.spec = vec4<f32>(out_s_rgb, sp_in.a);
  } else {
    o.spec = sp_in;
  }
  o.var_lv = vec2<f32>(out_var_l, out_var_v);
  return o;
}
