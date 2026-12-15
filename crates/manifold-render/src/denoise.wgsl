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

const DN_VIEW_MODEL_MOTION: f32 = -16.0;
const DN_NORMAL_COS: f32 = 0.9;
const DN_PLANE_TOL_PX: f32 = 2.0;
const DN_PLANE_TOL_ABS: f32 = 0.002;
const DN_MIN_WEIGHT: f32 = 1.0e-3;

fn dn_oct_decode(p: vec2<f32>) -> vec3<f32> {
  let nz = 1.0 - abs(p.x) - abs(p.y);
  var n = vec3<f32>(p.x, p.y, nz);
  if (nz < 0.0) {
    n.x = (1.0 - abs(p.y)) * select(-1.0, 1.0, (p.x >= 0.0));
    n.y = (1.0 - abs(p.x)) * select(-1.0, 1.0, (p.y >= 0.0));
  }
  return normalize(n);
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

struct DnSurface {
  x: vec3<f32>,
  n: vec3<f32>,
  t: f32,
  lit: bool,
  vm: bool,
  nl: vec3<f32>,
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

  let rw = max(dn_frame.res_info.x, 1.0);
  let rh = max(dn_frame.res_info.y, 1.0);
  let sample_px = vec2<f32>(ip) + vec2<f32>(0.5) + vec2<f32>(dn_frame.cam_right_jx.w, dn_frame.cam_up_jy.w);
  let ndc_x = (sample_px.x / rw) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sample_px.y / rh) * 2.0;
  let dir = normalize(
    dn_frame.cam_fwd_aspect.xyz
    + (dn_frame.cam_right_jx.xyz * (ndc_x * dn_frame.cam_fwd_aspect.w) + dn_frame.cam_up_jy.xyz * ndc_y)
      * dn_frame.cam_pos_tan.w
  );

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
        acc_w.x = bw.x;
      } else if (k == 1u) {
        acc_w.y = bw.y;
      } else if (k == 2u) {
        acc_w.z = bw.z;
      } else {
        acc_w.w = bw.w;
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
  let s = dn_current_surface(ip);
  let r = dn_reproject(ip, s, s.x);

  let raw_diff = textureLoad(t_raw_diff, ip, 0);
  let sun_term = textureLoad(t_sun_term, ip, 0);
  let raw_spec = textureLoad(t_raw_spec, ip, 0);

  let w_sum = select(0.0, dot(r.w, vec4<f32>(1.0)), r.ok);
  let mask_f = select(0.0, f32(r.mask), r.ok);

  var out: DnCaptureOut;
  out.reproj = vec4<f32>(r.prev_px, w_sum, mask_f);
  out.raw_diff = vec4<f32>(raw_diff.rgb, sun_term.a);
  out.raw_spec = raw_spec;
  return out;
}
