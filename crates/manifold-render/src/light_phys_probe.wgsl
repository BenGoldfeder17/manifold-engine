// Physical indirect diffuse probe lookup, geometry, validity, and debug display.

const PROBES_PER_CELL: u32 = 16u;
const PROBE_BLOCK_W: u32 = 16u;
const PROBE_BLOCK_H: u32 = 5u;
const PROBE_FLOOR_OFFSET: f32 = 0.15;
const PROBE_TOP_DEFAULT: f32 = 6.0;
const PROBE_SH_Y0: f32 = 0.282095; // Y_00
const PROBE_SH_Y1: f32 = 0.488603; // Y_1 = PROBE_SH_Y1 * (x, y, z)
const PROBE_BACKFACE_MAX: f32 = 0.3;
const PROBE_NORMAL_BIAS: f32 = 0.05;          // cells, along the shading normal
const PROBE_EDGE_BLEND: f32 = 0.25;           // cells from an edge where the neighbour blends in
const PROBE_MIN_WEIGHT: f32 = 1.0e-3;
const PROBE_VIS_SOFTNESS_DEFAULT: f32 = 0.08; // used when env.probe.z is 0
const PROBE_VIS_AXIS_SCALE: f32 = 0.85;       // plane foreshortening compensation for per-axis wall test

struct ProbeShAccum {
  sh_r: vec4<f32>,
  sh_g: vec4<f32>,
  sh_b: vec4<f32>,
  w: f32,
}

struct ProbeIndirect {
  irr: vec3<f32>,
  rad: vec3<f32>,
  valid: bool,
}

// Atlas width in cells, from the bound texture (never from EnvUniforms, which lags one frame
// after a level change); the 1x1 dummy gives capacity 0, so every lookup falls back.
fn probe_atlas_width_cells() -> u32 {
  return max(textureDimensions(t_probe_atlas).x / PROBE_BLOCK_W, 1u);
}

// Cells that have a block (0 for a texture smaller than one block, e.g. the 1x1 dummy). It may
// exceed the world's cell count (the last block row is partly used); never less than the layout's
// capacity.
fn probe_capacity() -> u32 {
  let d = textureDimensions(t_probe_atlas);
  if (d.x < PROBE_BLOCK_W || d.y < PROBE_BLOCK_H) { return 0u; }
  return (d.x / PROBE_BLOCK_W) * (d.y / PROBE_BLOCK_H);
}

fn probe_texel(cell: u32, probe: u32, kind: u32) -> vec2<i32> {
  let w = probe_atlas_width_cells();
  return vec2<i32>(i32((cell % w) * PROBE_BLOCK_W + probe), i32((cell / w) * PROBE_BLOCK_H + kind));
}

fn probe_top() -> f32 {
  return select(PROBE_TOP_DEFAULT, env.probe.w, (env.probe.w > 0.0));
}

fn probe_pos(c: Cell, probe: u32) -> vec3<f32> {
  let ix = probe & 1u;
  let iy = (probe >> 1u) & 1u;
  let layer = (probe >> 2u) & 3u;
  let xy = vec2<f32>(0.25 + 0.5 * f32(ix), 0.25 + 0.5 * f32(iy));
  let zf = plane_at(c.floor, xy);
  let zc = plane_at(c.ceil, xy);
  var lo = zf + PROBE_FLOOR_OFFSET;
  var hi = min(zc - PROBE_FLOOR_OFFSET, zf + probe_top());
  if (hi < lo) {
    let mid = 0.5 * (zf + zc);
    lo = mid;
    hi = mid;
  }
  let z = lo + (hi - lo) * f32(layer) / 3.0;
  return vec3<f32>(xy, z);
}

// vis1 = the probe's kind-4 texel (dist +z, dist -z, back-face fraction, has data).
fn probe_is_valid(vis1: vec4<f32>) -> bool {
  return vis1.w > 0.5 && vis1.z <= PROBE_BACKFACE_MAX;
}

fn probe_sh_irradiance_ch(sh: vec4<f32>, n: vec3<f32>) -> f32 {
  let e = (PI * PROBE_SH_Y0 * sh.x + (2.0 * PI / 3.0) * PROBE_SH_Y1 * dot(sh.yzw, n)) / PROBE_SCALE;
  return max(e, 0.0);
}

// Incoming L1 SH radiance (cd/m2) in unit direction `w` for one channel, clamped >= 0.
// Matches `probe_sh_irradiance_ch`: integrating `L_probe(w) * (n.w)` over the hemisphere
// around `n` yields `E_probe(n)` identically for non-negative L1 lobes.
fn probe_sh_radiance_ch(sh: vec4<f32>, w: vec3<f32>) -> f32 {
  let l = (PROBE_SH_Y0 * sh.x + PROBE_SH_Y1 * dot(sh.yzw, w)) / PROBE_SCALE;
  return max(l, 0.0);
}

// Rough specular L1 SH radiance (cd/m2) along reflection direction `w` with roughness-dependent
// L1 lobe convolution factor `k1` in [2/3, 1]. Constant radiance `L0` evaluates identically to `L0`.
fn probe_sh_spec_radiance_ch(sh: vec4<f32>, w: vec3<f32>, k1: f32) -> f32 {
  let l = (PROBE_SH_Y0 * sh.x + k1 * PROBE_SH_Y1 * dot(sh.yzw, w)) / PROBE_SCALE;
  return max(l, 0.0);
}

// Irradiance (lux) at normal n of one probe, from its three SH texels.
fn probe_irradiance(cell: u32, probe: u32, n: vec3<f32>) -> vec3<f32> {
  let base = probe_texel(cell, probe, 0u);
  let sh_r = textureLoad(t_probe_atlas, base, 0);
  let sh_g = textureLoad(t_probe_atlas, vec2<i32>(base.x, base.y + 1), 0);
  let sh_b = textureLoad(t_probe_atlas, vec2<i32>(base.x, base.y + 2), 0);
  return vec3<f32>(
    probe_sh_irradiance_ch(sh_r, n),
    probe_sh_irradiance_ch(sh_g, n),
    probe_sh_irradiance_ch(sh_b, n),
  );
}

// Incoming radiance (cd/m2) in direction `w` of one probe, from its three SH texels.
fn probe_radiance(cell: u32, probe: u32, w: vec3<f32>) -> vec3<f32> {
  let base = probe_texel(cell, probe, 0u);
  let sh_r = textureLoad(t_probe_atlas, base, 0);
  let sh_g = textureLoad(t_probe_atlas, vec2<i32>(base.x, base.y + 1), 0);
  let sh_b = textureLoad(t_probe_atlas, vec2<i32>(base.x, base.y + 2), 0);
  return vec3<f32>(
    probe_sh_radiance_ch(sh_r, w),
    probe_sh_radiance_ch(sh_g, w),
    probe_sh_radiance_ch(sh_b, w),
  );
}

// Transform L1 SH coefficients from neighbour cell `to`'s chart back into `cell`'s chart across
// portal `(e -> e2, fl)`. Since `cross_dir(e, e2, fl, .)` is an orthogonal 2x2 matrix M, its
// transpose is `cross_dir(e2, e, fl, .)`, preserving dot(sh_to.yzw, M*v) == dot(M^T*sh_to.yzw, v).
fn probe_sh_from_neighbor(sh: vec4<f32>, e: u32, e2: u32, fl: bool) -> vec4<f32> {
  let xy = cross_dir(e2, e, fl, sh.yz);
  return vec4<f32>(sh.x, xy.x, xy.y, sh.w);
}

fn probe_eval_sh_irradiance(sh: ProbeShAccum, n: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    probe_sh_irradiance_ch(sh.sh_r, n),
    probe_sh_irradiance_ch(sh.sh_g, n),
    probe_sh_irradiance_ch(sh.sh_b, n),
  );
}

fn probe_eval_sh_radiance(sh: ProbeShAccum, w: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    probe_sh_radiance_ch(sh.sh_r, w),
    probe_sh_radiance_ch(sh.sh_g, w),
    probe_sh_radiance_ch(sh.sh_b, w),
  );
}

fn probe_eval_sh_spec(sh: ProbeShAccum, r_dir: vec3<f32>, k1: f32) -> vec3<f32> {
  return vec3<f32>(
    probe_sh_spec_radiance_ch(sh.sh_r, r_dir, k1),
    probe_sh_spec_radiance_ch(sh.sh_g, r_dir, k1),
    probe_sh_spec_radiance_ch(sh.sh_b, r_dir, k1),
  );
}

// Fallback irradiance fill before probes exist or when no valid probe covers a cell.
fn probe_fill_irradiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
}

// Unified weighted L1 SH accumulation over `cell`'s 2x2x4 probe grid around `q` (cell chart).
fn probe_cell_sh(cell: u32, q: vec3<f32>, n: vec3<f32>, strict: bool) -> ProbeShAccum {
  let c = cells[cell];
  let tx = clamp((q.x - 0.25) * 2.0, 0.0, 1.0);
  let ty = clamp((q.y - 0.25) * 2.0, 0.0, 1.0);
  let top = probe_top();
  let soft = select(PROBE_VIS_SOFTNESS_DEFAULT, env.probe.z, (env.probe.z > 0.0));
  let base = probe_texel(cell, 0u, 0u);
  var acc = ProbeShAccum(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), 0.0);

  for (var col: u32 = 0u; col < 4u; col = col + 1u) {
    let ix = col & 1u;
    let iy = col >> 1u;
    let wxy = select(1.0 - tx, tx, ix == 1u) * select(1.0 - ty, ty, iy == 1u);
    if (wxy <= 0.0) { continue; }
    let xy = vec2<f32>(0.25 + 0.5 * f32(ix), 0.25 + 0.5 * f32(iy));
    let zf = plane_at(c.floor, xy);
    let zc = plane_at(c.ceil, xy);
    var lo = zf + PROBE_FLOOR_OFFSET;
    var hi = min(zc - PROBE_FLOOR_OFFSET, zf + top);
    if (hi < lo) {
      let mid = 0.5 * (zf + zc);
      lo = mid;
      hi = mid;
    }
    let dz_span = hi - lo;
    let tz = select(0.0, clamp((q.z - lo) / max(dz_span, 1.0e-4) * 3.0, 0.0, 3.0), (dz_span > 1.0e-4));
    let k0 = min(u32(floor(tz)), 2u);
    let fz = tz - f32(k0);

    for (var kk: u32 = 0u; kk < 2u; kk = kk + 1u) {
      let wz = select(1.0 - fz, fz, kk == 1u);
      if (wz <= 0.0) { continue; }
      let layer = k0 + kk;
      let px = base.x + i32(col + 4u * layer);
      let vis1 = textureLoad(t_probe_atlas, vec2<i32>(px, base.y + 4), 0);
      if (!probe_is_valid(vis1)) { continue; }
      var w = wxy * wz;
      if (strict) {
        let vis0 = textureLoad(t_probe_atlas, vec2<i32>(px, base.y + 3), 0);
        let pp = vec3<f32>(xy, lo + dz_span * f32(layer) / 3.0);
        let diff = q - pp;
        let r2 = dot(diff, diff);
        let inv_r = inverseSqrt(max(r2, 1.0e-8));
        let r = r2 * inv_r;
        let d = diff * inv_r;
        let bf_t = (dot(-d, n) + 1.0) * 0.5;
        w = w * (bf_t * bf_t + 0.05);
        if (r2 > 1.0e-8) {
          let vis_lim = vec3<f32>(
            select(vis0.y, vis0.x, (diff.x > 0.0)),
            select(vis0.w, vis0.z, (diff.y > 0.0)),
            select(vis1.y, vis1.x, (diff.z > 0.0)),
          );
          let mean_d = dot(d * d, vis_lim);
          let axis_ex = abs(diff) - vis_lim * PROBE_VIS_AXIS_SCALE;
          let excess = max(r - mean_d, max(axis_ex.x, max(axis_ex.y, axis_ex.z)));
          w = w * (1.0 - smoothstep(0.0, soft, excess));
        }
      }
      if (w > 0.0) {
        let sh_r = textureLoad(t_probe_atlas, vec2<i32>(px, base.y), 0);
        let sh_g = textureLoad(t_probe_atlas, vec2<i32>(px, base.y + 1), 0);
        let sh_b = textureLoad(t_probe_atlas, vec2<i32>(px, base.y + 2), 0);
        acc.sh_r = acc.sh_r + w * sh_r;
        acc.sh_g = acc.sh_g + w * sh_g;
        acc.sh_b = acc.sh_b + w * sh_b;
        acc.w = acc.w + w;
      }
    }
  }
  return acc;
}

// Unified probe-atlas L1 SH lookup (strict visibility jointly across own cell and optional open
// portal neighbours, falling back to loose on the own cell only if total strict weight < threshold).
// Returns normalized L1 SH in `cell`'s chart (`w == 0` when no valid probe covers `(cell, pos)`).
fn probe_atlas_sh(cell: u32, pos: vec3<f32>, n: vec3<f32>, edge_blend: bool) -> ProbeShAccum {
  let zero = ProbeShAccum(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), 0.0);
  let cap = probe_capacity();
  if (cell >= u.counts.y || cell >= cap || (env.probe_grid.w & 1u) == 0u) {
    return zero;
  }
  let c = cells[cell];
  let q = pos + n * PROBE_NORMAL_BIAS;
  let max_slots = select(1u, 5u, edge_blend);

  var sum_r = vec4<f32>(0.0);
  var sum_g = vec4<f32>(0.0);
  var sum_b = vec4<f32>(0.0);
  var wsum = 0.0;

  for (var pass_i: u32 = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
    let strict = pass_i == 0u;
    let slots = select(1u, max_slots, strict);
    for (var slot: u32 = 0u; slot < slots; slot = slot + 1u) {
      var cur_cell = cell;
      var cur_q = q;
      var cur_n = n;
      var we = 1.0;
      var e_out = 0u;
      var e_in = 0u;
      var fl = false;
      if (slot > 0u) {
        let e = slot - 1u;
        let de = max(edge_coords(e, q.xy).x, 0.0);
        if (de >= PROBE_EDGE_BLEND) { continue; }
        let to = c.e_to[e];
        let info = c.e_info[e];
        let k = edge_kind(info);
        if (to == NO_CELL || to >= u.counts.y || to >= cap || k == KIND_WALL || k == KIND_EXIT) { continue; }
        e_out = e;
        e_in = edge_to_edge(info);
        fl = edge_flip(info);
        cur_cell = to;
        cur_q = vec3<f32>(cross_point(e_out, e_in, fl, q.xy) + edge_n(e_in) * de, q.z + c.e_dz[e]);
        cur_n = vec3<f32>(cross_dir(e_out, e_in, fl, n.xy), n.z);
        we = 1.0 - de / PROBE_EDGE_BLEND;
      }
      let a = probe_cell_sh(cur_cell, cur_q, cur_n, strict);
      if (a.w > 0.0) {
        var sr = a.sh_r;
        var sg = a.sh_g;
        var sb = a.sh_b;
        if (slot > 0u) {
          sr = probe_sh_from_neighbor(sr, e_out, e_in, fl);
          sg = probe_sh_from_neighbor(sg, e_out, e_in, fl);
          sb = probe_sh_from_neighbor(sb, e_out, e_in, fl);
        }
        sum_r = sum_r + sr * we;
        sum_g = sum_g + sg * we;
        sum_b = sum_b + sb * we;
        wsum = wsum + a.w * we;
      }
    }
    if (!strict || wsum >= PROBE_MIN_WEIGHT) {
      break;
    }
    sum_r = vec4<f32>(0.0);
    sum_g = vec4<f32>(0.0);
    sum_b = vec4<f32>(0.0);
    wsum = 0.0;
  }

  if (wsum <= 0.0) {
    return zero;
  }
  let inv_w = 1.0 / wsum;
  return ProbeShAccum(sum_r * inv_w, sum_g * inv_w, sum_b * inv_w, wsum);
}

fn indirect_diffuse_primary(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  let sh = probe_atlas_sh(cell, pos, n, true);
  if (sh.w <= 0.0) {
    return probe_fill_irradiance(cell, pos, n);
  }
  return probe_eval_sh_irradiance(sh, n);
}

// Joint evaluation of primary-hit probe irradiance E_probe(n) and incoming directional radiance
// L_probe(w_dir) from the exact same visibility-weighted L1 SH field across portals.
fn probe_indirect_and_dir(cell: u32, pos: vec3<f32>, n: vec3<f32>, w_dir: vec3<f32>) -> ProbeIndirect {
  let sh = probe_atlas_sh(cell, pos, n, true);
  if (sh.w <= 0.0) {
    let fill = probe_fill_irradiance(cell, pos, n);
    return ProbeIndirect(fill, fill / PI, false);
  }
  return ProbeIndirect(
    probe_eval_sh_irradiance(sh, n),
    probe_eval_sh_radiance(sh, w_dir),
    true,
  );
}

// Incoming L1 SH radiance L_probe(w) (cd/m2, clamped >= 0) at (cell, pos) in direction `w`.
fn probe_radiance_dir(cell: u32, pos: vec3<f32>, w: vec3<f32>) -> vec3<f32> {
  let sh = probe_atlas_sh(cell, pos, w, false);
  if (sh.w <= 0.0) {
    return probe_fill_irradiance(cell, pos, w) / PI;
  }
  return probe_eval_sh_radiance(sh, w);
}

// Rough specular probe radiance (cd/m2) at `(cell, pos)` with shading normal `n`, reflection
// direction `r_dir`, and perceptual roughness `rough` (portal-blended across open edges).
fn probe_spec_radiance_n(cell: u32, pos: vec3<f32>, n: vec3<f32>, r_dir: vec3<f32>, rough: f32) -> vec3<f32> {
  let sh = probe_atlas_sh(cell, pos, n, true);
  if (sh.w <= 0.0) {
    return probe_fill_irradiance(cell, pos, r_dir) / PI;
  }
  let k1 = mix(1.0, 2.0 / 3.0, clamp(rough * rough, 0.0, 1.0));
  return probe_eval_sh_spec(sh, r_dir, k1);
}

fn probe_spec_radiance(cell: u32, pos: vec3<f32>, r_dir: vec3<f32>, rough: f32) -> vec3<f32> {
  return probe_spec_radiance_n(cell, pos, r_dir, r_dir, rough);
}

// Secondary-hit probe irradiance (cells, meshes, and multi-bounce probe rays): single-cell probe
// lookup (no 4-neighbour portal blend, since secondary hits are already hemisphere-integrated).
// Returns 0 when probes are active but a cell has no folded data yet (preventing fake sky fill
// from leaking into sealed interiors on frame 1); falls back to `probe_fill_irradiance` when
// probe updates are disabled.
fn secondary_probe_irradiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  if ((env.probe_grid.w & 1u) == 0u) {
    return probe_fill_irradiance(cell, pos, n);
  }
  let sh = probe_atlas_sh(cell, pos, n, false);
  if (sh.w <= 0.0) {
    return vec3<f32>(0.0);
  }
  return probe_eval_sh_irradiance(sh, n);
}

// The same probes as `secondary_probe_irradiance(cell, pos, n)`, evaluated toward `-n`: with it,
// `subsurface_irradiance` splits the field into its even and directional halves.
fn secondary_probe_irradiance_back(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  if ((env.probe_grid.w & 1u) == 0u) {
    return probe_fill_irradiance(cell, pos, -n);
  }
  let sh = probe_atlas_sh(cell, pos, n, false);
  if (sh.w <= 0.0) {
    return vec3<f32>(0.0);
  }
  return probe_eval_sh_irradiance(sh, -n);
}

// Radiance (cd/m2, not pre-exposed) of DebugView::Probes at a primary hit: the hit cell's nearest
// probe, its irradiance at n over pi; blue = no data, magenta = invalid (both at mid grey after
// pre-exposure).
fn probe_debug_radiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  let grey = 0.18 / max(env.exposure.x, 1.0e-20);
  if (cell >= u.counts.y || cell >= probe_capacity()) {
    return vec3<f32>(0.0, 0.0, 1.0) * grey;
  }
  let c = cells[cell];
  let ix = select(0u, 1u, (pos.x >= 0.5));
  let iy = select(0u, 1u, (pos.y >= 0.5));
  var best_p = ix + 2u * iy;
  var best_dz = abs(probe_pos(c, best_p).z - pos.z);
  for (var layer: u32 = 1u; layer < 4u; layer = layer + 1u) {
    let p = ix + 2u * iy + 4u * layer;
    let dz = abs(probe_pos(c, p).z - pos.z);
    if (dz < best_dz) {
      best_dz = dz;
      best_p = p;
    }
  }
  let vis1 = textureLoad(t_probe_atlas, probe_texel(cell, best_p, 4u), 0);
  if (!(vis1.w > 0.5)) {
    return vec3<f32>(0.0, 0.0, 1.0) * grey;
  }
  if (!probe_is_valid(vis1)) {
    return vec3<f32>(1.0, 0.0, 1.0) * grey;
  }
  return f16_safe(probe_irradiance(cell, best_p, n) / PI);
}
