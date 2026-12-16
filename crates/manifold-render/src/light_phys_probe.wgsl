// Physical indirect diffuse probe lookup, geometry, validity, and debug display.

const PROBES_PER_CELL: u32 = 16u;
const PROBE_BLOCK_W: u32 = 16u;
const PROBE_BLOCK_H: u32 = 5u;
const PROBE_FLOOR_OFFSET: f32 = 0.15;
const PROBE_TOP_DEFAULT: f32 = 6.0;
const PROBE_SH_Y0: f32 = 0.282095; // Y_00
const PROBE_SH_Y1: f32 = 0.488603; // Y_1 = PROBE_SH_Y1 * (x, y, z)
const PROBE_BACKFACE_MAX: f32 = 0.3;
const PROBE_NORMAL_BIAS: f32 = 0.05;         // cells, along the shading normal
const PROBE_EDGE_BLEND: f32 = 0.25;          // cells from an edge where the neighbour blends in
const PROBE_MIN_WEIGHT: f32 = 1.0e-3;
const PROBE_VIS_SOFTNESS_DEFAULT: f32 = 0.3; // used when env.probe.z is 0

struct ProbeAccum {
  e: vec3<f32>,
  w: f32,
}

struct ProbePairAccum {
  e: vec3<f32>,
  l: vec3<f32>,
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
  let sh_r = textureLoad(t_probe_atlas, probe_texel(cell, probe, 0u), 0);
  let sh_g = textureLoad(t_probe_atlas, probe_texel(cell, probe, 1u), 0);
  let sh_b = textureLoad(t_probe_atlas, probe_texel(cell, probe, 2u), 0);
  return vec3<f32>(
    probe_sh_irradiance_ch(sh_r, n),
    probe_sh_irradiance_ch(sh_g, n),
    probe_sh_irradiance_ch(sh_b, n),
  );
}

// Incoming radiance (cd/m2) in direction `w` of one probe, from its three SH texels.
fn probe_radiance(cell: u32, probe: u32, w: vec3<f32>) -> vec3<f32> {
  let sh_r = textureLoad(t_probe_atlas, probe_texel(cell, probe, 0u), 0);
  let sh_g = textureLoad(t_probe_atlas, probe_texel(cell, probe, 1u), 0);
  let sh_b = textureLoad(t_probe_atlas, probe_texel(cell, probe, 2u), 0);
  return vec3<f32>(
    probe_sh_radiance_ch(sh_r, w),
    probe_sh_radiance_ch(sh_g, w),
    probe_sh_radiance_ch(sh_b, w),
  );
}

// Weighted irradiance of `cell`'s probes around q (cell chart). strict = with the back-face and
// visibility weights.
fn probe_cell_accum(cell: u32, q: vec3<f32>, n: vec3<f32>, strict: bool) -> ProbeAccum {
  let c = cells[cell];
  let tx = clamp((q.x - 0.25) * 2.0, 0.0, 1.0);
  let ty = clamp((q.y - 0.25) * 2.0, 0.0, 1.0);
  let soft = select(PROBE_VIS_SOFTNESS_DEFAULT, env.probe.z, (env.probe.z > 0.0));
  var acc = ProbeAccum(vec3<f32>(0.0), 0.0);

  for (var col: u32 = 0u; col < 4u; col = col + 1u) {
    let ix = col & 1u;
    let iy = col >> 1u;
    let wxy = select(1.0 - tx, tx, ix == 1u) * select(1.0 - ty, ty, iy == 1u);
    if (wxy <= 0.0) { continue; }
    let z0 = probe_pos(c, col).z;
    let z3 = probe_pos(c, col + 12u).z;
    let dz_span = z3 - z0;
    let tz = select(0.0, clamp((q.z - z0) / max(dz_span, 1.0e-4) * 3.0, 0.0, 3.0), (dz_span > 1.0e-4));
    let k0 = min(u32(floor(tz)), 2u);
    let fz = tz - f32(k0);

    for (var kk: u32 = 0u; kk < 2u; kk = kk + 1u) {
      let wz = select(1.0 - fz, fz, kk == 1u);
      if (wz <= 0.0) { continue; }
      let probe = col + 4u * (k0 + kk);
      let vis1 = textureLoad(t_probe_atlas, probe_texel(cell, probe, 4u), 0);
      if (!probe_is_valid(vis1)) { continue; }
      var w = wxy * wz;
      if (strict) {
        let vis0 = textureLoad(t_probe_atlas, probe_texel(cell, probe, 3u), 0);
        let pp = probe_pos(c, probe);
        let diff = q - pp;
        let r = length(diff);
        let bf_t = (dot(-diff / max(r, 1.0e-4), n) + 1.0) * 0.5;
        w = w * (bf_t * bf_t + 0.2);
        if (r > 1.0e-4) {
          let d = diff / r;
          let mean_d =
            d.x * d.x * select(vis0.y, vis0.x, (d.x > 0.0)) +
            d.y * d.y * select(vis0.w, vis0.z, (d.y > 0.0)) +
            d.z * d.z * select(vis1.y, vis1.x, (d.z > 0.0));
          w = w * (1.0 - smoothstep(mean_d, mean_d + soft, r));
        }
      }
      if (w > 0.0) {
        acc.e = acc.e + w * probe_irradiance(cell, probe, n);
        acc.w = acc.w + w;
      }
    }
  }
  return acc;
}

// strict, then (when the weight is below PROBE_MIN_WEIGHT) loose; w = 0 when no valid probe.
fn probe_cell_irradiance(cell: u32, q: vec3<f32>, n: vec3<f32>) -> ProbeAccum {
  let a = probe_cell_accum(cell, q, n, true);
  if (a.w >= PROBE_MIN_WEIGHT) {
    return a;
  }
  return probe_cell_accum(cell, q, n, false);
}

// Fallback irradiance fill before probes exist or when no valid probe covers a cell.
fn probe_fill_irradiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
}

// Shared probe-atlas irradiance query (strict then loose per cell + linear edge blend across
// passable portals). Returns `w = 0` when no valid probe covers `(cell, pos)` yet.
fn probe_atlas_irradiance_at(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> ProbeAccum {
  let cap = probe_capacity();
  if (cell >= u.counts.y || cell >= cap || (env.probe_grid.w & 1u) == 0u) {
    return ProbeAccum(vec3<f32>(0.0), 0.0);
  }
  let c = cells[cell];
  let q = pos + n * PROBE_NORMAL_BIAS;
  var sum = vec3<f32>(0.0);
  var wsum = 0.0;
  let a = probe_cell_irradiance(cell, q, n);
  if (a.w > 0.0) {
    sum = sum + a.e / a.w;
    wsum = wsum + 1.0;
  }
  for (var e: u32 = 0u; e < 4u; e = e + 1u) {
    let de = max(edge_coords(e, q.xy).x, 0.0);
    if (de >= PROBE_EDGE_BLEND) { continue; }
    let to = c.e_to[e];
    let info = c.e_info[e];
    let k = edge_kind(info);
    if (to == NO_CELL || to >= u.counts.y || to >= cap || k == KIND_WALL || k == KIND_EXIT) { continue; }
    let e2 = edge_to_edge(info);
    let fl = edge_flip(info);
    let q2 = vec3<f32>(cross_point(e, e2, fl, q.xy) + edge_n(e2) * de, q.z + c.e_dz[e]);
    let n2 = vec3<f32>(cross_dir(e, e2, fl, n.xy), n.z);
    let b = probe_cell_irradiance(to, q2, n2);
    if (b.w > 0.0) {
      let we = 1.0 - de / PROBE_EDGE_BLEND;
      sum = sum + (b.e / b.w) * we;
      wsum = wsum + we;
    }
  }
  if (wsum <= 0.0) {
    return ProbeAccum(vec3<f32>(0.0), 0.0);
  }
  return ProbeAccum(max(sum / wsum, vec3<f32>(0.0)), wsum);
}

fn indirect_diffuse_primary(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  let acc = probe_atlas_irradiance_at(cell, pos, n);
  if (acc.w <= 0.0) {
    return probe_fill_irradiance(cell, pos, n);
  }
  return acc.e;
}

// Weighted irradiance E(n) and incoming directional radiance L(w_dir) of `cell`'s probes
// around q (cell chart), sharing identical probe weights and one atlas load per probe.
fn probe_cell_accum_pair(
  cell: u32,
  q: vec3<f32>,
  n: vec3<f32>,
  w_dir: vec3<f32>,
  strict: bool,
) -> ProbePairAccum {
  let c = cells[cell];
  let tx = clamp((q.x - 0.25) * 2.0, 0.0, 1.0);
  let ty = clamp((q.y - 0.25) * 2.0, 0.0, 1.0);
  let soft = select(PROBE_VIS_SOFTNESS_DEFAULT, env.probe.z, (env.probe.z > 0.0));
  var acc = ProbePairAccum(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);

  for (var col: u32 = 0u; col < 4u; col = col + 1u) {
    let ix = col & 1u;
    let iy = col >> 1u;
    let wxy = select(1.0 - tx, tx, ix == 1u) * select(1.0 - ty, ty, iy == 1u);
    if (wxy <= 0.0) { continue; }
    let z0 = probe_pos(c, col).z;
    let z3 = probe_pos(c, col + 12u).z;
    let dz_span = z3 - z0;
    let tz = select(0.0, clamp((q.z - z0) / max(dz_span, 1.0e-4) * 3.0, 0.0, 3.0), (dz_span > 1.0e-4));
    let k0 = min(u32(floor(tz)), 2u);
    let fz = tz - f32(k0);

    for (var kk: u32 = 0u; kk < 2u; kk = kk + 1u) {
      let wz = select(1.0 - fz, fz, kk == 1u);
      if (wz <= 0.0) { continue; }
      let probe = col + 4u * (k0 + kk);
      let vis1 = textureLoad(t_probe_atlas, probe_texel(cell, probe, 4u), 0);
      if (!probe_is_valid(vis1)) { continue; }
      var w = wxy * wz;
      if (strict) {
        let vis0 = textureLoad(t_probe_atlas, probe_texel(cell, probe, 3u), 0);
        let pp = probe_pos(c, probe);
        let diff = q - pp;
        let r = length(diff);
        let bf_t = (dot(-diff / max(r, 1.0e-4), n) + 1.0) * 0.5;
        w = w * (bf_t * bf_t + 0.2);
        if (r > 1.0e-4) {
          let d = diff / r;
          let mean_d =
            d.x * d.x * select(vis0.y, vis0.x, (d.x > 0.0)) +
            d.y * d.y * select(vis0.w, vis0.z, (d.y > 0.0)) +
            d.z * d.z * select(vis1.y, vis1.x, (d.z > 0.0));
          w = w * (1.0 - smoothstep(mean_d, mean_d + soft, r));
        }
      }
      if (w > 0.0) {
        let sh_r = textureLoad(t_probe_atlas, probe_texel(cell, probe, 0u), 0);
        let sh_g = textureLoad(t_probe_atlas, probe_texel(cell, probe, 1u), 0);
        let sh_b = textureLoad(t_probe_atlas, probe_texel(cell, probe, 2u), 0);
        let e_p = vec3<f32>(
          probe_sh_irradiance_ch(sh_r, n),
          probe_sh_irradiance_ch(sh_g, n),
          probe_sh_irradiance_ch(sh_b, n),
        );
        let l_p = vec3<f32>(
          probe_sh_radiance_ch(sh_r, w_dir),
          probe_sh_radiance_ch(sh_g, w_dir),
          probe_sh_radiance_ch(sh_b, w_dir),
        );
        acc.e = acc.e + w * e_p;
        acc.l = acc.l + w * l_p;
        acc.w = acc.w + w;
      }
    }
  }
  return acc;
}

fn probe_cell_pair(cell: u32, q: vec3<f32>, n: vec3<f32>, w_dir: vec3<f32>) -> ProbePairAccum {
  let a = probe_cell_accum_pair(cell, q, n, w_dir, true);
  if (a.w >= PROBE_MIN_WEIGHT) {
    return a;
  }
  return probe_cell_accum_pair(cell, q, n, w_dir, false);
}

// Joint evaluation of primary-hit probe irradiance E_probe(n) and incoming directional radiance
// L_probe(w_dir) using the exact same weighted probes and edge-blending across portals.
fn probe_indirect_and_dir(cell: u32, pos: vec3<f32>, n: vec3<f32>, w_dir: vec3<f32>) -> ProbeIndirect {
  let cap = probe_capacity();
  if (cell >= u.counts.y || cell >= cap || (env.probe_grid.w & 1u) == 0u) {
    let fill = probe_fill_irradiance(cell, pos, n);
    return ProbeIndirect(fill, fill / PI, false);
  }
  let c = cells[cell];
  let q = pos + n * PROBE_NORMAL_BIAS;
  var sum_e = vec3<f32>(0.0);
  var sum_l = vec3<f32>(0.0);
  var wsum = 0.0;
  let a = probe_cell_pair(cell, q, n, w_dir);
  if (a.w > 0.0) {
    let inv_w = 1.0 / a.w;
    sum_e = sum_e + a.e * inv_w;
    sum_l = sum_l + a.l * inv_w;
    wsum = wsum + 1.0;
  }
  for (var e: u32 = 0u; e < 4u; e = e + 1u) {
    let de = max(edge_coords(e, q.xy).x, 0.0);
    if (de >= PROBE_EDGE_BLEND) { continue; }
    let to = c.e_to[e];
    let info = c.e_info[e];
    let k = edge_kind(info);
    if (to == NO_CELL || to >= u.counts.y || to >= cap || k == KIND_WALL || k == KIND_EXIT) { continue; }
    let e2 = edge_to_edge(info);
    let fl = edge_flip(info);
    let q2 = vec3<f32>(cross_point(e, e2, fl, q.xy) + edge_n(e2) * de, q.z + c.e_dz[e]);
    let n2 = vec3<f32>(cross_dir(e, e2, fl, n.xy), n.z);
    let w2 = vec3<f32>(cross_dir(e, e2, fl, w_dir.xy), w_dir.z);
    let b = probe_cell_pair(to, q2, n2, w2);
    if (b.w > 0.0) {
      let we = 1.0 - de / PROBE_EDGE_BLEND;
      let inv_w = we / b.w;
      sum_e = sum_e + b.e * inv_w;
      sum_l = sum_l + b.l * inv_w;
      wsum = wsum + we;
    }
  }
  if (wsum <= 0.0) {
    let fill = probe_fill_irradiance(cell, pos, n);
    return ProbeIndirect(fill, fill / PI, false);
  }
  let inv_wsum = 1.0 / wsum;
  return ProbeIndirect(
    max(sum_e * inv_wsum, vec3<f32>(0.0)),
    max(sum_l * inv_wsum, vec3<f32>(0.0)),
    true,
  );
}

// Incoming L1 SH radiance L_probe(w) (cd/m2, clamped >= 0) at (cell, pos) in direction `w`.
fn probe_radiance_dir(cell: u32, pos: vec3<f32>, w: vec3<f32>) -> vec3<f32> {
  return probe_indirect_and_dir(cell, pos, w, w).rad;
}

// Weighted rough specular L1 SH radiance of `cell`'s probes around `q` along `r_dir`.
fn probe_cell_spec_accum(
  cell: u32,
  q: vec3<f32>,
  n: vec3<f32>,
  r_dir: vec3<f32>,
  k1: f32,
  strict: bool,
) -> ProbeAccum {
  let c = cells[cell];
  let tx = clamp((q.x - 0.25) * 2.0, 0.0, 1.0);
  let ty = clamp((q.y - 0.25) * 2.0, 0.0, 1.0);
  let soft = select(PROBE_VIS_SOFTNESS_DEFAULT, env.probe.z, (env.probe.z > 0.0));
  var acc = ProbeAccum(vec3<f32>(0.0), 0.0);

  for (var col: u32 = 0u; col < 4u; col = col + 1u) {
    let ix = col & 1u;
    let iy = col >> 1u;
    let wxy = select(1.0 - tx, tx, ix == 1u) * select(1.0 - ty, ty, iy == 1u);
    if (wxy <= 0.0) { continue; }
    let z0 = probe_pos(c, col).z;
    let z3 = probe_pos(c, col + 12u).z;
    let dz_span = z3 - z0;
    let tz = select(0.0, clamp((q.z - z0) / max(dz_span, 1.0e-4) * 3.0, 0.0, 3.0), (dz_span > 1.0e-4));
    let k0 = min(u32(floor(tz)), 2u);
    let fz = tz - f32(k0);

    for (var kk: u32 = 0u; kk < 2u; kk = kk + 1u) {
      let wz = select(1.0 - fz, fz, kk == 1u);
      if (wz <= 0.0) { continue; }
      let probe = col + 4u * (k0 + kk);
      let vis1 = textureLoad(t_probe_atlas, probe_texel(cell, probe, 4u), 0);
      if (!probe_is_valid(vis1)) { continue; }
      var w = wxy * wz;
      if (strict) {
        let vis0 = textureLoad(t_probe_atlas, probe_texel(cell, probe, 3u), 0);
        let pp = probe_pos(c, probe);
        let diff = q - pp;
        let r = length(diff);
        let bf_t = (dot(-diff / max(r, 1.0e-4), n) + 1.0) * 0.5;
        w = w * (bf_t * bf_t + 0.2);
        if (r > 1.0e-4) {
          let d = diff / r;
          let mean_d =
            d.x * d.x * select(vis0.y, vis0.x, (d.x > 0.0)) +
            d.y * d.y * select(vis0.w, vis0.z, (d.y > 0.0)) +
            d.z * d.z * select(vis1.y, vis1.x, (d.z > 0.0));
          w = w * (1.0 - smoothstep(mean_d, mean_d + soft, r));
        }
      }
      if (w > 0.0) {
        let sh_r = textureLoad(t_probe_atlas, probe_texel(cell, probe, 0u), 0);
        let sh_g = textureLoad(t_probe_atlas, probe_texel(cell, probe, 1u), 0);
        let sh_b = textureLoad(t_probe_atlas, probe_texel(cell, probe, 2u), 0);
        let l_p = vec3<f32>(
          probe_sh_spec_radiance_ch(sh_r, r_dir, k1),
          probe_sh_spec_radiance_ch(sh_g, r_dir, k1),
          probe_sh_spec_radiance_ch(sh_b, r_dir, k1),
        );
        acc.e = acc.e + w * l_p;
        acc.w = acc.w + w;
      }
    }
  }
  return acc;
}

fn probe_cell_spec(cell: u32, q: vec3<f32>, n: vec3<f32>, r_dir: vec3<f32>, k1: f32) -> ProbeAccum {
  let a = probe_cell_spec_accum(cell, q, n, r_dir, k1, true);
  if (a.w >= PROBE_MIN_WEIGHT) {
    return a;
  }
  return probe_cell_spec_accum(cell, q, n, r_dir, k1, false);
}

// Rough specular probe radiance (cd/m2) at `(cell, pos)` with shading normal `n`, reflection
// direction `r_dir`, and perceptual roughness `rough` (portal-blended across open edges).
fn probe_spec_radiance_n(cell: u32, pos: vec3<f32>, n: vec3<f32>, r_dir: vec3<f32>, rough: f32) -> vec3<f32> {
  let cap = probe_capacity();
  if (cell >= u.counts.y || cell >= cap || (env.probe_grid.w & 1u) == 0u) {
    return probe_fill_irradiance(cell, pos, r_dir) / PI;
  }
  let k1 = mix(1.0, 2.0 / 3.0, clamp(rough * rough, 0.0, 1.0));
  let c = cells[cell];
  let q = pos + n * PROBE_NORMAL_BIAS;
  var sum = vec3<f32>(0.0);
  var wsum = 0.0;
  let a = probe_cell_spec(cell, q, n, r_dir, k1);
  if (a.w > 0.0) {
    sum = sum + a.e / a.w;
    wsum = wsum + 1.0;
  }
  for (var e: u32 = 0u; e < 4u; e = e + 1u) {
    let de = max(edge_coords(e, q.xy).x, 0.0);
    if (de >= PROBE_EDGE_BLEND) { continue; }
    let to = c.e_to[e];
    let info = c.e_info[e];
    let k = edge_kind(info);
    if (to == NO_CELL || to >= u.counts.y || to >= cap || k == KIND_WALL || k == KIND_EXIT) { continue; }
    let e2 = edge_to_edge(info);
    let fl = edge_flip(info);
    let q2 = vec3<f32>(cross_point(e, e2, fl, q.xy) + edge_n(e2) * de, q.z + c.e_dz[e]);
    let n2 = vec3<f32>(cross_dir(e, e2, fl, n.xy), n.z);
    let r2 = vec3<f32>(cross_dir(e, e2, fl, r_dir.xy), r_dir.z);
    let b = probe_cell_spec(to, q2, n2, r2, k1);
    if (b.w > 0.0) {
      let we = 1.0 - de / PROBE_EDGE_BLEND;
      sum = sum + (b.e / b.w) * we;
      wsum = wsum + we;
    }
  }
  if (wsum <= 0.0) {
    return probe_fill_irradiance(cell, pos, r_dir) / PI;
  }
  return max(sum / wsum, vec3<f32>(0.0));
}

fn probe_spec_radiance(cell: u32, pos: vec3<f32>, r_dir: vec3<f32>, rough: f32) -> vec3<f32> {
  return probe_spec_radiance_n(cell, pos, r_dir, r_dir, rough);
}

// Secondary-hit probe irradiance (cells, meshes, and multi-bounce probe rays): reads the probe
// atlas with edge blending. Returns 0 when probes are active but a cell has no folded data yet
// (preventing fake sky fill from leaking into sealed interiors on frame 1); falls back to
// `probe_fill_irradiance` when probe updates are disabled.
fn secondary_probe_irradiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  if ((env.probe_grid.w & 1u) == 0u) {
    return probe_fill_irradiance(cell, pos, n);
  }
  return probe_atlas_irradiance_at(cell, pos, n).e;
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
