// Physical indirect diffuse probe lookup, geometry, validity, and debug display.

const PROBES_PER_CELL: u32 = 16u;
const PROBE_BLOCK_W: u32 = 16u;
const PROBE_BLOCK_H: u32 = 5u;
const PROBE_FLOOR_OFFSET: f32 = 0.15;
const PROBE_TOP_DEFAULT: f32 = 6.0;
const PROBE_SH_Y0: f32 = 0.282095; // Y_00
const PROBE_SH_Y1: f32 = 0.488603; // Y_1 = PROBE_SH_Y1 * (x, y, z)
const PROBE_BACKFACE_MAX: f32 = 0.3;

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

fn indirect_diffuse_primary(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
}

fn secondary_probe_irradiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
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
  let sh_r = textureLoad(t_probe_atlas, probe_texel(cell, best_p, 0u), 0);
  let sh_g = textureLoad(t_probe_atlas, probe_texel(cell, best_p, 1u), 0);
  let sh_b = textureLoad(t_probe_atlas, probe_texel(cell, best_p, 2u), 0);
  let irr = vec3<f32>(
    probe_sh_irradiance_ch(sh_r, n),
    probe_sh_irradiance_ch(sh_g, n),
    probe_sh_irradiance_ch(sh_b, n),
  );
  return f16_safe(irr / PI);
}
