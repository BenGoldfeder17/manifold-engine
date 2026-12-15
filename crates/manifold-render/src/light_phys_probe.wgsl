// Physical indirect diffuse probe lookup and probe geometry/atlas helpers.

fn indirect_diffuse_primary(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
}

fn secondary_probe_irradiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
}

fn probe_debug_radiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return indirect_diffuse_primary(cell, pos, n) / PI;
}

const PROBES_PER_CELL: u32 = 16u;
const PROBE_BLOCK_W: u32 = 16u;
const PROBE_BLOCK_H: u32 = 5u;
const PROBE_FLOOR_OFFSET: f32 = 0.15;
const PROBE_TOP_DEFAULT: f32 = 6.0;
const PROBE_SH_Y0: f32 = 0.282095; // Y_00
const PROBE_SH_Y1: f32 = 0.488603; // Y_1 = PROBE_SH_Y1 * (x, y, z)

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
