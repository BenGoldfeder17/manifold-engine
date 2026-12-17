// Cell surface coordinates, corner ambient, and triplanar micro-grain helpers.
// Stage A: world fills this file. Must not reference manifold_assets::materials_wgsl().

fn triplanar_micro(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
  let w = abs(n);
  let uv = select(select(p.xy, p.xz, w.y > w.x && w.y > w.z), p.yz, w.x >= w.y && w.x >= w.z);
  let g1 = sky_noise2(uv * 22.0) - 0.5;
  let g2 = sky_noise2(uv * 54.0 + vec2<f32>(7.3, 2.9)) - 0.5;
  return vec2<f32>(g1, g2);
}

fn eval_corner_ambient(c: Cell, p: vec2<f32>) -> f32 {
  // Corners: 0=SE(1,0), 1=NE(1,1), 2=NW(0,1), 3=SW(0,0)
  let s_south = mix(c.ambient.w, c.ambient.x, clamp(p.x, 0.0, 1.0));
  let s_north = mix(c.ambient.z, c.ambient.y, clamp(p.x, 0.0, 1.0));
  return mix(s_south, s_north, clamp(p.y, 0.0, 1.0));
}

fn surface_uv_and_mat(
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  hit_index: u32,
) -> vec3<f32> {
  // Returns vec3(u, v, mat_id_as_f32)
  if (surf == SURF_FLOOR) {
    // The side of the cell's floor blend `pos` is on (primary hits blend across the band in shade_cell_primary).
    return vec3<f32>(fract(pos.x), fract(pos.y), f32(cell_floor_mat_at(c, pos.xy)));
  }
  if (surf == SURF_CEIL) {
    return vec3<f32>(fract(pos.x), fract(pos.y), f32(cell_ceil_mat(c)));
  }
  if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    let ec = edge_coords(e, pos.xy);
    let fz = plane_at(c.floor, pos.xy);
    // A wall slab and an exit panel may carry their edge's material override; risers and soffits keep the cell's.
    let m = select(cell_wall_mat(c), edge_wall_mat(c, e), surf == SURF_WALL || surf == SURF_EXIT_PANEL);
    return vec3<f32>(clamp(ec.y, 0.0, 1.0), max(pos.z - fz, 0.0), f32(m));
  }
  let u_box = select(fract(pos.x + pos.y), fract(pos.y), abs(n.x) > 0.5);
  let v_box = fract(max(pos.z - c.floor.x, 0.0));
  return vec3<f32>(u_box, v_box, f32(cell_wall_mat(c)));
}

// Per-axis signs that lay override slot m's image upright (params.z = 1) on a surface of kind surf
// with geometric normal n: rows top-down and columns left to right as seen from the front
// (floors: north at the top). (1, 1) = legacy layout.
fn slot_upright_signs(surf: u32, n: vec3<f32>, m: u32) -> vec2<f32> {
  if (custom_pbr_slots.params[m].z < 0.5) { return vec2<f32>(1.0, 1.0); }
  if (surf == SURF_FLOOR) { return vec2<f32>(1.0, -1.0); }
  if (surf == SURF_CEIL) { return vec2<f32>(-1.0, -1.0); }
  if (surf == SURF_PILLAR || surf == SURF_PROP) {
    // Box projection: u runs along +y on x-facing sides and along +x on y-facing sides.
    let flip_u = select((n.y > 0.0), (n.x < 0.0), abs(n.x) > 0.5);
    return vec2<f32>(select(1.0, -1.0, flip_u), -1.0);
  }
  // Wall slabs, exit panels, risers and soffits: u runs counter-clockwise along the edge (right to
  // left seen from inside the cell) and v up the wall.
  return vec2<f32>(-1.0, -1.0);
}

// Sampling coordinates of override slot m at a cell-surface point (repeat sampler; not wrapped).
// uv_local is surface_uv_and_mat's uv. With upright off and world_uv off this is uv_local / scale bit-identically.
fn slot_uv(c: Cell, surf: u32, pos: vec3<f32>, n: vec3<f32>, hit_index: u32, uv_local: vec2<f32>, m: u32) -> vec2<f32> {
  var base = uv_local;
  if (custom_pbr_slots.params2[m].x > 0.0) { base = slot_world_coords(c, surf, pos, hit_index, uv_local); }
  return (base * slot_upright_signs(surf, n, m)) / max(custom_pbr_slots.params[m].x, 1.0e-3);
}

// slot_uv of a slot whose image drifts (params.w, params2.w = image repeats per second along the
// surface's u and v) at `time` seconds: the image moves towards +u / +v. Callers pass the frame
// time (this file is also part of the probe module, which has no frame uniform). The shift is
// wrapped to one repeat, and it is exactly zero for a slot that does not drift.
fn slot_uv_at(
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  hit_index: u32,
  uv_local: vec2<f32>,
  m: u32,
  time: f32,
) -> vec2<f32> {
  let uv = slot_uv(c, surf, pos, n, hit_index, uv_local, m);
  let rate = vec2<f32>(custom_pbr_slots.params[m].w, custom_pbr_slots.params2[m].w);
  if (rate.x == 0.0 && rate.y == 0.0) { return uv; }
  return uv - fract(rate * time) * slot_upright_signs(surf, n, m);
}

// The D4 element of a UV-origin code (cell_uv_code): mirror x (bit 2) first, then (code & 3)
// quarter turns counter-clockwise. CPU twin: manifold_core::world::UvOrigin::matrix.
fn uv_d4(code: u32, v: vec2<f32>) -> vec2<f32> {
  let r = select(v, vec2<f32>(-v.x, v.y), (code & 4u) != 0u);
  let k = code & 3u;
  let s0 = select(r, vec2<f32>(-r.y, r.x), k == 1u);
  let s1 = select(-r, vec2<f32>(r.y, -r.x), k == 3u);
  return select(s0, s1, (k & 2u) != 0u);
}

// Its inverse: turn back, then mirror.
fn uv_d4_inv(code: u32, v: vec2<f32>) -> vec2<f32> {
  let k = (4u - (code & 3u)) & 3u;
  let s0 = select(v, vec2<f32>(-v.y, v.x), k == 1u);
  let s1 = select(-v, vec2<f32>(v.y, -v.x), k == 3u);
  let r = select(s0, s1, (k & 2u) != 0u);
  return select(r, vec2<f32>(-r.x, r.y), (code & 4u) != 0u);
}

// Texture-space point (cells, 0..257) of cell-local floor point p: origin + M p.
fn cell_world_uv(c: Cell, p: vec2<f32>) -> vec2<f32> {
  return cell_uv_origin(c) + uv_d4(cell_uv_code(c), p);
}

// Unscaled texture-space coordinates of a cell-surface point for a world-UV slot: floors and
// ceilings cell_world_uv; walls, exit panels, risers and soffits (u = position along the wall in
// texture space, v = chart height, so courses stay level over sloped floors); others uv_local.
fn slot_world_coords(c: Cell, surf: u32, pos: vec3<f32>, hit_index: u32, uv_local: vec2<f32>) -> vec2<f32> {
  if (surf == SURF_FLOOR || surf == SURF_CEIL) {
    return cell_world_uv(c, pos.xy);
  }
  if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    let u_along = dot(cell_world_uv(c, pos.xy), uv_d4(cell_uv_code(c), edge_t(e)));
    return vec2<f32>(u_along, pos.z);
  }
  return uv_local;
}

// Periodic value noise in 0..1 on texture-space coordinates (cells): lattice spacing `spacing`
// (must divide 256, so n = 256 / spacing is a power of two), period 256 cells.
fn world_vnoise(w: vec2<f32>, spacing: f32, seed: u32) -> f32 {
  let mask = u32(256.0 / spacing) - 1u;
  let s = w / spacing;
  let i = floor(s);
  let f = s - i;
  let a = f * f * (3.0 - 2.0 * f);
  let x0 = bitcast<u32>(i32(i.x)) & mask;
  let x1 = (x0 + 1u) & mask;
  let y0 = bitcast<u32>(i32(i.y)) & mask;
  let y1 = (y0 + 1u) & mask;
  let v00 = hash_f32(x0 + y0 * 1031u, seed);
  let v10 = hash_f32(x1 + y0 * 1031u, seed);
  let v01 = hash_f32(x0 + y1 * 1031u, seed);
  let v11 = hash_f32(x1 + y1 * 1031u, seed);
  return mix(mix(v00, v10, a.x), mix(v01, v11, a.x), a.y);
}

// Two octaves (lattice 32 and 8 cells), centred: about -0.5..0.5.
fn world_macro_noise(w: vec2<f32>, seed: u32) -> f32 {
  return 0.6 * world_vnoise(w, 32.0, seed) + 0.4 * world_vnoise(w, 8.0, seed ^ 0x9E37u) - 0.5;
}

// params2.y taken apart: x = macro strength (0..1), y = macro hue (0..1, 8 bits). Without hue the
// strength is params2.y itself, bit for bit. CPU twin: surface_params::unpack_macro.
fn slot_macro(packed: f32) -> vec2<f32> {
  let q = floor(packed * 0.5);
  return vec2<f32>(packed - 2.0 * q, q / 255.0);
}

// Warm / cool tint of a world-UV slot's macro hue at texture-space point w: red and blue move in
// opposite directions by up to 30 % at hue 1 (green by 3 %), on the macro noise with its own seed.
fn slot_macro_tint(w: vec2<f32>, hue: f32) -> vec3<f32> {
  return vec3<f32>(1.0) + vec3<f32>(1.0, 0.1, -1.0) * (hue * 0.6 * world_macro_noise(w, 0x4855u));
}

// Stochastic tiling of a world-UV slot (params2.z = strength). Texture space is cut into a
// triangle grid: a square lattice of spacing h cells, each square split along one diagonal, h the
// power of two at or below the image size (clamped to 1/8..32 cells) so the lattice repeats every
// 256 cells like the texture space itself. Each lattice point carries a random offset of up to
// `strength` images, and a point inside a triangle blends the three copies of its corners:
// o0..o2 are their offsets in sampling coordinates and wt their weights (barycentric, sharpened,
// summing to 1; a corner's weight is zero on the opposite side, so the blend is continuous).
// CPU twin: reference::override_slot_tiles (at time 0; slot_tiles_at adds the drift).
struct SlotTiles {
  o0: vec2<f32>,
  o1: vec2<f32>,
  o2: vec2<f32>,
  wt: vec3<f32>,
}

fn slot_tile_offset(p: vec2<i32>, mask: u32, m: u32, strength: f32) -> vec2<f32> {
  let k = (bitcast<u32>(p.x) & mask) + (bitcast<u32>(p.y) & mask) * 1031u;
  return vec2<f32>(hash_f32(k, 0x5431u + m * 2u), hash_f32(k, 0x5432u + m * 2u)) * strength;
}

fn slot_tiles(w: vec2<f32>, m: u32) -> SlotTiles {
  let p2 = custom_pbr_slots.params2[m];
  let h = clamp(exp2(floor(log2(max(p2.x, 1.0e-3)) + 1.0e-4)), 0.125, 32.0);
  let mask = u32(256.0 / h) - 1u;
  let g = w / h;
  let i = floor(g);
  let f = g - i;
  let up = (f.x + f.y) > 1.0;
  // Corners: (0,0) below the diagonal or (1,1) above it, then (1,0) and (0,1).
  let wv = vec3<f32>(
    select(1.0 - f.x - f.y, f.x + f.y - 1.0, up),
    select(f.x, 1.0 - f.y, up),
    select(f.y, 1.0 - f.x, up),
  );
  let w2 = wv * wv;
  let w4 = w2 * w2;
  let ip = vec2<i32>(i);
  var t: SlotTiles;
  t.o0 = slot_tile_offset(ip + select(vec2<i32>(0, 0), vec2<i32>(1, 1), up), mask, m, p2.z);
  t.o1 = slot_tile_offset(ip + vec2<i32>(1, 0), mask, m, p2.z);
  t.o2 = slot_tile_offset(ip + vec2<i32>(0, 1), mask, m, p2.z);
  t.wt = w4 / max(w4.x + w4.y + w4.z, 1.0e-12);
  return t;
}

// Texture-space drift (cells) of world-UV slot m at `time` seconds (scroll in cells per second
// times time), wrapped to the 256-cell period of texture space. slot_uv_at moves the image by the
// same amount (modulo one repeat when the image size divides 256), so subtracting it from the
// point at which the triangle grid is evaluated makes the grid, its offsets and its blend move
// with the image instead of the image sliding under a still grid. Zero for a still slot.
fn slot_drift_cells(m: u32, time: f32) -> vec2<f32> {
  let rate = vec2<f32>(custom_pbr_slots.params[m].w, custom_pbr_slots.params2[m].w);
  if (rate.x == 0.0 && rate.y == 0.0) { return vec2<f32>(0.0); }
  return fract(rate * (custom_pbr_slots.params2[m].x / 256.0) * time) * 256.0;
}

// slot_tiles at texture-space point w of a slot whose image may drift (see slot_uv_at).
fn slot_tiles_at(w: vec2<f32>, m: u32, time: f32) -> SlotTiles {
  return slot_tiles(w - slot_drift_cells(m, time), m);
}

// The offset of the corner with the largest weight: one read instead of three, for paths that
// load single texels (reflections and GI in stylised shading, emission masks).
fn slot_tiles_nearest(t: SlotTiles) -> vec2<f32> {
  let a = select(t.o1, t.o0, t.wt.x >= t.wt.y);
  return select(t.o2, a, max(t.wt.x, t.wt.y) >= t.wt.z);
}
