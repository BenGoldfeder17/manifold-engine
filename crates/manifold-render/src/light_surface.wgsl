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
