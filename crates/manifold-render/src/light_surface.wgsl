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
// uv_local is surface_uv_and_mat's uv. With upright off this is uv_local / scale bit-identically.
fn slot_uv(c: Cell, surf: u32, pos: vec3<f32>, n: vec3<f32>, hit_index: u32, uv_local: vec2<f32>, m: u32) -> vec2<f32> {
  return (uv_local * slot_upright_signs(surf, n, m)) / max(custom_pbr_slots.params[m].x, 1.0e-3);
}
