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
