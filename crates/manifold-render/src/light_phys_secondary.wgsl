// Physical secondary-hit shading, called once after the ray walk (shared by light and probe modules).

// Radiance leaving `hit` toward the ray origin, before `hit.throughput`. `light` / `light_vis`
// carry a sampled local light and its visibility (unused until R7b); `exclude_emitters` omits
// emission on sampled emitters (unused until R7b).
fn shade_secondary(hit: PendingHit, light: LocalLightSample, light_vis: f32, exclude_emitters: bool) -> vec3<f32> {
  if (hit.state == SLOT_EMPTY || hit.state == SLOT_UNKNOWN) {
    return vec3<f32>(0.0);
  }

  let chart = pending_chart(hit);
  let camera_mirrored = (u.mode_flags.w & 1u) != 0u;
  let dir_root = dir_hit_to_root(hit.dir, chart.y, (chart.x != 0u) != camera_mirrored);

  if (hit.state == SLOT_ESCAPED && hit.surf == SURF_SKY) {
    return sky_radiance(dir_root, 0.0);
  }
  if (hit.state == SLOT_ESCAPED && hit.surf == SURF_MISS) {
    return fog_colour(dir_root);
  }

  let c2 = cells[hit.cell];
  if (hit.surf == SURF_MESH) {
    let tri = mesh_tris[hit.extra];
    let mc = srgb_to_lin(unpack_rgba8_wgsl(tri.rgba).rgb);
    let me = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    let amb2 = eval_corner_ambient(c2, hit.pos.xy) * 1.1;
    return mc * (amb2 + me * 1.35);
  }

  let ss = cell_surface_sample(hit.cell, hit.surf, hit.pos, hit.n, hit.index, 0.0);
  let light_lin = srgb_to_lin(u.light_time.rgb);
  let sky_on = (u.mode_flags.w & 2u) != 0u;
  let cell_count = u.counts.y;

  var irr = light_lin * (eval_corner_ambient(c2, hit.pos.xy) * 0.55);
  for (var l2: i32 = 0; l2 < 2; l2 = l2 + 1) {
    let ls2 = c2.light_src[l2];
    if (ls2 == NO_CELL || ls2 >= cell_count) { continue; }
    let li2 = c2.lights[l2];
    let lv2 = li2.xyz - hit.pos;
    let ld2 = max(length(lv2), 1.0e-3);
    let ndl2 = max(dot(hit.n, lv2 / ld2), 0.0);
    irr = irr + light_lin * (li2.w * 1.65 * ndl2 / (0.65 + 0.52 * ld2 * ld2));
  }
  if (sky_on && cell_ceil_mat(c2) == MAT_SKY) {
    let vis = select(1.0, hit.sun_vis, hit.sun_vis >= 0.0);
    irr = irr + srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 0.85 * max(dot(hit.n, normalize(u.sun_dir.xyz)), 0.0) * vis);
  }

  var rad = ss.albedo * irr + ss.emission;
  if (hit.surf == SURF_WALL && hit.index < 4u) {
    let tint2 = edge_frame_tint(c2, hit.index);
    rad = rad + tint2.rgb * (tint2.w * edge_frame_weight(c2, hit.index, hit.pos));
  }
  return fog_apply(rad, dir_root, hit.t, u.cam_pos_tan.z, fog_openness(hit.cell, hit.cell));
}
