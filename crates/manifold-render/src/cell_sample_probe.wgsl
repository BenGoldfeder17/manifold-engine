// Physical probe-pass secondary cell surface sampling: per-material mean table (no material switch).

fn cell_surface_sample(cell: u32, surf: u32, pos: vec3<f32>, n: vec3<f32>, index: u32, level: f32) -> SurfaceSample {
  var s: SurfaceSample;
  s.albedo = vec3<f32>(0.214);
  s.rough = 0.8;
  s.emission = vec3<f32>(0.0);
  s.metallic = 0.0;
  if (cell >= u.counts.y) { return s; }
  let c = cells[cell];
  let mat = min(u32(surface_uv_and_mat(c, surf, pos, n, index).z), 255u);
  var m = custom_pbr_slots.mean[mat];
  if (surf == SURF_FLOOR) {
    m = mix(
      custom_pbr_slots.mean[cell_floor_mat(c)],
      custom_pbr_slots.mean[cell_floor_blend_mat(c)],
      cell_floor_blend_t(c, pos.xy),
    );
  }
  s.albedo = max(m.rgb, vec3<f32>(0.0));
  s.rough = clamp(m.a, 0.0, 1.0);
  if (surf == SURF_CEIL) {
    let lk = cell_light(c);
    if ((lk == LIGHT_ON || lk == LIGHT_FLICKER)
        && pos.x > 0.24 && pos.x < 0.76 && pos.y > 0.34 && pos.y < 0.66) {
      s.emission = luminaire_radiance(cell);
    }
  }
  return s;
}
