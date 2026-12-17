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
    m = floor_mean_at(c, pos.xy);
  }
  let mw = water_secondary(c, pos, vec4<f32>(max(m.rgb, vec3<f32>(0.0)), m.a));
  s.albedo = mw.rgb;
  s.rough = clamp(mw.a, 0.0, 1.0);
  if (surf == SURF_CEIL) {
    let lk = cell_light(c);
    if (lk == LIGHT_ON || lk == LIGHT_FLICKER) {
      let prof_id = cell_own_light_profile(c, cell);
      let prof = light_profile_get(prof_id);
      if (abs(pos.x - 0.5) < prof.geom.x * 0.5 && abs(pos.y - 0.5) < prof.geom.y * 0.5) {
        s.emission = luminaire_radiance(cell, prof_id);
      }
    }
  }
  return s;
}
