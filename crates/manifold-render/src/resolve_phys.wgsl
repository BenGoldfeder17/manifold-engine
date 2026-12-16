// Physical composition of pre-exposed light targets with unit-correct fog and NaN/Inf scrub.
// `ray_dir` is the camera-chart primary direction, `ids` the raw G-buffer ids.
fn resolve_phys_color(ip: vec2<i32>, ray_dir: vec3<f32>, ids: vec2<u32>, hit_t: f32) -> vec4<f32> {
  let diff = textureLoad(t_diff_irrad, ip, 0).rgb;
  let spec = textureLoad(t_spec_emissive, ip, 0).rgb;
  let albedo_lin = srgb_eotf(textureLoad(t_albedo_rough, ip, 0).rgb);
  let aux = textureLoad(t_aux, ip, 0).rgb;
  let sun = textureLoad(t_sun_term, ip, 0).rgb;
  let vis = textureLoad(t_sun_vis, ip, 0).a;
  let p = max(env.exposure.x, 1.0e-12);
  var c = albedo_lin * diff + spec + aux + sun * max(vis, 0.0);
  let surf = ids.y & 0xFu;
  if (surf != 0u && surf != 1u && surf != 12u) {
    let hit_cell = ids.x & 0xFFFFu;
    let dir_root = select(ray_dir, vec3<f32>(-ray_dir.x, ray_dir.y, ray_dir.z), (u.mode_flags.w & 1u) != 0u);
    c = fog_apply(c / p, dir_root, hit_t, u.cam_pos_tan.z, fog_openness(u.counts.x, hit_cell)) * p;
  }
  return vec4<f32>(f16_safe(c), 1.0);
}

// Linear normalized view depth in (0, 1] for physical TSR (0.0 is reserved for view models,
// 1.0 for sky and misses). Uses `env.ranges.x` (at least 64 cells) so surfaces beyond 10 m
// retain full linear depth precision.
fn resolve_phys_depth(view_z: f32, is_far: bool) -> f32 {
  let far_z = max(env.ranges.x, 64.0);
  return select(clamp(view_z / far_z, 1.0e-5, 1.0), 1.0, is_far);
}
