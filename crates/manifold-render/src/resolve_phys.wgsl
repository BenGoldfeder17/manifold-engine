// Far plane for physical TSR depth encoding, derived from `env.ranges.x` so hits across the
// full physical view range remain strictly closer than sky/miss (`1.0`).
fn resolve_far_z() -> f32 {
  return max(select(160.0, env.ranges.x, env.ranges.x > 0.0) + 4.0, 64.0);
}

// Physical composition of pre-exposed light targets with unit-correct fog and NaN/Inf scrub.
// `ray_dir` is the camera-chart primary direction, `ids` the raw G-buffer ids.
// Alpha carries the physical TSR reactive mask in [0..1] (0 = normal, 1 = emissive/glass/flicker).
const RESOLVE_AUX_FLAG_REACTIVE: u32 = 16u;
const RESOLVE_CLASS_THIN_GLASS: u32 = 1u;
const RESOLVE_CLASS_SOLID_GLASS: u32 = 2u;

fn resolve_phys_color(ip: vec2<i32>, ray_dir: vec3<f32>, ids: vec2<u32>, hit_t: f32) -> vec4<f32> {
  let diff = textureLoad(t_diff_irrad, ip, 0).rgb;
  let spec = textureLoad(t_spec_emissive, ip, 0).rgb;
  let albedo_lin = srgb_eotf(textureLoad(t_albedo_rough, ip, 0).rgb);
  let aux_tex = textureLoad(t_aux, ip, 0);
  let aux = aux_tex.rgb;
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
  let aux_finite = (bitcast<u32>(aux_tex.a) & 0x7F800000u) != 0x7F800000u;
  let aux_bits = select(0u, u32(clamp(round(aux_tex.a), 0.0, 2047.0)), aux_finite);
  let surf_class = (aux_bits >> 1u) & 7u;
  let is_reactive = ((aux_bits & RESOLVE_AUX_FLAG_REACTIVE) != 0u)
    || surf_class == RESOLVE_CLASS_THIN_GLASS
    || surf_class == RESOLVE_CLASS_SOLID_GLASS;
  return vec4<f32>(f16_safe(c), select(0.0, 1.0, is_reactive));
}

// Linear normalized view depth in (0, 1] for physical TSR (0.0 is reserved for view models,
// 1.0 for sky and misses). Uses `resolve_far_z()` (`env.ranges.x + 4`, at least 64 cells) so
// surfaces across the full physical view range remain strictly < 1.0 with full linear precision.
fn resolve_phys_depth(view_z: f32, is_far: bool) -> f32 {
  let far_z = resolve_far_z();
  return select(clamp(view_z / far_z, 1.0e-5, 1.0), 1.0, is_far);
}
