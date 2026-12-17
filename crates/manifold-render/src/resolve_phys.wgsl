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

// Sun visibility of the fog along the primary ray of pixel `ip`, whose G-buffer distance is
// `hit_t`: a 3 x 3 tent over the quarter-resolution fog-shafts target (`dim` texels), each texel
// weighted by how close the distance it was traced at (`.g`; -1 for sky and void) is to `hit_t`,
// so a silhouette does not take the visibility of what lies behind it.
fn resolve_fog_shaft(ip: vec2<i32>, dim: vec2<i32>, hit_t: f32) -> f32 {
  let q = (vec2<f32>(ip) + vec2<f32>(0.5)) * 0.25 - vec2<f32>(0.5);
  let centre = vec2<i32>(round(q));
  var sum = 0.0;
  var wsum = 0.0;
  var tent_sum = 0.0;
  var tent_wsum = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let tp = centre + vec2<i32>(dx, dy);
      let w2 = max(vec2<f32>(1.5) - abs(q - vec2<f32>(tp)), vec2<f32>(0.0));
      let w = w2.x * w2.y;
      let cp = clamp(tp, vec2<i32>(0), dim - vec2<i32>(1));
      let s = textureLoad(t_fog_shafts, cp, 0);
      let rel = abs(s.g - hit_t) / (0.15 * hit_t + 0.1);
      let wd = w / (1.0 + rel * rel * rel * rel);
      sum = sum + wd * s.r;
      wsum = wsum + wd;
      tent_sum = tent_sum + w * s.r;
      tent_wsum = tent_wsum + w;
    }
  }
  // No texel near this distance (a thin feature): the plain tent.
  if (wsum < 1.0e-3 * tent_wsum) {
    return clamp(tent_sum / max(tent_wsum, 1.0e-6), 0.0, 1.0);
  }
  return clamp(sum / wsum, 0.0, 1.0);
}

// The fog the light pass put on a far miss or on sky below the horizon (`fog_far_miss_t`,
// `fog_low_sky_t`), with its sun glow shadowed by the fog-shafts target: `c` less the glow's
// unlit part.
fn resolve_far_fog_shaft(c: vec3<f32>, ip: vec2<i32>, surf: u32, hit_cell: u32, dir_root: vec3<f32>, hit_t: f32) -> vec3<f32> {
  let far_t = select(fog_low_sky_t(dir_root), fog_far_miss_t(u.counts.x, hit_cell, hit_t), surf == 0u);
  if (!(far_t > 0.0)) {
    return c;
  }
  let shade = 1.0 - resolve_fog_shaft(ip, vec2<i32>(textureDimensions(t_fog_shafts)), hit_t);
  if (!(shade > 0.0)) {
    return c;
  }
  let p = max(env.exposure.x, 1.0e-12);
  return max(c - fog_sun_glow_added(dir_root, far_t, u.cam_pos_tan.z) * (shade * p), vec3<f32>(0.0));
}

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
  let shaft_dim = vec2<i32>(textureDimensions(t_fog_shafts));
  let shafts = shaft_dim.x > 1 || shaft_dim.y > 1;
  if (surf != 0u && surf != 1u && surf != 12u) {
    let hit_cell = ids.x & 0xFFFFu;
    let dir_root = select(ray_dir, vec3<f32>(-ray_dir.x, ray_dir.y, ray_dir.z), (u.mode_flags.w & 1u) != 0u);
    let open = fog_openness(u.counts.x, hit_cell);
    if (shafts) {
      c = fog_apply_vis(c / p, dir_root, hit_t, u.cam_pos_tan.z, open, resolve_fog_shaft(ip, shaft_dim, hit_t)) * p;
    } else {
      c = fog_apply(c / p, dir_root, hit_t, u.cam_pos_tan.z, open) * p;
    }
  } else if (shafts && surf != 1u) {
    // Far misses and sky below the horizon were fogged in the light pass.
    let dir_root = select(ray_dir, vec3<f32>(-ray_dir.x, ray_dir.y, ray_dir.z), (u.mode_flags.w & 1u) != 0u);
    c = resolve_far_fog_shaft(c, ip, surf, ids.x & 0xFFFFu, dir_root, hit_t);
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
