// Physical secondary-hit shading, called once after the ray walk (shared by light and probe modules).

// Root frame -> the chart of a hit whose walk state there is `(code, walk_mirrored)`, the encoding
// of G-buffer `ids.x` bits 22-23 and `PendingHit.mirrored` (`pending_chart`). Exact inverse of
// `dir_hit_to_root(d, code, walk_mirrored != camera_mirrored)`.
fn dir_root_to_chart(d: vec3<f32>, code: u32, walk_mirrored: bool) -> vec3<f32> {
  let cam_m = (u.mode_flags.w & 1u) != 0u;
  var v = d;
  if (cam_m) {
    v.x = -v.x;
  }
  return dir_in_hit_chart(v, code, walk_mirrored != cam_m);
}

const SUN_RAY_EPS: f32 = 0.005;
const SUN_CAP_BVH: u32 = 48u;

fn sun_enabled() -> bool {
  return (env.flags.y & 4u) != 0u && env.sun_radiance.w > 0.0;
}

fn sun_root() -> vec3<f32> {
  let raw = env.sun_dir_radius.xyz;
  let l2 = dot(raw, raw);
  return select(vec3<f32>(0.0, 0.0, 1.0), raw * inverseSqrt(l2), (l2 > 1.0e-12));
}

fn sun_disc_dir(s: vec3<f32>, radius: f32, xi: vec2<f32>) -> vec3<f32> {
  let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (abs(s.z) < 0.9));
  let t = normalize(cross(up_ref, s));
  let b = cross(s, t);
  let r = tan(clamp(radius, 0.0, 0.5)) * sqrt(clamp(xi.x, 0.0, 1.0));
  let phi = TAU * xi.y;
  return normalize(s + (t * cos(phi) + b * sin(phi)) * r);
}

fn sun_runout_lit(cell: u32) -> bool {
  if (cell >= u.counts.y) {
    return false;
  }
  let c = cells[cell];
  return cell_ceil_mat(c) == MAT_SKY || (cell_flags(c) & FLAG_OPEN_BOUNDARY) != 0u;
}

fn sun_cap(cell: u32, pos: vec3<f32>, d: vec3<f32>) -> u32 {
  let per_cell = select(1u, 2u, (u.counts.w > 0u));
  let reach = env.ranges.z;
  var h = reach * d.z;
  if (cell < u.counts.y) {
    let c = cells[cell];
    if (cell_ceil_mat(c) == MAT_SKY) {
      h = max(plane_at(c.ceil, pos.xy) - pos.z, 0.0);
    }
  }
  let run = min(h / max(d.z, 1.0e-3), reach);
  let crossed = u32(ceil(run * (abs(d.x) + abs(d.y)))) + 1u;
  return min(CAP_SUN, SUN_CAP_BVH + per_cell * crossed);
}

// 1 = lit, 0 = shadow, -1 = keep walking (portal crossing).
fn sun_shadow_step(step: CellStepOut, r_t: f32, r_tmax: f32, r_cell: u32) -> i32 {
  if (step.hit_inside && step.surf == SURF_SKY) {
    return 1;
  }
  if (step.hit_inside && (r_t + step.best_t) < r_tmax) {
    return 0;
  }
  if ((r_t + step.t_exit) >= r_tmax) {
    return select(0, 1, sun_runout_lit(r_cell));
  }
  return -1;
}

// PendingHit.state packing: bits 0-15 = SLOT_*; bits 16-31 = ray-cone width at hit (cells, IEEE f16).
// Encodes/decodes non-negative binary16 via pure integer bit ops so baseline WGSL validation needs
// no float16 capability.
fn pending_state(h: PendingHit) -> u32 {
  return h.state & 0xFFFFu;
}

fn pending_cone(h: PendingHit) -> f32 {
  let bits = h.state >> 16u;
  if (bits == 0u) {
    return 0.0;
  }
  let e = (bits >> 10u) & 0x1Fu;
  let m = bits & 0x3FFu;
  if (e == 0u) {
    return f32(m) * 5.9604645e-8;
  }
  return bitcast<f32>(((e + 112u) << 23u) | (m << 13u));
}

fn pack_pending_state(state: u32, cone: f32) -> u32 {
  let c = clamp(cone, 0.0, 60000.0);
  let bits = bitcast<u32>(c);
  let exp = i32((bits >> 23u) & 0xFFu) - 127;
  var h: u32 = 0u;
  if (exp >= -14) {
    h = (u32(exp + 15) << 10u) | ((bits >> 13u) & 0x3FFu);
  } else if (exp >= -24) {
    let mant = (bits & 0x007FFFFFu) | 0x00800000u;
    h = mant >> u32(-1 - exp);
  }
  return (state & 0xFFFFu) | ((h & 0xFFFFu) << 16u);
}

// Radiance leaving `hit` toward the ray origin (cd/m2), before `hit.throughput`. `light` / `light_vis`
// carry a sampled local light and its visibility; `exclude_emitters` omits emission on sampled emitters.
fn shade_secondary(hit: PendingHit, light: LocalLightSample, light_vis: f32, exclude_emitters: bool) -> vec3<f32> {
  let st = pending_state(hit);
  if (st == SLOT_EMPTY || st == SLOT_UNKNOWN) {
    return vec3<f32>(0.0);
  }

  let chart = pending_chart(hit);
  let camera_mirrored = (u.mode_flags.w & 1u) != 0u;
  let dir_root = dir_hit_to_root(hit.dir, chart.y, (chart.x != 0u) != camera_mirrored);

  if (st == SLOT_ESCAPED && hit.surf == SURF_SKY) {
    return sky_radiance(dir_root, 0.0);
  }
  if (st == SLOT_ESCAPED && hit.surf == SURF_MISS) {
    return fog_apply(vec3<f32>(0.0), dir_root, hit.t, u.cam_pos_tan.z, 0.0);
  }

  let c2 = cells[hit.cell];
  let n_f = select(hit.n, -hit.n, dot(hit.n, hit.dir) > 0.0);

  // Common physical irradiance (lux) at surface hits: sun + usable luminaires + probe term.
  var irr = secondary_probe_irradiance(hit.cell, hit.pos, n_f);
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    if (!luminaire_usable(c2, k)) { continue; }
    let src = c2.light_src[k];
    let q = c2.lights[k].xyz;
    let lv = q - hit.pos;
    let d = length(lv);
    if (d <= 1.0e-4) { continue; }
    let ndl = max(dot(n_f, lv / d), 0.0);
    if (ndl > 0.0) {
      irr = irr + luminaire_point_irradiance(src, q, hit.pos) * ndl;
    }
  }
  if (sun_enabled() && sun_runout_lit(hit.cell)) {
    let s_dir = dir_root_to_chart(sun_root(), chart.y, chart.x != 0u);
    if (s_dir.z > 0.01) {
      let vis = select(1.0, hit.sun_vis, (hit.sun_vis >= 0.0));
      irr = irr + sun_irradiance_rgb(env.sun_radiance) * (max(dot(n_f, s_dir), 0.0) * vis);
    }
  }

  let em_mul = select(1.0, 0.0, exclude_emitters && hit_is_sampled_emitter(hit));

  if (hit.surf == SURF_MESH) {
    let tri = mesh_tris[hit.extra];
    let mc = srgb_eotf(unpack_rgba8_wgsl(tri.rgba).rgb);
    let me = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    let kd_diel = diffuse_factor(vec3<f32>(DIELECTRIC_F0), 0.0);
    return mc * kd_diel * (irr / PI) + mc * (me * 1.35 * STYL_TO_NITS * em_mul);
  }

  let ss = cell_surface_sample(hit.cell, hit.surf, hit.pos, hit.n, hit.index, 0.0);
  let f0 = mix(vec3<f32>(DIELECTRIC_F0), ss.albedo, ss.metallic);
  let kd = diffuse_factor(f0, ss.metallic);
  var rad = ss.albedo * kd * (irr / PI) + ss.emission * em_mul;
  if (hit.surf == SURF_WALL && hit.index < 4u) {
    let tint2 = edge_frame_tint(c2, hit.index);
    rad = rad + tint2.rgb * (tint2.w * edge_frame_weight(c2, hit.index, hit.pos) * STYL_TO_NITS);
  }
  return fog_apply(rad, dir_root, hit.t, u.cam_pos_tan.z, fog_openness(hit.cell, hit.cell));
}
