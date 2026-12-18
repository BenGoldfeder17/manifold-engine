// Physical local light selection via exhaustive single-pass Weighted Reservoir Sampling (RIS)
// over baked ceiling-panel luminaires and cell-sorted dynamic lights (Point / Sphere / Rect / Disc),
// unified physical inverse-square falloff with emitter cosine, unshadowed dynamic/flashlight
// lighting in candela/lux, and sampled-emitter classification (shared by light and probe modules).

const PANEL_SIZE: vec2<f32> = vec2<f32>(0.52, 0.32);             // default CEIL_TILE panel (uv 0.24..0.76 x 0.34..0.66)
const PANEL_RADIANCE: vec3<f32> = vec3<f32>(3.8, 3.648, 3.268);  // (1.0, 0.96, 0.86) * 3.8, stylised units
const DYN_CD_PER_UNIT: f32 = 13659.84;                           // PI * STYL_TO_NITS * (1.15 / 0.65) * 4
const MIN_LIGHT_DIST_M: f32 = 0.1;
// A first-person view model is lit by the flashlight and by dynamic lights as if it were at
// least this far (cells; 1.5 m) from each of them: it is unshadowed and sits centimetres from
// lights held near the camera, where inverse-square falloff would burn it out.
const VIEW_MODEL_MIN_LIGHT_DIST: f32 = 0.75;

fn light_profile_get(prof_id: u32) -> GpuLightProfile {
  return light_profiles.p[min(prof_id, LIGHT_PROFILE_COUNT - 1u)];
}

// Find `cell`'s own luminaire profile id from its packed `light_src` slots (0 when absent).
fn cell_own_light_profile(c: Cell, cell: u32) -> u32 {
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    let raw = c.light_src[k];
    if (raw != NO_CELL && light_src_cell(raw) == cell) {
      return light_src_profile(raw);
    }
  }
  return 0u;
}

fn luminaire_usable(c: Cell, k: u32) -> bool {
  let raw = c.light_src[k];
  if (raw == NO_CELL) {
    return false;
  }
  let src = light_src_cell(raw);
  if (src >= u.counts.y) {
    return false;
  }
  let kind = cell_light(cells[src]);
  if (kind != LIGHT_ON && kind != LIGHT_FLICKER) {
    return false;
  }
  return light_flicker_level(kind, src, u.light_time.w) > 0.001;
}

// Emitted radiance (cd/m2) of cell `src`'s lit ceiling panel using profile `prof_id`.
// Profile 0 sets `LIGHT_PROFILE_FLAG_SCENE_TINT` to multiply by `srgb_to_lin(u.light_time.rgb)`.
fn luminaire_radiance(src: u32, prof_id: u32) -> vec3<f32> {
  let kind = cell_light(cells[src]);
  let flick = light_flicker_level(kind, src, u.light_time.w);
  let prof = light_profile_get(prof_id);
  let tint = select(
    vec3<f32>(1.0),
    srgb_to_lin(u.light_time.rgb),
    (prof.flags.x & LIGHT_PROFILE_FLAG_SCENE_TINT) != 0u,
  );
  return prof.radiance_lumens.rgb * tint * flick;
}

// Unified physical normal-incidence irradiance (lux, before receiver ndl) at `pos` from an emitter
// point `q` with axial luminous intensity `intensity_cd` (cd = L * A_m2 for area emitters),
// optional emitter-cosine term (`has_emit_cos`, `emit_n`, `two_sided`), optional spotlight cone
// (`spot_dir`, `spot_cos > 0.01`), and smooth reach window `win`.
fn unified_light_irradiance(
  intensity_cd: vec3<f32>,
  q: vec3<f32>,
  pos: vec3<f32>,
  emit_n: vec3<f32>,
  has_emit_cos: bool,
  two_sided: bool,
  spot_dir: vec3<f32>,
  spot_cos: f32,
  win: f32,
) -> vec3<f32> {
  if (win <= 0.0) {
    return vec3<f32>(0.0);
  }
  let lv = q - pos;
  let d2_cells = dot(lv, lv);
  if (d2_cells <= 1.0e-8) {
    return vec3<f32>(0.0);
  }
  let inv_d = inverseSqrt(d2_cells);
  let l_to_pos = -lv * inv_d;

  var emit_factor = 1.0;
  if (has_emit_cos) {
    let raw_cos = dot(l_to_pos, emit_n);
    emit_factor = select(max(raw_cos, 0.0), abs(raw_cos), two_sided);
    if (emit_factor <= 0.0) {
      return vec3<f32>(0.0);
    }
  }

  var spot = 1.0;
  if (spot_cos > 0.01 && dot(spot_dir, spot_dir) > 1.0e-12) {
    let sc = dot(l_to_pos, normalize(spot_dir));
    spot = smoothstep(spot_cos, min(spot_cos + 0.12, 0.999), sc);
    if (spot <= 0.001) {
      return vec3<f32>(0.0);
    }
  }

  let d2_m = max(d2_cells * (METRES_PER_CELL * METRES_PER_CELL), MIN_LIGHT_DIST_M * MIN_LIGHT_DIST_M);
  return intensity_cd * (emit_factor * spot * win / d2_m);
}

// Normal-incidence irradiance (lux) at `pos` from cell `src`'s luminaire panel centred at `q`.
fn luminaire_point_irradiance(src: u32, prof_id: u32, q: vec3<f32>, pos: vec3<f32>) -> vec3<f32> {
  let prof = light_profile_get(prof_id);
  let intensity_cd = luminaire_radiance(src, prof_id) * prof.geom.w;
  let two_sided = (prof.flags.x & LIGHT_PROFILE_FLAG_TWO_SIDED) != 0u;
  return unified_light_irradiance(
    intensity_cd,
    q,
    pos,
    vec3<f32>(0.0, 0.0, -1.0),
    true,
    two_sided,
    vec3<f32>(0.0, 0.0, -1.0),
    prof.geom.z,
    1.0,
  );
}

// Axial luminous intensity (cd) of a dynamic light record (applying any non-zero `profile_id` tint).
fn dyn_light_intensity_cd(dl: GpuDynamicLight) -> vec3<f32> {
  var cd: vec3<f32>;
  if ((dl.cell_flags.y & LIGHT_FLAG_PHYSICAL_CD) != 0u) {
    cd = max(dl.color_intensity.rgb, vec3<f32>(0.0)) * max(dl.color_intensity.w, 0.0);
  } else {
    cd = srgb_eotf(max(dl.color_intensity.rgb, vec3<f32>(0.0)))
      * (max(dl.color_intensity.w, 0.0) * DYN_CD_PER_UNIT);
  }
  let prof_id = (dl.cell_flags.y >> LIGHT_FLAG_PROFILE_SHIFT) & LIGHT_FLAG_PROFILE_MASK;
  if (prof_id != 0u) {
    let prof = light_profile_get(prof_id);
    cd = cd * prof.color_cd.rgb;
  }
  return cd;
}

fn dyn_light_spot_cos(dl: GpuDynamicLight) -> f32 {
  var sc = dl.spot_dir_cos.w;
  let prof_id = (dl.cell_flags.y >> LIGHT_FLAG_PROFILE_SHIFT) & LIGHT_FLAG_PROFILE_MASK;
  if (prof_id != 0u && sc <= 0.01) {
    sc = light_profile_get(prof_id).geom.z;
  }
  return sc;
}

// Unshadowed RIS target weight for baked luminaire slot `k` of `c` at receiver `(pos, n)`.
fn luminaire_target_weight(c: Cell, k: u32, pos: vec3<f32>, n: vec3<f32>) -> f32 {
  if (!luminaire_usable(c, k)) {
    return 0.0;
  }
  let raw = c.light_src[k];
  let src = light_src_cell(raw);
  let prof_id = light_src_profile(raw);
  let prof = light_profile_get(prof_id);
  let q_c = c.lights[k].xyz;
  let lv = q_c - pos;
  let d = length(lv);
  if (d < 1.0e-4) {
    return 0.0;
  }
  let extent = length(prof.geom.xy) * 0.5;
  let plane_dist = dot(n, lv);
  if (plane_dist + extent <= 0.0) {
    return 0.0;
  }
  let ndl_est = max(plane_dist / d, 0.1 * clamp((plane_dist + extent) / max(extent, 1.0e-4), 0.0, 1.0));
  let irr = luminaire_point_irradiance(src, prof_id, q_c, pos);
  return max(phys_luminance(irr) * ndl_est, 0.0);
}

// Unshadowed RIS target weight for dynamic light record `dl` at receiver `(pos, n)`.
fn dyn_light_target_weight(dl: GpuDynamicLight, pos: vec3<f32>, n: vec3<f32>) -> f32 {
  let center = dl.pos_radius.xyz;
  let lv = center - pos;
  let d = length(lv);
  let rad = max(dl.pos_radius.w, 0.1);
  if (d >= rad || d < 1.0e-4) {
    return 0.0;
  }
  let shape = dl.cell_flags.y & LIGHT_FLAG_SHAPE_MASK;
  var extent = 0.0;
  if (shape == LIGHT_SHAPE_SPHERE || shape == LIGHT_SHAPE_DISC) {
    extent = max(dl.axis_u_half.w, 0.0);
  } else if (shape == LIGHT_SHAPE_RECT) {
    extent = length(vec2<f32>(max(dl.axis_u_half.w, 0.0), max(dl.axis_v_half.w, 0.0)));
  }
  let plane_dist = dot(n, lv);
  if (plane_dist + extent <= 0.0) {
    return 0.0;
  }
  let ndl_est = select(
    max(plane_dist / d, 0.0),
    max(plane_dist / d, 0.1 * clamp((plane_dist + extent) / max(extent, 1.0e-4), 0.0, 1.0)),
    extent > 1.0e-4,
  );
  if (ndl_est <= 0.0) {
    return 0.0;
  }
  let has_emit_cos = shape == LIGHT_SHAPE_RECT || shape == LIGHT_SHAPE_DISC;
  let n_len2 = dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz);
  let emit_n = select(vec3<f32>(0.0, 0.0, -1.0), dl.spot_dir_cos.xyz * inverseSqrt(n_len2), n_len2 > 1.0e-12);
  let two_sided = (dl.cell_flags.y & LIGHT_FLAG_TWO_SIDED) != 0u;
  var spot_cos = dyn_light_spot_cos(dl);
  if (spot_cos > 0.01 && extent > 1.0e-4) {
    spot_cos = max(spot_cos - extent / max(d, extent), 0.0);
  }
  let irr = unified_light_irradiance(
    dyn_light_intensity_cd(dl),
    center,
    pos,
    emit_n,
    has_emit_cos,
    two_sided,
    dl.spot_dir_cos.xyz,
    spot_cos,
    point_window(d, rad),
  );
  return max(phys_luminance(irr) * ndl_est, 0.0);
}

// Exhaustive single-pass weighted reservoir sampling (RIS) over all usable baked luminaires in
// `cell` and all dynamic lights unfolded into `cell` (`only_shadow_dyn = true` skips
// `!casts_shadow` dynamic lights already evaluated analytically in `phys_dynamic_lights`).
// With exhaustive traversal, the unbiased estimator multiplier is `sum_w / w_chosen`.
fn pick_local_light_ris(
  cell: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  xi: vec2<f32>,
  u_sel: f32,
  seed_sel: u32,
  only_shadow_dyn: bool,
) -> LocalLightSample {
  let empty = LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false, 0u);
  if (cell >= u.counts.y) {
    return empty;
  }

  let u_dith = fract(u_sel + (hash_f32(seed_sel, 99u) - 0.5) * (1.0 / 256.0));
  var sum_w = 0.0;
  var w_chosen = 0.0;
  var cand_count = 0u;
  var chosen_is_dyn = false;
  var chosen_idx = 0u;

  // 1. Baked ceiling-panel luminaires in `cell`.
  let c = cells[cell];
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    let w = luminaire_target_weight(c, k, pos, n);
    if (w <= 0.0) { continue; }
    sum_w = sum_w + w;
    if (cand_count == 0u) {
      chosen_is_dyn = false;
      chosen_idx = k;
      w_chosen = w;
    } else {
      let r = select(hash_f32(seed_sel, cand_count), u_dith, cand_count == 1u);
      if (r * sum_w < w) {
        chosen_is_dyn = false;
        chosen_idx = k;
        w_chosen = w;
      }
    }
    cand_count = cand_count + 1u;
  }

  // 2. Dynamic lights unfolded into `cell` (contiguous cell-sorted run).
  let dyn_count = min((u.mode_flags.w >> 8u) & 0xFFFFu, MAX_GPU_DYN_LIGHTS);
  let first_d = dyn_light_lower_bound(cell, dyn_count);
  for (var di: u32 = first_d; di < dyn_count; di = di + 1u) {
    let dl = dyn_lights[di];
    if (dl.cell_flags.x != cell) { break; }
    if (only_shadow_dyn && (dl.cell_flags.y & LIGHT_FLAG_CASTS_SHADOW) == 0u) { continue; }
    let w = dyn_light_target_weight(dl, pos, n);
    if (w <= 0.0) { continue; }
    sum_w = sum_w + w;
    if (cand_count == 0u) {
      chosen_is_dyn = true;
      chosen_idx = di;
      w_chosen = w;
    } else {
      let r = select(hash_f32(seed_sel, cand_count), u_dith, cand_count == 1u);
      if (r * sum_w < w) {
        chosen_is_dyn = true;
        chosen_idx = di;
        w_chosen = w;
      }
    }
    cand_count = cand_count + 1u;
  }

  if (cand_count == 0u || w_chosen <= 0.0) {
    return empty;
  }

  let ris_mult = sum_w / w_chosen;
  let stoch_flag = select(0u, LLS_FLAG_STOCHASTIC, cand_count > 1u);

  if (!chosen_is_dyn) {
    let raw = c.light_src[chosen_idx];
    let src = light_src_cell(raw);
    let prof_id = light_src_profile(raw);
    let prof = light_profile_get(prof_id);
    let q = c.lights[chosen_idx].xyz + vec3<f32>((xi.x - 0.5) * prof.geom.x, (xi.y - 0.5) * prof.geom.y, 0.0);
    let irr = luminaire_point_irradiance(src, prof_id, q, pos);
    if (irr.x <= 0.0 && irr.y <= 0.0 && irr.z <= 0.0) {
      return empty;
    }
    var flags = LLS_FLAG_SAMPLED_EMITTER | stoch_flag;
    if (cell_light(cells[src]) == LIGHT_FLICKER) {
      flags = flags | LLS_FLAG_REACTIVE;
    }
    return LocalLightSample(q, src, irr * ris_mult, true, flags);
  }

  let dl = dyn_lights[chosen_idx];
  let shape = dl.cell_flags.y & LIGHT_FLAG_SHAPE_MASK;
  let two_sided = (dl.cell_flags.y & LIGHT_FLAG_TWO_SIDED) != 0u;
  let sampled_em = (dl.cell_flags.y & LIGHT_FLAG_SAMPLED_EMITTER) != 0u;
  let is_reactive = (dl.cell_flags.y & LIGHT_FLAG_REACTIVE) != 0u;
  let center = dl.pos_radius.xyz;
  let rad = max(dl.pos_radius.w, 0.1);
  let d_c = length(center - pos);
  let win = point_window(d_c, rad);
  let intensity_cd = dyn_light_intensity_cd(dl);
  let spot_cos = dyn_light_spot_cos(dl);

  var q = center;
  var irr = vec3<f32>(0.0);
  if (shape == LIGHT_SHAPE_POINT) {
    irr = unified_light_irradiance(
      intensity_cd, q, pos, vec3<f32>(0.0, 0.0, -1.0), false, false, dl.spot_dir_cos.xyz, spot_cos, win,
    );
  } else if (shape == LIGHT_SHAPE_SPHERE) {
    let r_s = max(dl.axis_u_half.w, 0.0);
    if (r_s > 1.0e-4 && d_c > r_s + 1.0e-3) {
      let to_pos = (pos - center) / d_c;
      let cos_min = clamp(r_s / d_c, 0.0, 0.999);
      let cos_t = mix(cos_min, 1.0, clamp(xi.x, 0.0, 1.0));
      let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
      let phi = TAU * xi.y;
      let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(to_pos.z) < 0.9);
      let t_ax = normalize(cross(up_ref, to_pos));
      let b_ax = cross(to_pos, t_ax);
      let cap_n = normalize(t_ax * (cos(phi) * sin_t) + b_ax * (sin(phi) * sin_t) + to_pos * cos_t);
      q = center + cap_n * r_s;
      let cap_scale = 2.0 * (1.0 - cos_min);
      irr = unified_light_irradiance(
        intensity_cd * cap_scale, q, pos, cap_n, true, false, dl.spot_dir_cos.xyz, spot_cos, win,
      );
    } else {
      irr = unified_light_irradiance(
        intensity_cd, q, pos, vec3<f32>(0.0, 0.0, -1.0), false, false, dl.spot_dir_cos.xyz, spot_cos, win,
      );
    }
  } else {
    let n_len2 = dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz);
    let emit_n = select(vec3<f32>(0.0, 0.0, -1.0), dl.spot_dir_cos.xyz * inverseSqrt(n_len2), n_len2 > 1.0e-12);
    if (shape == LIGHT_SHAPE_RECT) {
      q = center
        + dl.axis_u_half.xyz * ((xi.x * 2.0 - 1.0) * max(dl.axis_u_half.w, 0.0))
        + dl.axis_v_half.xyz * ((xi.y * 2.0 - 1.0) * max(dl.axis_v_half.w, 0.0));
    } else {
      let r_d = max(dl.axis_u_half.w, 0.0) * sqrt(clamp(xi.x, 0.0, 1.0));
      let phi = TAU * xi.y;
      q = center + (dl.axis_u_half.xyz * cos(phi) + dl.axis_v_half.xyz * sin(phi)) * r_d;
    }
    if (sampled_em && two_sided) {
      q = q + emit_n * select(-0.01, 0.01, dot(pos - center, emit_n) >= 0.0);
    }
    irr = unified_light_irradiance(
      intensity_cd, q, pos, emit_n, true, two_sided, dl.spot_dir_cos.xyz, spot_cos, win,
    );
  }

  if (irr.x <= 0.0 && irr.y <= 0.0 && irr.z <= 0.0) {
    return empty;
  }
  var flags = stoch_flag;
  if (sampled_em) {
    flags = flags | LLS_FLAG_SAMPLED_EMITTER;
  }
  if (is_reactive) {
    flags = flags | LLS_FLAG_REACTIVE;
  }
  return LocalLightSample(q, NO_CELL, irr * ris_mult, true, flags);
}

fn pick_local_light(cell: u32, pos: vec3<f32>, n: vec3<f32>, xi: vec2<f32>) -> LocalLightSample {
  let seed = hash_u32(bitcast<u32>(xi.x), bitcast<u32>(xi.y) ^ 0x9E3779B9u);
  let u_sel = hash_f32(seed, 0u);
  return pick_local_light_ris(cell, pos, n, xi, u_sel, seed, false);
}

fn phys_dynamic_lights(
  cell: u32,
  pos: vec3<f32>,
  shade_n: vec3<f32>,
  view_dir: vec3<f32>,
  primary_dir: vec3<f32>,
  f0: vec3<f32>,
  rough: f32,
  t: f32,
  include_shadowed: bool,
  // Thin-sheet translucency (0..1): a light in front adds `1 - trans` of its diffuse and specular,
  // a light behind the surface adds `trans` of its irradiance over pi to `through`.
  trans: f32,
  // Subsurface class (0 = none): the diffuse response of a light in front (`subsurface_response`).
  sss: u32,
  // Receiver-to-light distance floor in cells (0 = none; `VIEW_MODEL_MIN_LIGHT_DIST` for view models).
  min_dist_cells: f32,
  // Light from behind a translucent sheet (see `trans`); the caller adds it (`pp_add_through`).
  through: ptr<function, vec3<f32>>,
) -> LightAcc {
  var acc = LightAcc(vec3<f32>(0.0), vec3<f32>(0.0));
  let min_d2 = MIN_LIGHT_DIST_M * MIN_LIGHT_DIST_M;
  let floor_m = min_dist_cells * METRES_PER_CELL;
  let floor_d2 = max(floor_m * floor_m, min_d2);

  // Flashlight (analytic, unshadowed)
  if ((u.mode_flags.w & 4u) != 0u) {
    let spot_cos = dot(primary_dir, u.cam_fwd_aspect.xyz);
    let cone = smoothstep(u.sun_dir.w, min(u.sun_dir.w + 0.10, 0.999), spot_cos);
    if (cone > 0.0) {
      let d_m = t * METRES_PER_CELL;
      let win = point_window(t, max(u.sky_horizon.w, 1.0));
      let intensity = u.flash_color_cd.rgb * max(u.flash_color_cd.w, 0.0);
      let irr = intensity * (cone * win / max(d_m * d_m, floor_d2)) * (1.0 - trans);
      let ndl = max(dot(shade_n, view_dir), 0.0);
      acc.diff = acc.diff + irr * (subsurface_response(ndl, sss) / PI);
      acc.spec = acc.spec + irr * brdf_spec(shade_n, view_dir, view_dir, f0, rough);
    }
  }

  // Dynamic lights unfolded into `cell` (sorted by cell_flags.x). Shadowed dynamic lights are
  // handled via RIS in `JOB_LIGHT0`/`JOB_LIGHT1` unless `include_shadowed` is true (Quality::Off
  // or view models).
  let dyn_count = (u.mode_flags.w >> 8u) & 0xFFFFu;
  let max_d = min(dyn_count, MAX_GPU_DYN_LIGHTS);
  let first = dyn_light_lower_bound(cell, max_d);
  for (var di: u32 = first; di < max_d; di = di + 1u) {
    let dl = dyn_lights[di];
    if (dl.cell_flags.x != cell) { break; }
    if (!include_shadowed && (dl.cell_flags.y & LIGHT_FLAG_CASTS_SHADOW) != 0u) { continue; }
    let lv = dl.pos_radius.xyz - pos;
    let dist = length(lv);
    let rad = max(dl.pos_radius.w, 0.1);
    if (dist >= rad || dist < 1.0e-4) { continue; }
    let ldir = lv / dist;
    let ndl_raw = dot(shade_n, ldir);
    let ndl = max(ndl_raw, 0.0);
    let behind = ndl_raw < 0.0 && trans > 0.0;
    if (ndl <= 0.0 && !behind) { continue; }
    let shape = dl.cell_flags.y & LIGHT_FLAG_SHAPE_MASK;
    let has_emit_cos = shape == LIGHT_SHAPE_RECT || shape == LIGHT_SHAPE_DISC;
    let n_len2 = dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz);
    let emit_n = select(vec3<f32>(0.0, 0.0, -1.0), dl.spot_dir_cos.xyz * inverseSqrt(n_len2), n_len2 > 1.0e-12);
    let two_sided = (dl.cell_flags.y & LIGHT_FLAG_TWO_SIDED) != 0u;
    let irr = unified_light_irradiance(
      dyn_light_intensity_cd(dl),
      dl.pos_radius.xyz,
      pos,
      emit_n,
      has_emit_cos,
      two_sided,
      dl.spot_dir_cos.xyz,
      dyn_light_spot_cos(dl),
      point_window(dist, rad),
    );
    if (irr.x <= 0.0 && irr.y <= 0.0 && irr.z <= 0.0) { continue; }
    // `unified_light_irradiance` divides by max(d^2, MIN_LIGHT_DIST_M^2); raise that floor.
    let d2_m = max(dist * dist * (METRES_PER_CELL * METRES_PER_CELL), min_d2);
    let irr_f = irr * (d2_m / max(d2_m, floor_d2));
    if (behind) {
      *through = *through + irr_f * (trans * -ndl_raw / PI);
      continue;
    }
    let irr_front = irr_f * (1.0 - trans);
    acc.diff = acc.diff + irr_front * (subsurface_response(ndl, sss) / PI);
    acc.spec = acc.spec + irr_front * brdf_spec(shade_n, view_dir, ldir, f0, rough);
  }
  return acc;
}

fn hit_is_sampled_emitter(hit: PendingHit) -> bool {
  if (hit.surf == SURF_MESH && hit.index < u.counts.w) {
    return (mesh_insts[hit.index].inst_info.z & INST_FLAG_SAMPLED_EMITTER) != 0u;
  }
  if (hit.surf == SURF_CEIL && hit.cell < u.counts.y) {
    let kind = cell_light(cells[hit.cell]);
    return kind == LIGHT_ON || kind == LIGHT_FLICKER;
  }
  return false;
}
