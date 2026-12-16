// Physical local light selection (profiled ceiling-panel luminaires), unified physical inverse-square
// falloff with emitter cosine, unshadowed dynamic/flashlight lighting in candela/lux, and
// sampled-emitter classification (shared by light and probe modules).

const PANEL_SIZE: vec2<f32> = vec2<f32>(0.52, 0.32);             // default CEIL_TILE panel (uv 0.24..0.76 x 0.34..0.66)
const PANEL_RADIANCE: vec3<f32> = vec3<f32>(3.8, 3.648, 3.268);  // (1.0, 0.96, 0.86) * 3.8, stylised units
const DYN_CD_PER_UNIT: f32 = 13659.84;                           // PI * STYL_TO_NITS * (1.15 / 0.65) * 4
const FLASH_CD_PER_UNIT: f32 = 42893.21;                         // PI * STYL_TO_NITS * 4 / 0.18
const MIN_LIGHT_DIST_M: f32 = 0.1;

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

fn pick_local_light(cell: u32, pos: vec3<f32>, n: vec3<f32>, xi: vec2<f32>) -> LocalLightSample {
  let c = cells[cell];
  var m: u32 = 0u;
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    if (luminaire_usable(c, k)) {
      m = m + 1u;
    }
  }
  if (m == 0u) {
    return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
  }
  let scaled = xi.x * f32(m);
  let target_j = min(u32(scaled), m - 1u);
  let xx = scaled - f32(target_j);
  var seen: u32 = 0u;
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    if (!luminaire_usable(c, k)) { continue; }
    if (seen == target_j) {
      let raw = c.light_src[k];
      let src = light_src_cell(raw);
      let prof_id = light_src_profile(raw);
      let prof = light_profile_get(prof_id);
      let q = c.lights[k].xyz + vec3<f32>((xx - 0.5) * prof.geom.x, (xi.y - 0.5) * prof.geom.y, 0.0);
      let irr = luminaire_point_irradiance(src, prof_id, q, pos);
      if (irr.x <= 0.0 && irr.y <= 0.0 && irr.z <= 0.0) {
        return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
      }
      return LocalLightSample(q, src, irr * f32(m), true);
    }
    seen = seen + 1u;
  }
  return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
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

fn phys_dynamic_lights(
  cell: u32,
  pos: vec3<f32>,
  shade_n: vec3<f32>,
  view_dir: vec3<f32>,
  primary_dir: vec3<f32>,
  f0: vec3<f32>,
  rough: f32,
  t: f32,
) -> LightAcc {
  var acc = LightAcc(vec3<f32>(0.0), vec3<f32>(0.0));
  let min_d2 = MIN_LIGHT_DIST_M * MIN_LIGHT_DIST_M;

  // Flashlight (analytic, unshadowed)
  if ((u.mode_flags.w & 4u) != 0u) {
    let spot_cos = dot(primary_dir, u.cam_fwd_aspect.xyz);
    let cone = smoothstep(u.sun_dir.w, min(u.sun_dir.w + 0.10, 0.999), spot_cos);
    if (cone > 0.0) {
      let d_m = t * METRES_PER_CELL;
      let win = point_window(t, max(u.sky_horizon.w, 1.0));
      let intensity = vec3<f32>(1.0, 0.94, 0.82) * (max(u.sun_color.w, 0.0) * FLASH_CD_PER_UNIT);
      let irr = intensity * (cone * win / max(d_m * d_m, min_d2));
      let ndl = max(dot(shade_n, view_dir), 0.0);
      acc.diff = acc.diff + irr * (ndl / PI);
      acc.spec = acc.spec + irr * brdf_spec(shade_n, view_dir, view_dir, f0, rough);
    }
  }

  // Dynamic lights unfolded into `cell` (sorted by cell_flags.x)
  let dyn_count = (u.mode_flags.w >> 8u) & 0xFFFFu;
  let max_d = min(dyn_count, MAX_GPU_DYN_LIGHTS);
  let first = dyn_light_lower_bound(cell, max_d);
  for (var di: u32 = first; di < max_d; di = di + 1u) {
    let dl = dyn_lights[di];
    if (dl.cell_flags.x != cell) { break; }
    let lv = dl.pos_radius.xyz - pos;
    let dist = length(lv);
    let rad = max(dl.pos_radius.w, 0.1);
    if (dist >= rad || dist < 1.0e-4) { continue; }
    let ldir = lv / dist;
    let ndl = max(dot(shade_n, ldir), 0.0);
    if (ndl <= 0.0) { continue; }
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
    acc.diff = acc.diff + irr * (ndl / PI);
    acc.spec = acc.spec + irr * brdf_spec(shade_n, view_dir, ldir, f0, rough);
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
