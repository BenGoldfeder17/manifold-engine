// Physical local light selection (ceiling-panel area luminaires), unshadowed dynamic/flashlight
// lighting in candela/lux, and sampled-emitter classification (shared by light and probe modules).

const PANEL_SIZE: vec2<f32> = vec2<f32>(0.52, 0.32);             // CEIL_TILE panel (uv 0.24..0.76 x 0.34..0.66)
const PANEL_RADIANCE: vec3<f32> = vec3<f32>(3.8, 3.648, 3.268);  // (1.0, 0.96, 0.86) * 3.8, stylised units
const DYN_CD_PER_UNIT: f32 = 13659.84;                           // PI * STYL_TO_NITS * (1.15 / 0.65) * 4
const FLASH_CD_PER_UNIT: f32 = 42893.21;                         // PI * STYL_TO_NITS * 4 / 0.18
const MIN_LIGHT_DIST_M: f32 = 0.1;

fn luminaire_usable(c: Cell, k: u32) -> bool {
  let src = c.light_src[k];
  if (src == NO_CELL || src >= u.counts.y) {
    return false;
  }
  let kind = cell_light(cells[src]);
  if (kind != LIGHT_ON && kind != LIGHT_FLICKER) {
    return false;
  }
  return light_flicker_level(kind, src, u.light_time.w) > 0.001;
}

// Emitted radiance (cd/m2) of cell `src`'s lit ceiling panel. Decodes `u.light_time.rgb` with
// `srgb_to_lin` (pow 2.2) to match the shared primary emission path so what is seen is what lights.
fn luminaire_radiance(src: u32) -> vec3<f32> {
  let kind = cell_light(cells[src]);
  let flick = light_flicker_level(kind, src, u.light_time.w);
  return PANEL_RADIANCE * (flick * STYL_TO_NITS) * srgb_to_lin(u.light_time.rgb);
}

// Normal-incidence irradiance at `pos` from the whole downward-facing ceiling panel centred at `q`.
fn luminaire_point_irradiance(src: u32, q: vec3<f32>, pos: vec3<f32>) -> vec3<f32> {
  let l = q - pos;
  let d2 = max(dot(l, l), 1.0e-4);
  let cos_l = max(l.z, 0.0) / sqrt(d2);
  return luminaire_radiance(src) * (cos_l * (PANEL_SIZE.x * PANEL_SIZE.y) / d2);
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
      let src = c.light_src[k];
      let q = c.lights[k].xyz + vec3<f32>((xx - 0.5) * PANEL_SIZE.x, (xi.y - 0.5) * PANEL_SIZE.y, 0.0);
      let l = q - pos;
      let d2 = dot(l, l);
      if (d2 <= 1.0e-8) {
        return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
      }
      let cos_l = max(l.z, 0.0) / sqrt(d2);
      if (cos_l <= 0.0) {
        return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
      }
      let weight = luminaire_radiance(src) * (cos_l * (PANEL_SIZE.x * PANEL_SIZE.y) / max(d2, 1.0e-4) * f32(m));
      return LocalLightSample(q, src, weight, true);
    }
    seen = seen + 1u;
  }
  return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
}

// Axial luminous intensity (cd) of a dynamic light record.
fn dyn_light_intensity_cd(dl: GpuDynamicLight) -> vec3<f32> {
  if ((dl.cell_flags.y & LIGHT_FLAG_PHYSICAL_CD) != 0u) {
    return max(dl.color_intensity.rgb, vec3<f32>(0.0)) * max(dl.color_intensity.w, 0.0);
  }
  return srgb_eotf(max(dl.color_intensity.rgb, vec3<f32>(0.0)))
    * (max(dl.color_intensity.w, 0.0) * DYN_CD_PER_UNIT);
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
    var emit_cos = 1.0;
    if (shape == LIGHT_SHAPE_RECT || shape == LIGHT_SHAPE_DISC) {
      let n_len2 = dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz);
      let emit_n = select(vec3<f32>(0.0, 0.0, -1.0), dl.spot_dir_cos.xyz * inverseSqrt(n_len2), n_len2 > 1.0e-12);
      let raw_c = dot(-ldir, emit_n);
      let two_sided = (dl.cell_flags.y & LIGHT_FLAG_TWO_SIDED) != 0u;
      emit_cos = select(max(raw_c, 0.0), abs(raw_c), two_sided);
      if (emit_cos <= 0.0) { continue; }
    }
    var spot = 1.0;
    if (dl.spot_dir_cos.w > 0.01 && dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz) > 1.0e-12) {
      let sc = dot(-ldir, normalize(dl.spot_dir_cos.xyz));
      spot = smoothstep(dl.spot_dir_cos.w, min(dl.spot_dir_cos.w + 0.12, 0.999), sc);
      if (spot <= 0.001) { continue; }
    }
    let d_m = dist * METRES_PER_CELL;
    let intensity = dyn_light_intensity_cd(dl);
    let irr = intensity * (emit_cos * spot * point_window(dist, rad) / max(d_m * d_m, min_d2));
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
