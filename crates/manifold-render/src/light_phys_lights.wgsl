// Physical local light selection, unshadowed dynamic/flashlight lighting, and sampled-emitter test
// (stage-0 ports; R5 replaces pick_local_light and phys_dynamic_lights with physical units).

fn pick_local_light(cell: u32, pos: vec3<f32>, n: vec3<f32>, xi: vec2<f32>) -> LocalLightSample {
  let c = cells[cell];
  let cell_count = u.counts.y;
  let time = u.light_time.w;
  var m: u32 = 0u;
  for (var li: i32 = 0; li < LIGHTS_PER_CELL; li = li + 1) {
    let lsrc = c.light_src[li];
    if (lsrc == NO_CELL || lsrc >= cell_count) { continue; }
    let src_lk = cell_light(cells[lsrc]);
    let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
    if (flick > 0.001) {
      m = m + 1u;
    }
  }
  if (m == 0u) {
    return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
  }
  let scaled = xi.x * f32(m);
  let target_k = min(u32(scaled), m - 1u);
  let j1 = fract(scaled) - 0.5;
  let j2 = xi.y - 0.5;
  var seen: u32 = 0u;
  for (var li: i32 = 0; li < LIGHTS_PER_CELL; li = li + 1) {
    let lsrc = c.light_src[li];
    if (lsrc == NO_CELL || lsrc >= cell_count) { continue; }
    let src_lk = cell_light(cells[lsrc]);
    let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
    if (flick <= 0.001) { continue; }
    if (seen == target_k) {
      let linfo = c.lights[li];
      let target_p = linfo.xyz + vec3<f32>(j1 * 0.40, j2 * 0.28, -0.015);
      let lv = target_p - (pos + n * 0.004);
      let ldist = length(lv);
      if (ldist < 1.0e-3) {
        return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
      }
      let light_lin = srgb_to_lin(u.light_time.rgb);
      let weight = light_lin * (f32(m) * linfo.w * flick * falloff_luminaire_styl(ldist));
      return LocalLightSample(target_p, lsrc, weight, true);
    }
    seen = seen + 1u;
  }
  return LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
}

fn phys_dynamic_lights(
  cell: u32,
  pos: vec3<f32>,
  shade_n: vec3<f32>,
  view_dir: vec3<f32>,
  primary_dir: vec3<f32>,
  f0: vec3<f32>,
  rough: f32,
  diff_energy: f32,
  t: f32,
) -> LightAcc {
  var acc = LightAcc(vec3<f32>(0.0), vec3<f32>(0.0));
  // Flashlight
  if ((u.mode_flags.w & 4u) != 0u) {
    let spot_cos = dot(primary_dir, u.cam_fwd_aspect.xyz);
    let cone = smoothstep(u.sun_dir.w, min(u.sun_dir.w + 0.10, 0.999), spot_cos);
    if (cone > 0.0) {
      let atten = cone * falloff_flashlight_styl(t, u.sky_horizon.w);
      let fl_col = vec3<f32>(1.0, 0.94, 0.82) * (u.sun_color.w * atten);
      let term = phys_light_terms(shade_n, view_dir, view_dir, f0, rough, diff_energy, fl_col);
      acc.diff = acc.diff + term.diff;
      acc.spec = acc.spec + term.spec;
    }
  }
  // Dynamic point / spot lights unfolded into `cell`
  let dyn_count = (u.mode_flags.w >> 8u) & 0xFFFFu;
  let max_d = min(dyn_count, 256u);
  for (var di: u32 = 0u; di < max_d; di = di + 1u) {
    let dl = dyn_lights[di];
    if (dl.cell_flags.x != cell) { continue; }
    let lv = dl.pos_radius.xyz - pos;
    let dist = length(lv);
    let rad = max(dl.pos_radius.w, 0.1);
    if (dist >= rad || dist < 1.0e-4) { continue; }
    let ldir = lv / dist;
    let ndl = max(dot(shade_n, ldir), 0.0);
    if (ndl <= 0.0) { continue; }
    var spot = 1.0;
    if (dl.spot_dir_cos.w > 0.01 && dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz) > 1.0e-12) {
      let sc = dot(-ldir, normalize(dl.spot_dir_cos.xyz));
      spot = smoothstep(dl.spot_dir_cos.w, min(dl.spot_dir_cos.w + 0.12, 0.999), sc);
      if (spot <= 0.001) { continue; }
    }
    let atten = spot * falloff_dynamic_styl(dist, rad);
    let lcol = srgb_to_lin(dl.color_intensity.rgb) * (dl.color_intensity.w * atten);
    let term = phys_light_terms(shade_n, view_dir, ldir, f0, rough, diff_energy, lcol);
    acc.diff = acc.diff + term.diff;
    acc.spec = acc.spec + term.spec;
  }
  return acc;
}

fn hit_is_sampled_emitter(hit: PendingHit) -> bool {
  if (hit.surf == SURF_MESH && hit.index < u.counts.w) {
    return (mesh_insts[hit.index].inst_info.z & INST_FLAG_SAMPLED_EMITTER) != 0u;
  }
  return false;
}
