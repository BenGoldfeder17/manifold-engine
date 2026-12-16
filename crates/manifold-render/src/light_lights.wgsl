// Stylised dynamic lights, quality-Off unshadowed lighting, and luminaire shadow job starts (jobs 0-3).
// Frozen after stage 0.

struct JobStart {
  ok: bool,                 // false: the job is skipped (continue before ray starts)
  o: vec3<f32>,             // ray origin (hit chart), with per-job normal offset
  tmax: f32,
  d: vec3<f32>,
  weight: vec3<f32>,        // job_weight (shadow jobs)
  ldir: vec3<f32>,          // job_ldir (shadow jobs)
  throughput: vec3<f32>,    // refl_throughput (job 5)
}

// Dynamic colored point & spotlights unfolded into `hit_cell`'s local chart.
fn dynamic_lights_styl(
  acc_in: LightAcc,
  hit_cell: u32,
  hit_pos: vec3<f32>,
  shade_n: vec3<f32>,
  view_dir: vec3<f32>,
  f0: vec3<f32>,
  rough: f32,
  diff_energy: f32,
) -> LightAcc {
  var acc = acc_in;
  let dyn_count = (u.mode_flags.w >> 8u) & 0xFFFFu;
  let max_d = min(dyn_count, MAX_GPU_DYN_LIGHTS);
  let first = dyn_light_lower_bound(hit_cell, max_d);
  for (var di: u32 = first; di < max_d; di = di + 1u) {
    let dl = dyn_lights[di];
    if (dl.cell_flags.x != hit_cell) { break; }
    let lv = dl.pos_radius.xyz - hit_pos;
    let dist = length(lv);
    let rad = max(dl.pos_radius.w, 0.1);
    if (dist >= rad || dist < 1.0e-4) { continue; }
    let ldir = lv / dist;
    let ndl = max(dot(shade_n, ldir), 0.0);
    if (ndl <= 0.0) { continue; }
    var spot = 1.0;
    // A spot cone needs a direction; a zero direction means an omnidirectional point light.
    if (dl.spot_dir_cos.w > 0.01 && dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz) > 1.0e-12) {
      let sc = dot(-ldir, normalize(dl.spot_dir_cos.xyz));
      spot = smoothstep(dl.spot_dir_cos.w, min(dl.spot_dir_cos.w + 0.12, 0.999), sc);
      if (spot <= 0.001) { continue; }
    }
    let win = clamp(1.0 - (dist / rad) * (dist / rad), 0.0, 1.0);
    let atten = (win * win * spot) / (0.28 + 0.65 * dist * dist);
    let lcol = srgb_to_lin(dl.color_intensity.rgb) * (dl.color_intensity.w * atten * 1.15);
    acc.diff = acc.diff + lcol * (ndl * diff_energy);
    acc.spec = acc.spec + lcol * ggx_specular(shade_n, view_dir, ldir, f0, rough);
  }
  return acc;
}

// Quality-Off / view-model analytical unshadowed ceiling lights and view-model open-sky sun.
fn quality_off_styl(
  acc_in: LightAcc,
  c: Cell,
  hit_pos: vec3<f32>,
  shade_n: vec3<f32>,
  view_dir: vec3<f32>,
  f0: vec3<f32>,
  rough: f32,
  diff_energy: f32,
  time: f32,
  light_lin: vec3<f32>,
  sky_on: bool,
  hit_view_model: bool,
) -> LightAcc {
  var acc = acc_in;
  for (var li: i32 = 0; li < LIGHTS_PER_CELL; li = li + 1) {
    let raw_src = c.light_src[li];
    if (raw_src == NO_CELL) { continue; }
    let lsrc = light_src_cell(raw_src);
    if (lsrc >= u.counts.y) { continue; }
    let linfo = c.lights[li];
    let lv = linfo.xyz - hit_pos;
    let ldist = length(lv);
    if (ldist < 1.0e-4) { continue; }
    let ldir = lv / ldist;
    let ndl = max(dot(shade_n, ldir), 0.0);
    if (ndl <= 0.0) { continue; }
    let src_lk = cell_light(cells[lsrc]);
    let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
    let rad = light_lin * (linfo.w * flick * 1.65 / (0.75 + 0.50 * ldist * ldist));
    acc.diff = acc.diff + rad * (ndl * diff_energy);
    acc.spec = acc.spec + rad * ggx_specular(shade_n, view_dir, ldir, f0, rough);
  }
  // A view model under open sky gets the sun, unshadowed (it casts no rays of its own), with
  // the weight the sun shadow job gives an unoccluded hit.
  if (hit_view_model && sky_on && cell_ceil_mat(c) == MAT_SKY) {
    let sdir = normalize(u.sun_dir.xyz);
    let ndl = max(dot(shade_n, sdir), 0.0);
    if (ndl > 0.0 && sdir.z > 0.01) {
      let sun_w = srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 1.15);
      acc.diff = acc.diff + sun_w * (ndl * diff_energy);
      acc.spec = acc.spec + sun_w * ggx_specular(shade_n, view_dir, sdir, f0, rough);
    }
  }
  return acc;
}

// Jobs 0-3: luminaire `li` of cell `c`.
fn start_light_job_styl(
  li: u32,
  c: Cell,
  hit_pos: vec3<f32>,
  geom_n: vec3<f32>,
  shade_n: vec3<f32>,
  pixel_seed: u32,
  time: f32,
  light_lin: vec3<f32>,
  cell_count: u32,
) -> JobStart {
  var js: JobStart;
  js.ok = false;
  let raw_src = c.light_src[li];
  if (raw_src == NO_CELL) { return js; }
  let lsrc = light_src_cell(raw_src);
  if (lsrc >= cell_count) { return js; }
  let linfo = c.lights[li];
  let j1 = hash_f32(pixel_seed, li * 13u + 1u) - 0.5;
  let j2 = hash_f32(pixel_seed, li * 13u + 2u) - 0.5;
  // Area-light soft shadow jitter across the ceiling luminaire panel (`0.42 x 0.28`)
  let target_p = linfo.xyz + vec3<f32>(j1 * 0.40, j2 * 0.28, -0.015);
  let lv = target_p - (hit_pos + geom_n * 0.004);
  let ldist = length(lv);
  if (ldist < 1.0e-3) { return js; }
  let ldir = lv / ldist;
  let ndl = max(dot(shade_n, ldir), 0.0);
  if (ndl <= 0.0) { return js; }
  let src_lk = cell_light(cells[lsrc]);
  let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
  if (flick <= 0.001) { return js; }

  js.ok = true;
  js.ldir = ldir;
  js.weight = light_lin * (linfo.w * flick * 1.95 / (0.65 + 0.52 * ldist * ldist));
  js.o = hit_pos + geom_n * 0.004;
  js.d = ldir;
  js.tmax = max(ldist - 0.025, 0.005);
  return js;
}
