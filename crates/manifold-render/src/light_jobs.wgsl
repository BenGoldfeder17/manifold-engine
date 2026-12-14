// Stylised job starts for sun shadow (job 4), reflection (job 5), and 1-bounce GI (job 6).
// Frozen after stage 0.

fn start_job_styl(
  jid: u32,
  hit_pos: vec3<f32>,
  geom_n: vec3<f32>,
  shade_n: vec3<f32>,
  inc_dir: vec3<f32>,
  view_dir: vec3<f32>,
  f0: vec3<f32>,
  rough: f32,
  gloss: f32,
  metallic: f32,
  pixel_seed: u32,
  quality: u32,
  sky_on: bool,
) -> JobStart {
  var js: JobStart;
  js.ok = false;
  if (jid == 4u) {
    if (!sky_on) { return js; }
    let j1 = (hash_f32(pixel_seed, 71u) - 0.5) * 0.02;
    let j2 = (hash_f32(pixel_seed, 73u) - 0.5) * 0.02;
    let sdir = normalize(u.sun_dir.xyz + vec3<f32>(j1, j2, 0.0));
    let ndl = max(dot(shade_n, sdir), 0.0);
    if (ndl <= 0.0 || sdir.z <= 0.01) { return js; }

    js.ok = true;
    js.ldir = sdir;
    js.weight = srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 1.15);
    js.o = hit_pos + geom_n * 0.005;
    js.d = sdir;
    js.tmax = 24.0;
    return js;
  } else if (jid == 5u) {
    if (quality < 2u || (gloss < 0.06 && rough > 0.72)) { return js; }
    var refl_d = reflect(inc_dir, shade_n);
    if (rough > 0.04) {
      let r1 = hash_f32(pixel_seed, 97u) - 0.5;
      let r2 = hash_f32(pixel_seed, 101u) - 0.5;
      let r3 = hash_f32(pixel_seed, 103u) - 0.5;
      refl_d = normalize(refl_d + vec3<f32>(r1, r2, r3) * (rough * rough * 0.42));
    }
    if (dot(refl_d, geom_n) <= 0.001) { return js; }
    let ndv_r = max(dot(shade_n, view_dir), 0.0);
    let fresnel_rgb = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv_r, 5.0) * clamp(1.0 - rough * 0.85, 0.05, 1.0);
    js.throughput = clamp(fresnel_rgb * mix(0.92, 1.0, metallic) * select(1.0, 0.96, gloss > 0.92), vec3<f32>(0.0), vec3<f32>(0.97));
    js.ok = true;
    js.o = hit_pos + geom_n * 0.005;
    js.d = refl_d;
    js.tmax = 32.0;
    return js;
  } else if (jid == 6u) {
    if (quality < 3u) { return js; }
    let r1 = hash_f32(pixel_seed, 131u);
    let r2 = hash_f32(pixel_seed, 137u);
    let gi_d = cosine_hemisphere(shade_n, r1, r2);
    if (dot(gi_d, geom_n) <= 0.001) { return js; }
    js.ok = true;
    js.o = hit_pos + geom_n * 0.006;
    js.d = gi_d;
    js.tmax = 12.0;
    return js;
  }
  return js;
}
