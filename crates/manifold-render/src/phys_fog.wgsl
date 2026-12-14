// Physical fog colour, attenuation, and open-sky openness (stage-0 exponential port; R23 replaces fog_apply/fog_colour).

fn fog_colour(dir_root: vec3<f32>) -> vec3<f32> {
  var fog_col = srgb_to_lin(u.fog_info.rgb);
  if ((u.mode_flags.w & 2u) != 0u) {
    let sun_mu = max(dot(dir_root, normalize(u.sun_dir.xyz)), 0.0);
    let scatter = pow(sun_mu, 6.0) * 0.25 * u.sky_zenith.w;
    fog_col = mix(fog_col, srgb_to_lin(u.sky_horizon.rgb) * 0.45, 0.45)
      + srgb_to_lin(u.sun_color.rgb) * (scatter * 0.22);
  }
  return max(fog_col, vec3<f32>(0.0));
}

fn fog_apply(lit: vec3<f32>, dir_root: vec3<f32>, t: f32, cam_z: f32, openness: f32) -> vec3<f32> {
  let density = u.fog_info.w;
  if (density <= 0.0) {
    return lit;
  }
  let fog_f = clamp(1.0 - exp(-t * density), 0.0, 1.0);
  return mix(lit, fog_colour(dir_root), fog_f);
}

fn fog_openness(from_cell: u32, to_cell: u32) -> f32 {
  let n = arrayLength(&cells);
  if (from_cell < n && cell_ceil_mat(cells[from_cell]) == MAT_SKY) {
    return 1.0;
  }
  if (to_cell < n && cell_ceil_mat(cells[to_cell]) == MAT_SKY) {
    return 1.0;
  }
  return 0.0;
}
