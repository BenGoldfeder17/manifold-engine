// Physical indirect diffuse probe lookup (stage-0 SH sky x corner ambient; R24b/R30b replace).

fn indirect_diffuse_primary(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
}

fn secondary_probe_irradiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return sky_irradiance_sh(n) * eval_corner_ambient(cells[cell], pos.xy);
}

fn probe_debug_radiance(cell: u32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
  return indirect_diffuse_primary(cell, pos, n) / PI;
}
