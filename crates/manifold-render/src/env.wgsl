// Physical environment uniform record (512 bytes; bound by each pass at its own index).
// Frozen after stage 0; R4 fills the per-frame values and SH basis notes.

struct EnvUniforms {
  // x = pre-exposure P of this frame (stylised: 1.0); y = EV100; z = previous frame's P;
  // w = x / z (history scale; 1 after a scene reset).
  exposure: vec4<f32>,
  // xyz = unit direction to the sun (root frame); w = angular radius (radians).
  sun_dir_radius: vec4<f32>,
  // rgb = sun-disc radiance (cd/m2, not pre-exposed); w = illuminance at normal incidence (lux).
  sun_radiance: vec4<f32>,
  // L2 spherical harmonics of sky radiance (rgb, w = 0), cd/m2, root frame, sun disc excluded.
  sky_sh: array<vec4<f32>, 9>,
  // rgb = fog colour / in-scatter albedo (linear); w = density per cell.
  fog: vec4<f32>,
  // x = height falloff per cell; y = base height (cells, root z); z = HG g; w = max opacity (0 = 1).
  fog_height: vec4<f32>,
  // x = primary range (60); y = secondary range (32); z = sun reach (96); w = near-field reach.
  ranges: vec4<f32>,
  // x = PROBE_SCALE; y = hysteresis; z = visibility softness; w = highest probe above floor (6).
  probe: vec4<f32>,
  // x = atlas width in cells; y = cells with probes; z = first slice cell; w = bit 0 folded.
  probe_grid: vec4<u32>,
  // x = sky model (0 gradient, 1 physical, 2 map); y = bit 0 physical, bit 1 raw, bit 2 sky on; zw reserved.
  flags: vec4<u32>,
  // rgb = ground albedo below the horizon; w = env map decode factor (cd/m2 per stored texel unit).
  ground: vec4<f32>,
  // Reserved for stage B (lights, far field, reconstructor).
  reserved: array<vec4<f32>, 13>,
}
