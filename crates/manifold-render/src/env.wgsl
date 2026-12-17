// Physical environment uniform record (512 bytes; bound by each pass at its own index).
// Frozen after stage 0.

struct EnvUniforms {
  // x = pre-exposure P of this frame (stylised: 1.0); y = EV100; z = previous frame's P;
  // w = x / z (history scale; 1 after a scene reset).
  exposure: vec4<f32>,
  // xyz = unit direction to the sun (root frame); w = angular radius (radians).
  sun_dir_radius: vec4<f32>,
  // rgb = sun-disc radiance (cd/m2, not pre-exposed); w = illuminance at normal incidence (lux).
  sun_radiance: vec4<f32>,
  // L2 real spherical harmonics of sky radiance (rgb, w = 0), cd/m2, root frame, z up, sun disc excluded.
  // Basis order: 0: 0.282095; 1: 0.488603*y; 2: 0.488603*z; 3: 0.488603*x; 4: 1.092548*x*y;
  // 5: 1.092548*y*z; 6: 0.315392*(3*z^2 - 1); 7: 1.092548*x*z; 8: 0.546274*(x^2 - y^2).
  // Cosine-lobe irradiance weights: A0 = pi, A1 = 2*pi/3, A2 = pi/4.
  sky_sh: array<vec4<f32>, 9>,
  // rgb = fog colour / in-scatter albedo (linear); w = density per cell.
  fog: vec4<f32>,
  // x = height falloff per cell; y = base height (cells, root z); z = HG g; w = max opacity (0 = 1).
  fog_height: vec4<f32>,
  // x = primary range (60 stylised, 160 physical); y = secondary range (32); z = sun reach (96); w = near-field reach.
  ranges: vec4<f32>,
  // x = PROBE_SCALE; y = hysteresis; z = visibility softness; w = highest probe above floor (6).
  probe: vec4<f32>,
  // x = atlas width in cells; y = cells with probes; z = first slice cell; w = bit 0 folded.
  probe_grid: vec4<u32>,
  // x = sky model (0 gradient, 1 physical, 2 map); y = bit 0 physical, bit 1 raw, bit 2 sky on;
  // z = bit 0 physical far-field active; w = physical ray features: bit 0 reflection rays,
  // bit 1 near-field GI rays, bit 2 sky reflection without a ray.
  flags: vec4<u32>,
  // rgb = ground albedo below the horizon; w = env map decode factor (cd/m2 per stored texel unit).
  ground: vec4<f32>,
  // Reserved for stage B (lights, far field, reconstructor).
  reserved: array<vec4<f32>, 13>,
}
