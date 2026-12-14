// Stylised procedural sky dome and cloud layer (shared by light, probe, and physical resolve).
// Frozen after stage 0.

fn eval_sky_radiance(ray_d: vec3<f32>) -> vec3<f32> {
  let zen = srgb_to_lin(u.sky_zenith.rgb);
  let hor = srgb_to_lin(u.sky_horizon.rgb);
  let elev = max(ray_d.z, 0.0);
  let up_t = pow(elev, 0.58);
  var sky = mix(hor, zen, up_t);

  // Subtle horizon atmospheric scattering band
  let horiz_glow = exp(-elev * 7.5);
  sky = sky + hor * horiz_glow * 0.28;

  // Rayleigh + Mie solar scattering halo & sharp sun disc
  let sun_d = normalize(u.sun_dir.xyz);
  let mu = max(dot(ray_d, sun_d), 0.0);
  let sun_lin = srgb_to_lin(u.sun_color.rgb) * u.sky_zenith.w;
  let mie_wide = pow(mu, 6.0) * 0.16;
  let mie_tight = pow(mu, 48.0) * 0.45;
  let disc = smoothstep(0.9986, 0.9996, mu) * 8.0;
  sky = sky + sun_lin * (mie_wide + mie_tight + disc);

  // Soft sunlit procedural cloud layer above horizon
  if (ray_d.z > 0.04) {
    let cuv = ray_d.xy / (ray_d.z + 0.18) * 1.45 + vec2<f32>(u.light_time.w * 0.006, 0.0);
    let cl = sky_noise2(cuv) * 0.58 + sky_noise2(cuv * 2.3 + vec2<f32>(4.1, 1.7)) * 0.28 + sky_noise2(cuv * 5.1) * 0.14;
    let density = smoothstep(0.54, 0.84, cl) * smoothstep(0.04, 0.28, ray_d.z) * 0.52;
    let cloud_lit = mix(hor * 0.85 + vec3<f32>(0.08), sun_lin * 0.95 + hor * 0.5, 0.45 + 0.55 * pow(mu, 2.0));
    sky = mix(sky, cloud_lit, density);
  }
  return max(sky, vec3<f32>(0.0));
}
