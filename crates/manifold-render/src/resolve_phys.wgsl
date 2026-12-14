// Physical composition of the raw light targets. Stage 0: no denoiser, no fog (R3c2 adds
// fog_apply), no NaN scrub (R4). `ray_dir` is the camera-chart primary direction, `ids` the
// raw G-buffer ids (surface, cell, chart rotation and mirror derivable as in fs_light).
fn resolve_phys_color(ip: vec2<i32>, ray_dir: vec3<f32>, ids: vec2<u32>, hit_t: f32) -> vec4<f32> {
  let diff = textureLoad(t_diff_irrad, ip, 0).rgb;
  let spec = textureLoad(t_spec_emissive, ip, 0).rgb;
  let albedo_lin = srgb_eotf(textureLoad(t_albedo_rough, ip, 0).rgb);
  let aux = textureLoad(t_aux, ip, 0).rgb;
  let sun = textureLoad(t_sun_term, ip, 0).rgb;
  let vis = textureLoad(t_sun_vis, ip, 0).a;
  let c = albedo_lin * diff + spec + aux + sun * max(vis, 0.0);
  return vec4<f32>(max(c, vec3<f32>(0.0)), 1.0);
}
