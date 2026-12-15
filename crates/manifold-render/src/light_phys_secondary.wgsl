// Physical secondary-hit shading, called once after the ray walk (shared by light and probe modules).

// Radiance leaving `hit` toward the ray origin (cd/m2), before `hit.throughput`. `light` / `light_vis`
// carry a sampled local light and its visibility; `exclude_emitters` omits emission on sampled emitters.
fn shade_secondary(hit: PendingHit, light: LocalLightSample, light_vis: f32, exclude_emitters: bool) -> vec3<f32> {
  if (hit.state == SLOT_EMPTY || hit.state == SLOT_UNKNOWN) {
    return vec3<f32>(0.0);
  }

  let chart = pending_chart(hit);
  let camera_mirrored = (u.mode_flags.w & 1u) != 0u;
  let dir_root = dir_hit_to_root(hit.dir, chart.y, (chart.x != 0u) != camera_mirrored);

  if (hit.state == SLOT_ESCAPED && hit.surf == SURF_SKY) {
    return sky_radiance(dir_root, 0.0);
  }
  if (hit.state == SLOT_ESCAPED && hit.surf == SURF_MISS) {
    return fog_colour(dir_root);
  }

  let c2 = cells[hit.cell];
  let n_f = select(hit.n, -hit.n, dot(hit.n, hit.dir) > 0.0);

  // Common physical irradiance (lux) at surface hits: sun + usable luminaires + probe term.
  var irr = secondary_probe_irradiance(hit.cell, hit.pos, n_f);
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    if (!luminaire_usable(c2, k)) { continue; }
    let src = c2.light_src[k];
    let q = c2.lights[k].xyz;
    let lv = q - hit.pos;
    let d = length(lv);
    if (d <= 1.0e-4) { continue; }
    let ndl = max(dot(n_f, lv / d), 0.0);
    if (ndl > 0.0) {
      irr = irr + luminaire_point_irradiance(src, q, hit.pos) * ndl;
    }
  }
  if ((env.flags.y & 4u) != 0u && env.sun_radiance.w > 0.0 && cell_ceil_mat(c2) == MAT_SKY) {
    let sd_raw = env.sun_dir_radius.xyz;
    let s_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(sd_raw), dot(sd_raw, sd_raw) > 1.0e-12);
    if (s_dir.z > 0.01) {
      let vis = select(1.0, hit.sun_vis, hit.sun_vis >= 0.0);
      irr = irr + sun_irradiance_rgb(env.sun_radiance) * (max(dot(n_f, s_dir), 0.0) * vis);
    }
  }

  if (hit.surf == SURF_MESH) {
    let tri = mesh_tris[hit.extra];
    let mc = srgb_eotf(unpack_rgba8_wgsl(tri.rgba).rgb);
    let me = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    let kd_diel = diffuse_factor(vec3<f32>(DIELECTRIC_F0), 0.0);
    return mc * kd_diel * (irr / PI) + mc * (me * 1.35 * STYL_TO_NITS);
  }

  let ss = cell_surface_sample(hit.cell, hit.surf, hit.pos, hit.n, hit.index, 0.0);
  let f0 = mix(vec3<f32>(DIELECTRIC_F0), ss.albedo, ss.metallic);
  let kd = diffuse_factor(f0, ss.metallic);
  var rad = ss.albedo * kd * (irr / PI) + ss.emission;
  if (hit.surf == SURF_WALL && hit.index < 4u) {
    let tint2 = edge_frame_tint(c2, hit.index);
    rad = rad + tint2.rgb * (tint2.w * edge_frame_weight(c2, hit.index, hit.pos) * STYL_TO_NITS);
  }
  return fog_apply(rad, dir_root, hit.t, u.cam_pos_tan.z, fog_openness(hit.cell, hit.cell));
}
