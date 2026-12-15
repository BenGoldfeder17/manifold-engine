// Physical light-pass secondary cell surface sampling: procedural material + custom PBR override.
// The light pass's only post-loop call of `evaluate_material` (probe module uses `cell_sample_probe.wgsl`).

fn cell_surface_sample(cell: u32, surf: u32, pos: vec3<f32>, n: vec3<f32>, index: u32, level: f32) -> SurfaceSample {
  let sec_c = cells[cell];
  let uvm2 = surface_uv_and_mat(sec_c, surf, pos, n, index);
  let mat2 = u32(uvm2.z);

  var m2: MatIn;
  m2.mat = mat2;
  m2.surf = select(2u, 1u, surf == SURF_CEIL);
  m2.uv = uvm2.xy;
  m2.cell_hash = cell_hash(sec_c);
  m2.zone = cell_zone(sec_c);
  m2.footprint = 0.02;
  let lk2 = cell_light(sec_c);
  let time = u.light_time.w;
  m2.light_level = light_flicker_level(lk2, cell, time);
  m2.light_kind = lk2;
  m2.time = time;
  let s2 = evaluate_material(m2);

  let light_lin = srgb_to_lin(u.light_time.rgb);
  var alb2 = s2.albedo;
  var em2 = s2.emissive * light_lin;
  if (mat2 < 255u && surf != SURF_EXIT_PANEL) {
    let base2 = custom_pbr_slots.slots[mat2 >> 2u][mat2 & 3u];
    if (base2 != NO_MESH_TEX) {
      let pdim2 = vec2<i32>(textureDimensions(t_custom_pbr));
      let pp2 = clamp(
        vec2<i32>(fract(uvm2.xy / custom_pbr_scale(mat2)) * vec2<f32>(pdim2)),
        vec2<i32>(0),
        pdim2 - vec2<i32>(1),
      );
      let orm2 = textureLoad(t_custom_pbr, pp2, i32(base2 + 2u), 0);
      alb2 = clamp(
        textureLoad(t_custom_pbr, pp2, i32(base2), 0).rgb * mix(0.60, 1.0, orm2.r),
        vec3<f32>(0.02),
        vec3<f32>(0.98),
      );
      let ce2 = custom_pbr_slots.emissive[mat2];
      if (ce2.a > 0.5) {
        em2 = ce2.rgb * orm2.a * light_lin;
      }
    }
  }
  let metallic = clamp((s2.gloss - 0.45) * 1.9, 0.0, 0.94);
  return SurfaceSample(srgb_eotf(alb2), s2.rough, max(em2, vec3<f32>(0.0)) * STYL_TO_NITS, metallic);
}
