// Physical light-pass secondary cell surface sampling: procedural material + custom PBR override
// for specular reflections and glass transmissions (`level >= 0.0`), and the radiometric mean
// table (`custom_pbr_slots.mean`) for opaque diffuse GI bounces (`level < 0.0`, matching probes).
// The light pass's only post-loop call of `evaluate_material` (probe module uses `cell_sample_probe.wgsl`).
// `level` is the ray-cone width in cells at the hit, or negative to select the diffuse GI mean path.

fn cell_surface_sample(cell: u32, surf: u32, pos: vec3<f32>, n: vec3<f32>, index: u32, level: f32) -> SurfaceSample {
  let sec_c = cells[cell];
  let uvm2 = surface_uv_and_mat(sec_c, surf, pos, n, index);
  let mat2 = min(u32(uvm2.z), 255u);

  var m_surf = 2u;
  if (surf == SURF_FLOOR) { m_surf = 0u; }
  else if (surf == SURF_CEIL) { m_surf = 1u; }
  else if (surf == SURF_PILLAR) { m_surf = 4u; }
  else if (surf == SURF_PROP) { m_surf = 5u; }
  else if (surf == SURF_EXIT_PANEL) { m_surf = select(6u, 2u, edge_has_wall_mat(sec_c.e_info[min(index, 3u)])); }
  else if (surf == SURF_RISER || surf == SURF_SOFFIT) { m_surf = 7u; }

  let lk2 = cell_light(sec_c);

  if (level < 0.0) {
    var m = custom_pbr_slots.mean[mat2];
    if (surf == SURF_FLOOR) {
      m = floor_mean_at(sec_c, pos.xy);
    }
    let has_ov_slot = mat2 < 255u && m_surf != 6u;
    let base2 = select(NO_MESH_TEX, custom_pbr_slots.slots[mat2 >> 2u][mat2 & 3u], has_ov_slot);
    let has_ov = cell_override_present(base2);
    var metallic2 = select(cell_proc_metallic(mat2, m_surf), 0.0, has_ov);
    var em2 = vec3<f32>(0.0);
    if (has_ov) {
      let ce2 = custom_pbr_slots.emissive[mat2];
      if (ce2.a > 0.5) {
        let sc2 = custom_pbr_scale(mat2);
        // The emission mask is read on the one projection single-sample rays use (a triplanar
        // slot's floor or ceiling: its heaviest projection), as in the specular path below.
        let sp2e = slot_dominant_at(sec_c, surf, pos, n, index, uvm2.xy, mat2, u.light_time.w);
        var uvs2 = sp2e.uv;
        let p2e = custom_pbr_slots.params2[mat2];
        if (p2e.x > 0.0 && slot_anti_tiling(mat2) > 0.0) {
          uvs2 = uvs2 + slot_tiles_nearest(slot_tiles_at(sp2e.w, mat2, u.light_time.w));
        }
        let tdim2 = mesh_word_dim(base2);
        let lod2 = custom_pbr_lod(sc2, 0.25, 1.0, tdim2);
        let orm2 = mesh_word_sample(base2 + 2u, uvs2, lod2);
        metallic2 = clamp(orm2.b, 0.0, 0.98);
        em2 = ce2.rgb * orm2.a * srgb_to_lin(u.light_time.rgb);
      }
    }
    var emission = max(em2, vec3<f32>(0.0)) * STYL_TO_NITS;
    if (surf == SURF_CEIL && cell < u.counts.y && (lk2 == LIGHT_ON || lk2 == LIGHT_FLICKER)) {
      let prof_id = cell_own_light_profile(sec_c, cell);
      let prof = light_profile_get(prof_id);
      if (abs(pos.x - 0.5) < prof.geom.x * 0.5 && abs(pos.y - 0.5) < prof.geom.y * 0.5) {
        emission = luminaire_radiance(cell, prof_id);
      }
    }
    if ((surf == SURF_WALL || surf == SURF_EXIT_PANEL) && index < 4u) {
      let tint2 = edge_frame_tint(sec_c, index);
      if (tint2.w > 0.0) {
        let fw = select(
          edge_frame_weight(sec_c, index, pos),
          edge_panel_frame_weight(sec_c, index, pos),
          surf == SURF_EXIT_PANEL,
        );
        emission = emission + tint2.rgb * (tint2.w * fw * STYL_TO_NITS);
      }
    }
    let mw = water_secondary(sec_c, pos, vec4<f32>(max(m.rgb, vec3<f32>(0.0)), m.a));
    return SurfaceSample(mw.rgb, clamp(mw.a, ROUGH_MIN, 1.0), emission, metallic2);
  }

  let light_lin = srgb_to_lin(u.light_time.rgb);

  var m2: MatIn;
  m2.mat = mat2;
  m2.surf = m_surf;
  m2.uv = uvm2.xy;
  m2.cell_hash = cell_hash(sec_c);
  m2.zone = cell_zone(sec_c);
  m2.footprint = max(level, 0.02);
  let time = u.light_time.w;
  m2.light_level = light_flicker_level(lk2, cell, time);
  m2.light_kind = lk2;
  m2.time = time;
  let s2 = evaluate_material(m2);

  var alb2 = s2.albedo;
  var rough2 = s2.rough;
  var metallic2 = cell_proc_metallic(mat2, m_surf);
  var em2 = s2.emissive * light_lin;
  if (mat2 < 255u && m_surf != 6u) {
    let base2 = custom_pbr_slots.slots[mat2 >> 2u][mat2 & 3u];
    if (cell_override_present(base2)) {
      let sc2 = custom_pbr_scale(mat2);
      let sp2 = slot_dominant_at(sec_c, surf, pos, n, index, uvm2.xy, mat2, time);
      let uvs2 = sp2.uv;
      let tdim2 = mesh_word_dim(base2);
      let lod2 = custom_pbr_lod(sc2, max(level, 0.0), 1.0, tdim2);
      let p2 = custom_pbr_slots.params2[mat2];
      var c_alb2: vec3<f32>;
      var orm2: vec4<f32>;
      if (p2.x > 0.0 && slot_anti_tiling(mat2) > 0.0) {
        // Stochastic tiling, as at primary hits (on the heaviest projection of a triplanar slot).
        let tl = slot_tiles_at(sp2.w, mat2, time);
        c_alb2 = mesh_word_sample(base2, uvs2 + tl.o0, lod2).rgb * tl.wt.x
          + mesh_word_sample(base2, uvs2 + tl.o1, lod2).rgb * tl.wt.y
          + mesh_word_sample(base2, uvs2 + tl.o2, lod2).rgb * tl.wt.z;
        orm2 = mesh_word_sample(base2 + 2u, uvs2 + tl.o0, lod2) * tl.wt.x
          + mesh_word_sample(base2 + 2u, uvs2 + tl.o1, lod2) * tl.wt.y
          + mesh_word_sample(base2 + 2u, uvs2 + tl.o2, lod2) * tl.wt.z;
      } else {
        c_alb2 = mesh_word_sample(base2, uvs2, lod2).rgb;
        orm2 = mesh_word_sample(base2 + 2u, uvs2, lod2);
      }
      alb2 = clamp(c_alb2, vec3<f32>(0.02), vec3<f32>(0.98));
      rough2 = clamp(orm2.g, 0.04, 1.0);
      metallic2 = clamp(orm2.b, 0.0, 0.98);
      if (p2.x > 0.0 && p2.y > 0.0) {
        let w = slot_world_coords(sec_c, surf, pos, index, uvm2.xy);
        let mac = slot_macro(p2.y);
        alb2 = clamp(alb2 * (1.0 + mac.x * 0.5 * world_macro_noise(w, 0x4D41u)), vec3<f32>(0.02), vec3<f32>(0.98));
        rough2 = clamp(rough2 + mac.x * 0.2 * world_macro_noise(w, 0x5247u), 0.04, 1.0);
        if (mac.y > 0.0) {
          alb2 = clamp(alb2 * slot_macro_tint(w, mac.y), vec3<f32>(0.02), vec3<f32>(0.98));
        }
      }
      let ce2 = custom_pbr_slots.emissive[mat2];
      if (ce2.a > 0.5) {
        em2 = ce2.rgb * orm2.a * light_lin;
      }
    }
  }

  var emission = max(em2, vec3<f32>(0.0)) * STYL_TO_NITS;
  if (surf == SURF_CEIL && cell < u.counts.y) {
    if (lk2 == LIGHT_ON || lk2 == LIGHT_FLICKER) {
      let prof_id = cell_own_light_profile(sec_c, cell);
      if (prof_id != 0u) {
        let prof = light_profile_get(prof_id);
        let in_panel = abs(pos.x - 0.5) < prof.geom.x * 0.5 && abs(pos.y - 0.5) < prof.geom.y * 0.5;
        emission = select(vec3<f32>(0.0), luminaire_radiance(cell, prof_id), in_panel);
      }
    }
  }
  if ((surf == SURF_WALL || surf == SURF_EXIT_PANEL) && index < 4u) {
    let tint2 = edge_frame_tint(sec_c, index);
    if (tint2.w > 0.0) {
      let fw = select(
        edge_frame_weight(sec_c, index, pos),
        edge_panel_frame_weight(sec_c, index, pos),
        surf == SURF_EXIT_PANEL,
      );
      emission = emission + tint2.rgb * (tint2.w * fw * STYL_TO_NITS);
    }
  }
  let aw = water_secondary(sec_c, pos, vec4<f32>(srgb_eotf(alb2), rough2));
  return SurfaceSample(aw.rgb, clamp(aw.a, ROUGH_MIN, 1.0), emission, metallic2);
}
