// Stylised secondary-ray hit shading (reflection job 5 and GI bounce job 6).
// Frozen after stage 0 (except the stage-A world lane's override UV line).

struct SecondaryStyl {
  rad: vec3<f32>,
  mirror: bool,
}

// Radiance of a reflection (job 5) or GI (job 6) hit. `mirror = true` and `rad` unused when
// job 5 hits a MAT_MIRROR cell surface with bounces < 2 (caller continues the ray).
fn secondary_radiance_styl(
  job: u32,
  bounces: u32,
  cell: u32,
  step: CellStepOut,
  pos: vec3<f32>,
  t: f32,
  d: vec3<f32>,
  time: f32,
  light_lin: vec3<f32>,
  sky_on: bool,
  cell_count: u32,
) -> SecondaryStyl {
  let sec_c = cells[cell];
  var sec_rad = vec3<f32>(0.0);

  if (step.surf == SURF_SKY) {
    sec_rad = eval_sky_radiance(d);
  } else if (step.surf == SURF_MESH) {
    let tri = mesh_tris[step.extra];
    let tint = mesh_inst_tint(mesh_insts[min(step.index, max(u.counts.w, 1u) - 1u)]);
    let mc = srgb_to_lin(min(unpack_rgba8_wgsl(tri.rgba).rgb * tint, vec3<f32>(1.0)));
    let me = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    let amb2 = eval_corner_ambient(sec_c, pos.xy) * 1.1;
    // A submerged mesh is seen through the water straight above it, as cell surfaces are.
    sec_rad = water_secondary(sec_c, pos, vec4<f32>(mc, 1.0)).rgb * amb2 + mc * (me * 1.35);
  } else {
    let uvm2 = surface_uv_and_mat(sec_c, step.surf, pos, step.n, step.index);
    let mat2 = u32(uvm2.z);
    // Multi-bounce planar mirror continuation!
    if (job == 5u && mat2 == MAT_MIRROR && bounces < 2u) {
      return SecondaryStyl(vec3<f32>(0.0), true);
    }
    var m2: MatIn;
    m2.mat = mat2;
    m2.surf = select(2u, 1u, step.surf == SURF_CEIL);
    m2.uv = uvm2.xy;
    m2.cell_hash = cell_hash(sec_c);
    m2.zone = cell_zone(sec_c);
    m2.footprint = 0.02;
    let lk2 = cell_light(sec_c);
    m2.light_level = light_flicker_level(lk2, cell, time);
    m2.light_kind = lk2;
    m2.time = time;
    let s2 = evaluate_material(m2);

    var sec_irrad = light_lin * (eval_corner_ambient(sec_c, pos.xy) * 0.55);
    for (var l2: i32 = 0; l2 < 2; l2 = l2 + 1) {
      let raw_ls2 = sec_c.light_src[l2];
      if (raw_ls2 == NO_CELL) { continue; }
      let ls2 = light_src_cell(raw_ls2);
      if (ls2 >= cell_count) { continue; }
      let li2 = sec_c.lights[l2];
      let lv2 = li2.xyz - pos;
      let ld2 = max(length(lv2), 1.0e-3);
      let ndl2 = max(dot(step.n, lv2 / ld2), 0.0);
      sec_irrad = sec_irrad + light_lin * (li2.w * 1.65 * ndl2 / (0.65 + 0.52 * ld2 * ld2));
    }
    if (sky_on && cell_ceil_mat(sec_c) == MAT_SKY) {
      sec_irrad = sec_irrad + srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 0.85 * max(dot(step.n, normalize(u.sun_dir.xyz)), 0.0));
    }
    // Custom image-based override, as in the direct path: its albedo, and its own emission
    // in place of the procedural material's.
    var alb2 = s2.albedo;
    var em2 = s2.emissive * light_lin;
    if (mat2 < 255u && step.surf != SURF_EXIT_PANEL) {
      let base2 = custom_pbr_slots.slots[mat2 >> 2u][mat2 & 3u];
      if (cell_override_present(base2)) {
        let sp2 = slot_dominant_at(sec_c, step.surf, pos, step.n, step.index, uvm2.xy, mat2, u.light_time.w);
        var uvs2 = sp2.uv;
        if (custom_pbr_slots.params2[mat2].x > 0.0 && slot_anti_tiling(mat2) > 0.0) {
          uvs2 = uvs2 + slot_tiles_nearest(slot_tiles_at(sp2.w, mat2, u.light_time.w));
        }
        let orm2 = mesh_word_load0(base2 + 2u, uvs2);
        alb2 = clamp(mesh_word_load0(base2, uvs2).rgb * mix(0.60, 1.0, orm2.r), vec3<f32>(0.02), vec3<f32>(0.98));
        let ce2 = custom_pbr_slots.emissive[mat2];
        if (ce2.a > 0.5) {
          em2 = ce2.rgb * orm2.a * light_lin;
        }
      }
    }
    sec_rad = water_secondary(sec_c, pos, vec4<f32>(srgb_to_lin(alb2), 1.0)).rgb * sec_irrad + em2;
    if (step.surf == SURF_WALL && step.index < 4u) {
      // Emissive frame tint around this edge's opening (linear light), as seen in reflections and GI.
      let tint2 = edge_frame_tint(sec_c, step.index);
      sec_rad = sec_rad + tint2.rgb * (tint2.w * edge_frame_weight(sec_c, step.index, pos));
    }
    let fog2 = clamp(1.0 - exp(-t * u.fog_info.w), 0.0, 1.0);
    sec_rad = mix(sec_rad, srgb_to_lin(u.fog_info.rgb), fog2);
  }
  return SecondaryStyl(sec_rad, false);
}
