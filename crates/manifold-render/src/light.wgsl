// Pass 2: Ray-Traced PBR Direct Lighting, Soft Area Shadows, Multi-Bounce Reflections & Diffuse GI.
// Assembled by `light_shader_source` after the prelude, materials library, and light_*.wgsl modules.

struct VsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_light(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

var<private> walk_cost_counts: WalkCostCounts;

@fragment
fn fs_light(@builtin(position) frag: vec4<f32>) -> LightOut {
  let ip = vec2<i32>(frag.xy);
  let pos_t = textureLoad(t_g_pos_t, ip, 0);
  let ids = textureLoad(t_g_ids, ip, 0).xy;
  let nm = textureLoad(t_g_norm_mot, ip, 0);

  let hit_pos = pos_t.xyz;
  let hit_t = pos_t.w;

  let hit_cell = ids.x & 0xFFFFu;
  let hit_part = (ids.x >> 24u) & 0xFFu;
  let hit_surf = ids.y & 0xFu;
  let hit_index = (ids.y >> 4u) & 0xFFu;
  let hit_mirrored = ((ids.y >> 12u) & 1u) != 0u;
  let hit_extra = ids.y >> 13u;

  let rw = max(u.res_info.x, 1.0);
  let rh = max(u.res_info.y, 1.0);
  let sample_px = frag.xy + vec2<f32>(u.cam_right_jx.w, u.cam_up_jy.w);
  let ndc_x = (sample_px.x / rw) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sample_px.y / rh) * 2.0;
  let primary_dir = normalize(
    u.cam_fwd_aspect.xyz
    + (u.cam_right_jx.xyz * (ndc_x * u.cam_fwd_aspect.w) + u.cam_up_jy.xyz * ndc_y) * u.cam_pos_tan.w
  );

  var out: LightOut;
  if (hit_surf == SURF_MISS || hit_surf == SURF_VOID || hit_cell >= u.counts.y) {
    if (PHYSICAL) {
      if (WALK_COST) { return walk_cost_light_out(walk_cost_counts); }
      return phys_miss_pixel(ip, hit_surf, hit_t, primary_dir);
    }
    let bg = select(vec3<f32>(0.0), srgb_to_lin(u.fog_info.rgb), hit_surf == SURF_MISS);
    out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, hit_t);
    out.spec_emissive = vec4<f32>(bg, 1.0);
    out.albedo_rough = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (WALK_COST) { return walk_cost_light_out(walk_cost_counts); }
    return out;
  }

  if (hit_surf == SURF_SKY) {
    if (PHYSICAL) {
      if (WALK_COST) { return walk_cost_light_out(walk_cost_counts); }
      return phys_sky_pixel(ip, primary_dir, (ids.x >> 22u) & 3u, hit_mirrored != ((u.mode_flags.w & 1u) != 0u));
    }
    let sky_col = eval_sky_radiance(primary_dir);
    out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, hit_t);
    out.spec_emissive = vec4<f32>(sky_col, 1.0);
    out.albedo_rough = vec4<f32>(clamp(sky_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    if (WALK_COST) { return walk_cost_light_out(walk_cost_counts); }
    return out;
  }

  let geom_n = decode_oct_normal(nm.xy);
  let c = cells[hit_cell];
  let time = u.light_time.w;
  let tex_footprint = hit_t * u.cam_pos_tan.w * 2.0 / rh;
  let footprint = max(tex_footprint, 0.0015);

  let h = PrimaryHit(
    hit_pos,
    hit_t,
    geom_n,
    footprint,
    primary_dir,
    tex_footprint,
    hit_cell,
    hit_surf,
    hit_index,
    hit_part,
    hit_extra,
    (ids.x >> 22u) & 3u,
    hit_mirrored != ((u.mode_flags.w & 1u) != 0u),
    hit_mirrored,
  );
  var ps = primary_surface_default(geom_n);
  if (hit_surf == SURF_MESH) {
    ps = shade_mesh_primary(h);
  } else if (hit_surf == SURF_SPRITE) {
    let sp = sprites[min(hit_index | (((hit_extra >> 10u) & 0xFFu) << 8u), max(u.counts.z, 1u) - 1u)];
    let facing = (hit_extra >> 8u) & 3u;
    let u_sp = f32(hit_part) / 255.0;
    let v_sp = f32(hit_extra & 0xFFu) / 255.0;
    let texel = textureLoad(t_sprite_atlas, sprite_atlas_texel(sprite_kind(sp), facing, sprite_frame(sp), u_sp, v_sp), 0);
    // Per-sprite tint (white = unchanged) colours both the albedo and the glow.
    let tinted = texel.rgb * sprite_tint(sp);
    ps.albedo = tinted;
    ps.rough = 0.75;
    ps.gloss = 0.05;
    ps.emissive = srgb_to_lin(tinted) * sp.shape.z * 1.6;
  } else {
    ps = shade_cell_primary(h, c);
  }
  if (hit_surf != SURF_SPRITE) { ps = apply_water_primary(ps, h, c); }
  var albedo = ps.albedo;
  var rough = ps.rough;
  var gloss = ps.gloss;
  var metallic = ps.metallic;
  var emissive = ps.emissive;
  var shade_n = ps.shade_n;
  // A view-model hit may lie beyond a wall: no shadow or bounce rays from it (see below).
  let hit_view_model = (ps.flags & PS_FLAG_VIEW_MODEL) != 0u;

  // Compute exact incident/view direction in hit_cell's local dihedral portal frame FIRST so all direct & dynamic lights use true GGX BRDF!
  let rot_code = (ids.x >> 22u) & 3u;
  var inc_xy = primary_dir.xy;
  if (hit_mirrored != ((u.mode_flags.w & 1u) != 0u)) {
    inc_xy.x = -inc_xy.x;
  }
  if (rot_code == 1u) {
    inc_xy = vec2<f32>(-inc_xy.y, inc_xy.x);
  } else if (rot_code == 2u) {
    inc_xy = vec2<f32>(-inc_xy.x, -inc_xy.y);
  } else if (rot_code == 3u) {
    inc_xy = vec2<f32>(inc_xy.y, -inc_xy.x);
  }
  let inc_dir = normalize(vec3<f32>(inc_xy.x, inc_xy.y, primary_dir.z));
  let view_dir = -inc_dir;
  let albedo_lin = srgb_to_lin(albedo);
  let f0 = mix(vec3<f32>(0.04), albedo_lin, metallic);
  let diff_energy = 1.0 - metallic * 0.85;

  // Architectural wall-floor / ceiling-wall crevice ambient occlusion!
  var arch_ao = 1.0;
  let fz_local = plane_at(c.floor, hit_pos.xy);
  let cz_local = plane_at(c.ceil, hit_pos.xy);
  if (hit_surf == SURF_WALL) {
    let h_floor = max(hit_pos.z - fz_local, 0.0);
    let h_ceil = max(cz_local - hit_pos.z, 0.0);
    arch_ao = smoothstep(0.0, 0.22, h_floor) * 0.36 + 0.64;
    arch_ao = arch_ao * (smoothstep(0.0, 0.16, h_ceil) * 0.22 + 0.78);
  } else if (hit_surf == SURF_FLOOR) {
    // Darken gently right against closed room walls for grounded architectural seams
    var wall_near = 1.0;
    // (An open world boundary has no wall there.)
    if (c.e_to[0] == NO_CELL && !edge_open_slab(c, 0u)) { wall_near = min(wall_near, 1.0 - hit_pos.x); }
    if (c.e_to[1] == NO_CELL && !edge_open_slab(c, 1u)) { wall_near = min(wall_near, 1.0 - hit_pos.y); }
    if (c.e_to[2] == NO_CELL && !edge_open_slab(c, 2u)) { wall_near = min(wall_near, hit_pos.x); }
    if (c.e_to[3] == NO_CELL && !edge_open_slab(c, 3u)) { wall_near = min(wall_near, hit_pos.y); }
    arch_ao = smoothstep(0.0, 0.24, wall_near) * 0.38 + 0.62;
  }

  // Physically grounded hemisphere ambient fill (kept rich & restrained so ray-traced shadows & GI sculpt the room!)
  let amb_level = eval_corner_ambient(c, hit_pos.xy);
  let sky_on = (u.mode_flags.w & 2u) != 0u;
  let light_lin = srgb_to_lin(u.light_time.rgb);
  let sky_top = select(light_lin * 0.55, srgb_to_lin(u.sky_zenith.rgb) * 0.85 + srgb_to_lin(u.sky_horizon.rgb) * 0.35, sky_on);
  let sky_bot = select(light_lin * 0.24, srgb_to_lin(u.sky_horizon.rgb) * 0.28 + vec3<f32>(0.03), sky_on);
  let hemi_t = clamp(shade_n.z * 0.5 + 0.5, 0.0, 1.0);
  var diff_irrad = mix(sky_bot, sky_top, hemi_t) * (amb_level * 0.48 * arch_ao * diff_energy);
  var spec_accum = vec3<f32>(0.0);

  // Camera spotlight / flashlight (Cook-Torrance GGX)
  if (!PHYSICAL && (u.mode_flags.w & 4u) != 0u) {
    let spot_cos = dot(primary_dir, u.cam_fwd_aspect.xyz);
    let cone = smoothstep(u.sun_dir.w, min(u.sun_dir.w + 0.10, 0.999), spot_cos);
    if (cone > 0.0) {
      let atten = cone / (1.0 + 0.18 * hit_t * hit_t) * clamp(1.0 - hit_t / max(u.sky_horizon.w, 1.0), 0.0, 1.0);
      let ndl = max(dot(shade_n, view_dir), 0.0);
      let fl_col = u.flash_color_cd.rgb * (u.sun_color.w * atten);
      diff_irrad = diff_irrad + fl_col * (ndl * diff_energy);
      spec_accum = spec_accum + fl_col * ggx_specular(shade_n, view_dir, view_dir, f0, rough);
    }
  }

  // Dynamic colored point & spotlights unfolded into `hit_cell`'s exact local chart (works across portals!)
  let dyn_count = (u.mode_flags.w >> 8u) & 0xFFFFu;
  var acc = LightAcc(diff_irrad, spec_accum);
  if (!PHYSICAL && dyn_count > 0u) {
    acc = dynamic_lights_styl(acc, hit_cell, hit_pos, shade_n, view_dir, f0, rough, diff_energy);
  }
  diff_irrad = acc.diff;
  spec_accum = acc.spec;

  let quality = u.mode_flags.x;
  // Secondary rays of a twist-wedge floor hit start on the floor plane (`wedge_ray_base`).
  let ray_base = wedge_ray_base(hit_cell, hit_surf, hit_pos);
  let pixel_seed = hash_u32(u32(ip.x) + u32(ip.y) * 4099u, u.mode_flags.z * 7919u + 17u);
  var pp = phys_begin_pixel(ps, h, ip, pixel_seed);

  // If quality == 0 (Off), evaluate analytical unshadowed ceiling lights without secondary rays.
  // View models always take this path (plus the flashlight and dynamic lights above, and an
  // unshadowed sun term under open sky).
  if (!PHYSICAL && (quality == 0u || hit_view_model)) {
    let a = quality_off_styl(
      LightAcc(diff_irrad, spec_accum),
      c, hit_pos, shade_n, view_dir, f0, rough, diff_energy, time, light_lin, sky_on, hit_view_model
    );
    out.diff_irrad = vec4<f32>(a.diff, hit_t);
    out.spec_emissive = vec4<f32>(a.spec + emissive, 1.0);
    out.albedo_rough = vec4<f32>(albedo, rough);
    if (WALK_COST) { return walk_cost_light_out(walk_cost_counts); }
    return out;
  }

  // ---- Single State-Machine Secondary Ray Tracer ----
  // Jobs:
  //   0..3 : Soft area-light shadow rays to `c.lights[0..4]`
  //   4    : Outdoor directional sun shadow ray (when `sky_on`)
  //   5    : Glossy / Mirror reflection ray (up to 2 mirror bounces, when `quality >= 2`)
  //   6    : 1-bounce diffuse Global Illumination ray (when `quality >= 3`)
  var job: u32 = 0u;
  var ray_active = false;
  var r_cell = hit_cell;
  var r_o = vec3<f32>(0.0);
  var r_d = vec3<f32>(0.0, 0.0, 1.0);
  var r_tmax = 0.0;
  var r_t = 0.0;
  var r_mirrored = hit_mirrored;
  var r_crossed = false;
  var r_entry_edge = 0u;
  var r_back_n = vec3<f32>(0.0);
  var r_steps = 0u;

  var job_weight = vec3<f32>(0.0);
  var job_ldir = vec3<f32>(0.0, 0.0, 1.0);
  var refl_throughput = vec3<f32>(1.0);
  var refl_bounces = 0u;

  var w_state = WALK_CELL;
  var cur_step: CellStepOut;
  var inst_cursor = 0u;
  // End of the instance range being scanned, and the next node of the cell's instance BVH
  // (`cell_tlas_step`; 0 = none, the range is the whole run).
  var scan_end = 0u;
  var tlas_next = 0u;
  var active_inst = 0u;
  var bvh_node = BVH_SENTINEL;
  var local_o = vec3<f32>(0.0);
  var local_d = vec3<f32>(0.0, 0.0, 1.0);
  let inst_count = u.counts.w;
  let cell_count = u.counts.y;

  for (var loop_i: i32 = 0; loop_i < select(420, PHYS_LOOP_BOUND, PHYSICAL); loop_i = loop_i + 1) {
    if (WALK_COST) { walk_cost_counts.total = walk_cost_counts.total + 1u; }
    if (!ray_active) {
      if (PHYSICAL) {
        if (!phys_start_job(&pp, &r_cell, &r_o, &r_d, &r_tmax, &r_mirrored)) {
          if (WALK_COST) { walk_cost_counts.done = 1u; }
          break;
        }
      } else {
        if (job > 6u) {
          if (WALK_COST) { walk_cost_counts.done = 1u; }
          break;
        }
        let jid = job;
        job = job + 1u;
        var js: JobStart;
        if (jid < 4u) {
          js = start_light_job_styl(jid, c, ray_base, geom_n, shade_n, pixel_seed, time, light_lin, cell_count);
        } else {
          js = start_job_styl(
            jid, ray_base, geom_n, shade_n, inc_dir, view_dir, f0, rough, gloss, metallic,
            pixel_seed, quality, sky_on
          );
        }
        if (!js.ok) { continue; }
        if (jid <= 4u) {
          job_ldir = js.ldir;
          job_weight = js.weight;
        }
        if (jid == 5u) {
          refl_throughput = js.throughput;
          refl_bounces = 0u;
        }
        r_cell = hit_cell;
        r_o = js.o;
        r_d = js.d;
        r_tmax = js.tmax;
        r_mirrored = hit_mirrored;
      }
      r_t = 0.0;
      r_crossed = false;
      r_steps = 0u;
      w_state = WALK_CELL;
      ray_active = true;
    }

    if (r_cell >= cell_count) {
      if (PHYSICAL) { phys_abort_job(&pp); }
      ray_active = false;
      continue;
    }
    if (PHYSICAL && !phys_tick(&pp)) {
      ray_active = false;
      continue;
    }

    let active_job = select(job - 1u, phys_active_job(&pp), PHYSICAL);
    let is_shadow = select(active_job <= 4u, phys_job_is_shadow(active_job), PHYSICAL);
    if (WALK_COST && active_job < 10u) {
      walk_cost_counts.job[active_job] = walk_cost_counts.job[active_job] + 1u;
      walk_cost_counts.last_job = active_job;
    }

    if (w_state == WALK_CELL) {
      cur_step = march_cell_step(
        r_cell, r_o, r_d, r_crossed, r_entry_edge, r_back_n,
        !is_shadow, 255u, u.counts.z, r_t, r_mirrored
      );
      if (cur_step.hit_entry) {
        cur_step.best_t = 0.0;
        cur_step.hit_inside = true;
      } else if (inst_count > 0u) {
        let run = cell_inst_run(r_cell);
        let blocked = is_shadow && cur_step.hit_inside && cur_step.surf != SURF_SKY
          && (r_t + cur_step.best_t) < r_tmax;
        if (run.y > 0u && !blocked && !ray_above_run(r_o, r_d, min(cur_step.best_t, max(r_tmax - r_t, 0.0)), run.z)) {
          inst_cursor = run.x;
          scan_end = run.x + run.y;
          tlas_next = 0u;
          if (run.w != 0u) {
            // The run has an instance BVH: its leaves hand out the ranges to scan.
            scan_end = inst_cursor;
            tlas_next = run.w;
          }
          w_state = WALK_SCAN_INST;
          continue;
        }
      }
    } else if (w_state == WALK_SCAN_INST) {
      // Test this cell's contiguous run of instances, at most 16 per outer iteration.
      var found_inst = false;
      var scan_done = false;
      for (var sc: u32 = 0u; sc < 16u; sc = sc + 1u) {
        if (inst_cursor >= scan_end) {
          if (tlas_next == 0u) { scan_done = true; break; }
          let ts = cell_tlas_step(tlas_next, r_o, r_d, min(cur_step.best_t, max(r_tmax - r_t, 0.0)));
          inst_cursor = ts.cursor;
          scan_end = ts.end;
          tlas_next = ts.next;
          continue;
        }
        if (inst_cursor >= inst_count) { scan_done = true; break; }
        let idx = inst_cursor;
        let inst = mesh_insts[idx];
        if (inst.cell != r_cell) { scan_done = true; break; }
        inst_cursor = inst_cursor + 1u;
        let limit_t = min(cur_step.best_t, max(r_tmax - r_t, 0.0));
        // The shared instance rule (march.wgsl): view models are primary-only; shadow rays skip INST_FLAG_NO_SHADOW instances.
        if (inst_passes_filter(inst, select(JOB_KIND_SECONDARY, JOB_KIND_SHADOW, is_shadow))
            && ray_aabb_overlap(r_o, r_d, inst.cell_aabb_min, inst.cell_aabb_max, limit_t)) {
          active_inst = idx;
          local_o = vec3<f32>(
            dot(inst.c2l_row0.xyz, r_o) + inst.c2l_row0.w,
            dot(inst.c2l_row1.xyz, r_o) + inst.c2l_row1.w,
            dot(inst.c2l_row2.xyz, r_o) + inst.c2l_row2.w,
          );
          local_d = vec3<f32>(
            dot(inst.c2l_row0.xyz, r_d),
            dot(inst.c2l_row1.xyz, r_d),
            dot(inst.c2l_row2.xyz, r_d),
          );
          bvh_node = mesh_bvh_entry(inst, local_d);
          w_state = WALK_MESH_BVH;
          found_inst = true;
          break;
        }
      }
      if (found_inst || !scan_done) { continue; }
    } else {
      let inst = mesh_insts[active_inst];
      walk_cutout_level = inst_cutout_level(inst);
      let limit_t = min(cur_step.best_t, max(r_tmax - r_t, 0.0));
      // Shadow jobs walk closest-hit like the others: stopping them at the first blocking mesh
      // gives the same answer, but measured slower where few shadow rays are blocked and no
      // faster where many are (issue 82).
      for (var bi: u32 = 0u; bi < 8u; bi = bi + 1u) {
        if (bvh_node == BVH_SENTINEL) {
          w_state = WALK_SCAN_INST;
          break;
        }
        let node = mesh_nodes[bvh_node];
        if (!ray_aabb_overlap(local_o, local_d, node.aabb_min, node.aabb_max, limit_t)) {
          bvh_node = node.miss_skip;
          continue;
        }
        let tri_cnt = node.leaf_info >> 24u;
        if (tri_cnt == 0u) {
          bvh_node = bvh_node + 1u;
          continue;
        }
        let first_tri = node.leaf_info & 0x00FFFFFFu;
        for (var ti: u32 = 0u; ti < MAX_LEAF_TRIS; ti = ti + 1u) {
          if (ti >= tri_cnt) { break; }
          let tri_idx = first_tri + ti;
          let tri = mesh_tris[tri_idx];
          // Test against the nearest hit so far, so a later triangle cannot replace a nearer one.
          let th = mesh_leaf_hit(
            tri, local_o, local_d, min(cur_step.best_t, limit_t), select(JOB_KIND_SECONDARY, JOB_KIND_SHADOW, is_shadow), 0.0, 0.0,
          );
          if (th.x > 0.0) {
            cur_step.best_t = th.x;
            cur_step.hit_inside = true;
            cur_step.surf = SURF_MESH;
            cur_step.index = active_inst;
            cur_step.extra = tri_idx;
            cur_step.n = mesh_hit_normal(inst, tri, th, local_o, local_d, r_d);
          }
        }
        bvh_node = node.miss_skip;
      }
      continue;
    }

    // Resolve step result for `active_job`
    if (!cur_step.hit_inside && edge_open_sky(cells[r_cell], cur_step.exit_edge)) {
      // Open world boundary: leaving through this edge reaches the sky.
      cur_step.hit_inside = true;
      cur_step.surf = SURF_SKY;
      cur_step.best_t = cur_step.t_exit;
      cur_step.index = cur_step.exit_edge;
    }
    if (PHYSICAL) {
      let act = phys_resolve_step(&pp, cur_step, r_cell, &r_o, &r_d, &r_t, r_tmax, r_steps, &r_crossed, &w_state);
      if (act == PHYS_STEP_DONE) { ray_active = false; continue; }
      if (act == PHYS_STEP_CONTINUE) { continue; }
    } else if (is_shadow) {
      if (active_job == 4u && cur_step.hit_inside && cur_step.surf == SURF_SKY) {
        // Sun shadow ray reached open sky ceiling -> unoccluded sunlight (Cook-Torrance GGX!)
        let ndl = max(dot(shade_n, job_ldir), 0.0);
        diff_irrad = diff_irrad + job_weight * (ndl * diff_energy);
        spec_accum = spec_accum + job_weight * ggx_specular(shade_n, view_dir, job_ldir, f0, rough);
        ray_active = false;
        continue;
      }
      if (cur_step.hit_inside && (r_t + cur_step.best_t) < r_tmax) {
        // Shadow ray occluded!
        ray_active = false;
        continue;
      }
      if ((r_t + cur_step.t_exit) >= r_tmax) {
        // Reached light target unoccluded! A sun ray (job 4) that runs out of range unblocked
        // counts as lit only in an open-sky area (`flag::OPEN_BOUNDARY`).
        if (active_job < 4u || (cell_flags(cells[r_cell]) & FLAG_OPEN_BOUNDARY) != 0u) {
          let ndl = max(dot(shade_n, job_ldir), 0.0);
          diff_irrad = diff_irrad + job_weight * (ndl * diff_energy);
          spec_accum = spec_accum + job_weight * ggx_specular(shade_n, view_dir, job_ldir, f0, rough);
        }
        ray_active = false;
        continue;
      }
    } else {
      // Reflection (job 5) or GI bounce (job 6)
      if (cur_step.hit_inside && (r_t + cur_step.best_t) <= r_tmax) {
        let sec_pos = r_o + r_d * cur_step.best_t;
        let sec_t = r_t + cur_step.best_t;
        let sr = secondary_radiance_styl(
          active_job, refl_bounces, r_cell, cur_step, sec_pos, sec_t, r_d,
          time, light_lin, sky_on, cell_count
        );
        if (sr.mirror) {
          refl_bounces = refl_bounces + 1u;
          refl_throughput = refl_throughput * vec3<f32>(0.93, 0.95, 0.97);
          r_o = wedge_ray_base(r_cell, cur_step.surf, sec_pos) + cur_step.n * 0.005;
          r_d = reflect(r_d, cur_step.n);
          r_t = sec_t;
          r_crossed = false;
          w_state = WALK_CELL;
          continue;
        }
        let sec_rad = sr.rad;

        if (active_job == 5u) {
          spec_accum = spec_accum + sec_rad * refl_throughput;
        } else {
          // Short-range GI ray distance gives real contact darkening in tight corners & under objects!
          let gi_occ = smoothstep(0.06, 0.52, sec_t) * 0.65 + 0.35;
          diff_irrad = diff_irrad + min(sec_rad, vec3<f32>(3.5)) * (0.52 * gi_occ * diff_energy);
        }
        ray_active = false;
        continue;
      }
      if ((r_t + cur_step.t_exit) > r_tmax || r_steps >= 24u) {
        // The primary run-out rule: a level or rising ray that runs out in an open-sky cell sees
        // the sky, as if it had reached the lid; any other run-out is a miss (fog colour in a
        // reflection, nothing for GI).
        let rc = cells[r_cell];
        if (r_d.z >= 0.0 && (cell_ceil_mat(rc) == MAT_SKY || (cell_flags(rc) & FLAG_OPEN_BOUNDARY) != 0u)) {
          let sky_rad = eval_sky_radiance(r_d);
          if (active_job == 5u) {
            spec_accum = spec_accum + sky_rad * refl_throughput;
          } else {
            diff_irrad = diff_irrad + min(sky_rad, vec3<f32>(3.5)) * (0.52 * diff_energy);
          }
        } else if (active_job == 5u) {
          spec_accum = spec_accum + srgb_to_lin(u.fog_info.rgb) * refl_throughput;
        }
        ray_active = false;
        continue;
      }
    }

    // Advance secondary ray across portal edge
    r_t = r_t + cur_step.t_exit;
    r_o = r_o + r_d * cur_step.t_exit;
    let pe = cur_step.exit_edge;
    let pc = cells[r_cell];
    let p_to = pc.e_to[pe];
    if (p_to == NO_CELL) {
      ray_active = false;
      continue;
    }
    let pinfo = pc.e_info[pe];
    let pe2 = edge_to_edge(pinfo);
    let pflip = edge_flip(pinfo);
    let nxy = snap_to_edge(cross_point(pe, pe2, pflip, r_o.xy), pe2);
    let ndxy = cross_dir(pe, pe2, pflip, r_d.xy);
    r_o = vec3<f32>(nxy.x, nxy.y, r_o.z + pc.e_dz[pe]);
    r_d = vec3<f32>(ndxy.x, ndxy.y, r_d.z);
    r_mirrored = r_mirrored != pflip;
    r_cell = p_to;
    r_steps = r_steps + 1u;
    r_crossed = true;
    r_entry_edge = pe2;
    let pbn = edge_n(pe2);
    r_back_n = vec3<f32>(pbn.x, pbn.y, 0.0);
    w_state = WALK_CELL;
  }

  if (WALK_COST && walk_cost_counts.total >= u32(select(420, PHYS_LOOP_BOUND, PHYSICAL)) && walk_cost_counts.done == 0u) {
    walk_cost_counts.exhausted = 1u;
    if (ray_active) {
      walk_cost_counts.cut = walk_cost_counts.cut | (1u << walk_cost_counts.last_job);
    }
  }

  if (PHYSICAL) {
    if (WALK_COST) { return walk_cost_light_out(walk_cost_counts); }
    return phys_finish_pixel(&pp);
  }

  // Mirror surfaces replace diffuse base with pure reflection
  if (gloss > 0.92) {
    albedo = albedo * 0.06;
  }

  out.diff_irrad = vec4<f32>(max(diff_irrad, vec3<f32>(0.0)), hit_t);
  out.spec_emissive = vec4<f32>(max(spec_accum + emissive, vec3<f32>(0.0)), 1.0);
  out.albedo_rough = vec4<f32>(albedo, rough);
  if (WALK_COST) { return walk_cost_light_out(walk_cost_counts); }
  return out;
}
