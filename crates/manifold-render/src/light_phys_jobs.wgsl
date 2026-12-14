// Physical per-pixel state and job dispatcher hooks (`PhysPixel`, jobs 0-9, caps, valid bits,
// two pending-hit slots, and 4-target + sun_term stores).

const PHYS_OUTCOME_LIT: u32 = 0u;
const PHYS_OUTCOME_SHADOWED: u32 = 1u;
const PHYS_OUTCOME_HIT: u32 = 2u;
const PHYS_OUTCOME_ESCAPED: u32 = 3u;
const PHYS_OUTCOME_CUT: u32 = 4u;

struct PhysPixel {
  ip: vec2<i32>,
  s: PrimarySurface,
  h: PrimaryHit,
  view_dir: vec3<f32>,
  inc_dir: vec3<f32>,
  albedo_lin: vec3<f32>,
  sun_albedo_lin: vec3<f32>,
  f0: vec3<f32>,
  diff_energy: f32,
  seed: u32,
  quality: u32,
  sky_on: bool,
  start_mirrored: bool,
  order_i: u32,
  job: u32,
  iters: u32,
  job_weight: vec3<f32>,
  job_ldir: vec3<f32>,
  shadow_tp: vec3<f32>,
  refl_tp: vec3<f32>,
  refl_bounces: u32,
  ray_basis: vec2<f32>,
  ray_mirrored: bool,
  slot_a: PendingHit,
  slot_b: PendingHit,
  diff: vec3<f32>,
  spec: vec3<f32>,
  aux: vec3<f32>,
  sun: vec3<f32>,
  sun_vis: f32,
  direct_valid: bool,
  indirect_valid: bool,
  refl_dist: f32,
}

fn phys_miss_pixel(ip: vec2<i32>, hit_surf: u32, hit_t: f32, primary_dir: vec3<f32>) -> LightOut {
  textureStore(sun_term, ip, vec4<f32>(0.0, 0.0, 0.0, -1.0));
  var dir_root = primary_dir;
  if ((u.mode_flags.w & 1u) != 0u) {
    dir_root.x = -dir_root.x;
  }
  let bg = select(vec3<f32>(0.0), fog_colour(dir_root), hit_surf == SURF_MISS);
  let p = env.exposure.x;
  var out: LightOut;
  out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, pack_diff_alpha(vec3<f32>(0.0, 0.0, 1.0), false));
  out.spec_emissive = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  out.albedo_rough = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  out.aux = vec4<f32>(f16_safe(bg * p), pack_aux_alpha(false, 0u));
  return out;
}

fn phys_sky_pixel(ip: vec2<i32>, primary_dir: vec3<f32>, rot_code: u32, flip: bool) -> LightOut {
  textureStore(sun_term, ip, vec4<f32>(0.0, 0.0, 0.0, -1.0));
  let dir_root = dir_hit_to_root(dir_in_hit_chart(primary_dir, rot_code, flip), rot_code, flip);
  let sky_col = sky_radiance(dir_root, 0.0);
  let p = env.exposure.x;
  var out: LightOut;
  out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, pack_diff_alpha(vec3<f32>(0.0, 0.0, 1.0), false));
  out.spec_emissive = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  out.albedo_rough = vec4<f32>(clamp(sky_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  out.aux = vec4<f32>(f16_safe(sky_col * p), pack_aux_alpha(false, 0u));
  return out;
}

fn phys_begin_pixel(s: PrimarySurface, h: PrimaryHit, ip: vec2<i32>, pixel_seed: u32) -> PhysPixel {
  var pp: PhysPixel;
  pp.ip = ip;
  pp.s = s;
  pp.h = h;
  pp.inc_dir = normalize(dir_in_hit_chart(h.primary_dir, h.rot_code, h.view_flip));
  pp.view_dir = -pp.inc_dir;
  pp.albedo_lin = srgb_to_lin(s.albedo);
  pp.sun_albedo_lin = srgb_to_lin(select(s.albedo, s.albedo * 0.06, s.gloss > 0.92));
  pp.f0 = mix(vec3<f32>(0.04), pp.albedo_lin, s.metallic);
  pp.diff_energy = 1.0 - s.metallic * 0.85;
  pp.seed = pixel_seed;
  pp.quality = u.mode_flags.x;
  pp.sky_on = (u.mode_flags.w & 2u) != 0u;
  pp.start_mirrored = (u.mode_flags.w & 1u) != 0u;
  pp.order_i = 0u;
  pp.job = JOB_NONE;
  pp.iters = 0u;
  pp.job_weight = vec3<f32>(0.0);
  pp.job_ldir = vec3<f32>(0.0, 0.0, 1.0);
  pp.shadow_tp = vec3<f32>(1.0);
  pp.refl_tp = vec3<f32>(1.0);
  pp.refl_bounces = 0u;
  pp.ray_basis = chart_basis(h.rot_code, h.view_flip);
  pp.ray_mirrored = h.mirrored;
  pp.slot_a = empty_pending_hit();
  pp.slot_b = empty_pending_hit();
  pp.diff = indirect_diffuse_primary(h.cell, h.pos, s.shade_n);
  pp.spec = vec3<f32>(0.0);
  pp.aux = s.emissive;

  // Frame tint around wall openings and exit panels (unfiltered radiance in physical mode -> aux).
  if ((h.surf == SURF_WALL || h.surf == SURF_EXIT_PANEL) && h.index < 4u && h.cell < u.counts.y) {
    let c = cells[h.cell];
    let tint = edge_frame_tint(c, h.index);
    if (tint.w > 0.0) {
      let fw = select(
        edge_frame_weight(c, h.index, h.pos),
        edge_panel_frame_weight(c, h.index, h.pos),
        h.surf == SURF_EXIT_PANEL,
      );
      pp.aux = pp.aux + tint.rgb * (tint.w * fw);
    }
  }

  let dyn_acc = phys_dynamic_lights(
    h.cell, h.pos, s.shade_n, pp.view_dir, h.primary_dir, pp.f0, s.rough, pp.diff_energy, h.t
  );
  pp.diff = pp.diff + dyn_acc.diff;
  pp.spec = pp.spec + dyn_acc.spec;

  pp.sun = vec3<f32>(0.0);
  pp.sun_vis = 0.0;
  pp.direct_valid = true;
  pp.indirect_valid = true;
  pp.refl_dist = -1.0;

  let hit_vm = (s.flags & PS_FLAG_VIEW_MODEL) != 0u;
  if (pp.quality == 0u || hit_vm) {
    let c = cells[h.cell];
    let light_lin = srgb_to_lin(u.light_time.rgb);
    let a = quality_off_styl(
      LightAcc(pp.diff, pp.spec),
      c, h.pos, s.shade_n, pp.view_dir, pp.f0, s.rough, pp.diff_energy,
      u.light_time.w, light_lin, pp.sky_on, false
    );
    pp.diff = a.diff;
    pp.spec = a.spec;
    if (hit_vm && pp.sky_on && cell_ceil_mat(c) == MAT_SKY) {
      let sdir = normalize(u.sun_dir.xyz);
      let ndl = max(dot(s.shade_n, sdir), 0.0);
      if (ndl > 0.0 && sdir.z > 0.01) {
        let sun_w = srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 1.15);
        pp.sun = pp.sun_albedo_lin * sun_w * (ndl * pp.diff_energy)
          + sun_w * ggx_specular(s.shade_n, pp.view_dir, sdir, pp.f0, s.rough);
        pp.sun_vis = 1.0;
      }
    }
    pp.order_i = PHYS_ORDER_LEN;
  }

  return pp;
}

fn end_job(pp: ptr<function, PhysPixel>, outcome: u32) {
  let j = (*pp).job;
  if (j == JOB_LIGHT0 || j == JOB_LIGHT1) {
    if (outcome == PHYS_OUTCOME_LIT) {
      let term = phys_light_terms(
        (*pp).s.shade_n, (*pp).view_dir, (*pp).job_ldir, (*pp).f0, (*pp).s.rough,
        (*pp).diff_energy, (*pp).job_weight * (*pp).shadow_tp
      );
      (*pp).diff = (*pp).diff + term.diff;
      (*pp).spec = (*pp).spec + term.spec;
    } else if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).direct_valid = false;
    }
  } else if (j == JOB_SUN) {
    if (outcome == PHYS_OUTCOME_LIT) {
      (*pp).sun_vis = 1.0;
    } else if (outcome == PHYS_OUTCOME_SHADOWED) {
      (*pp).sun_vis = 0.0;
    } else if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).sun_vis = -1.0;
    }
  } else if (j == JOB_REFLECT) {
    if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_a.state = SLOT_UNKNOWN;
      (*pp).refl_dist = -2.0;
    }
  } else if (j == JOB_SLOT_B || j == JOB_TRANSMIT) {
    if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_b.state = SLOT_UNKNOWN;
      (*pp).indirect_valid = false;
    }
  }
  (*pp).job = JOB_NONE;
}

fn phys_start_job(
  pp: ptr<function, PhysPixel>,
  r_cell: ptr<function, u32>,
  r_o: ptr<function, vec3<f32>>,
  r_d: ptr<function, vec3<f32>>,
  r_tmax: ptr<function, f32>,
  r_mirrored: ptr<function, bool>,
) -> bool {
  let h = (*pp).h;
  let s = (*pp).s;
  let seed = (*pp).seed;
  loop {
    if ((*pp).order_i >= PHYS_ORDER_LEN) {
      return false;
    }
    var jid = phys_order((*pp).order_i);
    (*pp).order_i = (*pp).order_i + 1u;

    if (jid == JOB_SLOT_B) {
      let cls = (s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
      if (cls == SURFACE_CLASS_THIN_GLASS || cls == SURFACE_CLASS_SOLID_GLASS) {
        jid = JOB_TRANSMIT;
      }
    }

    var started = false;
    if (jid == JOB_SUN) {
      if ((*pp).sky_on) {
        let j1 = (hash_f32(seed, 71u) - 0.5) * 0.02;
        let j2 = (hash_f32(seed, 73u) - 0.5) * 0.02;
        let sdir = normalize(u.sun_dir.xyz + vec3<f32>(j1, j2, 0.0));
        let ndl = max(dot(s.shade_n, sdir), 0.0);
        if (ndl > 0.0 && sdir.z > 0.01) {
          let w = srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 1.15);
          (*pp).job_weight = w;
          (*pp).job_ldir = sdir;
          (*pp).shadow_tp = vec3<f32>(1.0);
          (*pp).sun = (*pp).sun_albedo_lin * w * (ndl * (*pp).diff_energy)
            + w * ggx_specular(s.shade_n, (*pp).view_dir, sdir, (*pp).f0, s.rough);
          (*pp).sun_vis = 0.0;
          *r_o = h.pos + h.geom_n * 0.005;
          *r_d = sdir;
          *r_tmax = 24.0;
          started = true;
        }
      }
    } else if (jid == JOB_LIGHT0 || jid == JOB_LIGHT1) {
      if (jid == JOB_LIGHT0 || (*pp).quality >= 3u) {
        let xi = vec2<f32>(hash_f32(seed, jid * 13u + 1u), hash_f32(seed, jid * 13u + 2u));
        let ls = pick_local_light(h.cell, h.pos, h.geom_n, xi);
        if (ls.valid) {
          let origin = h.pos + h.geom_n * 0.004;
          let lv = ls.pos - origin;
          let ldist = length(lv);
          if (ldist >= 1.0e-3) {
            let ldir = lv / ldist;
            let ndl = max(dot(s.shade_n, ldir), 0.0);
            if (ndl > 0.0) {
              let picks = select(1.0, 2.0, (*pp).quality >= 3u);
              (*pp).job_weight = ls.weight / picks;
              (*pp).job_ldir = ldir;
              (*pp).shadow_tp = vec3<f32>(1.0);
              *r_o = origin;
              *r_d = ldir;
              *r_tmax = max(ldist - 0.025, 0.005);
              started = true;
            }
          }
        }
      }
    } else if (jid == JOB_REFLECT) {
      if ((*pp).quality >= 2u && s.rough < REFLECT_MAX_ROUGHNESS) {
        var refl_d = reflect((*pp).inc_dir, s.shade_n);
        if (s.rough > 0.04) {
          let r1 = hash_f32(seed, 97u) - 0.5;
          let r2 = hash_f32(seed, 101u) - 0.5;
          let r3 = hash_f32(seed, 103u) - 0.5;
          refl_d = normalize(refl_d + vec3<f32>(r1, r2, r3) * (s.rough * s.rough * 0.42));
        }
        if (dot(refl_d, h.geom_n) > 0.001) {
          let ndv_r = max(dot(s.shade_n, (*pp).view_dir), 0.0);
          let fresnel_rgb = (*pp).f0
            + (vec3<f32>(1.0) - (*pp).f0) * pow(1.0 - ndv_r, 5.0) * clamp(1.0 - s.rough * 0.85, 0.05, 1.0);
          (*pp).refl_tp = clamp(
            fresnel_rgb * mix(0.92, 1.0, s.metallic) * select(1.0, 0.96, s.gloss > 0.92),
            vec3<f32>(0.0),
            vec3<f32>(0.97),
          );
          (*pp).refl_bounces = 0u;
          *r_o = h.pos + h.geom_n * 0.005;
          *r_d = refl_d;
          *r_tmax = 32.0;
          started = true;
        }
      }
    } else if (jid == JOB_SLOT_B) {
      if ((*pp).quality >= 3u) {
        let r1 = hash_f32(seed, 131u);
        let r2 = hash_f32(seed, 137u);
        let gi_d = cosine_hemisphere(s.shade_n, r1, r2);
        if (dot(gi_d, h.geom_n) > 0.001) {
          *r_o = h.pos + h.geom_n * 0.006;
          *r_d = gi_d;
          *r_tmax = 12.0;
          started = true;
        }
      }
    }
    // Jobs 7, 8, 9 are skipped at stage 0.

    if (started) {
      (*pp).job = jid;
      (*pp).iters = 0u;
      *r_cell = h.cell;
      *r_mirrored = h.mirrored;
      (*pp).ray_basis = chart_basis(h.rot_code, h.view_flip);
      (*pp).ray_mirrored = h.mirrored;
      return true;
    }
  }
  return false;
}

fn phys_active_job(pp: ptr<function, PhysPixel>) -> u32 {
  return (*pp).job;
}

fn phys_tick(pp: ptr<function, PhysPixel>) -> bool {
  (*pp).iters = (*pp).iters + 1u;
  if ((*pp).iters >= phys_job_cap((*pp).job)) {
    if (WALK_COST) { walk_cost_counts.cut = walk_cost_counts.cut | (1u << (*pp).job); }
    end_job(pp, PHYS_OUTCOME_CUT);
    return false;
  }
  return true;
}

fn phys_abort_job(pp: ptr<function, PhysPixel>) {
  (*pp).iters = (*pp).iters + 1u;
  end_job(pp, PHYS_OUTCOME_CUT);
}

fn phys_resolve_step(
  pp: ptr<function, PhysPixel>,
  step: CellStepOut,
  r_cell: u32,
  r_o: ptr<function, vec3<f32>>,
  r_d: ptr<function, vec3<f32>>,
  r_t: ptr<function, f32>,
  r_tmax: f32,
  r_steps: u32,
  r_crossed: ptr<function, bool>,
  w_state: ptr<function, u32>,
) -> u32 {
  let j = (*pp).job;
  if (phys_job_is_shadow(j)) {
    if (j == JOB_SUN && step.hit_inside && step.surf == SURF_SKY) {
      end_job(pp, PHYS_OUTCOME_LIT);
      return PHYS_STEP_DONE;
    }
    if (step.hit_inside && (*r_t + step.best_t) < r_tmax) {
      end_job(pp, PHYS_OUTCOME_SHADOWED);
      return PHYS_STEP_DONE;
    }
    if ((*r_t + step.t_exit) >= r_tmax) {
      if (j != JOB_SUN || (cell_flags(cells[r_cell]) & FLAG_OPEN_BOUNDARY) != 0u) {
        end_job(pp, PHYS_OUTCOME_LIT);
      } else {
        end_job(pp, PHYS_OUTCOME_SHADOWED);
      }
      return PHYS_STEP_DONE;
    }
  } else {
    // Reflection (job 5) or GI bounce (job 6).
    if (step.hit_inside && (*r_t + step.best_t) <= r_tmax) {
      let sec_pos = *r_o + *r_d * step.best_t;
      let sec_t = *r_t + step.best_t;
      if (j == JOB_REFLECT && step.surf != SURF_SKY && step.surf != SURF_MESH && (*pp).refl_bounces < 2u) {
        let uvm2 = surface_uv_and_mat(cells[r_cell], step.surf, sec_pos, step.n, step.index);
        if (u32(uvm2.z) == MAT_MIRROR) {
          (*pp).refl_bounces = (*pp).refl_bounces + 1u;
          (*pp).refl_tp = (*pp).refl_tp * vec3<f32>(0.93, 0.95, 0.97);
          *r_o = sec_pos + step.n * 0.005;
          *r_d = reflect(*r_d, step.n);
          *r_t = sec_t;
          *r_crossed = false;
          *w_state = WALK_CELL;
          return PHYS_STEP_CONTINUE;
        }
      }
      var slot: PendingHit;
      slot.pos = sec_pos;
      slot.t = sec_t;
      slot.n = step.n;
      slot.cell = r_cell;
      slot.dir = *r_d;
      slot.surf = step.surf;
      slot.throughput = select(vec3<f32>(1.0), (*pp).refl_tp, j == JOB_REFLECT);
      slot.index = step.index;
      slot.extra = step.extra;
      slot.state = select(SLOT_HIT, SLOT_ESCAPED, step.surf == SURF_SKY);
      slot.mirrored = pack_pending_chart(
        (*pp).ray_mirrored,
        chart_code((*pp).ray_basis, (*pp).ray_mirrored, (*pp).start_mirrored),
      );
      slot.sun_vis = -1.0;
      if (j == JOB_REFLECT) {
        (*pp).slot_a = slot;
        (*pp).refl_dist = sec_t;
      } else {
        (*pp).slot_b = slot;
      }
      end_job(pp, PHYS_OUTCOME_HIT);
      return PHYS_STEP_DONE;
    }
    if ((*r_t + step.t_exit) > r_tmax || r_steps >= 24u) {
      var slot: PendingHit;
      slot.pos = *r_o + *r_d * min(step.t_exit, max(r_tmax - *r_t, 0.0));
      slot.t = r_tmax;
      slot.n = vec3<f32>(0.0, 0.0, 1.0);
      slot.cell = r_cell;
      slot.dir = *r_d;
      slot.surf = SURF_MISS;
      slot.throughput = select(vec3<f32>(1.0), (*pp).refl_tp, j == JOB_REFLECT);
      slot.index = 0u;
      slot.extra = 0u;
      slot.state = SLOT_ESCAPED;
      slot.mirrored = pack_pending_chart(
        (*pp).ray_mirrored,
        chart_code((*pp).ray_basis, (*pp).ray_mirrored, (*pp).start_mirrored),
      );
      slot.sun_vis = -1.0;
      if (j == JOB_REFLECT) {
        (*pp).slot_a = slot;
        (*pp).refl_dist = r_tmax;
      } else {
        (*pp).slot_b = slot;
      }
      end_job(pp, PHYS_OUTCOME_ESCAPED);
      return PHYS_STEP_DONE;
    }
  }

  // Portal crossing: stop cleanly on NO_CELL (void), otherwise track chart across the portal.
  let pe = step.exit_edge;
  let pc = cells[r_cell];
  let p_to = pc.e_to[pe];
  if (p_to == NO_CELL) {
    if (phys_job_is_shadow(j)) {
      end_job(pp, PHYS_OUTCOME_SHADOWED);
    } else {
      (*pp).job = JOB_NONE;
    }
    return PHYS_STEP_DONE;
  }
  let pinfo = pc.e_info[pe];
  let pe2 = edge_to_edge(pinfo);
  let pflip = edge_flip(pinfo);
  (*pp).ray_basis = cross_dir(pe, pe2, pflip, (*pp).ray_basis);
  (*pp).ray_mirrored = (*pp).ray_mirrored != pflip;
  return PHYS_STEP_ADVANCE;
}

fn phys_finish_pixel(pp: ptr<function, PhysPixel>) -> LightOut {
  if ((*pp).job != JOB_NONE) {
    end_job(pp, PHYS_OUTCOME_CUT);
  }

  let no_light = LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false);
  for (var k: u32 = 0u; k < 2u; k = k + 1u) {
    var slot = (*pp).slot_b;
    if (k == 0u) {
      slot = (*pp).slot_a;
    }
    let want = slot.state == SLOT_HIT || (slot.state == SLOT_ESCAPED && (k == 0u || slot.surf == SURF_SKY));
    if (want) {
      let rad = shade_secondary(slot, no_light, 1.0, false);
      if (k == 0u) {
        (*pp).spec = (*pp).spec + rad * slot.throughput;
      } else {
        let gi_occ = smoothstep(0.06, 0.52, slot.t) * 0.65 + 0.35;
        (*pp).diff = (*pp).diff + min(rad, vec3<f32>(3.5)) * (0.52 * gi_occ * (*pp).diff_energy);
      }
    }
  }

  var albedo = (*pp).s.albedo;
  if ((*pp).s.gloss > 0.92) {
    albedo = albedo * 0.06;
  }

  if (u.mode_flags.y == 11u) {
    (*pp).diff = probe_debug_radiance((*pp).h.cell, (*pp).h.pos, (*pp).s.shade_n);
    (*pp).spec = vec3<f32>(0.0);
    (*pp).aux = vec3<f32>(0.0);
    (*pp).sun = vec3<f32>(0.0);
  }

  let p = env.exposure.x;
  textureStore(sun_term, (*pp).ip, vec4<f32>(f16_safe((*pp).sun * p), (*pp).sun_vis));

  var out: LightOut;
  out.diff_irrad = vec4<f32>(f16_safe((*pp).diff * p), pack_diff_alpha((*pp).s.shade_n, (*pp).indirect_valid));
  out.spec_emissive = vec4<f32>(f16_safe((*pp).spec * p), (*pp).refl_dist);
  out.albedo_rough = vec4<f32>(albedo, (*pp).s.rough);
  let cls = ((*pp).s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
  out.aux = vec4<f32>(f16_safe((*pp).aux * p), pack_aux_alpha((*pp).direct_valid, cls));
  return out;
}
