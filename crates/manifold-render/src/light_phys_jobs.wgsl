// Physical per-pixel state and job dispatcher hooks (`PhysPixel`, jobs 0-9, caps, valid bits,
// two pending-hit slots, and 4-target + sun_term stores).

const PHYS_OUTCOME_LIT: u32 = 0u;
const PHYS_OUTCOME_SHADOWED: u32 = 1u;
const PHYS_OUTCOME_HIT: u32 = 2u;
const PHYS_OUTCOME_ESCAPED: u32 = 3u;
const PHYS_OUTCOME_CUT: u32 = 4u;
const TRANS_EPS: f32 = 0.0005;

struct PhysPixel {
  ip: vec2<i32>,
  s: PrimarySurface,
  h: PrimaryHit,
  view_dir: vec3<f32>,
  inc_dir: vec3<f32>,
  mat: PhysMat,
  seed: u32,
  quality: u32,
  sky_on: bool,
  start_mirrored: bool,
  order_i: u32,
  job: u32,
  iters: u32, // bits 0-15: active job iteration count; bits 16-31: per-pixel job_cap
  job_weight: vec3<f32>,
  job_ldir: vec3<f32>,
  job_light_cell: u32,
  job_light_flags: u32,
  light_reactive: bool,
  shadow_tp: vec3<f32>,
  shadow_sigma: vec3<f32>,
  shadow_enter_t: f32,
  shadow_inside: bool,
  shadow_crossings: u32,
  refl_tp: vec3<f32>,
  refl_bounces: u32,
  trans_tp: vec3<f32>,
  trans_ior: f32,
  trans_sigma: vec3<f32>,
  trans_enter_t: f32,
  trans_inside: bool,
  trans_ifaces: u32,
  ray_basis: vec2<f32>,
  ray_mirrored: bool,
  slot_a: PendingHit,
  slot_b: PendingHit,
  diff: vec3<f32>,
  spec: vec3<f32>,
  aux: vec3<f32>,
  sun: vec3<f32>,
  sun_vis: f32,
  gi_sum: vec3<f32>,
  gi_dir: vec3<f32>,
  gi_done: bool,
  direct_valid: bool,
  indirect_valid: bool,
  refl_dist: f32,
}

// Dimension table for `phys_rand2` (16 dimensions per frame):
// 0: job 0 local-light pick
// 1: job 1 local-light pick
// 2: sun disc (job 4)
// 3: reflection direction (job 5)
// 4: GI direction (job 6)
// 5: sun disc of job 7 (slot A)
// 6: sun disc of job 9 (slot B)
// 7: transmission (job 8)
// 8: slot A local-light sample
// 9: slot B local-light sample
// 10: job 0 RIS selector
// 11: job 1 RIS selector
// 12: slot A RIS selector
// 13: slot B RIS selector
// 14-15: reserved
const PHYS_NOISE_DIMS: u32 = 16u;
const BN_ALPHA_X: u32 = 3242174889u; // 0.7548776662 * 2^32 (1 / plastic number)
const BN_ALPHA_Y: u32 = 2447445413u; // 0.5698402910 * 2^32 (1 / plastic number^2)

fn blue_noise2(ip: vec2<i32>, frame: u32, dim: u32) -> vec2<f32> {
  let k = frame * PHYS_NOISE_DIMS + dim;
  let off = vec2<u32>((k * BN_ALPHA_X) >> 25u, (k * BN_ALPHA_Y) >> 25u);
  let p = (vec2<u32>(ip) + off) & vec2<u32>(127u);
  let t = textureLoad(t_blue_noise, vec2<i32>(p), 0).rg;
  return (round(t * 255.0) + 0.5) / 256.0;
}

fn phys_rand2(pp: ptr<function, PhysPixel>, dim: u32) -> vec2<f32> {
  return blue_noise2((*pp).ip, u.mode_flags.z, dim);
}

fn phys_emission(s: PrimarySurface) -> vec3<f32> {
  return select(
    max(s.emissive, vec3<f32>(0.0)) * STYL_TO_NITS,
    max(s.emission.rgb, vec3<f32>(0.0)),
    s.emission.a > 0.5,
  );
}

fn phys_sun_term(pp: ptr<function, PhysPixel>, s_dir: vec3<f32>) -> vec3<f32> {
  if (!sun_enabled() || s_dir.z <= 0.01) {
    return vec3<f32>(0.0);
  }
  let n = (*pp).s.shade_n;
  let ndl = dot(n, s_dir);
  let m = (*pp).mat;
  let e = sun_irradiance_rgb(env.sun_radiance);
  if (ndl <= 0.0) {
    let cls = ((*pp).s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
    let mid = (*pp).s.material;
    if (cls == SURFACE_CLASS_FOLIAGE && mid != 0u && mid < MESH_MATERIAL_COUNT) {
      let gm = mesh_materials.m[mid];
      let trans = f32((gm.flags.y >> MESH_MAT_TRANSLUCENCY_SHIFT) & 0xFFu) / 255.0;
      if (trans > 0.0) {
        return e * (m.base * (trans * abs(ndl) / PI));
      }
    }
    return vec3<f32>(0.0);
  }
  return e * (m.base * m.kd * (ndl / PI) + brdf_spec(n, (*pp).view_dir, s_dir, m.f0, m.rough));
}

fn phys_miss_pixel(ip: vec2<i32>, hit_surf: u32, hit_t: f32, primary_dir: vec3<f32>) -> LightOut {
  textureStore(sun_term, ip, vec4<f32>(0.0, 0.0, 0.0, -1.0));
  var dir_root = primary_dir;
  if ((u.mode_flags.w & 1u) != 0u) {
    dir_root.x = -dir_root.x;
  }
  var bg = vec3<f32>(0.0);
  if (hit_surf == SURF_MISS && (env.flags.y & 4u) != 0u) {
    let hit_cell = textureLoad(t_g_ids, ip, 0).x & 0xFFFFu;
    let is_open = fog_openness(u.counts.x, hit_cell) > 0.0
      || sun_runout_lit(u.counts.x)
      || sun_runout_lit(hit_cell);
    if (is_open) {
      let far_t = select(hit_t, env.ranges.x, env.ranges.x > 0.0);
      bg = fog_apply(sky_radiance(dir_root, 0.0), dir_root, far_t, u.cam_pos_tan.z, 1.0);
    }
  }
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
  let dir_root = normalize(dir_hit_to_root(dir_in_hit_chart(primary_dir, rot_code, flip), rot_code, flip));
  var sky_col = sky_radiance(dir_root, 0.0);
  if (sun_enabled() && dot(dir_root, sun_root()) >= cos(env.sun_dir_radius.w)) {
    sky_col = sky_col + env.sun_radiance.rgb;
  }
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
  pp.mat = phys_mat_from(s.albedo, s.rough, s.metallic, s.gloss);
  let start_cls = (s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
  let start_glass = start_cls == SURFACE_CLASS_THIN_GLASS || start_cls == SURFACE_CLASS_SOLID_GLASS;
  if (start_glass && s.material != 0u && s.material < MESH_MATERIAL_COUNT) {
    let gm = mesh_materials.m[s.material];
    let g_ior = select(1.5, gm.params.w, gm.params.w >= 1.0001);
    pp.mat.f0 = vec3<f32>(ior_to_f0(g_ior));
    pp.mat.kd = vec3<f32>(0.0);
  }
  pp.seed = pixel_seed;
  pp.quality = u.mode_flags.x;
  pp.sky_on = (u.mode_flags.w & 2u) != 0u;
  pp.start_mirrored = (u.mode_flags.w & 1u) != 0u;
  pp.order_i = 0u;
  pp.job = JOB_NONE;
  pp.iters = 0u;
  pp.job_weight = vec3<f32>(0.0);
  pp.job_ldir = vec3<f32>(0.0, 0.0, 1.0);
  pp.job_light_cell = NO_CELL;
  pp.job_light_flags = 0u;
  pp.light_reactive = false;
  pp.shadow_tp = vec3<f32>(1.0);
  pp.shadow_sigma = vec3<f32>(0.0);
  pp.shadow_enter_t = 0.0;
  pp.shadow_inside = false;
  pp.shadow_crossings = 0u;
  pp.refl_tp = vec3<f32>(1.0);
  pp.refl_bounces = 0u;
  pp.trans_tp = vec3<f32>(1.0);
  pp.trans_ior = 1.5;
  pp.trans_sigma = vec3<f32>(0.0);
  pp.trans_enter_t = 0.0;
  pp.trans_inside = false;
  pp.trans_ifaces = 0u;
  pp.ray_basis = chart_basis(h.rot_code, h.view_flip);
  pp.ray_mirrored = h.mirrored;
  pp.slot_a = empty_pending_hit();
  pp.slot_b = empty_pending_hit();
  pp.diff = vec3<f32>(0.0);
  pp.spec = vec3<f32>(0.0);
  pp.aux = phys_emission(s);

  // Custom luminaire profile (`light_profile != 0`): match visible ceiling panel size and radiance
  // to the `LightProfiles` entry so what is seen equals what lights.
  if (h.surf == SURF_CEIL && h.cell < u.counts.y) {
    let c_own = cells[h.cell];
    let lk_own = cell_light(c_own);
    if (lk_own == LIGHT_ON || lk_own == LIGHT_FLICKER) {
      let prof_id = cell_own_light_profile(c_own, h.cell);
      if (prof_id != 0u) {
        let prof = light_profile_get(prof_id);
        let in_panel = abs(h.pos.x - 0.5) < prof.geom.x * 0.5 && abs(h.pos.y - 0.5) < prof.geom.y * 0.5;
        pp.aux = select(vec3<f32>(0.0), luminaire_radiance(h.cell, prof_id), in_panel);
      }
    }
  }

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
      pp.aux = pp.aux + tint.rgb * (tint.w * fw * STYL_TO_NITS);
    }
  }

  let hit_vm = (s.flags & PS_FLAG_VIEW_MODEL) != 0u;
  let all_unshadowed = pp.quality == 0u || hit_vm;
  let dyn_acc = phys_dynamic_lights(
    h.cell, h.pos, s.shade_n, pp.view_dir, h.primary_dir, pp.mat.f0, pp.mat.rough, h.t, all_unshadowed,
  );
  pp.diff = pp.diff + dyn_acc.diff;
  pp.spec = pp.spec + dyn_acc.spec;

  pp.sun = vec3<f32>(0.0);
  pp.sun_vis = 0.0;
  pp.gi_sum = vec3<f32>(0.0);
  pp.gi_dir = vec3<f32>(0.0, 0.0, 1.0);
  pp.gi_done = false;
  pp.direct_valid = true;
  pp.indirect_valid = true;
  pp.refl_dist = -1.0;

  if (all_unshadowed) {
    let c = cells[h.cell];
    for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
      if (!luminaire_usable(c, k)) { continue; }
      let raw = c.light_src[k];
      let src = light_src_cell(raw);
      let prof_id = light_src_profile(raw);
      let q = c.lights[k].xyz;
      let lv = q - h.pos;
      let d = length(lv);
      if (d <= 1.0e-4) { continue; }
      let l = lv / d;
      let ndl = max(dot(s.shade_n, l), 0.0);
      if (ndl > 0.0) {
        let e = luminaire_point_irradiance(src, prof_id, q, h.pos);
        pp.diff = pp.diff + e * (ndl / PI);
        pp.spec = pp.spec + e * brdf_spec(s.shade_n, pp.view_dir, l, pp.mat.f0, pp.mat.rough);
      }
    }
    if (sun_enabled()) {
      let sun_hit = dir_root_to_chart(sun_root(), h.rot_code, h.mirrored);
      pp.sun = phys_sun_term(&pp, sun_hit);
    }
    pp.sun_vis = select(0.0, 1.0, sun_runout_lit(h.cell));
    pp.order_i = PHYS_ORDER_LEN;
  }

  return pp;
}

fn end_job(pp: ptr<function, PhysPixel>, outcome: u32) {
  let j = (*pp).job;
  if (j == JOB_LIGHT0 || j == JOB_LIGHT1) {
    if (outcome == PHYS_OUTCOME_LIT) {
      let p = env.exposure.x;
      let w = (*pp).job_weight * (*pp).shadow_tp;
      let n = (*pp).s.shade_n;
      let ndl = max(dot(n, (*pp).job_ldir), 0.0);
      let stoch = ((*pp).job_light_flags & LLS_FLAG_STOCHASTIC) != 0u;
      // RIS weights each candidate by its unshadowed diffuse luminance `w_i = lum(E_i * ndl_i)`,
      // so the diffuse estimate `sum_w / w_i * E_i * ndl_i / PI` equals the true deterministic
      // unshadowed diffuse sum (no light-selection firefly spikes, and exposure calibration at
      // arbitrary EV stays unbiased). Specular is not in the RIS target, so multi-light specular
      // keeps `firefly_clamp`.
      let d_add = w * (ndl / PI);
      (*pp).diff = (*pp).diff + scrub_nonfinite_pos(d_add);
      if (((*pp).job_light_flags & LLS_FLAG_SAMPLED_EMITTER) == 0u || (*pp).mat.rough >= EMITTER_SPEC_SPLIT) {
        let s_add = w * brdf_spec(n, (*pp).view_dir, (*pp).job_ldir, (*pp).mat.f0, (*pp).mat.rough);
        (*pp).spec = (*pp).spec + select(scrub_nonfinite_pos(s_add), firefly_clamp(s_add, p), stoch);
      }
    } else if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).direct_valid = false;
    }
  } else if (j == JOB_SUN) {
    if (outcome == PHYS_OUTCOME_LIT) {
      (*pp).sun = (*pp).sun * (*pp).shadow_tp;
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
  } else if (j == JOB_SUN_A) {
    if (outcome == PHYS_OUTCOME_LIT) {
      (*pp).slot_a.sun_vis = clamp(phys_luminance((*pp).shadow_tp), 0.0, 1.0);
    } else if (outcome == PHYS_OUTCOME_SHADOWED) {
      (*pp).slot_a.sun_vis = 0.0;
    } else if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_a.sun_vis = -1.0;
    }
  } else if (j == JOB_SUN_B) {
    if (outcome == PHYS_OUTCOME_LIT) {
      (*pp).slot_b.sun_vis = clamp(phys_luminance((*pp).shadow_tp), 0.0, 1.0);
    } else if (outcome == PHYS_OUTCOME_SHADOWED) {
      (*pp).slot_b.sun_vis = 0.0;
    } else if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_b.sun_vis = -1.0;
    }
  }
  (*pp).job = JOB_NONE;
}

fn phys_reset_shadow(pp: ptr<function, PhysPixel>) {
  (*pp).shadow_tp = vec3<f32>(1.0);
  (*pp).shadow_sigma = vec3<f32>(0.0);
  (*pp).shadow_enter_t = 0.0;
  (*pp).shadow_inside = false;
  (*pp).shadow_crossings = 0u;
}

fn phys_start_slot_sun(
  pp: ptr<function, PhysPixel>,
  is_a: bool,
  jid: u32,
  dim: u32,
  r_cell: ptr<function, u32>,
  r_o: ptr<function, vec3<f32>>,
  r_d: ptr<function, vec3<f32>>,
  r_tmax: ptr<function, f32>,
  r_mirrored: ptr<function, bool>,
) -> bool {
  let st = select(pending_state((*pp).slot_b), pending_state((*pp).slot_a), is_a);
  if (st != SLOT_HIT) {
    return false;
  }
  if (!sun_enabled()) {
    if (is_a) { (*pp).slot_a.sun_vis = 0.0; } else { (*pp).slot_b.sun_vis = 0.0; }
    return false;
  }
  let sn = select((*pp).slot_b.n, (*pp).slot_a.n, is_a);
  let sdir_hit = select((*pp).slot_b.dir, (*pp).slot_a.dir, is_a);
  let smir = select((*pp).slot_b.mirrored, (*pp).slot_a.mirrored, is_a);
  let sc = vec2<u32>(smir & 1u, (smir >> 1u) & 3u);
  let slot_m = sc.x != 0u;
  let n_f = select(sn, -sn, (dot(sn, sdir_hit) > 0.0));
  let s_dir = dir_root_to_chart(sun_root(), sc.y, slot_m);
  if (s_dir.z <= 0.01 || dot(n_f, s_dir) <= 0.0) {
    if (is_a) { (*pp).slot_a.sun_vis = 0.0; } else { (*pp).slot_b.sun_vis = 0.0; }
    return false;
  }
  let d = sun_disc_dir(s_dir, env.sun_dir_radius.w, phys_rand2(pp, dim));
  if (dot(d, n_f) <= 0.001) {
    if (is_a) { (*pp).slot_a.sun_vis = 0.0; } else { (*pp).slot_b.sun_vis = 0.0; }
    return false;
  }
  let spos = select((*pp).slot_b.pos, (*pp).slot_a.pos, is_a);
  let scell = select((*pp).slot_b.cell, (*pp).slot_a.cell, is_a);
  if (is_a) { (*pp).slot_a.sun_vis = -1.0; } else { (*pp).slot_b.sun_vis = -1.0; }
  phys_reset_shadow(pp);
  (*pp).job = jid;
  let cap = min(CAP_SLOT_SUN, sun_cap(scell, spos, d));
  (*pp).iters = (cap & 0xFFFFu) << 16u;
  *r_cell = scell;
  *r_o = spos + n_f * SUN_RAY_EPS;
  *r_d = d;
  *r_tmax = env.ranges.z;
  *r_mirrored = slot_m;
  (*pp).ray_basis = chart_basis(sc.y, slot_m != (*pp).start_mirrored);
  (*pp).ray_mirrored = slot_m;
  return true;
}

fn near_field_reach(quality: u32) -> f32 {
  if (env.ranges.w > 0.0) {
    return select(env.ranges.w, env.ranges.w * 3.0, quality >= 3u);
  }
  return select(2.0, 6.0, quality >= 3u);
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

    if (jid == JOB_SUN_A) {
      if (phys_start_slot_sun(pp, true, jid, 5u, r_cell, r_o, r_d, r_tmax, r_mirrored)) {
        return true;
      }
      continue;
    }
    if (jid == JOB_SUN_B) {
      if (phys_start_slot_sun(pp, false, jid, 6u, r_cell, r_o, r_d, r_tmax, r_mirrored)) {
        return true;
      }
      continue;
    }

    var started = false;
    var cap = phys_job_cap(jid);
    if (jid == JOB_SUN) {
      (*pp).sun = vec3<f32>(0.0);
      (*pp).sun_vis = 0.0;
      if (sun_enabled()) {
        let sun_hit = dir_root_to_chart(sun_root(), h.rot_code, h.mirrored);
        let sun_c = phys_sun_term(pp, sun_hit);
        (*pp).sun = sun_c;
        if (sun_c.x > 0.0 || sun_c.y > 0.0 || sun_c.z > 0.0) {
          let sdir = sun_disc_dir(sun_hit, env.sun_dir_radius.w, phys_rand2(pp, 2u));
          let cls = (s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
          let backlit_leaf = cls == SURFACE_CLASS_FOLIAGE && dot(s.shade_n, sun_hit) < 0.0;
          if (backlit_leaf) {
            if (dot(sdir, h.geom_n) < -0.001) {
              (*pp).job_ldir = sdir;
              phys_reset_shadow(pp);
              *r_o = h.pos - h.geom_n * SUN_RAY_EPS;
              *r_d = sdir;
              *r_tmax = env.ranges.z;
              cap = sun_cap(h.cell, h.pos, sdir);
              started = true;
            }
          } else if (dot(sdir, h.geom_n) > 0.001) {
            (*pp).job_ldir = sdir;
            phys_reset_shadow(pp);
            *r_o = h.pos + h.geom_n * SUN_RAY_EPS;
            *r_d = sdir;
            *r_tmax = env.ranges.z;
            cap = sun_cap(h.cell, h.pos, sdir);
            started = true;
          }
        }
      }
    } else if (jid == JOB_LIGHT0 || jid == JOB_LIGHT1) {
      if (jid == JOB_LIGHT0 || (*pp).quality >= 3u) {
        let xi = phys_rand2(pp, jid);
        let u_sel = phys_rand2(pp, select(11u, 10u, jid == JOB_LIGHT0)).x;
        let seed_sel = hash_u32((*pp).seed, select(0x20002u, 0x10001u, jid == JOB_LIGHT0));
        let ls = pick_local_light_ris(h.cell, h.pos, s.shade_n, xi, u_sel, seed_sel, true);
        if (ls.valid) {
          let shade_lv = ls.pos - h.pos;
          let shade_d = length(shade_lv);
          let origin = h.pos + h.geom_n * 0.004;
          let lv = ls.pos - origin;
          let ldist = length(lv);
          if (shade_d >= 1.0e-3 && ldist >= 1.0e-3) {
            let shade_ldir = shade_lv / shade_d;
            let ndl = max(dot(s.shade_n, shade_ldir), 0.0);
            if (ndl > 0.0) {
              let picks = select(1.0, 2.0, (*pp).quality >= 3u);
              (*pp).job_weight = ls.weight / picks;
              (*pp).job_ldir = shade_ldir;
              (*pp).job_light_cell = ls.cell;
              (*pp).job_light_flags = ls.flags;
              if ((ls.flags & LLS_FLAG_REACTIVE) != 0u) {
                (*pp).light_reactive = true;
              }
              phys_reset_shadow(pp);
              *r_o = origin;
              *r_d = lv / ldist;
              let backoff = select(0.005, 0.025, (ls.flags & LLS_FLAG_SAMPLED_EMITTER) != 0u);
              *r_tmax = max(ldist - backoff, 0.002);
              started = true;
            }
          }
        }
      }
    } else if (jid == JOB_REFLECT) {
      if ((*pp).quality >= 2u && (*pp).mat.rough < REFLECT_MAX_ROUGHNESS) {
        let m = (*pp).mat;
        let ndv_r = dot(s.shade_n, (*pp).view_dir);
        if (ndv_r > 1.0e-4) {
          let cls = (s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
          let is_glass = cls == SURFACE_CLASS_THIN_GLASS || cls == SURFACE_CLASS_SOLID_GLASS;
          let is_mirror = s.gloss > MIRROR_GLOSS && s.rough <= ROUGH_MIN;
          let is_smooth_glass = is_glass && s.rough <= 0.06 && s.material != 0u && s.material < MESH_MATERIAL_COUNT;
          if (is_mirror || is_smooth_glass) {
            let refl_d = reflect((*pp).inc_dir, s.shade_n);
            if (dot(refl_d, h.geom_n) > 0.001) {
              if (is_smooth_glass) {
                let gm = mesh_materials.m[s.material];
                let g_ior = select(1.5, gm.params.w, gm.params.w >= 1.0001);
                (*pp).refl_tp = vec3<f32>(fresnel_dielectric(ndv_r, 1.0 / g_ior));
              } else {
                (*pp).refl_tp = fresnel_schlick(m.f0, ndv_r);
              }
              (*pp).refl_bounces = 0u;
              *r_o = h.pos + h.geom_n * 0.005;
              *r_d = refl_d;
              *r_tmax = env.ranges.y;
              started = true;
            }
          } else {
            let onb = brdf_onb(s.shade_n);
            let v_local = vec3<f32>(
              dot((*pp).view_dir, onb.t),
              dot((*pp).view_dir, onb.b),
              ndv_r,
            );
            let h_local = sample_ggx_vndf(v_local, m.rough * m.rough, phys_rand2(pp, 3u));
            let h_vec = normalize(h_local.x * onb.t + h_local.y * onb.b + h_local.z * s.shade_n);
            let vdh = dot((*pp).view_dir, h_vec);
            let refl_d = normalize(2.0 * vdh * h_vec - (*pp).view_dir);
            let ndl = dot(s.shade_n, refl_d);
            if (vdh > 1.0e-5 && ndl > 1.0e-4 && dot(refl_d, h.geom_n) > 0.001) {
              (*pp).refl_tp = vndf_spec_weight(m.f0, m.rough, ndv_r, ndl, vdh);
              (*pp).refl_bounces = 0u;
              *r_o = h.pos + h.geom_n * 0.005;
              *r_d = refl_d;
              *r_tmax = env.ranges.y;
              started = true;
            }
          }
        }
      }
    } else if (jid == JOB_TRANSMIT) {
      if ((*pp).quality >= 1u && s.material != 0u && s.material < MESH_MATERIAL_COUNT) {
        let gm = mesh_materials.m[s.material];
        let tr = f32((gm.flags.y >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFFu) / 255.0;
        if (tr > 0.0) {
          let cls = (s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
          let g_ior = select(1.5, gm.params.w, gm.params.w >= 1.0001);
          let cos_i = clamp(dot(s.shade_n, (*pp).view_dir), 0.0, 1.0);
          let f_entry = fresnel_dielectric(cos_i, 1.0 / g_ior);
          let entry_tp = (*pp).mat.base * (tr * (1.0 - f_entry));
          if (cls == SURFACE_CLASS_THIN_GLASS) {
            (*pp).trans_tp = entry_tp;
            (*pp).trans_ior = g_ior;
            (*pp).trans_sigma = vec3<f32>(0.0);
            (*pp).trans_enter_t = 0.0;
            (*pp).trans_inside = false;
            (*pp).trans_ifaces = 1u;
            *r_o = h.pos - h.geom_n * TRANS_EPS;
            *r_d = (*pp).inc_dir;
            *r_tmax = env.ranges.y;
            started = true;
          } else {
            let refr = refract_dir((*pp).view_dir, s.shade_n, 1.0 / g_ior);
            if (refr.w > 0.5) {
              (*pp).trans_tp = entry_tp;
              (*pp).trans_ior = g_ior;
              (*pp).trans_sigma = mesh_mat_sigma(gm);
              (*pp).trans_enter_t = -TRANS_EPS;
              (*pp).trans_inside = true;
              (*pp).trans_ifaces = 1u;
              *r_o = h.pos - h.geom_n * TRANS_EPS;
              *r_d = refr.xyz;
              *r_tmax = env.ranges.y;
              started = true;
            }
          }
        }
      }
    } else if (jid == JOB_SLOT_B) {
      let probes_active = (env.probe_grid.w & 1u) != 0u;
      let want_near = (*pp).quality >= 2u && (probes_active || WALK_COST);
      let want_full = (*pp).quality >= 3u && !probes_active && !WALK_COST;
      if (want_near || want_full) {
        let xi = phys_rand2(pp, 4u);
        let gi_d = cosine_hemisphere(s.shade_n, xi.x, xi.y);
        if (dot(gi_d, h.geom_n) > 0.001) {
          (*pp).gi_dir = gi_d;
          *r_o = h.pos + h.geom_n * 0.006;
          *r_d = gi_d;
          *r_tmax = select(env.ranges.y, near_field_reach((*pp).quality), want_near);
          started = true;
        }
      }
    }

    if (started) {
      (*pp).job = jid;
      (*pp).iters = (cap & 0xFFFFu) << 16u;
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
  let it = ((*pp).iters & 0xFFFFu) + 1u;
  let cap = (*pp).iters >> 16u;
  (*pp).iters = (cap << 16u) | it;
  if (it >= cap) {
    if (WALK_COST) { walk_cost_counts.cut = walk_cost_counts.cut | (1u << (*pp).job); }
    end_job(pp, PHYS_OUTCOME_CUT);
    return false;
  }
  return true;
}

fn phys_abort_job(pp: ptr<function, PhysPixel>) {
  let it = ((*pp).iters & 0xFFFFu) + 1u;
  let cap = (*pp).iters >> 16u;
  (*pp).iters = (cap << 16u) | it;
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
    let hit_mesh = step.hit_inside && step.surf == SURF_MESH && (*r_t + step.best_t) < r_tmax;
    if (hit_mesh && (mesh_tris[step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u) {
      let sec_t = *r_t + step.best_t;
      let hit_pos = *r_o + *r_d * step.best_t;
      if ((*pp).shadow_crossings < 8u) {
        let gstep = glass_shadow_step(
          step.index,
          step.extra,
          hit_pos,
          *r_d,
          sec_t,
          (*pp).shadow_tp,
          (*pp).shadow_inside,
          (*pp).shadow_sigma,
          (*pp).shadow_enter_t,
        );
        if (gstep.transmitted) {
          (*pp).shadow_crossings = (*pp).shadow_crossings + 1u;
          (*pp).shadow_tp = gstep.tp;
          (*pp).shadow_inside = gstep.inside;
          (*pp).shadow_sigma = gstep.sigma;
          (*pp).shadow_enter_t = gstep.enter_t;
          if (max(gstep.tp.r, max(gstep.tp.g, gstep.tp.b)) < 0.01) {
            end_job(pp, PHYS_OUTCOME_SHADOWED);
            return PHYS_STEP_DONE;
          }
          *r_o = hit_pos + *r_d * 0.002;
          *r_t = sec_t + 0.002;
          *r_crossed = false;
          *w_state = WALK_CELL;
          return PHYS_STEP_CONTINUE;
        }
      }
      end_job(pp, PHYS_OUTCOME_SHADOWED);
      return PHYS_STEP_DONE;
    }
    if (j == JOB_SUN || j == JOB_SUN_A || j == JOB_SUN_B) {
      let res = sun_shadow_step(step, *r_t, r_tmax, r_cell);
      if (res == 1) {
        if ((*pp).shadow_inside) {
          let end_t = select(r_tmax, *r_t + step.best_t, step.hit_inside);
          (*pp).shadow_tp = (*pp).shadow_tp * beer_lambert((*pp).shadow_sigma, max(end_t - (*pp).shadow_enter_t, 0.0));
        }
        end_job(pp, PHYS_OUTCOME_LIT);
        return PHYS_STEP_DONE;
      }
      if (res == 0) {
        end_job(pp, PHYS_OUTCOME_SHADOWED);
        return PHYS_STEP_DONE;
      }
    } else {
      if (step.hit_inside && (*r_t + step.best_t) < r_tmax) {
        end_job(pp, PHYS_OUTCOME_SHADOWED);
        return PHYS_STEP_DONE;
      }
      if ((*r_t + step.t_exit) >= r_tmax) {
        if ((*pp).shadow_inside) {
          (*pp).shadow_tp = (*pp).shadow_tp * beer_lambert((*pp).shadow_sigma, max(r_tmax - (*pp).shadow_enter_t, 0.0));
        }
        end_job(pp, PHYS_OUTCOME_LIT);
        return PHYS_STEP_DONE;
      }
    }
  } else {
    // Reflection (job 5), GI bounce (job 6), or glass transmission (job 8).
    if (step.hit_inside && (*r_t + step.best_t) <= r_tmax) {
      let sec_pos = *r_o + *r_d * step.best_t;
      let sec_t = *r_t + step.best_t;
      if (j == JOB_TRANSMIT && (*pp).trans_inside) {
        let seg_cells = max(sec_t - (*pp).trans_enter_t, 0.0);
        (*pp).trans_tp = (*pp).trans_tp * beer_lambert((*pp).trans_sigma, seg_cells);
        if (step.surf == SURF_MESH
            && (mesh_tris[step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u
            && (*pp).trans_ifaces < 4u) {
          let n_out = step.n;
          let cos_e = clamp(dot(-*r_d, n_out), 0.0, 1.0);
          let refr_out = refract_dir(-*r_d, n_out, (*pp).trans_ior);
          (*pp).trans_ifaces = (*pp).trans_ifaces + 1u;
          if (refr_out.w > 0.5) {
            let f_exit = fresnel_dielectric(cos_e, (*pp).trans_ior);
            (*pp).trans_tp = (*pp).trans_tp * (1.0 - f_exit);
            (*pp).trans_inside = false;
            *r_o = sec_pos - n_out * TRANS_EPS;
            *r_d = refr_out.xyz;
            *r_t = sec_t;
            *r_crossed = false;
            *w_state = WALK_CELL;
            return PHYS_STEP_CONTINUE;
          } else {
            let refl_in = reflect(*r_d, n_out);
            (*pp).trans_enter_t = sec_t - TRANS_EPS;
            *r_o = sec_pos + n_out * TRANS_EPS;
            *r_d = refl_in;
            *r_t = sec_t;
            *r_crossed = false;
            *w_state = WALK_CELL;
            return PHYS_STEP_CONTINUE;
          }
        }
        (*pp).trans_inside = false;
      }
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
      let spread = select(0.5, max((*pp).s.rough * (*pp).s.rough, 0.002), (j == JOB_REFLECT || j == JOB_TRANSMIT));
      let cone = (*pp).h.tex_footprint + spread * sec_t;
      var slot: PendingHit;
      slot.pos = sec_pos;
      slot.t = sec_t;
      slot.n = step.n;
      slot.cell = r_cell;
      slot.dir = *r_d;
      slot.surf = step.surf;
      slot.throughput = select(
        select(vec3<f32>(1.0), (*pp).trans_tp, (j == JOB_TRANSMIT)),
        (*pp).refl_tp,
        (j == JOB_REFLECT),
      );
      slot.index = step.index;
      slot.extra = step.extra;
      slot.state = pack_pending_state(select(SLOT_HIT, SLOT_ESCAPED, (step.surf == SURF_SKY)), cone);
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
    if ((*r_t + step.t_exit) > r_tmax) {
      let spread = select(0.5, max((*pp).s.rough * (*pp).s.rough, 0.002), (j == JOB_REFLECT || j == JOB_TRANSMIT));
      let cone = (*pp).h.tex_footprint + spread * r_tmax;
      var slot: PendingHit;
      slot.pos = *r_o + *r_d * max(r_tmax - *r_t, 0.0);
      slot.t = r_tmax;
      slot.n = vec3<f32>(0.0, 0.0, 1.0);
      slot.cell = r_cell;
      slot.dir = *r_d;
      slot.surf = select(SURF_MISS, SURF_SKY, sun_runout_lit(r_cell));
      slot.throughput = select(
        select(vec3<f32>(1.0), (*pp).trans_tp, (j == JOB_TRANSMIT)),
        (*pp).refl_tp,
        (j == JOB_REFLECT),
      );
      slot.index = 0u;
      slot.extra = 0u;
      slot.state = pack_pending_state(SLOT_ESCAPED, cone);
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
    if (r_steps >= 64u) {
      if (WALK_COST) { walk_cost_counts.cut = walk_cost_counts.cut | (1u << j); }
      end_job(pp, PHYS_OUTCOME_CUT);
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

// True when `hit` is an emitter this pixel's local-light jobs sample (a lit panel counts only if
// it is one of the primary cell's usable luminaires).
fn emitter_sampled_here(pp: ptr<function, PhysPixel>, hit: PendingHit) -> bool {
  if (!hit_is_sampled_emitter(hit)) {
    return false;
  }
  if (hit.surf != SURF_CEIL) {
    return true;
  }
  let pc = cells[(*pp).h.cell];
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    let raw = pc.light_src[k];
    if (luminaire_usable(pc, k) && light_src_cell(raw) == hit.cell) {
      return true;
    }
  }
  return false;
}

// True when `cell_id` itself or any baked luminaire illuminating it flickers.
fn cell_has_flicker_luminaire(cell_id: u32) -> bool {
  if (cell_id >= u.counts.y) {
    return false;
  }
  let c = cells[cell_id];
  if (cell_light(c) == LIGHT_FLICKER) {
    return true;
  }
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    let raw = c.light_src[k];
    if (raw == NO_CELL) { continue; }
    let src = light_src_cell(raw);
    if (src >= u.counts.y) { continue; }
    if (cell_light(cells[src]) == LIGHT_FLICKER) {
      return true;
    }
  }
  return false;
}

fn phys_finish_pixel(pp: ptr<function, PhysPixel>) -> LightOut {
  if ((*pp).job != JOB_NONE) {
    end_job(pp, PHYS_OUTCOME_CUT);
  }

  let p = env.exposure.x;
  let probes_active = (env.probe_grid.w & 1u) != 0u;
  let cls = ((*pp).s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
  let is_glass = cls == SURFACE_CLASS_THIN_GLASS || cls == SURFACE_CLASS_SOLID_GLASS;
  let no_light = LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false, 0u);
  for (var k: u32 = 0u; k < 2u; k = k + 1u) {
    var slot = (*pp).slot_b;
    if (k == 0u) {
      slot = (*pp).slot_a;
    }
    let st = pending_state(slot);
    let skip_slot_b_escape = k == 1u && !is_glass && probes_active && st == SLOT_ESCAPED;
    if ((st == SLOT_HIT || st == SLOT_ESCAPED) && !skip_slot_b_escape) {
      var ls = no_light;
      if (st == SLOT_HIT) {
        let n_f = select(slot.n, -slot.n, dot(slot.n, slot.dir) > 0.0);
        let xi_s = phys_rand2(pp, select(9u, 8u, k == 0u));
        let u_sel_s = phys_rand2(pp, select(13u, 12u, k == 0u)).x;
        let seed_sel_s = hash_u32((*pp).seed, select(0x40004u, 0x30003u, k == 0u));
        ls = pick_local_light_ris(slot.cell, slot.pos, n_f, xi_s, u_sel_s, seed_sel_s, false);
        if (slot.sun_vis < 0.0) {
          if (k == 0u) {
            (*pp).refl_dist = -2.0;
          } else {
            (*pp).indirect_valid = false;
          }
        }
      }
      var excl = emitter_sampled_here(pp, slot);
      if (k == 0u) {
        excl = excl && (*pp).mat.rough >= EMITTER_SPEC_SPLIT;
      } else if (is_glass) {
        excl = false;
      }
      let rad = shade_secondary(slot, ls, 1.0, excl);
      if (k == 0u || is_glass) {
        (*pp).spec = (*pp).spec + firefly_clamp(rad * slot.throughput, p);
      } else {
        (*pp).gi_sum = firefly_clamp(rad * slot.throughput, p);
        (*pp).gi_done = true;
      }
    }
  }

  var diff_out = vec3<f32>(0.0);
  if (!is_glass) {
    var indirect: vec3<f32>;
    if (probes_active) {
      if ((*pp).quality >= 2u && (*pp).gi_done && pending_state((*pp).slot_b) == SLOT_HIT) {
        let pr = probe_indirect_and_dir((*pp).h.cell, (*pp).h.pos, (*pp).s.shade_n, (*pp).gi_dir);
        indirect = max(pr.irr / PI + ((*pp).gi_sum - pr.rad), vec3<f32>(0.0));
      } else {
        indirect = indirect_diffuse_primary((*pp).h.cell, (*pp).h.pos, (*pp).s.shade_n) / PI;
      }
    } else {
      let use_gi = (*pp).quality == 3u && (*pp).gi_done;
      indirect = select(
        indirect_diffuse_primary((*pp).h.cell, (*pp).h.pos, (*pp).s.shade_n) / PI,
        (*pp).gi_sum,
        use_gi,
      );
    }
    indirect = indirect * (*pp).s.occlusion;
    diff_out = ((*pp).diff + indirect) * (*pp).mat.kd;
  }

  if (!is_glass
      && (*pp).quality >= 1u
      && ((*pp).mat.rough >= REFLECT_MAX_ROUGHNESS || (*pp).quality < 2u)
      && ((*pp).s.flags & PS_FLAG_VIEW_MODEL) == 0u) {
    let m = (*pp).mat;
    let ndv = clamp(dot((*pp).s.shade_n, (*pp).view_dir), 0.0, 1.0);
    let r_dir = reflect((*pp).inc_dir, (*pp).s.shade_n);
    let dfg = env_brdf_approx(m.f0, m.rough, ndv) * spec_energy_comp(m.f0, m.rough, ndv);
    let spec_occ = lagarde_spec_occlusion(ndv, (*pp).s.occlusion, m.rough);
    let probe_rad = probe_spec_radiance_n((*pp).h.cell, (*pp).h.pos, (*pp).s.shade_n, r_dir, m.rough);
    (*pp).spec = (*pp).spec + dfg * probe_rad * spec_occ;
  }

  if (u.mode_flags.y == 11u) {
    diff_out = probe_debug_radiance((*pp).h.cell, (*pp).h.pos, (*pp).s.shade_n);
    (*pp).spec = vec3<f32>(0.0);
    (*pp).aux = vec3<f32>(0.0);
    (*pp).sun = vec3<f32>(0.0);
  }

  textureStore(sun_term, (*pp).ip, vec4<f32>(f16_safe((*pp).sun * p), (*pp).sun_vis));

  var out: LightOut;
  out.diff_irrad = vec4<f32>(f16_safe(diff_out * p), pack_diff_alpha((*pp).s.shade_n, (*pp).indirect_valid));
  out.spec_emissive = vec4<f32>(f16_safe((*pp).spec * p), (*pp).refl_dist);
  out.albedo_rough = vec4<f32>((*pp).s.albedo, (*pp).s.rough);
  let is_emissive = (*pp).aux.r > 0.0 || (*pp).aux.g > 0.0 || (*pp).aux.b > 0.0;
  let is_flicker = (*pp).light_reactive || cell_has_flicker_luminaire((*pp).h.cell);
  let aux_flags = select(0u, AUX_FLAG_REACTIVE, is_glass || is_emissive || is_flicker);
  out.aux = vec4<f32>(f16_safe((*pp).aux * p), pack_aux_alpha_flags((*pp).direct_valid, cls, aux_flags));
  return out;
}
