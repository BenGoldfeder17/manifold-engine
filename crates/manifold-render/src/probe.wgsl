// Diffuse irradiance probe trace and blend entry points.
// Probe-only bindings start at binding 32; shared bindings reuse light-pass indices.

const PROBE_RAYS: u32 = 8u;
const PROBE_RAY_REACH: f32 = 32.0;        // cells
const PROBE_CAP_RAY: u32 = 96u;
const PROBE_CAP_SUN: u32 = 160u;
const PROBE_CAP_LIGHT: u32 = 64u;
const PROBE_LOOP_BOUND: i32 = 324;        // caps + 4 job-start iterations
const PROBE_MAX_PORTAL_STEPS: u32 = 48u;  // >= reach * sqrt(2)
const PROBE_DIST_UNKNOWN: f32 = -65000.0;
const PROBE_SKY_LEVEL: f32 = 5.0;
const PROBE_JOB_RAY: u32 = 0u;
const PROBE_JOB_SUN: u32 = 1u;
const PROBE_JOB_LIGHT: u32 = 2u;
const PROBE_JOB_DONE: u32 = 3u;
const PROBE_PREV_CELLS_PER_ROW: u32 = 32u;
const PROBE_PREV_ROWS: u32 = 32u;

struct ProbeBatch {
  info: vec4<u32>,               // x = cells in the batch, y = atlas width (texels), z = atlas height (texels), w = 0
  cells: array<vec4<u32>, 256>,  // batch index b -> cell id at cells[b / 4][b % 4]
  blends: array<vec4<f32>, 256>, // batch index b -> temporal blend factor c at blends[b / 4][b % 4]
}

@group(0) @binding(32) var<uniform> probe_batch: ProbeBatch;
@group(0) @binding(33) var t_probe_rays: texture_2d<f32>; // trace pass output, textureLoad only
@group(0) @binding(34) var t_probe_prev: texture_2d<f32>; // snapshot of batched atlas cells before blend

fn probe_batch_cell(b: u32) -> u32 {
  return probe_batch.cells[b >> 2u][b & 3u];
}

fn probe_batch_blend(b: u32) -> f32 {
  return probe_batch.blends[b >> 2u][b & 3u];
}

// Round a finite f32 (clamped to [-F16_SAFE_MAX, F16_SAFE_MAX]) to the nearest IEEE-754
// binary16 value (round-to-nearest-even). Returning an exact binary16 value as f32 makes the
// subsequent Rgba16Float store lossless regardless of hardware f32->f16 rounding mode.
fn round_f16_rne_scalar(x: f32) -> f32 {
  if (abs(x) < (1.0 / 16384.0)) {
    return round(x * 16777216.0) * (1.0 / 16777216.0);
  }
  let b = bitcast<u32>(x);
  let sign = b & 0x80000000u;
  let mag = b & 0x7FFFFFFFu;
  let bias = 0x0FFFu + ((mag >> 13u) & 1u);
  let rmag = (mag + bias) & 0xFFFFE000u;
  return bitcast<f32>(sign | rmag);
}

fn round_f16_rne(v: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    round_f16_rne_scalar(v.x),
    round_f16_rne_scalar(v.y),
    round_f16_rne_scalar(v.z),
    round_f16_rne_scalar(v.w),
  );
}

fn probe_ray_dir(cell: u32, probe: u32, ray: u32, frame: u32) -> vec3<f32> {
  let v = vec3<f32>(
    select(-1.0, 1.0, (ray & 1u) != 0u),
    select(-1.0, 1.0, (ray & 2u) != 0u),
    select(-1.0, 1.0, (ray & 4u) != 0u),
  ) * 0.57735027;
  let s = cell * 16u + probe;
  let base = frame * 3u;
  let u0 = hash_f32(s, base);
  let u1 = hash_f32(s, base + 1u);
  let u2 = hash_f32(s, base + 2u);
  let a = sqrt(max(1.0 - u0, 0.0));
  let b = sqrt(max(u0, 0.0));
  let p1 = TAU * u1;
  let p2 = TAU * u2;
  let q = vec4<f32>(a * sin(p1), a * cos(p1), b * sin(p2), b * cos(p2));
  let t = 2.0 * cross(q.xyz, v);
  let d = v + q.w * t + cross(q.xyz, t);
  return normalize(d);
}

fn probe_job_cap(job: u32) -> u32 {
  switch job {
    case 0u { return PROBE_CAP_RAY; }
    case 1u { return PROBE_CAP_SUN; }
    case 2u { return PROBE_CAP_LIGHT; }
    default { return 0u; }
  }
}

// True when a probe ray hit the back of a closed mesh surface (inside-geometry signal).
// Alpha-cut triangles, two-sided sheets (`TRI_FLAG_DOUBLE_SIDED`, set from the part or its
// material) and double-sided materials are never back faces.
fn probe_mesh_back_face(inst_idx: u32, tri_idx: u32, d: vec3<f32>) -> bool {
  let tri = mesh_tris[tri_idx];
  if (mesh_tri_cutoff(tri) > 0.0) { return false; }
  if ((tri.material & TRI_FLAG_DOUBLE_SIDED) != 0u) { return false; }
  let mid = (tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  // A double-sided or translucent material is a thin sheet too.
  if (mid != 0u && mid < MESH_MATERIAL_COUNT
      && (mesh_materials.m[mid].flags.x & (MESH_MAT_DOUBLE_SIDED | MESH_MAT_TRANSLUCENT_FOLIAGE)) != 0u) { return false; }
  let nf = oct_decode_snorm16(tri.normals.x) + oct_decode_snorm16(tri.normals.y) + oct_decode_snorm16(tri.normals.z);
  if (dot(nf, nf) < 1.0e-12) { return false; }
  return dot(mesh_local_to_cell_n(mesh_insts[inst_idx], nf), d) > 0.0;
}

// exclude_emitters for a probe hit: whether pixels in `probe_cell` sample the hit emitter via
// their own local-light jobs. A lit panel is sampled only where `probe_cell` lists it in
// `light_src`; other sampled emitters always. `shade_secondary` ANDs this with
// `hit_is_sampled_emitter(hit)`, so non-emitters are unaffected.
fn probe_emitter_sampled(probe_cell: u32, hit: PendingHit) -> bool {
  if (hit.surf != SURF_CEIL) { return true; }
  let srcs = cells[probe_cell].light_src;
  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    let raw = srcs[k];
    if (raw != NO_CELL && light_src_cell(raw) == hit.cell) {
      return true;
    }
  }
  return false;
}

struct ProbeVsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_probe_trace(@builtin(vertex_index) vi: u32) -> ProbeVsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: ProbeVsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

@fragment
fn fs_probe_trace(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
  let b = u32(frag.y);
  let x = u32(frag.x);
  let probe = x / PROBE_RAYS;
  let ray = x % PROBE_RAYS;
  if (b >= probe_batch.info.x || probe >= PROBES_PER_CELL) {
    return vec4<f32>(0.0, 0.0, 0.0, PROBE_DIST_UNKNOWN);
  }
  let cell = probe_batch_cell(b);
  let cell_count = u.counts.y;
  if (cell >= cell_count || cell >= probe_capacity()) {
    return vec4<f32>(0.0, 0.0, 0.0, PROBE_DIST_UNKNOWN);
  }

  let c = cells[cell];
  let p0 = probe_pos(c, probe);
  let d0 = probe_ray_dir(cell, probe, ray, u.mode_flags.z);
  let seed = cell * 16u + probe;

  var r_cell = cell;
  var r_o = p0;
  var r_d = d0;
  var r_tmax = PROBE_RAY_REACH;
  var r_t = 0.0;
  var r_mirrored = false;
  var r_crossed = false;
  var r_entry_edge = 0u;
  var r_back_n = vec3<f32>(0.0);
  var r_steps = 0u;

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

  var job = PROBE_JOB_RAY;
  var job_iters = 0u;
  var ray_active = true;
  var unknown = false;
  var escaped = false;
  var back_face = false;
  var t_hit = PROBE_RAY_REACH;
  var hit = empty_pending_hit();
  var sun_vis = -1.0;
  var light_vis = 0.0;
  var shadow_tp = vec3<f32>(1.0);
  var shadow_sigma = vec3<f32>(0.0);
  var shadow_enter_t = 0.0;
  var shadow_inside = false;
  var shadow_crossings = 0u;
  var lsamp = LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false, 0u);
  var r_mx = vec2<f32>(1.0, 0.0);
  var r_my = vec2<f32>(0.0, 1.0);

  for (var loop_i: i32 = 0; loop_i < PROBE_LOOP_BOUND; loop_i = loop_i + 1) {
    if (!ray_active) {
      if (job == PROBE_JOB_DONE) {
        break;
      } else if (job == PROBE_JOB_SUN) {
        let s = sun_root();
        let s_h = vec3<f32>(r_mx * s.x + r_my * s.y, s.z);
        // A hit that faces away from the sun is unlit, unless it is a translucent sheet: its sun
        // ray then starts on the far side (`shade_secondary` adds the light that comes through).
        var sun_side = 1.0;
        if ((env.flags.y & 4u) != 0u && s.z > 0.01 && dot(hit.n, s_h) <= 0.0
            && hit.surf == SURF_MESH && mesh_tri_translucency(hit.extra) > 0.0) {
          sun_side = -1.0;
        }
        if ((env.flags.y & 4u) == 0u || s.z <= 0.01 || dot(hit.n, s_h) * sun_side <= 0.0) {
          sun_vis = 0.0;
          job = PROBE_JOB_LIGHT;
          continue;
        }
        r_cell = hit.cell;
        r_o = wedge_ray_base(hit.cell, hit.surf, hit.pos) + hit.n * (0.005 * sun_side);
        r_d = s_h;
        r_tmax = select(96.0, env.ranges.z, (env.ranges.z > 0.0));
        r_t = 0.0;
        r_mirrored = (hit.mirrored & 1u) != 0u;
        r_crossed = false;
        r_entry_edge = 0u;
        r_back_n = vec3<f32>(0.0);
        r_steps = 0u;
        w_state = WALK_CELL;
        job_iters = 0u;
        shadow_tp = vec3<f32>(1.0);
        shadow_sigma = vec3<f32>(0.0);
        shadow_enter_t = 0.0;
        shadow_inside = false;
        shadow_crossings = 0u;
        ray_active = true;
      } else if (job == PROBE_JOB_LIGHT) {
        let n_f = select(hit.n, -hit.n, dot(hit.n, hit.dir) > 0.0);
        let base_s = u.mode_flags.z * 16u + ray * 2u;
        let xi = vec2<f32>(
          hash_f32(seed, base_s + 0x40000u),
          hash_f32(seed, base_s + 0x40001u),
        );
        let u_sel = hash_f32(seed, base_s + 0x50000u);
        let seed_sel = hash_u32(seed, base_s + 0x60000u);
        lsamp = pick_local_light_ris(hit.cell, hit.pos, n_f, xi, u_sel, seed_sel, false);
        if (!lsamp.valid) {
          light_vis = 0.0;
          job = PROBE_JOB_DONE;
          continue;
        }
        let l_origin = wedge_ray_base(hit.cell, hit.surf, hit.pos) + n_f * 0.004;
        let lv = lsamp.pos - l_origin;
        let ld = length(lv);
        if (ld < 1.0e-3) {
          light_vis = 1.0;
          job = PROBE_JOB_DONE;
          continue;
        }
        r_cell = hit.cell;
        r_o = l_origin;
        r_d = lv / ld;
        let backoff = select(0.005, 0.025, (lsamp.flags & LLS_FLAG_SAMPLED_EMITTER) != 0u);
        r_tmax = max(ld - backoff, 0.002);
        r_t = 0.0;
        r_mirrored = (hit.mirrored & 1u) != 0u;
        r_crossed = false;
        r_entry_edge = 0u;
        r_back_n = vec3<f32>(0.0);
        r_steps = 0u;
        w_state = WALK_CELL;
        job_iters = 0u;
        shadow_tp = vec3<f32>(1.0);
        shadow_sigma = vec3<f32>(0.0);
        shadow_enter_t = 0.0;
        shadow_inside = false;
        shadow_crossings = 0u;
        ray_active = true;
      }
    }

    job_iters = job_iters + 1u;
    if (job_iters > probe_job_cap(job)) {
      if (job == PROBE_JOB_RAY) {
        if (r_cell < cell_count && cell_ceil_mat(cells[r_cell]) == MAT_SKY) {
          escaped = true;
          t_hit = min(r_t, PROBE_RAY_REACH);
          job = PROBE_JOB_DONE;
        } else {
          unknown = true;
          break;
        }
      } else if (job == PROBE_JOB_SUN) {
        if (r_cell < cell_count && sun_runout_lit(r_cell)) {
          if (shadow_inside) {
            shadow_tp = shadow_tp * beer_lambert(shadow_sigma, max(r_t - shadow_enter_t, 0.0));
          }
          sun_vis = clamp(phys_luminance(shadow_tp), 0.0, 1.0);
          job = PROBE_JOB_LIGHT;
        } else {
          unknown = true;
          break;
        }
      } else {
        unknown = true;
        break;
      }
      ray_active = false;
      continue;
    }

    if (r_cell >= cell_count) {
      unknown = true;
      break;
    }

    let is_shadow = job != PROBE_JOB_RAY;
    let job_kind = select(JOB_KIND_SECONDARY, JOB_KIND_SHADOW, is_shadow);

    // walk: copied from fs_light (with cell_inst_run/ray_above_run and blocked term; cut-outs stay at level 0)
    if (w_state == WALK_CELL) {
      cur_step = march_cell_step(
        r_cell, r_o, r_d, r_crossed, r_entry_edge, r_back_n,
        false, 255u, u.counts.z, r_t, r_mirrored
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
        if (inst_passes_filter(inst, job_kind)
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
      let limit_t = min(cur_step.best_t, max(r_tmax - r_t, 0.0));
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
          let th = mesh_leaf_hit(tri, local_o, local_d, min(cur_step.best_t, limit_t), job_kind, 0.0, 0.0);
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
    // walk: end of copy

    // Open world boundary conversion: leaving through an open-boundary edge reaches sky.
    if (!cur_step.hit_inside && edge_open_sky(cells[r_cell], cur_step.exit_edge)) {
      cur_step.hit_inside = true;
      cur_step.surf = SURF_SKY;
      cur_step.best_t = cur_step.t_exit;
      cur_step.index = cur_step.exit_edge;
    }

    let hit_now = cur_step.hit_inside && (r_t + cur_step.best_t) <= r_tmax;
    if (job == PROBE_JOB_RAY) {
      if (hit_now && cur_step.surf == SURF_SKY) {
        escaped = true;
        t_hit = r_t + cur_step.best_t;
        job = PROBE_JOB_DONE;
        ray_active = false;
        continue;
      } else if (hit_now) {
        hit = empty_pending_hit();
        hit.pos = r_o + r_d * cur_step.best_t;
        hit.t = r_t + cur_step.best_t;
        hit.n = cur_step.n;
        hit.cell = r_cell;
        hit.dir = r_d;
        hit.surf = cur_step.surf;
        hit.throughput = vec3<f32>(1.0);
        hit.index = cur_step.index;
        hit.extra = cur_step.extra;
        hit.state = SLOT_HIT;
        hit.mirrored = pack_pending_chart(r_mirrored, chart_code(r_mx, r_mirrored, false));
        hit.sun_vis = -1.0;
        t_hit = hit.t;
        if (cur_step.surf == SURF_MESH && probe_mesh_back_face(cur_step.index, cur_step.extra, r_d)) {
          back_face = true;
          job = PROBE_JOB_DONE;
        } else {
          job = PROBE_JOB_SUN;
        }
        ray_active = false;
        continue;
      } else if ((r_t + cur_step.t_exit) > r_tmax || r_steps >= PROBE_MAX_PORTAL_STEPS) {
        if (cell_ceil_mat(cells[r_cell]) == MAT_SKY) {
          escaped = true;
          t_hit = min(r_t + cur_step.t_exit, PROBE_RAY_REACH);
          job = PROBE_JOB_DONE;
          ray_active = false;
          continue;
        }
        unknown = true;
        break;
      }
    } else if (job == PROBE_JOB_SUN) {
      if (hit_now && cur_step.surf == SURF_MESH && (mesh_tris[cur_step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u) {
        let sec_t = r_t + cur_step.best_t;
        let hit_pos = r_o + r_d * cur_step.best_t;
        if (shadow_crossings < 8u) {
          let gstep = glass_shadow_step(
            cur_step.index,
            cur_step.extra,
            hit_pos,
            r_d,
            sec_t,
            shadow_tp,
            shadow_inside,
            shadow_sigma,
            shadow_enter_t,
          );
          if (gstep.transmitted && max(gstep.tp.r, max(gstep.tp.g, gstep.tp.b)) >= 0.01) {
            shadow_crossings = shadow_crossings + 1u;
            shadow_tp = gstep.tp;
            shadow_inside = gstep.inside;
            shadow_sigma = gstep.sigma;
            shadow_enter_t = gstep.enter_t;
            r_o = hit_pos + r_d * 0.002;
            r_t = sec_t + 0.002;
            r_crossed = false;
            w_state = WALK_CELL;
            continue;
          }
        }
        sun_vis = 0.0;
        job = PROBE_JOB_LIGHT;
        ray_active = false;
        continue;
      } else if (hit_now && cur_step.surf == SURF_SKY) {
        if (shadow_inside) {
          shadow_tp = shadow_tp * beer_lambert(shadow_sigma, max((r_t + cur_step.best_t) - shadow_enter_t, 0.0));
        }
        sun_vis = clamp(phys_luminance(shadow_tp), 0.0, 1.0);
        job = PROBE_JOB_LIGHT;
        ray_active = false;
        continue;
      } else if (hit_now) {
        sun_vis = 0.0;
        job = PROBE_JOB_LIGHT;
        ray_active = false;
        continue;
      } else if ((r_t + cur_step.t_exit) >= r_tmax || r_steps >= PROBE_MAX_PORTAL_STEPS) {
        if (shadow_inside) {
          shadow_tp = shadow_tp * beer_lambert(shadow_sigma, max(r_tmax - shadow_enter_t, 0.0));
        }
        sun_vis = select(0.0, clamp(phys_luminance(shadow_tp), 0.0, 1.0), sun_runout_lit(r_cell));
        job = PROBE_JOB_LIGHT;
        ray_active = false;
        continue;
      }
    } else {
      if (hit_now && cur_step.surf == SURF_MESH && (mesh_tris[cur_step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u) {
        let sec_t = r_t + cur_step.best_t;
        let hit_pos = r_o + r_d * cur_step.best_t;
        if (shadow_crossings < 8u) {
          let gstep = glass_shadow_step(
            cur_step.index,
            cur_step.extra,
            hit_pos,
            r_d,
            sec_t,
            shadow_tp,
            shadow_inside,
            shadow_sigma,
            shadow_enter_t,
          );
          if (gstep.transmitted && max(gstep.tp.r, max(gstep.tp.g, gstep.tp.b)) >= 0.01) {
            shadow_crossings = shadow_crossings + 1u;
            shadow_tp = gstep.tp;
            shadow_inside = gstep.inside;
            shadow_sigma = gstep.sigma;
            shadow_enter_t = gstep.enter_t;
            r_o = hit_pos + r_d * 0.002;
            r_t = sec_t + 0.002;
            r_crossed = false;
            w_state = WALK_CELL;
            continue;
          }
        }
        light_vis = 0.0;
        job = PROBE_JOB_DONE;
        ray_active = false;
        continue;
      } else if (hit_now) {
        light_vis = 0.0;
        job = PROBE_JOB_DONE;
        ray_active = false;
        continue;
      } else if ((r_t + cur_step.t_exit) >= r_tmax) {
        if (shadow_inside) {
          shadow_tp = shadow_tp * beer_lambert(shadow_sigma, max(r_tmax - shadow_enter_t, 0.0));
        }
        light_vis = clamp(phys_luminance(shadow_tp), 0.0, 1.0);
        job = PROBE_JOB_DONE;
        ray_active = false;
        continue;
      } else if (r_steps >= PROBE_MAX_PORTAL_STEPS) {
        unknown = true;
        break;
      }
    }

    // Advance ray across portal edge.
    r_t = r_t + cur_step.t_exit;
    r_o = r_o + r_d * cur_step.t_exit;
    let pe = cur_step.exit_edge;
    let pc = cells[r_cell];
    let p_to = pc.e_to[pe];
    if (p_to == NO_CELL) {
      if (job == PROBE_JOB_RAY) {
        if (cell_ceil_mat(pc) == MAT_SKY) {
          escaped = true;
          t_hit = min(r_t, PROBE_RAY_REACH);
          job = PROBE_JOB_DONE;
          ray_active = false;
          continue;
        }
        unknown = true;
        break;
      } else if (job == PROBE_JOB_SUN) {
        sun_vis = 0.0;
        job = PROBE_JOB_LIGHT;
        ray_active = false;
        continue;
      } else {
        light_vis = 0.0;
        job = PROBE_JOB_DONE;
        ray_active = false;
        continue;
      }
    }
    let pinfo = pc.e_info[pe];
    let pe2 = edge_to_edge(pinfo);
    let pflip = edge_flip(pinfo);
    let nxy = snap_to_edge(cross_point(pe, pe2, pflip, r_o.xy), pe2);
    let ndxy = cross_dir(pe, pe2, pflip, r_d.xy);
    r_o = vec3<f32>(nxy.x, nxy.y, r_o.z + pc.e_dz[pe]);
    r_d = vec3<f32>(ndxy.x, ndxy.y, r_d.z);
    if (job == PROBE_JOB_RAY) {
      r_mx = cross_dir(pe, pe2, pflip, r_mx);
      r_my = cross_dir(pe, pe2, pflip, r_my);
    }
    r_mirrored = r_mirrored != pflip;
    r_cell = p_to;
    r_steps = r_steps + 1u;
    r_crossed = true;
    r_entry_edge = pe2;
    let pbn = edge_n(pe2);
    r_back_n = vec3<f32>(pbn.x, pbn.y, 0.0);
    w_state = WALK_CELL;
  }

  if (unknown || job != PROBE_JOB_DONE) {
    return vec4<f32>(0.0, 0.0, 0.0, PROBE_DIST_UNKNOWN);
  }
  if (back_face) {
    return vec4<f32>(0.0, 0.0, 0.0, -max(t_hit, 1.0e-3));
  }

  var rad: vec3<f32>;
  var out_d: f32;
  if (escaped) {
    rad = fog_apply(sky_radiance(d0, PROBE_SKY_LEVEL), d0, t_hit, p0.z, 1.0);
    out_d = PROBE_RAY_REACH;
  } else {
    hit.sun_vis = sun_vis;
    rad = shade_secondary(hit, lsamp, light_vis, probe_emitter_sampled(cell, hit));
    out_d = min(t_hit, PROBE_RAY_REACH);
  }
  let finite_rad = select(
    vec3<f32>(0.0),
    rad,
    ((rad == rad) & (abs(rad) < vec3<f32>(3.0e38))),
  );
  return round_f16_rne(vec4<f32>(f16_safe(finite_rad * PROBE_SCALE), out_d));
}

struct ProbeBlendVs {
  @builtin(position) pos: vec4<f32>,
  @location(0) @interpolate(flat) batch: u32,
}

// Gather each batched cell's previous 16 x 5 atlas block into the 32 x 32 slot scratch texture
// so fs_probe_blend can accumulate in f32 without fixed-function Rgba16Float ROP blending.
@vertex
fn vs_probe_snapshot(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ProbeBlendVs {
  let corner = vec2<f32>(f32((0x1Au >> vi) & 1u), f32((0x34u >> vi) & 1u));
  let px = vec2<f32>(
    f32((ii & (PROBE_PREV_CELLS_PER_ROW - 1u)) * PROBE_BLOCK_W),
    f32((ii / PROBE_PREV_CELLS_PER_ROW) * PROBE_BLOCK_H),
  ) + corner * vec2<f32>(f32(PROBE_BLOCK_W), f32(PROBE_BLOCK_H));
  let size = vec2<f32>(
    f32(PROBE_PREV_CELLS_PER_ROW * PROBE_BLOCK_W),
    f32(PROBE_PREV_ROWS * PROBE_BLOCK_H),
  );
  var o: ProbeBlendVs;
  o.pos = vec4<f32>(px.x / size.x * 2.0 - 1.0, 1.0 - px.y / size.y * 2.0, 0.0, 1.0);
  o.batch = ii;
  return o;
}

@fragment
fn fs_probe_snapshot(v: ProbeBlendVs) -> @location(0) vec4<f32> {
  let probe = u32(v.pos.x) - (v.batch & (PROBE_PREV_CELLS_PER_ROW - 1u)) * PROBE_BLOCK_W;
  let kind = u32(v.pos.y) - (v.batch / PROBE_PREV_CELLS_PER_ROW) * PROBE_BLOCK_H;
  if (probe >= PROBES_PER_CELL || kind >= 5u) {
    discard;
  }
  let cell = probe_batch_cell(v.batch);
  let wc = max(probe_batch.info.y / PROBE_BLOCK_W, 1u);
  let src_xy = vec2<i32>(
    i32((cell % wc) * PROBE_BLOCK_W + probe),
    i32((cell / wc) * PROBE_BLOCK_H + kind),
  );
  return textureLoad(t_probe_atlas, src_xy, 0);
}

// One 16 x 5 quad per instance (= batch index) over that cell's block of the atlas.
@vertex
fn vs_probe_blend(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ProbeBlendVs {
  let cell = probe_batch_cell(ii);
  let wc = max(probe_batch.info.y / PROBE_BLOCK_W, 1u);
  // Corners of two triangles: (0,0) (1,0) (0,1) (1,0) (1,1) (0,1) as bit tables.
  let corner = vec2<f32>(f32((0x1Au >> vi) & 1u), f32((0x34u >> vi) & 1u));
  let px = vec2<f32>(f32((cell % wc) * PROBE_BLOCK_W), f32((cell / wc) * PROBE_BLOCK_H))
         + corner * vec2<f32>(f32(PROBE_BLOCK_W), f32(PROBE_BLOCK_H));
  let size = vec2<f32>(f32(probe_batch.info.y), f32(probe_batch.info.z));
  var o: ProbeBlendVs;
  o.pos = vec4<f32>(px.x / size.x * 2.0 - 1.0, 1.0 - px.y / size.y * 2.0, 0.0, 1.0);
  o.batch = ii;
  return o;
}

@fragment
fn fs_probe_blend(v: ProbeBlendVs) -> @location(0) vec4<f32> {
  let cell = probe_batch_cell(v.batch);
  let wc = max(probe_batch.info.y / PROBE_BLOCK_W, 1u);
  let probe = u32(v.pos.x) - (cell % wc) * PROBE_BLOCK_W;
  let kind = u32(v.pos.y) - (cell / wc) * PROBE_BLOCK_H;
  if (probe >= PROBES_PER_CELL || kind >= 5u) {
    discard;
  }

  var n: u32 = 0u;
  var nb: u32 = 0u;
  var acc = vec4<f32>(0.0);
  var dp = vec3<f32>(0.0);
  var dn = vec3<f32>(0.0);
  var swp = vec3<f32>(0.0);
  var swn = vec3<f32>(0.0);
  var dsum = 0.0;

  for (var r: u32 = 0u; r < PROBE_RAYS; r = r + 1u) {
    let t = textureLoad(t_probe_rays, vec2<i32>(i32(probe * PROBE_RAYS + r), i32(v.batch)), 0);
    if (!(t.a > -60000.0)) { continue; }
    let d = probe_ray_dir(cell, probe, r, u.mode_flags.z);
    n = n + 1u;
    let dist = abs(t.a);
    if (t.a < 0.0) { nb = nb + 1u; }
    if (kind < 3u) {
      let ch = select(select(t.r, t.g, kind == 1u), t.b, kind == 2u);
      let y = vec4<f32>(PROBE_SH_Y0, PROBE_SH_Y1 * d.x, PROBE_SH_Y1 * d.y, PROBE_SH_Y1 * d.z);
      acc = acc + y * ch;
    } else {
      let wp = max(d, vec3<f32>(0.0));
      let wn = max(-d, vec3<f32>(0.0));
      let wp2 = wp * wp;
      let wn2 = wn * wn;
      let wp4 = wp2 * wp2;
      let wn4 = wn2 * wn2;
      dp = dp + wp4 * dist;
      dn = dn + wn4 * dist;
      swp = swp + wp4;
      swn = swn + wn4;
      dsum = dsum + dist;
    }
  }

  if (n == 0u) {
    discard;
  }

  var res: vec4<f32>;
  if (kind < 3u) {
    res = acc * (4.0 * PI / f32(n));
  } else {
    let dmean = dsum / f32(n);
    let mp = select(vec3<f32>(dmean), dp / max(swp, vec3<f32>(1.0e-4)), (swp > vec3<f32>(1.0e-4)));
    let mn = select(vec3<f32>(dmean), dn / max(swn, vec3<f32>(1.0e-4)), (swn > vec3<f32>(1.0e-4)));
    if (kind == 3u) {
      res = vec4<f32>(mp.x, mn.x, mp.y, mn.y);
    } else {
      res = vec4<f32>(mp.z, mn.z, f32(nb) / f32(n), 1.0);
    }
  }

  let finite_res = select(
    vec4<f32>(0.0),
    res,
    ((res == res) & (abs(res) < vec4<f32>(3.0e38))),
  );
  let clamped_res = clamp(finite_res, vec4<f32>(-F16_SAFE_MAX), vec4<f32>(F16_SAFE_MAX));
  let c = probe_batch_blend(v.batch);
  var blended: vec4<f32>;
  if (c <= 0.0) {
    blended = clamped_res;
  } else {
    let prev_xy = vec2<i32>(
      i32((v.batch & (PROBE_PREV_CELLS_PER_ROW - 1u)) * PROBE_BLOCK_W + probe),
      i32((v.batch / PROBE_PREV_CELLS_PER_ROW) * PROBE_BLOCK_H + kind),
    );
    let prev_raw = textureLoad(t_probe_prev, prev_xy, 0);
    let prev = select(
      vec4<f32>(0.0),
      prev_raw,
      ((prev_raw == prev_raw) & (abs(prev_raw) < vec4<f32>(3.0e38))),
    );
    blended = clamped_res * (1.0 - c) + prev * c;
  }
  let finite_out = select(
    vec4<f32>(0.0),
    blended,
    ((blended == blended) & (abs(blended) < vec4<f32>(3.0e38))),
  );
  return round_f16_rne(clamp(finite_out, vec4<f32>(-F16_SAFE_MAX), vec4<f32>(F16_SAFE_MAX)));
}
