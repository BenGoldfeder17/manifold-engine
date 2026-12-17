// Fog light shafts (physical): how much of the fog along each primary ray the sun reaches.
//
// One quarter-resolution fragment pass after the G-buffer. For one pixel of each 4 x 4 block it
// walks the primary ray again from the camera (cells and portals only: every sample lies in front
// of the G-buffer hit) and, at a few distances drawn from the fog's own transmittance, turns the
// same walker into a sun shadow ray (cells, portals, meshes with cut-outs). The result, the
// transmittance-weighted fraction of the ray's fog that is in sunlight, multiplies the sun glow
// of the fog in the resolve pass (`fog_apply_vis`). The sun rays are most of the cost, so ray
// quality `High` (`u.mode_flags.x` = 2) casts `SHAFT_SAMPLES_HIGH` of them and `Ultra` (3)
// `SHAFT_SAMPLES_ULTRA`; the estimate is then blended with the previous frame's, reprojected
// with the G-buffer motion (`shaft_blend`), so the few rays settle into a smooth value.
//
// Pixels the light pass fogs itself are traced too, over the distance it fogs them: far misses
// out to the view range (`fog_far_miss_t`) and sky below the horizon past an open world's edge
// (`fog_low_sky_t`, where the fog beyond the edge is all in sun). Other sky and void pixels
// store a distance of -1, so the resolve pass leaves them out of its upsampling.
//
// Built like the probe module: the shared walk and physical modules, then this file. One
// state-machine loop serves both legs.

const SHAFT_SAMPLES_HIGH: u32 = 2u;
const SHAFT_SAMPLES_ULTRA: u32 = 4u;
const SHAFT_BLOCK: i32 = 4;
// Cell steps of the primary leg: enough for a ray across the whole physical view range
// (160 cells cross at most 227 cells). Fog past the cap counts as lit.
const SHAFT_CAP_PRIMARY: u32 = 256u;
const SHAFT_MAX_PORTAL_STEPS: u32 = 96u;
const SHAFT_GLASS_CROSSINGS: u32 = 8u;
// Primary cap + per sample of `SHAFT_SAMPLES_ULTRA` (sun cap + job start), see the caps above and
// `CAP_SUN`.
const SHAFT_LOOP_BOUND: i32 = 1320;
const SHAFT_MODE_PRIMARY: u32 = 0u;
const SHAFT_MODE_SUN: u32 = 1u;
// Weight of this frame's estimate against the reprojected history.
const SHAFT_HISTORY_BLEND: f32 = 0.2;

// The previous frame's target (`.r` lit fraction, `.g` hit distance), or the 1 x 1 white texel
// when there is no history.
@group(0) @binding(32) var t_shaft_hist: texture_2d<f32>;

struct ShaftVsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_fog_shafts(@builtin(vertex_index) vi: u32) -> ShaftVsOut {
  var out: ShaftVsOut;
  let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
  out.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
  return out;
}

fn shaft_noise(ip: vec2<i32>, frame: u32, dim: u32) -> vec2<f32> {
  let k = frame * 7u + dim;
  let off = vec2<u32>((k * 3242174889u) >> 25u, (k * 2447445413u) >> 25u);
  let p = (vec2<u32>(ip) + off) & vec2<u32>(127u);
  let t = textureLoad(t_blue_noise, vec2<i32>(p), 0).rg;
  return (round(t * 255.0) + 0.5) / 256.0;
}

// Fog density (per cell of path) at root height `z`, as `fog_optical_depth` integrates it.
fn shaft_density(z: f32) -> f32 {
  let density = max(env.fog.w, 0.0);
  let falloff = max(env.fog_height.x, 0.0);
  if (falloff <= 0.0) {
    return density;
  }
  return density * exp(clamp(-falloff * (z - env.fog_height.y), -80.0, 40.0));
}

// Weight of a sample `t` cells along a ray from height `cam_z` with direction height `dz`, drawn
// as if the fog were uniform at `sigma_eff`: the fog's density there over the density it was
// drawn from.
fn shaft_sample_weight(cam_z: f32, dz: f32, t: f32, sigma_eff: f32) -> f32 {
  let tau_t = fog_optical_depth(cam_z, dz, t);
  let ratio = shaft_density(cam_z + dz * t) / max(sigma_eff, 1.0e-9);
  return clamp(ratio * exp(clamp(sigma_eff * t - tau_t, -20.0, 20.0)), 0.0, 16.0);
}

// This frame's lit fraction `v` of pixel `ip` (jittered sample `sample_px`, hit at `hit_t` along
// `dir`), blended with the previous frame's value at the same point when the history holds it:
// a target of this frame's size (not the white texel), a valid motion vector, and a stored
// distance within 10 % of the point's distance from the previous camera (no depth edge).
fn shaft_blend(ip: vec2<i32>, sample_px: vec2<f32>, dir: vec3<f32>, hit_t: f32, v: f32) -> vec4<f32> {
  let fresh = vec4<f32>(v, hit_t, 0.0, 1.0);
  let full = vec2<i32>(textureDimensions(t_g_pos_t));
  let hist_dim = vec2<i32>(textureDimensions(t_shaft_hist));
  if (any(hist_dim != (full + vec2<i32>(SHAFT_BLOCK - 1)) / SHAFT_BLOCK)) {
    return fresh;
  }
  // `prev_uv - cur_uv`; 16 when the point was not in front of the previous camera, -16 on view
  // models.
  let mv = textureLoad(t_g_norm_mot, ip, 0).zw;
  if (!(abs(mv.x) < 2.0 && abs(mv.y) < 2.0)) {
    return fresh;
  }
  let prev_uv = sample_px / vec2<f32>(full) + mv;
  if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0))) {
    return fresh;
  }
  let h = textureLoad(t_shaft_hist, vec2<i32>(prev_uv * vec2<f32>(hist_dim)), 0);
  let prev_t = length(u.cam_pos_tan.xyz + dir * hit_t - u.prev_pos_tan.xyz);
  if (!(abs(h.g - prev_t) <= 0.1 * prev_t + 0.05)) {
    return fresh;
  }
  return vec4<f32>(mix(clamp(h.r, 0.0, 1.0), v, SHAFT_HISTORY_BLEND), hit_t, 0.0, 1.0);
}

@fragment
fn fs_fog_shafts(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
  let dim = vec2<i32>(textureDimensions(t_g_pos_t));
  let qp = vec2<i32>(frag.xy);
  let frame = u.mode_flags.z;
  // The pixel of this block that is traced changes every frame.
  let pick = shaft_noise(qp, frame, 0u);
  let ip = clamp(
    qp * SHAFT_BLOCK + vec2<i32>(pick * f32(SHAFT_BLOCK)),
    vec2<i32>(0),
    dim - vec2<i32>(1),
  );
  let pos_t = textureLoad(t_g_pos_t, ip, 0);
  let ids = textureLoad(t_g_ids, ip, 0).xy;
  let surf = ids.y & 0xFu;
  let hit_t = pos_t.w;
  let unused = vec4<f32>(1.0, -1.0, 0.0, 1.0);
  if (surf == SURF_VOID || !(hit_t > 0.05)) {
    return unused;
  }

  // The primary ray of pixel `ip`, exactly as the G-buffer pass builds it.
  let rw = max(u.res_info.x, 1.0);
  let rh = max(u.res_info.y, 1.0);
  let sample_px = vec2<f32>(ip) + vec2<f32>(0.5) + vec2<f32>(u.cam_right_jx.w, u.cam_up_jy.w);
  let ndc_x = (sample_px.x / rw) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sample_px.y / rh) * 2.0;
  let primary_dir = normalize(
    u.cam_fwd_aspect.xyz
    + (u.cam_right_jx.xyz * (ndc_x * u.cam_fwd_aspect.w) + u.cam_up_jy.xyz * ndc_y) * u.cam_pos_tan.w
  );
  let start_mirrored = (u.mode_flags.w & 1u) != 0u;
  let cam_z = u.cam_pos_tan.z;

  // How far the fog reaches along the ray (`fog_t`), and how far of that lies inside the world
  // (`world_t`; past it nothing shades the fog). Surfaces: both are the hit. Far misses and sky
  // below the horizon: what the light pass fogs (`phys_miss_pixel`, `phys_sky_pixel`).
  var fog_t = hit_t;
  var world_t = hit_t;
  if (surf == SURF_MISS) {
    fog_t = fog_far_miss_t(u.counts.x, ids.x & 0xFFFFu, hit_t);
    world_t = fog_t;
  } else if (surf == SURF_SKY) {
    let dir_root = select(primary_dir, vec3<f32>(-primary_dir.x, primary_dir.yz), start_mirrored);
    fog_t = fog_low_sky_t(dir_root);
  }
  if (!(fog_t > 0.05)) {
    return unused;
  }
  let lit = vec4<f32>(1.0, hit_t, 0.0, 1.0);
  if (!sun_enabled() || !(env.fog.w > 0.0) || env.fog_height.z == 0.0) {
    return lit;
  }
  let s_root = sun_root();
  if (s_root.z <= 0.01) {
    return lit;
  }

  // Sample distances follow the fog's transmittance along the ray (exact for uniform fog; the
  // weight of each sample corrects for a height profile).
  let tau = fog_optical_depth(cam_z, primary_dir.z, fog_t);
  if (!(tau > 1.0e-5)) {
    return lit;
  }
  let sigma_eff = tau / fog_t;
  let absorbed = 1.0 - exp(-min(tau, 80.0));
  let strat = shaft_noise(qp, frame, 1u).x;
  let n_samples = select(SHAFT_SAMPLES_HIGH, SHAFT_SAMPLES_ULTRA, u.mode_flags.x >= 3u);

  let cell_count = u.counts.y;
  let inst_count = u.counts.w;

  // Primary leg.
  var p_cell = u.counts.x;
  var p_o = u.cam_pos_tan.xyz;
  var p_d = primary_dir;
  var p_t = 0.0;
  var p_mirrored = start_mirrored;
  var p_basis = vec2<f32>(1.0, 0.0);
  var p_crossed = false;
  var p_entry_edge = 0u;
  var p_back_n = vec3<f32>(0.0);
  var p_steps = 0u;
  var p_iters = 0u;
  var p_have = false;
  // The walk ran out of steps: later samples count as lit.
  var p_lost = false;
  var p_step: CellStepOut;

  // Sun leg (one shadow ray at a time).
  var r_cell = p_cell;
  var r_o = p_o;
  var r_d = s_root;
  var r_tmax = 96.0;
  var r_t = 0.0;
  var r_mirrored = false;
  var r_crossed = false;
  var r_entry_edge = 0u;
  var r_back_n = vec3<f32>(0.0);
  var r_steps = 0u;
  var r_cap = 0u;
  var r_crossings = 0u;
  var job_iters = 0u;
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

  var mode = SHAFT_MODE_PRIMARY;
  var k = 0u;
  var k_weight = 0.0;
  var vis_sum = 0.0;
  var w_sum = 0.0;

  for (var loop_i: i32 = 0; loop_i < SHAFT_LOOP_BOUND; loop_i = loop_i + 1) {
    if (mode == SHAFT_MODE_PRIMARY) {
      if (k >= n_samples) {
        break;
      }
      // Distance of sample `k` along the primary ray.
      let xi = (f32(k) + strat) / f32(n_samples);
      let t_k = clamp(-log(max(1.0 - xi * absorbed, 1.0e-6)) / sigma_eff, 0.0, max(fog_t - 0.02, 0.0));
      if (t_k >= world_t || p_lost) {
        // Past an open world's edge (or past the walk's reach) nothing is found to shade it.
        let w = shaft_sample_weight(cam_z, primary_dir.z, t_k, sigma_eff);
        vis_sum = vis_sum + w;
        w_sum = w_sum + w;
        k = k + 1u;
        continue;
      }
      if (p_cell >= cell_count) {
        break;
      }
      if (!p_have) {
        p_iters = p_iters + 1u;
        if (p_iters > SHAFT_CAP_PRIMARY) {
          p_lost = true;
          continue;
        }
        p_step = march_cell_step(
          p_cell, p_o, p_d, p_crossed, p_entry_edge, p_back_n,
          false, 255u, u.counts.z, p_t, p_mirrored
        );
        p_have = true;
      }
      // How far the primary ray gets inside this cell.
      let stopped = p_step.hit_entry || (p_step.hit_inside && p_step.best_t < p_step.t_exit);
      let seg = select(p_step.t_exit, select(max(p_step.best_t, 0.0), 0.0, p_step.hit_entry), stopped);
      let pc = cells[p_cell];
      let last_cell = stopped || pc.e_to[p_step.exit_edge] == NO_CELL;
      if (t_k <= p_t + seg || last_cell) {
        let local = clamp(t_k - p_t, 0.0, max(seg - 0.01, 0.0));
        k_weight = shaft_sample_weight(cam_z, primary_dir.z, p_t + local, sigma_eff);
        let code = chart_code(p_basis, p_mirrored, start_mirrored);
        r_cell = p_cell;
        r_o = p_o + p_d * local;
        r_d = dir_root_to_chart(s_root, code, p_mirrored);
        r_tmax = select(96.0, env.ranges.z, (env.ranges.z > 0.0));
        r_t = 0.0;
        r_mirrored = p_mirrored;
        r_crossed = false;
        r_entry_edge = 0u;
        r_back_n = vec3<f32>(0.0);
        r_steps = 0u;
        r_cap = sun_cap(r_cell, r_o, r_d);
        r_crossings = 0u;
        job_iters = 0u;
        w_state = WALK_CELL;
        mode = SHAFT_MODE_SUN;
        continue;
      }
      // Cross the portal to the next cell of the primary ray.
      if (p_steps >= SHAFT_CAP_PRIMARY) {
        p_lost = true;
        continue;
      }
      p_t = p_t + p_step.t_exit;
      p_o = p_o + p_d * p_step.t_exit;
      let pe = p_step.exit_edge;
      let pinfo = pc.e_info[pe];
      let pe2 = edge_to_edge(pinfo);
      let pflip = edge_flip(pinfo);
      let nxy = snap_to_edge(cross_point(pe, pe2, pflip, p_o.xy), pe2);
      let ndxy = cross_dir(pe, pe2, pflip, p_d.xy);
      p_basis = cross_dir(pe, pe2, pflip, p_basis);
      p_o = vec3<f32>(nxy.x, nxy.y, p_o.z + pc.e_dz[pe]);
      p_d = vec3<f32>(ndxy.x, ndxy.y, p_d.z);
      p_mirrored = p_mirrored != pflip;
      p_cell = pc.e_to[pe];
      p_steps = p_steps + 1u;
      p_crossed = true;
      p_entry_edge = pe2;
      let pbn = edge_n(pe2);
      p_back_n = vec3<f32>(pbn.x, pbn.y, 0.0);
      p_have = false;
      continue;
    }

    // Sun leg. `sun_vis` >= 0 ends the ray.
    var sun_vis = -1.0;
    job_iters = job_iters + 1u;
    if (job_iters > r_cap || r_cell >= cell_count) {
      sun_vis = select(0.0, 1.0, sun_runout_lit(r_cell));
    } else {
      // walk: copied from fs_probe_trace (shadow rays only)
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
          let blocked = cur_step.hit_inside && cur_step.surf != SURF_SKY && (r_t + cur_step.best_t) < r_tmax;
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
          if (inst_passes_filter(inst, JOB_KIND_SHADOW)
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
            // A line triangle is tested as its true capsule, not its proxy prism (`mesh_leaf_hit`).
            let th = mesh_leaf_hit(tri, local_o, local_d, min(cur_step.best_t, limit_t), JOB_KIND_SHADOW, 0.0, 0.0);
            if (th.x > 0.0) {
              cur_step.best_t = th.x;
              cur_step.hit_inside = true;
              cur_step.surf = SURF_MESH;
              cur_step.index = active_inst;
              cur_step.extra = tri_idx;
            }
          }
          bvh_node = node.miss_skip;
        }
        continue;
      }
      // walk: end of copy

      // Open world boundary: leaving through an open-boundary edge reaches the sky.
      if (!cur_step.hit_inside && edge_open_sky(cells[r_cell], cur_step.exit_edge)) {
        cur_step.hit_inside = true;
        cur_step.surf = SURF_SKY;
        cur_step.best_t = cur_step.t_exit;
      }

      let hit_now = cur_step.hit_inside && (r_t + cur_step.best_t) <= r_tmax;
      if (hit_now && cur_step.surf == SURF_SKY) {
        sun_vis = 1.0;
      } else if (hit_now && cur_step.surf == SURF_MESH
          && (mesh_tris[cur_step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u
          && r_crossings < SHAFT_GLASS_CROSSINGS) {
        // Glass does not shade the fog: carry on behind it.
        r_crossings = r_crossings + 1u;
        r_o = r_o + r_d * (cur_step.best_t + 0.002);
        r_t = r_t + cur_step.best_t + 0.002;
        r_crossed = false;
        w_state = WALK_CELL;
        continue;
      } else if (hit_now) {
        sun_vis = 0.0;
      } else if ((r_t + cur_step.t_exit) >= r_tmax || r_steps >= SHAFT_MAX_PORTAL_STEPS) {
        sun_vis = select(0.0, 1.0, sun_runout_lit(r_cell));
      } else {
        // Advance the sun ray across the portal edge.
        r_t = r_t + cur_step.t_exit;
        r_o = r_o + r_d * cur_step.t_exit;
        let se = cur_step.exit_edge;
        let sc = cells[r_cell];
        let s_to = sc.e_to[se];
        if (s_to == NO_CELL) {
          sun_vis = 0.0;
        } else {
          let sinfo = sc.e_info[se];
          let se2 = edge_to_edge(sinfo);
          let sflip = edge_flip(sinfo);
          let sxy = snap_to_edge(cross_point(se, se2, sflip, r_o.xy), se2);
          let sdxy = cross_dir(se, se2, sflip, r_d.xy);
          r_o = vec3<f32>(sxy.x, sxy.y, r_o.z + sc.e_dz[se]);
          r_d = vec3<f32>(sdxy.x, sdxy.y, r_d.z);
          r_mirrored = r_mirrored != sflip;
          r_cell = s_to;
          r_steps = r_steps + 1u;
          r_crossed = true;
          r_entry_edge = se2;
          let sbn = edge_n(se2);
          r_back_n = vec3<f32>(sbn.x, sbn.y, 0.0);
          w_state = WALK_CELL;
        }
      }
    }

    if (sun_vis >= 0.0) {
      vis_sum = vis_sum + k_weight * sun_vis;
      w_sum = w_sum + k_weight;
      k = k + 1u;
      mode = SHAFT_MODE_PRIMARY;
    }
  }

  let v = select(1.0, clamp(vis_sum / max(w_sum, 1.0e-6), 0.0, 1.0), w_sum > 0.0);
  return shaft_blend(ip, sample_px, primary_dir, hit_t, v);
}
