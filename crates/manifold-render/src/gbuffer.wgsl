// Pass 1: Primary Ray Tracer & G-Buffer Generator (`32 bytes/sample` MRT).
// Precede with `manifold_core::wgsl::prelude()` and `march.wgsl`.

struct RenderUniforms {
  // xyz = camera eye in start cell, w = tan(fov_y * 0.5)
  cam_pos_tan: vec4<f32>,
  // xyz = camera forward, w = aspect
  cam_fwd_aspect: vec4<f32>,
  // xyz = camera right (mirror-adjusted), w = jitter_x (render px)
  cam_right_jx: vec4<f32>,
  // xyz = camera up, w = jitter_y (render px)
  cam_up_jy: vec4<f32>,
  // xyz = prev camera eye in current start cell chart, w = prev tan(fov_y * 0.5)
  prev_pos_tan: vec4<f32>,
  prev_fwd_aspect: vec4<f32>,
  prev_right: vec4<f32>,
  prev_up_valid: vec4<f32>,
  // xy = render_w, render_h; zw = output_w, output_h
  res_info: vec4<f32>,
  // x = start_cell, y = cell_count, z = sprite_count, w = mesh_inst_count
  counts: vec4<u32>,
  // x = quality (0..3), y = debug_view (0..10, 0 = lit), z = frame_index,
  // w = view_flags (bit0 = mirror, bit1 = sky_enabled, bit2 = flashlight_on, bits 8..23 = dynamic light count)
  mode_flags: vec4<u32>,
  // rgb = fog_color, w = fog_density
  fog_info: vec4<f32>,
  // rgb = area_light_color, w = time_secs
  light_time: vec4<f32>,
  // rgb = sky_zenith, w = sun_intensity
  sky_zenith: vec4<f32>,
  // rgb = sky_horizon, w = flashlight_range
  sky_horizon: vec4<f32>,
  // xyz = sun_dir (unit), w = flashlight_spot_cos
  sun_dir: vec4<f32>,
  // rgb = sun_color, w = flashlight_intensity
  sun_color: vec4<f32>,
  // x = decal kinds in the decal buffer (with NONE), y = placed decals after them, zw unused
  vfx_counts: vec4<u32>,
  // x = local player whose view this is (sprites it owns are skipped near the camera)
  view_player: vec4<u32>,
  // rgb = flashlight colour (linear), w = flashlight candela (physical shading)
  flash_color_cd: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> sprites: array<Sprite>;
@group(0) @binding(3) var t_sprite_atlas: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> mesh_nodes: array<GpuBvhNode>;
@group(0) @binding(5) var<storage, read> mesh_tris: array<GpuMeshTri>;
@group(0) @binding(6) var<storage, read> mesh_insts: array<GpuMeshInst>;
@group(0) @binding(7) var t_mesh_tex: texture_2d_array<f32>;
@group(0) @binding(8) var t_mesh_tex_large: texture_2d_array<f32>;
// Previous-frame mesh motion history (R39a).
@group(0) @binding(9) var<storage, read> mesh_prev: array<vec4<f32>>;
// Per-cell mesh instance run table (R40).
@group(0) @binding(10) var t_cell_runs: texture_2d<u32>;
// Physical environment uniforms (R4).
@group(0) @binding(11) var<uniform> env: EnvUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_gbuffer(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

struct GbufferOut {
  @location(0) pos_t: vec4<f32>,      // Rgba32Float (16B): hit pos in hit cell's chart + unfolded ray t
  // Rg32Uint (8B):
  //   x = cell id (bits 0..15) | portal steps (16..21) | D4 frame rotation (22..23) | part (24..31)
  //   y = surface (0..3) | index (4..11) | mirrored (12) | extra (13..31)
  //   For SURF_MESH: instance (16 bits) = index | (extra & 0xFF) << 8, triangle relative to the
  //   instance's first triangle (`inst_info.w`, 19 bits) = part | ((extra >> 8) & 0x7FF) << 8.
  //   Limits: 65,536 instances per frame, 524,288 triangles per posed mesh
  //   (`manifold_assets::{MAX_FRAME_INSTANCES, MAX_MESH_TRIS}`).
  //   For SURF_SPRITE: sprite (16 bits) = index | ((extra >> 10) & 0xFF) << 8 (an index into the
  //   cell-sorted sprite buffer), part = u * 255, extra bits 0..7 = v * 255, bits 8..9 = facing.
  @location(1) ids: vec2<u32>,
  // Rgba16Float (8B): xy = octahedral normal (full sphere, no extra sign bit),
  //   zw = jitter-free motion vector (prev_uv - cur_uv of the sampled point; 0 without history, 16 when behind the previous camera,
  //   VIEW_MODEL_MOTION on a view model).
  @location(2) norm_mot: vec4<f32>,
}

// Motion written for view-model pixels (outside the valid -2..2 range; same value in resolve.wgsl).
const VIEW_MODEL_MOTION: f32 = -16.0;

fn encode_oct_normal(n: vec3<f32>) -> vec2<f32> {
  let inv = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-6);
  var p = n.xy * inv;
  if (n.z < 0.0) {
    p = (1.0 - abs(p.yx)) * vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
  }
  return p;
}

// A primary hit as the G-buffer stores it, for `hit_motion`.
struct MotionHit {
  surf: u32,        // SURF_* (SURF_MISS when nothing was hit within range)
  view_model: bool, // a view-model hit: it moves with the camera
  t: f32,           // distance along the portal-unfolded primary ray
  cell: u32,        // hit cell
  pos: vec3<f32>,   // hit position in the hit cell's chart
  inst: u32,        // SURF_MESH: index into mesh_insts; otherwise 0
  tri: u32,         // SURF_MESH: triangle counted from the instance's first; otherwise 0
  chart_e1: vec2<f32>, // the camera chart's x axis in the hit cell's chart (`basis_e1`)
  chart_flip: bool,    // the hit chart is mirrored relative to the camera's (`mirrored != start_mirrored`)
}

// Motion vector `prev_uv - cur_uv` (UV units) of a primary hit, measured from the jittered sample
// `sample_px` of a `rw` x `rh` target: VIEW_MODEL_MOTION on a view model, 16 when the point was
// behind the previous camera, 0 without a previous camera. Every other surface (cell surfaces,
// meshes, sky, misses) is reprojected as a static point of the camera's unfolded chart.
// `chart_e1` and `chart_flip` let a dynamic-mesh branch turn a displacement from the hit cell's
// chart into the camera chart without changing the call site.
fn hit_motion(h: MotionHit, primary_dir: vec3<f32>, sample_px: vec2<f32>, rw: f32, rh: f32) -> vec2<f32> {
  // Portal-unfolded reprojection motion vector (`prev_uv - cur_uv` in UV [0..1] units):
  // In unfolded start-cell Euclidean chart, the hit lies directly at `cam_pos + primary_dir * h.t`!
  // A view model moves with the camera: it has no motion. It is written as VIEW_MODEL_MOTION,
  // which the resolve pass recognises and hands to the upscaler as zero motion at depth 0.
  var mv = select(vec2<f32>(0.0, 0.0), vec2<f32>(VIEW_MODEL_MOTION), h.view_model);
  if (u.prev_up_valid.w > 0.5 && !h.view_model) {
    var unfolded_hit = u.cam_pos_tan.xyz + primary_dir * h.t;
    if (h.surf == SURF_MESH) {
      let base = h.inst * 4u;
      if (base + 3u < arrayLength(&mesh_prev)) {
        let prev_info = mesh_prev[base + 3u];
        if (prev_info.x > 0.5) {
          let inst = mesh_insts[h.inst];
          var p_prev_local = vec3<f32>(
            dot(inst.c2l_row0.xyz, h.pos) + inst.c2l_row0.w,
            dot(inst.c2l_row1.xyz, h.pos) + inst.c2l_row1.w,
            dot(inst.c2l_row2.xyz, h.pos) + inst.c2l_row2.w,
          );
          let raw = bitcast<u32>(prev_info.y);
          if (raw != 0u && raw != 0xFFFFFFFFu && (raw & 0x7F800000u) != 0x7F800000u && (raw & 0x00800000u) != 0u) {
            let p = (raw & 0x007FFFFFu) | (((raw >> 24u) & 0x1Fu) << 23u);
            if (p > 0u) {
              let tri_base = p - 1u;
              let prev_off = tri_base + h.tri * 3u;
              let cur_tri_idx = inst.inst_info.w + h.tri;
              if (prev_off + 2u < arrayLength(&mesh_prev) && cur_tri_idx < arrayLength(&mesh_tris)) {
                let tri = mesh_tris[cur_tri_idx];
                let bary = mesh_tri_bary(tri, p_prev_local);
                let pv0 = mesh_prev[prev_off].xyz;
                let pe1 = mesh_prev[prev_off + 1u].xyz;
                let pe2 = mesh_prev[prev_off + 2u].xyz;
                p_prev_local = pv0 + pe1 * bary.x + pe2 * bary.y;
              }
            }
          }
          let r0 = mesh_prev[base + 0u];
          let r1 = mesh_prev[base + 1u];
          let r2 = mesh_prev[base + 2u];
          let prev_cell_pos = vec3<f32>(
            dot(r0.xyz, p_prev_local) + r0.w,
            dot(r1.xyz, p_prev_local) + r1.w,
            dot(r2.xyz, p_prev_local) + r2.w,
          );
          let delta_cell = prev_cell_pos - h.pos;
          let e1 = h.chart_e1;
          let e2 = select(vec2<f32>(-e1.y, e1.x), vec2<f32>(e1.y, -e1.x), h.chart_flip);
          let delta_cam = vec3<f32>(dot(delta_cell.xy, e1), dot(delta_cell.xy, e2), delta_cell.z);
          unfolded_hit = unfolded_hit + delta_cam;
        }
      }
    }
    var rel = unfolded_hit - u.prev_pos_tan.xyz;
    // Physical sky and far-field misses lie at infinity: reproject by direction only so pure
    // camera translation produces zero motion while rotation produces exact rotational motion.
    if (PHYSICAL && (h.surf == SURF_SKY || h.surf == SURF_MISS)) {
      rel = primary_dir;
    }
    let pz = dot(rel, u.prev_fwd_aspect.xyz);
    if (pz > 1.0e-3) {
      let ptan = max(u.prev_pos_tan.w, 1.0e-4);
      let pasp = max(u.prev_fwd_aspect.w, 1.0e-4);
      let p_ndc_x = dot(rel, u.prev_right.xyz) / (pz * ptan * pasp);
      let p_ndc_y = dot(rel, u.prev_up_valid.xyz) / (pz * ptan);
      let prev_uv = vec2<f32>(0.5 * (p_ndc_x + 1.0), 0.5 * (1.0 - p_ndc_y));
      // Measure from the jittered sample position so the vector carries no jitter
      // (a static camera gives exactly zero motion).
      let cur_uv = sample_px / vec2<f32>(rw, rh);
      mv = prev_uv - cur_uv;
    } else {
      mv = vec2<f32>(16.0, 16.0);
    }
  }
  return mv;
}

@fragment
fn fs_gbuffer(@builtin(position) frag: vec4<f32>) -> GbufferOut {
  let rw = max(u.res_info.x, 1.0);
  let rh = max(u.res_info.y, 1.0);
  let jx = u.cam_right_jx.w;
  let jy = u.cam_up_jy.w;

  let sample_px = frag.xy + vec2<f32>(jx, jy);
  let ndc_x = (sample_px.x / rw) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sample_px.y / rh) * 2.0;

  let tan_half = u.cam_pos_tan.w;
  let aspect = u.cam_fwd_aspect.w;
  // Lines (`TRI_FLAG_LINE`) are drawn at least one traced pixel wide: one pixel's width per unit
  // of distance.
  let line_px = 2.0 * tan_half / rh;
  let primary_dir = normalize(
    u.cam_fwd_aspect.xyz
    + (u.cam_right_jx.xyz * (ndc_x * aspect) + u.cam_up_jy.xyz * ndc_y) * tan_half
  );

  var cell = u.counts.x;
  var o = u.cam_pos_tan.xyz;
  var d = primary_dir;
  var t_total = 0.0;
  let start_mirrored = (u.mode_flags.w & 1u) != 0u;
  var mirrored = start_mirrored;
  var basis_e1 = vec2<f32>(1.0, 0.0);
  var just_crossed = false;
  var entry_edge = 0u;
  var back_n = vec3<f32>(0.0);
  var portal_steps = 0u;

  let inst_count = u.counts.w;
  let cell_count = u.counts.y;
  // `RenderConfig::view_range` through `env.ranges.x` (60 cells stylised, 160 physical by default).
  let t_max = select(select(60.0, 160.0, PHYSICAL), env.ranges.x, env.ranges.x > 0.0);
  let max_steps = select(u32(MAX_RAY_STEPS), GBUFFER_PHYS_MAX_RAY_STEPS, PHYSICAL);

  var hit_surf = SURF_MISS;
  var hit_cell = cell;
  var hit_pos = o;
  var hit_n = vec3<f32>(0.0, 0.0, 1.0);
  var hit_index = 255u;
  var hit_part = 0u;
  var hit_extra = 0u;
  var hit_t = t_max;

  // Single state-machine loop driving BOTH portal cell marching and stackless 3D mesh BVH traversal!
  var state = WALK_CELL;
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

  // View models first: the camera cell's INST_FLAG_VIEWMODEL instances (the head of its run)
  // are scanned out to VIEW_MODEL_REACH ignoring the world, by the same cell, scan and BVH
  // states. A hit there is final (drawn over walls); otherwise the camera cell is walked again
  // as usual, and every later scan skips view models.
  var vm_phase = (u.mode_flags.w & VIEW_FLAG_VIEWMODEL) != 0u && inst_count > 0u;
  var hit_vm = false;

  // Stochastic cut-out threshold for instances with opacity below 1 (`inst_passes_filter`):
  // interleaved gradient noise in 0..1, shifted every frame so the upscaler averages it.
  let opacity_px = floor(frag.xy) + 5.588238 * f32(u.mode_flags.z & 63u);
  walk_opacity_threshold = fract(52.9829189 * fract(dot(opacity_px, vec2<f32>(0.06711056, 0.00583715))));

  var walk_cost_iters = 0u;
  var walk_cost_mesh = 0u;
  for (var iter: i32 = 0; iter < select(384, GBUFFER_PHYS_LOOP_BOUND, PHYSICAL); iter = iter + 1) {
    if (cell >= cell_count) {
      break;
    }
    if (WALK_COST) {
      walk_cost_iters = walk_cost_iters + 1u;
      if (state != WALK_CELL) {
        walk_cost_mesh = walk_cost_mesh + 1u;
      }
    }

    if (state == WALK_CELL) {
      cur_step = march_cell_step(
        cell, o, d, just_crossed, entry_edge, back_n,
        true, u.view_player.x, u.counts.z, t_total, mirrored
      );
      if (vm_phase) {
        // Nothing in the world can hide a view model within its reach.
        cur_step.hit_entry = false;
        cur_step.hit_inside = false;
        cur_step.best_t = VIEW_MODEL_REACH;
      }
      if (cur_step.hit_entry) {
        hit_surf = cur_step.surf;
        hit_cell = cell;
        hit_pos = o;
        hit_n = cur_step.n;
        hit_index = cur_step.index;
        hit_part = cur_step.part;
        hit_extra = select(portal_steps & 0xFFu, min(portal_steps, 0x7FFFFu), PHYSICAL);
        hit_t = t_total;
        break;
      }
      if (inst_count > 0u) {
        let run = cell_inst_run(cell);
        if (vm_phase || (run.y > 0u && !ray_above_run(o, d, cur_step.best_t, run.z))) {
          inst_cursor = run.x;
          scan_end = run.x + run.y;
          tlas_next = 0u;
          if (!vm_phase && run.w != 0u) {
            // The run has an instance BVH: its leaves hand out the ranges to scan.
            scan_end = inst_cursor;
            tlas_next = run.w;
          }
          state = WALK_SCAN_INST;
          continue;
        }
      }
    } else if (state == WALK_SCAN_INST) {
      // Test this cell's contiguous run of instances (or, with an instance BVH, the leaves the
      // ray reaches), at most 16 instances and BVH nodes per outer iteration.
      var found_inst = false;
      var scan_done = false;
      for (var scan: u32 = 0u; scan < 16u; scan = scan + 1u) {
        if (inst_cursor >= scan_end) {
          if (tlas_next == 0u) { scan_done = true; break; }
          let ts = cell_tlas_step(tlas_next, o, d, cur_step.best_t);
          inst_cursor = ts.cursor;
          scan_end = ts.end;
          tlas_next = ts.next;
          continue;
        }
        if (inst_cursor >= inst_count) { scan_done = true; break; }
        let idx = inst_cursor;
        let inst = mesh_insts[idx];
        let is_vm = (inst.inst_info.z & INST_FLAG_VIEWMODEL) != 0u;
        if (inst.cell != cell || (vm_phase && !is_vm)) { scan_done = true; break; }
        inst_cursor = inst_cursor + 1u;
        if (is_vm == vm_phase && inst_passes_filter(inst, JOB_KIND_PRIMARY) && ray_aabb_overlap(o, d, inst.cell_aabb_min, inst.cell_aabb_max, cur_step.best_t)) {
          active_inst = idx;
          local_o = vec3<f32>(
            dot(inst.c2l_row0.xyz, o) + inst.c2l_row0.w,
            dot(inst.c2l_row1.xyz, o) + inst.c2l_row1.w,
            dot(inst.c2l_row2.xyz, o) + inst.c2l_row2.w,
          );
          local_d = vec3<f32>(
            dot(inst.c2l_row0.xyz, d),
            dot(inst.c2l_row1.xyz, d),
            dot(inst.c2l_row2.xyz, d),
          );
          bvh_node = mesh_bvh_entry(inst, local_d);
          state = WALK_MESH_BVH;
          found_inst = true;
          break;
        }
      }
      if (found_inst || !scan_done) {
        continue;
      }
      if (vm_phase) {
        vm_phase = false;
        if (!cur_step.hit_inside) {
          state = WALK_CELL;
          continue;
        }
        hit_vm = true; // committed below like any interior hit
      }
      // Finished testing all 3D mesh instances in `cell`: resolve cell hit or cross portal!
    } else {
      // WALK_MESH_BVH: traverse up to 8 BVH nodes per outer iteration
      let inst = mesh_insts[active_inst];
      walk_cutout_level = inst_cutout_level(inst);
      for (var bi: u32 = 0u; bi < 8u; bi = bi + 1u) {
        if (bvh_node == BVH_SENTINEL) {
          state = WALK_SCAN_INST;
          break;
        }
        let node = mesh_nodes[bvh_node];
        if (!ray_aabb_overlap(local_o, local_d, node.aabb_min, node.aabb_max, cur_step.best_t)) {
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
          let th = mesh_leaf_hit(tri, local_o, local_d, cur_step.best_t, JOB_KIND_PRIMARY, line_px, t_total);
          if (th.x > 0.0) {
            cur_step.best_t = th.x;
            cur_step.hit_inside = true;
            cur_step.surf = SURF_MESH;
            // Mesh hit payload (see GbufferOut): 16-bit instance, 19-bit triangle index relative
            // to the instance's first triangle. Barycentrics are recomputed in the light pass.
            let rel_tri = tri_idx - inst.inst_info.w;
            cur_step.index = active_inst & 0xFFu;
            cur_step.part = rel_tri & 0xFFu;
            cur_step.extra = ((active_inst >> 8u) & 0xFFu) | (((rel_tri >> 8u) & 0x7FFu) << 8u);
            cur_step.n = mesh_hit_normal(inst, tri, th, local_o, local_d, d);
          }
        }
        bvh_node = node.miss_skip;
      }
      continue;
    }

    // Commit interior hit or step across the portal boundary
    if (cur_step.hit_inside) {
      if (t_total + cur_step.best_t <= t_max) {
        hit_surf = cur_step.surf;
        hit_cell = cell;
        hit_pos = o + d * cur_step.best_t;
        hit_n = cur_step.n;
        hit_index = cur_step.index;
        hit_part = cur_step.part;
        hit_extra = cur_step.extra;
        hit_t = t_total + cur_step.best_t;
      }
      break;
    }

    if (cur_step.t_exit >= BIG_T * 0.5 || t_total + cur_step.t_exit > t_max || portal_steps >= max_steps) {
      break;
    }

    t_total = t_total + cur_step.t_exit;
    o = o + d * cur_step.t_exit;
    let e = cur_step.exit_edge;
    let c = cells[cell];
    let to_cell = c.e_to[e];
    if (to_cell == NO_CELL) {
      // The world's edge: sky on an open world boundary, the void otherwise.
      hit_surf = select(SURF_VOID, SURF_SKY, edge_open_sky(c, e));
      hit_cell = cell;
      hit_pos = o;
      let en = edge_n(e);
      hit_n = vec3<f32>(-en.x, -en.y, 0.0);
      hit_index = e;
      hit_t = t_total;
      break;
    }
    let einfo = c.e_info[e];
    let e2 = edge_to_edge(einfo);
    let flip = edge_flip(einfo);
    let new_xy = snap_to_edge(cross_point(e, e2, flip, o.xy), e2);
    let new_dxy = cross_dir(e, e2, flip, d.xy);
    basis_e1 = cross_dir(e, e2, flip, basis_e1);
    o = vec3<f32>(new_xy.x, new_xy.y, o.z + c.e_dz[e]);
    d = vec3<f32>(new_dxy.x, new_dxy.y, d.z);
    mirrored = mirrored != flip;
    cell = to_cell;
    portal_steps = portal_steps + 1u;
    just_crossed = true;
    entry_edge = e2;
    let bn = edge_n(e2);
    back_n = vec3<f32>(bn.x, bn.y, 0.0);
    state = WALK_CELL;
  }

  // Run-out rule (R50a; stylised too since #93): a level or rising ray (d.z >= 0) that runs out of
  // range or steps
  // inside an open-sky cell becomes SURF_SKY at the current cell and distance. Every other run-out
  // is a miss: in physical shading the far field at the current cell and t_max, in stylised
  // shading as initialised above (painted in the fog colour).
  if (hit_surf == SURF_MISS && cell < cell_count) {
    let c_end = cells[cell];
    let open_sky_cell = cell_ceil_mat(c_end) == MAT_SKY || (cell_flags(c_end) & FLAG_OPEN_BOUNDARY) != 0u;
    if (d.z >= 0.0 && open_sky_cell) {
      hit_surf = SURF_SKY;
      hit_cell = cell;
      hit_pos = o;
      hit_n = vec3<f32>(0.0, 0.0, -1.0);
      hit_t = t_total;
    } else if (PHYSICAL) {
      hit_cell = cell;
      hit_pos = o;
      hit_t = t_max;
    }
  }

  // Motion of the hit (see hit_motion).
  let mesh_hit = hit_surf == SURF_MESH;
  let mv = hit_motion(
    MotionHit(
      hit_surf, hit_vm, hit_t, hit_cell, hit_pos,
      select(0u, hit_index | ((hit_extra & 0xFFu) << 8u), mesh_hit),
      select(0u, hit_part | (((hit_extra >> 8u) & 0x7FFu) << 8u), mesh_hit),
      basis_e1, mirrored != start_mirrored,
    ),
    primary_dir, sample_px, rw, rh,
  );

  let rot_vec = select(basis_e1, -basis_e1, mirrored != start_mirrored);
  var rot_code: u32 = 0u;
  if (rot_vec.y > 0.5) { rot_code = 1u; }
  else if (rot_vec.x < -0.5) { rot_code = 2u; }
  else if (rot_vec.y < -0.5) { rot_code = 3u; }

  let packed_steps = select(portal_steps & 0x3Fu, min(portal_steps, 0x3Fu), PHYSICAL);
  let packed_x = (hit_cell & 0xFFFFu)
    | (packed_steps << 16u)
    | ((rot_code & 3u) << 22u)
    | ((hit_part & 0xFFu) << 24u);

  let packed_y = (hit_surf & 0xFu)
    | ((hit_index & 0xFFu) << 4u)
    | (select(0u, 1u, mirrored) << 12u)
    | ((hit_extra & 0x7FFFFu) << 13u);

  let oct_n = encode_oct_normal(hit_n);

  var out: GbufferOut;
  out.pos_t = vec4<f32>(hit_pos, hit_t);
  out.ids = vec2<u32>(packed_x, packed_y);
  out.norm_mot = vec4<f32>(oct_n.x, oct_n.y, mv.x, mv.y);
  if (WALK_COST) {
    out.norm_mot = vec4<f32>(out.norm_mot.xy, f32(min(walk_cost_iters, 2047u)), f32(min(walk_cost_mesh, 2047u)));
  }
  return out;
}
