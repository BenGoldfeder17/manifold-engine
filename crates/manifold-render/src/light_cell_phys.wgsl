// Physical-only cell surface primary shading helpers.

// Unit tangent t = dP/du and bitangent b = dP/dv of slot_uv's coordinates on a cell surface, in the
// hit chart, made orthogonal to n (the shading base normal). ok = false where the image does not
// vary along the surface (jambs, sill tops, prop tops): callers fall back to the legacy frame.
struct SlotFrame {
  t: vec3<f32>,
  b: vec3<f32>,
  ok: bool,
}

fn slot_frame(c: Cell, surf: u32, pos: vec3<f32>, n: vec3<f32>, hit_index: u32, m: u32) -> SlotFrame {
  var du: vec3<f32>;
  var dv: vec3<f32>;
  let world_uv = custom_pbr_slots.params2[m].x > 0.0;
  if (surf == SURF_FLOOR || surf == SURF_CEIL) {
    let g = select(c.ceil.yz, c.floor.yz, surf == SURF_FLOOR);
    var du_xy = vec2<f32>(1.0, 0.0);
    var dv_xy = vec2<f32>(0.0, 1.0);
    if (world_uv) {
      let code = cell_uv_code(c);
      du_xy = uv_d4_inv(code, du_xy);
      dv_xy = uv_d4_inv(code, dv_xy);
    }
    du = vec3<f32>(du_xy.x, du_xy.y, g.x * du_xy.x + g.y * du_xy.y);
    dv = vec3<f32>(dv_xy.x, dv_xy.y, g.x * dv_xy.x + g.y * dv_xy.y);
  } else if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    let te = edge_t(e);
    let dz = select(c.floor.y * te.x + c.floor.z * te.y, 0.0, world_uv);
    du = vec3<f32>(te.x, te.y, dz);
    dv = vec3<f32>(0.0, 0.0, 1.0);
  } else {
    du = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.5);
    dv = vec3<f32>(0.0, 0.0, 1.0);
  }
  let sg = slot_upright_signs(surf, n, m);
  du = du * sg.x;
  dv = dv * sg.y;
  let t = du - n * dot(n, du);
  let b = dv - n * dot(n, dv);
  let t2 = dot(t, t);
  let b2 = dot(b, b);
  let ok = t2 > 1.0e-4 && b2 > 1.0e-4;
  if (!ok) {
    return SlotFrame(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), false);
  }
  return SlotFrame(t * inverseSqrt(t2), b * inverseSqrt(b2), true);
}

// The override's normal texel (rgb in 0..1, as sampled) decoded into a hit-chart normal at full
// strength and expressed in the legacy frame (lt, lb, n) that shade_cell_primary applies after the
// blend loop, so procedural and override normals can be mixed there.
// params[m].y > 0.5 selects OpenGL (+Y green, flipped since texture v grows down).
fn phys_override_bump(
  raw: vec3<f32>,
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  hit_index: u32,
  m: u32,
) -> vec3<f32> {
  var tn = raw * 2.0 - vec3<f32>(1.0);
  if (custom_pbr_slots.params[m].y > 0.5) {
    tn.y = -tn.y;
  }
  let f = slot_frame(c, surf, pos, n, hit_index, m);
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.9);
  let lt = normalize(cross(up, n));
  let lb = cross(n, lt);
  let ft = select(lt, f.t, f.ok);
  let fb = select(lb, f.b, f.ok);
  let ns = normalize(ft * tn.x + fb * tn.y + n * max(tn.z, 0.05));
  return vec3<f32>(dot(ns, lt), dot(ns, lb), dot(ns, n));
}

// Derivative of `slot_uv` along a hit-chart surface displacement `dv` (pre-scaled by ANISO_LOD_BIAS_SCALE).
fn cell_slot_uv_grad_one(
  c: Cell,
  surf: u32,
  n: vec3<f32>,
  hit_index: u32,
  m: u32,
  dv: vec3<f32>,
) -> vec2<f32> {
  let world_uv = custom_pbr_slots.params2[m].x > 0.0;
  var dbase: vec2<f32>;
  if (surf == SURF_FLOOR || surf == SURF_CEIL) {
    dbase = select(dv.xy, uv_d4(cell_uv_code(c), dv.xy), world_uv);
  } else if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    // uv_d4 is orthogonal, so dot(uv_d4(code, dv.xy), uv_d4(code, edge_t(e))) == dot(dv.xy, edge_t(e)).
    let du_w = dot(dv.xy, edge_t(e));
    let dv_w = select(dv.z - dot(c.floor.yz, dv.xy), dv.z, world_uv);
    dbase = vec2<f32>(du_w, dv_w);
  } else {
    let du_b = select(dv.x + dv.y, dv.y, abs(n.x) > 0.5);
    dbase = vec2<f32>(du_b, dv.z);
  }
  let scale = max(custom_pbr_slots.params[m].x, 1.0e-3);
  return (dbase * slot_upright_signs(surf, n, m)) * (ANISO_LOD_BIAS_SCALE / scale);
}

// Analytic UV gradients of override slot `m` from hit-chart surface differentials `(dp.dx, dp.dy)`.
fn cell_slot_uv_grads(
  c: Cell,
  surf: u32,
  n: vec3<f32>,
  hit_index: u32,
  m: u32,
  dp: PrimaryDiffs,
) -> UvGrads {
  return UvGrads(
    cell_slot_uv_grad_one(c, surf, n, hit_index, m, dp.dx),
    cell_slot_uv_grad_one(c, surf, n, hit_index, m, dp.dy),
  );
}

// phys_override_bump for side projection proj (1 or 2) of a triplanar slot (slot_tri_uv): u runs
// along the in-plane axis of the projection and v up, both made orthogonal to n.
fn phys_tri_bump(raw: vec3<f32>, c: Cell, n: vec3<f32>, n_tex: vec3<f32>, proj: u32, m: u32) -> vec3<f32> {
  var tn = raw * 2.0 - vec3<f32>(1.0);
  if (custom_pbr_slots.params[m].y > 0.5) {
    tn.y = -tn.y;
  }
  let sg = slot_tri_sign(m);
  let du = vec3<f32>(uv_d4_inv(cell_uv_code(c), slot_tri_u_tex(c, n_tex, proj)), 0.0) * sg;
  let dv = vec3<f32>(0.0, 0.0, sg);
  let t = du - n * dot(n, du);
  let b = dv - n * dot(n, dv);
  let t2 = dot(t, t);
  let b2 = dot(b, b);
  let ok = t2 > 1.0e-4 && b2 > 1.0e-4;
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.9);
  let lt = normalize(cross(up, n));
  let lb = cross(n, lt);
  let ft = select(lt, t * inverseSqrt(max(t2, 1.0e-8)), ok);
  let fb = select(lb, b * inverseSqrt(max(b2, 1.0e-8)), ok);
  let ns = normalize(ft * tn.x + fb * tn.y + n * max(tn.z, 0.05));
  return vec3<f32>(dot(ns, lt), dot(ns, lb), dot(ns, n));
}

// cell_slot_uv_grads for side projection proj (1 or 2) of a triplanar slot (slot_tri_uv).
fn cell_slot_tri_uv_grads(c: Cell, n_tex: vec3<f32>, proj: u32, m: u32, dp: PrimaryDiffs) -> UvGrads {
  let code = cell_uv_code(c);
  let axis = slot_tri_u_tex(c, n_tex, proj);
  let k = slot_tri_sign(m) * ANISO_LOD_BIAS_SCALE / max(custom_pbr_slots.params[m].x, 1.0e-3);
  return UvGrads(
    vec2<f32>(dot(uv_d4(code, dp.dx.xy), axis), dp.dx.z) * k,
    vec2<f32>(dot(uv_d4(code, dp.dy.xy), axis), dp.dy.z) * k,
  );
}

// Largest floor-height mismatch at a shared edge's midpoint (cells) that still counts as one
// continuous floor; a step (riser) above it is never smoothed across.
const SMOOTH_FLOOR_MAX_STEP: f32 = 0.02;

// The cell across edge e of cell a (index a_id) when the floor continues there: open edge kind,
// linked back to a through the same edge pair, same height at the shared edge's midpoint.
struct FloorLink {
  to: u32,
  e2: u32,
  flip: bool,
  ok: bool,
}

fn floor_link(a_id: u32, a: Cell, e: u32) -> FloorLink {
  let to = a.e_to[e];
  if (to == NO_CELL || to >= u.counts.y) {
    return FloorLink(NO_CELL, 0u, false, false);
  }
  let info = a.e_info[e];
  if (edge_kind(info) != KIND_OPEN) {
    return FloorLink(NO_CELL, 0u, false, false);
  }
  let e2 = edge_to_edge(info);
  let flip = edge_flip(info);
  let b = cells[to];
  let b_info = b.e_info[e2];
  if (b.e_to[e2] != a_id || edge_kind(b_info) != KIND_OPEN || edge_to_edge(b_info) != e || edge_flip(b_info) != flip) {
    return FloorLink(NO_CELL, 0u, false, false);
  }
  if (abs(edge_floor_z(a, e) + a.e_dz[e] - edge_floor_z(b, e2)) > SMOOTH_FLOOR_MAX_STEP) {
    return FloorLink(NO_CELL, 0u, false, false);
  }
  return FloorLink(to, e2, flip, true);
}

// Edge of a cell whose outward normal is closest to direction v (axis-aligned after a link).
fn dir_edge(v: vec2<f32>) -> u32 {
  return select(
    select(3u, 1u, (v.y > 0.0)),
    select(2u, 0u, (v.x > 0.0)),
    (abs(v.x) > abs(v.y)),
  );
}

// Smoothed floor normal at cell-local p of cell c (index cell): xyz in c's chart, w = 1 when at
// least one neighbour contributed with a non-zero weight, else w = 0 (callers keep geom_n).
fn smooth_floor_normal(cell: u32, c: Cell, p: vec2<f32>) -> vec4<f32> {
  let na = plane_normal_wgsl(c.floor.y, c.floor.z, 1.0);
  let ex = select(2u, 0u, p.x >= 0.5);
  let ey = select(3u, 1u, p.y >= 0.5);
  let fx = clamp(abs(p.x - 0.5), 0.0, 0.5);
  let fy = clamp(abs(p.y - 0.5), 0.0, 0.5);
  let wa = (1.0 - fx) * (1.0 - fy);
  let wx = fx * (1.0 - fy);
  let wy = (1.0 - fx) * fy;
  let wd = fx * fy;

  let lx = floor_link(cell, c, ex);
  var bx = c;
  var nx = na;
  if (lx.ok) {
    bx = cells[lx.to];
    let nx3 = plane_normal_wgsl(bx.floor.y, bx.floor.z, 1.0);
    nx = vec3<f32>(cross_dir(lx.e2, ex, lx.flip, nx3.xy), nx3.z);
  }

  let ly = floor_link(cell, c, ey);
  var by = c;
  var ny = na;
  if (ly.ok) {
    by = cells[ly.to];
    let ny3 = plane_normal_wgsl(by.floor.y, by.floor.z, 1.0);
    ny = vec3<f32>(cross_dir(ly.e2, ey, ly.flip, ny3.xy), ny3.z);
  }

  var nd = na;
  if (lx.ok && ly.ok) {
    let eyb = dir_edge(cross_dir(ex, lx.e2, lx.flip, edge_n(ey)));
    let ld1 = floor_link(lx.to, bx, eyb);
    if (ld1.ok) {
      let exb = dir_edge(cross_dir(ey, ly.e2, ly.flip, edge_n(ex)));
      let info2 = by.e_info[exb];
      if (by.e_to[exb] == ld1.to && edge_kind(info2) == KIND_OPEN) {
        let e2d = edge_to_edge(info2);
        let f2d = edge_flip(info2);
        let bd = cells[ld1.to];
        let d_info = bd.e_info[e2d];
        let back_ok = bd.e_to[e2d] == ly.to
          && edge_kind(d_info) == KIND_OPEN
          && edge_to_edge(d_info) == exb
          && edge_flip(d_info) == f2d;
        let z_ok = abs(edge_floor_z(by, exb) + by.e_dz[exb] - edge_floor_z(bd, e2d)) <= SMOOTH_FLOOR_MAX_STEP;
        if (back_ok && z_ok) {
          let nd3 = plane_normal_wgsl(bd.floor.y, bd.floor.z, 1.0);
          let nd_in_bx = cross_dir(ld1.e2, eyb, ld1.flip, nd3.xy);
          nd = vec3<f32>(cross_dir(lx.e2, ex, lx.flip, nd_in_bx), nd3.z);
        }
      }
    }
  }

  let n = normalize(wa * na + wx * nx + wy * ny + wd * nd);
  let w = select(0.0, 1.0, (lx.ok && wx > 0.0) || (ly.ok && wy > 0.0));
  return vec4<f32>(n, w);
}

// BEGIN generated: cell_proc_metallic
fn cell_proc_metallic(m: u32, m_surf: u32) -> f32 {
  if (m_surf == 5u || m_surf == 6u) { return 0.0; }
  if (m >= 128u) { return 0.0; }
  switch m {
    case 38u, 41u, 45u, 75u, 81u, 97u { return 0.02; }
    case 18u, 32u, 39u, 65u, 74u, 82u, 122u { return 0.04; }
    case 4u, 16u, 21u, 84u, 96u { return 0.05; }
    case 34u { return 0.06; }
    case 59u, 69u, 72u, 73u, 76u, 88u { return 0.08; }
    case 12u, 56u, 77u, 80u, 121u { return 0.1; }
    case 17u, 62u { return 0.12; }
    case 92u, 120u { return 0.14; }
    case 15u, 79u, 115u { return 0.15; }
    case 104u { return 0.16; }
    case 78u { return 0.18; }
    case 54u, 117u, 119u { return 0.2; }
    case 35u, 63u, 116u { return 0.25; }
    case 57u, 85u { return 0.28; }
    case 102u { return 0.3; }
    case 27u, 55u, 110u, 111u, 112u { return 0.35; }
    case 14u { return 0.4; }
    case 114u { return 0.42; }
    case 52u, 105u { return 0.45; }
    case 11u, 113u { return 0.55; }
    case 28u, 53u { return 0.65; }
    case 118u { return 0.7; }
    case 107u { return 0.72; }
    case 25u, 106u { return 0.78; }
    case 50u { return 0.82; }
    case 51u { return 0.85; }
    case 46u, 100u, 103u { return 0.86; }
    case 49u, 98u { return 0.88; }
    case 24u, 101u { return 0.9; }
    case 5u, 47u { return 0.92; }
    case 99u { return 0.95; }
    case 26u, 108u { return 0.96; }
    case 48u { return 0.98; }
    case 109u { return 0.99; }
    case 13u { return 1.0; }
    default { return 0.0; }
  }
}
// END generated: cell_proc_metallic
