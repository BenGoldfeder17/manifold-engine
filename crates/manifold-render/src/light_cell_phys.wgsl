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
