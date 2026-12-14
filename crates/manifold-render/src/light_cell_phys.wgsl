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
  if (surf == SURF_FLOOR) {
    du = vec3<f32>(1.0, 0.0, c.floor.y);
    dv = vec3<f32>(0.0, 1.0, c.floor.z);
  } else if (surf == SURF_CEIL) {
    du = vec3<f32>(1.0, 0.0, c.ceil.y);
    dv = vec3<f32>(0.0, 1.0, c.ceil.z);
  } else if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    let te = edge_t(e);
    du = vec3<f32>(te.x, te.y, c.floor.y * te.x + c.floor.z * te.y);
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
