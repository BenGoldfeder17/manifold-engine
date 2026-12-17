// Shared ray-intersection primitives for Manifold Engine (`manifold-render`).
// Contains NO unbounded or multi-site cell-walking loops: each pass drives a single state-machine loop
// so HLSL (DXC/FXC), Vulkan SPIR-V, and Apple Metal MSL compile in milliseconds.

const SURF_MISS: u32 = 0u;
const SURF_VOID: u32 = 1u;
const SURF_FLOOR: u32 = 2u;
const SURF_CEIL: u32 = 3u;
const SURF_WALL: u32 = 4u;
const SURF_PILLAR: u32 = 5u;
const SURF_RISER: u32 = 6u;
const SURF_SOFFIT: u32 = 7u;
const SURF_EXIT_PANEL: u32 = 8u;
const SURF_PROP: u32 = 9u;
const SURF_SPRITE: u32 = 10u;
const SURF_MESH: u32 = 11u;
const SURF_SKY: u32 = 12u;

const BVH_SENTINEL: u32 = 0xFFFFFFFFu;
const NO_MESH_TEX: u32 = 0xFFFFFFFFu;

const WALK_CELL: u32 = 0u;
const WALK_SCAN_INST: u32 = 1u;
const WALK_MESH_BVH: u32 = 2u;

// What a walk is tracing, for the shared instance and triangle rules below: the G-buffer's primary
// rays, shadow rays (light jobs that only ask "is anything in the way"), and every other secondary
// ray (reflections, GI and the like).
const JOB_KIND_PRIMARY: u32 = 0u;
const JOB_KIND_SHADOW: u32 = 1u;
const JOB_KIND_SECONDARY: u32 = 2u;

// `manifold_assets::INST_FLAG_VIEWMODEL`: tested only by primary rays in the camera's cell.
const INST_FLAG_VIEWMODEL: u32 = 8u;
// `manifold_assets::INST_FLAG_NO_SHADOW`: skipped by shadow rays (area lights and the sun).
const INST_FLAG_NO_SHADOW: u32 = 16u;
// `manifold_assets::INST_FLAG_SHADOW_ONLY`: tested by shadow rays only.
const INST_FLAG_SHADOW_ONLY: u32 = 32u;
// `manifold_assets::INST_FLAG_NO_SECONDARY`: skipped by secondary reflection and GI rays.
const INST_FLAG_NO_SECONDARY: u32 = 64u;
// `manifold_assets::INST_FLAG_SAMPLED_EMITTER`: carries a sampled emitter material.
const INST_FLAG_SAMPLED_EMITTER: u32 = 128u;
// `manifold_assets::INST_FLAG_NO_PRIMARY`: skipped by camera rays only.
const INST_FLAG_NO_PRIMARY: u32 = 4096u;
// `manifold_assets::INST_FLAG_ORDERED_BVH`: the instance's nodes are 8 direction-ordered copies of
// its BVH (`mesh_bvh_entry`).
const INST_FLAG_ORDERED_BVH: u32 = 8192u;
// `manifold_assets::INST_FLAG_CLIPPED_BVH`: with INST_FLAG_ORDERED_BVH, 16 copies (8 with boxes
// clipped to where alpha-cut triangles can stop a ray, then 8 with full boxes; `mesh_bvh_entry`).
const INST_FLAG_CLIPPED_BVH: u32 = 16384u;
// `manifold_assets::INST_CUTOUT_LEVEL_SHIFT` / `_MASK`: 4-bit cutout mip level in meta.z (bits 8..11).
const INST_CUTOUT_LEVEL_SHIFT: u32 = 8u;
const INST_CUTOUT_LEVEL_MASK: u32 = 15u;
// `manifold_assets::TRI_MATERIAL_SHIFT` / `_MASK`: 10-bit mesh material index in tri.material (bits 16..25).
const TRI_MATERIAL_SHIFT: u32 = 16u;
const TRI_MATERIAL_MASK: u32 = 1023u;
// `manifold_assets::TRI_FLAG_NO_SHADOW` / `TRI_FLAG_NO_SECONDARY` (bits 26..27): per-material ray
// masks, the triangle twins of `INST_FLAG_NO_SHADOW` / `INST_FLAG_NO_SECONDARY`.
const TRI_FLAG_NO_SHADOW: u32 = 67108864u;
const TRI_FLAG_NO_SECONDARY: u32 = 134217728u;
// `manifold_assets::TRI_FLAG_TRANSMISSIVE` / `TRI_FLAG_HASHED_ALPHA` (bits 28..29).
const TRI_FLAG_TRANSMISSIVE: u32 = 268435456u;
const TRI_FLAG_HASHED_ALPHA: u32 = 536870912u;
// `manifold_assets::TRI_FLAG_DOUBLE_SIDED` (bit 30): a two-sided sheet, its back is a real surface.
const TRI_FLAG_DOUBLE_SIDED: u32 = 1073741824u;
// `manifold_assets::TRI_FLAG_VERTEX_COLOR` (bit 31): `omm` and `tangents` hold 3 x RGB777 vertex colours.
const TRI_FLAG_VERTEX_COLOR: u32 = 2147483648u;
// `manifold_assets::TRI_FLAG_LINE` (= `TRI_FLAG_HASHED_ALPHA`): a face of a line's proxy prism;
// `uv01.x` = the line's true radius, `uv01.y` = the prism's circumradius (`manifold_assets::line`).
const TRI_FLAG_LINE: u32 = 536870912u;
// `manifold_assets::LINE_PROXY_FIT`: the widest capsule radius a proxy prism holds, over its circumradius.
const LINE_PROXY_FIT: f32 = 0.7;
// `manifold_assets::VIEW_MODEL_REACH`: view-model hits this close to the eye win over walls.
const VIEW_MODEL_REACH: f32 = 1.5;
// `mode_flags.w` bit: the frame has view-model instances.
const VIEW_FLAG_VIEWMODEL: u32 = 8u;

const MAX_RAY_STEPS: i32 = 192;
// Largest BVH leaf (`manifold_assets::bvh::MAX_LEAF_TRIS`).
const MAX_LEAF_TRIS: u32 = 4u;
const BIG_T: f32 = 1.0e30;

struct GpuBvhNode {
  aabb_min: vec3<f32>,
  leaf_info: u32,
  aabb_max: vec3<f32>,
  miss_skip: u32,
}

// 96 bytes, `manifold_assets::GpuMeshTri`.
struct GpuMeshTri {
  v0: vec3<f32>,
  tex_layer: u32,
  e1: vec3<f32>,
  rgba: u32,          // sRGB base colour + alpha (RGBA8)
  e2: vec3<f32>,
  rough_emit: u32,
  normals: vec3<u32>, // octahedral snorm16 vertex normals (all equal = flat-shaded)
  material: u32,      // bits 0..7 metallic, bits 8..15 alpha-cutout threshold (0 = opaque)
  uv01: vec4<f32>,    // unwrapped (u0, v0, u1, v1)
  uv2_xy: vec2<f32>,  // unwrapped (u2, v2)
  omm: u32,           // opacity micro-map u32 (vertex colours with TRI_FLAG_VERTEX_COLOR)
  tangents: u32,      // packed vertex tangents u32 (vertex colours with TRI_FLAG_VERTEX_COLOR)
}

struct GpuMeshInst {
  cell_aabb_min: vec3<f32>,
  cell: u32,
  cell_aabb_max: vec3<f32>,
  bvh_root: u32,
  c2l_row0: vec4<f32>,
  c2l_row1: vec4<f32>,
  c2l_row2: vec4<f32>,
  inst_info: vec4<u32>, // mesh id, BVH node count, INST_FLAG_* bits, first triangle in the frame
  // `GpuMeshInst::extra`: x = packed tint and opacity (`manifold_assets::inst_tint`; 0 = none),
  // yzw reserved (zero).
  inst_extra: vec4<u32>,
}

// Node at which a walk of `inst`'s mesh BVH starts for a ray whose direction in mesh space is
// `local_d` (`manifold_assets::bvh_ordered::ordered_bvh_entry`). A direction-ordered BVH is eight
// copies of one tree, `inst_info.y / 8` nodes each, in which every inner node is followed by the
// child lying first along a direction of that copy's octant (bit a of the octant: `local_d[a] < 0`),
// so the fixed-order skip-pointer walk goes front to back and prunes boxes behind the first hit.
// With INST_FLAG_CLIPPED_BVH there are sixteen copies (`manifold_assets::bvh_clip`): the first
// eight have their boxes clipped to the sub-triangles the opacity micro-map does not mark
// transparent, exact for cut-out levels up to OMM_MAX_LEVEL; an instance drawn at a coarser level
// enters the same copy among the last eight, which have full boxes.
fn mesh_bvh_entry(inst: GpuMeshInst, local_d: vec3<f32>) -> u32 {
  let flags = inst.inst_info.z;
  if ((flags & INST_FLAG_ORDERED_BVH) == 0u) {
    return inst.bvh_root;
  }
  let octant = u32(local_d.x < 0.0) | (u32(local_d.y < 0.0) << 1u) | (u32(local_d.z < 0.0) << 2u);
  if ((flags & INST_FLAG_CLIPPED_BVH) == 0u) {
    return inst.bvh_root + octant * (inst.inst_info.y >> 3u);
  }
  let full_boxes = select(0u, 8u, inst_cutout_level(inst) > OMM_MAX_LEVEL);
  return inst.bvh_root + (octant + full_boxes) * (inst.inst_info.y >> 4u);
}

// Tint of an instance: the multiplier for a triangle's sRGB-encoded base colour (1 = unchanged;
// bytes 0..2 of `inst_extra.x` over 127). `manifold_assets::inst_tint::inst_tint`.
fn mesh_inst_tint(inst: GpuMeshInst) -> vec3<f32> {
  let w = inst.inst_extra.x;
  if (w == 0u) {
    return vec3<f32>(1.0);
  }
  return vec3<f32>(f32(w & 0xFFu), f32((w >> 8u) & 0xFFu), f32((w >> 16u) & 0xFFu)) * (1.0 / 127.0);
}

// Opacity of an instance in 0..1 (byte 3 of `inst_extra.x`; a zero word is opaque).
fn mesh_inst_opacity(inst: GpuMeshInst) -> f32 {
  let w = inst.inst_extra.x;
  return select(f32(w >> 24u) / 255.0, 1.0, w == 0u);
}

// An instance is tested only when its opacity is above this. Shadow, secondary and probe walks
// keep the fixed 0.5 (`manifold_assets::inst_tint::INST_OPACITY_SOLID`: no noise in lighting);
// the G-buffer sets a per-pixel, per-frame value in 0..1 so a primary ray passes a translucent
// instance with probability 1 - opacity, which TSR blends over the frames.
var<private> walk_opacity_threshold: f32 = 0.5;

struct CellStepOut {
  hit_inside: bool,
  hit_entry: bool,
  best_t: f32,
  t_exit: f32,
  exit_edge: u32,
  surf: u32,
  index: u32,
  part: u32,
  extra: u32,
  n: vec3<f32>,
}

// First index in `mesh_insts[0..count]` whose cell is >= `cell`. The renderer uploads instances
// sorted by cell, so a cell's instances are the contiguous run starting here. Used by the probe
// walk and by `cell_inst_run`'s fallback.
fn mesh_inst_lower_bound(cell: u32, count: u32) -> u32 {
  var lo = 0u;
  var hi = count;
  for (var it: u32 = 0u; it < 32u; it = it + 1u) {
    if (lo >= hi) { break; }
    let mid = lo + (hi - lo) / 2u;
    if (mesh_insts[mid].cell < cell) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// `manifold_render::cell_runs::CELL_RUN_NO_TOP` and the margin a ray must clear above it.
const CELL_RUN_NO_TOP: u32 = 0xFF800000u;
const CELL_RUN_TOP_EPS: f32 = 1.0e-3;

// Cell-run table texel of `cell` (light binding 29, G-buffer binding 10): x = first instance in the
// sorted list, y = count, z = bitcast of the highest instance top (cell chart), w = texel index of
// the root of the cell's instance BVH (`cell_tlas_step`; 0 = none, scan the run linearly). A cell
// past the table's rows falls back to the binary search with no height skip.
fn cell_inst_run(cell: u32) -> vec4<u32> {
  let row = cell >> 8u;
  let dims = textureDimensions(t_cell_runs);
  if (row >= dims.y || dims.x < 256u) {
    let first = mesh_inst_lower_bound(cell, u.counts.w);
    return vec4<u32>(first, u.counts.w - first, 0x7F800000u, 0u);
  }
  return textureLoad(t_cell_runs, vec2<i32>(i32(cell & 255u), i32(row)), 0);
}

// One step of a walk through a cell's instance BVH (`manifold_render::cell_tlas`: built per frame
// for cells with many instances, stored after the cell rows of `t_cell_runs`, two texels per node
// laid out like `GpuBvhNode`). `cursor..end` is the range of instances to test next (empty when
// the step entered no leaf) and `next` the node to visit after it (0 = the tree is done).
struct CellTlasStep {
  cursor: u32,
  end: u32,
  next: u32,
}

// Visit node `node` (a texel index, never 0) for the ray `o + d * t`, t < `t_max`, in the cell
// chart: a missed node continues at its skip pointer, an inner node at its first child (the next
// node), and a leaf hands out its instances and continues at its skip pointer. Stackless, like
// the mesh BVH walk; call it whenever the current range is used up, until `next` is 0.
fn cell_tlas_step(node: u32, o: vec3<f32>, d: vec3<f32>, t_max: f32) -> CellTlasStep {
  let a = textureLoad(t_cell_runs, vec2<i32>(i32(node & 255u), i32(node >> 8u)), 0);
  let b = textureLoad(t_cell_runs, vec2<i32>(i32((node + 1u) & 255u), i32((node + 1u) >> 8u)), 0);
  if (!ray_aabb_overlap(o, d, bitcast<vec3<f32>>(a.xyz), bitcast<vec3<f32>>(b.xyz), t_max)) {
    return CellTlasStep(0u, 0u, b.w);
  }
  let count = a.w >> 24u;
  if (count == 0u) {
    return CellTlasStep(0u, 0u, node + 2u);
  }
  let first = a.w & 0x00FFFFFFu;
  return CellTlasStep(first, first + count, b.w);
}

// True when the ray `o + d * t`, t in [0, seg_t], stays above `top` (plus a margin) in this cell,
// so no instance AABB of the cell can overlap it.
fn ray_above_run(o: vec3<f32>, d: vec3<f32>, seg_t: f32, top_bits: u32) -> bool {
  let z_min = min(o.z, o.z + d.z * max(seg_t, 0.0));
  return z_min > bitcast<f32>(top_bits) + CELL_RUN_TOP_EPS;
}

// First index in `sprites[0..count]` whose cell is >= `cell`. The renderer uploads sprites sorted
// by cell, so a cell's sprites are the contiguous run starting here.
fn sprite_lower_bound(cell: u32, count: u32) -> u32 {
  var lo = 0u;
  var hi = count;
  for (var it: u32 = 0u; it < 32u; it = it + 1u) {
    if (lo >= hi) { break; }
    let mid = lo + (hi - lo) / 2u;
    if (sprites[mid].ids.x < cell) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// Atlas texel of `frame` (0..4) of sprite `kind` seen from `facing` (0 front, 1 side, 2 back) at
// (u, v) in 0..1. Each kind is a 4 x 3 block of SPRITE_TILE_W x SPRITE_TILE_H frames; kinds are
// stacked in column blocks as tall as the atlas (`manifold_assets::sprite_atlas_with`), so the
// kinds per block come from the atlas height.
fn sprite_atlas_texel(kind: u32, facing: u32, frame: u32, u_sp: f32, v_sp: f32) -> vec2<i32> {
  let dim = vec2<i32>(textureDimensions(t_sprite_atlas));
  let per_block = u32(max(dim.y / (3 * SPRITE_TILE_H), 1));
  let col = (kind / per_block) * 4u + (frame & 3u);
  let row = (kind % per_block) * 3u + facing;
  let px = clamp(i32(col) * SPRITE_TILE_W + i32(u_sp * f32(SPRITE_TILE_W)), 0, dim.x - 1);
  let py = clamp(i32(row) * SPRITE_TILE_H + i32(v_sp * f32(SPRITE_TILE_H)), 0, dim.y - 1);
  return vec2<i32>(px, py);
}

fn snap_to_edge(p: vec2<f32>, e: u32) -> vec2<f32> {
  switch e {
    case 0u { return vec2<f32>(1.0, clamp(p.y, 0.0, 1.0)); }
    case 1u { return vec2<f32>(clamp(p.x, 0.0, 1.0), 1.0); }
    case 2u { return vec2<f32>(0.0, clamp(p.y, 0.0, 1.0)); }
    default { return vec2<f32>(clamp(p.x, 0.0, 1.0), 0.0); }
  }
}

fn plane_normal_wgsl(gx: f32, gy: f32, up: f32) -> vec3<f32> {
  return normalize(vec3<f32>(-gx * up, -gy * up, up));
}

fn point_in_box(p: vec2<f32>, z: f32, lo: vec3<f32>, hi: vec3<f32>) -> bool {
  return p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && z >= lo.z && z <= hi.z;
}

fn ray_box_hit(o: vec3<f32>, d: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> vec4<f32> {
  var t_near: f32 = -BIG_T;
  var t_far: f32 = BIG_T;
  var axis: u32 = 0u;

  if (abs(d.x) < 1.0e-9) {
    if (o.x < lo.x || o.x > hi.x) { return vec4<f32>(-1.0, 0.0, 0.0, 0.0); }
  } else {
    let inv = 1.0 / d.x;
    var t1 = (lo.x - o.x) * inv;
    var t2 = (hi.x - o.x) * inv;
    if (t1 > t2) { let tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > t_near) { t_near = t1; axis = 0u; }
    t_far = min(t_far, t2);
  }

  if (abs(d.y) < 1.0e-9) {
    if (o.y < lo.y || o.y > hi.y) { return vec4<f32>(-1.0, 0.0, 0.0, 0.0); }
  } else {
    let inv = 1.0 / d.y;
    var t1 = (lo.y - o.y) * inv;
    var t2 = (hi.y - o.y) * inv;
    if (t1 > t2) { let tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > t_near) { t_near = t1; axis = 1u; }
    t_far = min(t_far, t2);
  }

  if (abs(d.z) < 1.0e-9) {
    if (o.z < lo.z || o.z > hi.z) { return vec4<f32>(-1.0, 0.0, 0.0, 0.0); }
  } else {
    let inv = 1.0 / d.z;
    var t1 = (lo.z - o.z) * inv;
    var t2 = (hi.z - o.z) * inv;
    if (t1 > t2) { let tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > t_near) { t_near = t1; axis = 2u; }
    t_far = min(t_far, t2);
  }

  if (t_near > t_far || t_near < 0.0) {
    return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
  }

  var n = vec3<f32>(0.0);
  if (axis == 0u) {
    n.x = select(1.0, -1.0, d.x > 0.0);
  } else if (axis == 1u) {
    n.y = select(1.0, -1.0, d.y > 0.0);
  } else {
    n.z = select(1.0, -1.0, d.z > 0.0);
  }
  return vec4<f32>(t_near, n.x, n.y, n.z);
}

fn ray_aabb_overlap(o: vec3<f32>, d: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, t_max: f32) -> bool {
  var t0: f32 = 1.0e-5;
  var t1: f32 = t_max;
  if (abs(d.x) < 1.0e-9) {
    if (o.x < lo.x || o.x > hi.x) { return false; }
  } else {
    let inv = 1.0 / d.x;
    let a = (lo.x - o.x) * inv;
    let b = (hi.x - o.x) * inv;
    t0 = max(t0, min(a, b));
    t1 = min(t1, max(a, b));
  }
  if (abs(d.y) < 1.0e-9) {
    if (o.y < lo.y || o.y > hi.y) { return false; }
  } else {
    let inv = 1.0 / d.y;
    let a = (lo.y - o.y) * inv;
    let b = (hi.y - o.y) * inv;
    t0 = max(t0, min(a, b));
    t1 = min(t1, max(a, b));
  }
  if (abs(d.z) < 1.0e-9) {
    if (o.z < lo.z || o.z > hi.z) { return false; }
  } else {
    let inv = 1.0 / d.z;
    let a = (lo.z - o.z) * inv;
    let b = (hi.z - o.z) * inv;
    t0 = max(t0, min(a, b));
    t1 = min(t1, max(a, b));
  }
  return t0 <= t1;
}

// Small barycentric tolerance so shared quad diagonals stay watertight under FMA rounding
// across Vulkan, DX12, and Metal.
const TRI_EDGE_EPS: f32 = 1.0e-5;

// Returns vec3(t, u, v); t < 0 means miss.
fn ray_tri_hit(o: vec3<f32>, d: vec3<f32>, v0: vec3<f32>, e1: vec3<f32>, e2: vec3<f32>, t_max: f32) -> vec3<f32> {
  let pvec = cross(d, e2);
  let det = dot(e1, pvec);
  if (abs(det) < 1.0e-9) { return vec3<f32>(-1.0); }
  let inv_det = 1.0 / det;
  let tvec = o - v0;
  let bu = dot(tvec, pvec) * inv_det;
  if (bu < -TRI_EDGE_EPS || bu > 1.0 + TRI_EDGE_EPS) { return vec3<f32>(-1.0); }
  let qvec = cross(tvec, e1);
  let bv = dot(d, qvec) * inv_det;
  if (bv < -TRI_EDGE_EPS || bu + bv > 1.0 + TRI_EDGE_EPS) { return vec3<f32>(-1.0); }
  let t = dot(e2, qvec) * inv_det;
  if (t < 1.0e-5 || t >= t_max) { return vec3<f32>(-1.0); }
  let cu = clamp(bu, 0.0, 1.0);
  let cv = clamp(bv, 0.0, 1.0 - cu);
  return vec3<f32>(t, cu, cv);
}

fn oct_decode_snorm16(p: u32) -> vec3<f32> {
  let raw_x = i32(p << 16u) >> 16;
  let raw_y = i32(p) >> 16;
  let sx = clamp(f32(raw_x) / 32767.0, -1.0, 1.0);
  let sy = clamp(f32(raw_y) / 32767.0, -1.0, 1.0);
  let sz = 1.0 - abs(sx) - abs(sy);
  var ox = sx;
  var oy = sy;
  if (sz < 0.0) {
    ox = (1.0 - abs(sy)) * select(-1.0, 1.0, sx >= 0.0);
    oy = (1.0 - abs(sx)) * select(-1.0, 1.0, sy >= 0.0);
  }
  return normalize(vec3<f32>(ox, oy, sz));
}

// Unwrapped texture coordinate at barycentrics (u, v) (weights of vertices 1 and 2).
fn mesh_tri_uv(tri: GpuMeshTri, u: f32, v: f32) -> vec2<f32> {
  return tri.uv01.xy * (1.0 - u - v) + tri.uv01.zw * u + tri.uv2_xy * v;
}

// Texel of the mesh texture array for an unwrapped UV: wrapped per sample, nearest texel.
fn mesh_texel(uv: vec2<f32>) -> vec2<i32> {
  return mesh_texel_in(uv, vec2<i32>(textureDimensions(t_mesh_tex)));
}

// Nearest texel of a `tdim`-sized layer for an unwrapped UV, wrapped per sample.
fn mesh_texel_in(uv: vec2<f32>, tdim: vec2<i32>) -> vec2<i32> {
  return clamp(vec2<i32>(floor((uv - floor(uv)) * vec2<f32>(tdim))), vec2<i32>(0), tdim - vec2<i32>(1));
}

// `tex_layer` bit selecting the large (1024x1024) array `t_mesh_tex_large`
// (`manifold_assets::MESH_TEX_LARGE_BIT`); NO_MESH_TEX (all bits) still means untextured.
const MESH_TEX_LARGE_BIT: u32 = 0x80000000u;
// Texture-class bits in `tex_layer` (`manifold_assets::MESH_TEX_*`); test NO_MESH_TEX first.
const MESH_TEX_CLASS_MASK: u32 = 0xC0000000u;
const MESH_TEX_HUGE_BITS: u32 = 0xC0000000u;
const MESH_TEX_INDEX_MASK: u32 = 0x3FFFFFFFu;

fn mesh_tri_is_large(tri: GpuMeshTri) -> bool {
  return (tri.tex_layer & MESH_TEX_CLASS_MASK) == MESH_TEX_LARGE_BIT;
}

// Layer index of a textured triangle within its array.
fn mesh_tri_layer(tri: GpuMeshTri) -> i32 {
  return i32(tri.tex_layer & MESH_TEX_INDEX_MASK);
}

fn mesh_tri_has_texture(tri: GpuMeshTri) -> bool {
  if (tri.tex_layer == NO_MESH_TEX) { return false; }
  let cls = tri.tex_layer & MESH_TEX_CLASS_MASK;
  let idx = tri.tex_layer & MESH_TEX_INDEX_MASK;
  if (cls == MESH_TEX_LARGE_BIT) {
    return idx < textureNumLayers(t_mesh_tex_large);
  }
  if (cls == 0u) {
    return idx < textureNumLayers(t_mesh_tex);
  }
  return false;
}

fn mesh_tri_metallic(tri: GpuMeshTri) -> f32 { return f32(tri.material & 0xFFu) / 255.0; }
fn mesh_tri_cutoff(tri: GpuMeshTri) -> f32 { return f32((tri.material >> 8u) & 0xFFu) / 255.0; }

// Cut-out mip level of the instance whose BVH the walk is testing (`inst_info.z` bits 8-11,
// written by `manifold_render::instances::InstancePrep::prepare` in physical mode). Set by each
// walk's BVH branch before testing triangles; 0 in walks that never set it (the probe walk).
var<private> walk_cutout_level: u32 = 0u;

fn inst_cutout_level(inst: GpuMeshInst) -> u32 {
  return select(0u, (inst.inst_info.z >> INST_CUTOUT_LEVEL_SHIFT) & INST_CUTOUT_LEVEL_MASK, PHYSICAL);
}

// Alpha of the cut-out texel at `uv` and mip `level` (clamped to the array's last level), nearest
// texel at that level, as `manifold_assets::mesh_texture::CutoutAlpha::alpha_at` samples it.
fn mesh_cutout_alpha(tri: GpuMeshTri, uv: vec2<f32>, level: u32) -> f32 {
  if (mesh_tri_is_large(tri)) {
    let lvl = min(level, textureNumLevels(t_mesh_tex_large) - 1u);
    let tdim = vec2<i32>(textureDimensions(t_mesh_tex_large, lvl));
    return textureLoad(t_mesh_tex_large, mesh_texel_in(uv, tdim), mesh_tri_layer(tri), i32(lvl)).a;
  }
  let lvl = min(level, textureNumLevels(t_mesh_tex) - 1u);
  let tdim = vec2<i32>(textureDimensions(t_mesh_tex, lvl));
  return textureLoad(t_mesh_tex, mesh_texel_in(uv, tdim), mesh_tri_layer(tri), i32(lvl)).a;
}

// Opacity micro-map constants (`manifold_assets::opacity_micromap::OMM_*`).
const OMM_UNKNOWN: u32 = 0u;
const OMM_OPAQUE: u32 = 1u;
const OMM_TRANSPARENT: u32 = 2u;
const OMM_MAX_LEVEL: u32 = 1u;

fn omm_sub_triangle(u: f32, v: f32) -> u32 {
  let fu = clamp(u, 0.0, 1.0) * 4.0;
  let fv = clamp(v, 0.0, 1.0) * 4.0;
  let iv = min(u32(fv), 3u);
  let iu = min(u32(fu), 3u - iv);
  let inverted = select(0u, 1u, (fu - f32(iu)) + (fv - f32(iv)) > 1.0 && (iu + iv) < 3u);
  return iv * (8u - iv) + 2u * iu + inverted;
}

fn mesh_tri_omm_state(tri: GpuMeshTri, u: f32, v: f32) -> u32 {
  let k = omm_sub_triangle(u, v);
  return (tri.omm >> (2u * k)) & 3u;
}

// Alpha-cutout test for a ray hit at barycentrics (u, v): base alpha times the texel alpha
// (`textureLoad`, so it is legal inside the ray walk). CPU twin: `manifold_assets::tri_alpha`
// (level 0) / `tri_alpha_at_level` (stamped physical level).
fn mesh_tri_cut_out(tri: GpuMeshTri, u: f32, v: f32) -> bool {
  let cut = mesh_tri_cutoff(tri);
  if (cut <= 0.0) { return false; }
  var a = f32((tri.rgba >> 24u) & 0xFFu) / 255.0;
  if (mesh_tri_has_texture(tri)) {
    if (walk_cutout_level <= OMM_MAX_LEVEL) {
      let s = mesh_tri_omm_state(tri, u, v);
      if (s == OMM_OPAQUE) { return false; }
      if (s == OMM_TRANSPARENT) { return true; }
    }
    a = a * mesh_cutout_alpha(tri, mesh_tri_uv(tri, u, v), walk_cutout_level);
  }
  return a < cut;
}

// Instance flags each ray kind rejects (`manifold_assets::bvh::inst_passes_filter`).
const INST_REJECT_PRIMARY: u32 = INST_FLAG_SHADOW_ONLY | INST_FLAG_NO_PRIMARY;
const INST_REJECT_SHADOW: u32 = INST_FLAG_VIEWMODEL | INST_FLAG_NO_SHADOW;
const INST_REJECT_SECONDARY: u32 = INST_FLAG_VIEWMODEL | INST_FLAG_NO_SECONDARY | INST_FLAG_SHADOW_ONLY;

// Whether a ray of `job_kind` tests instance `inst` at all (checked before its bounds, so a skipped
// instance's BVH is never entered). Primary rays skip shadow-only proxies and NO_PRIMARY (the G-buffer
// decides the view-model phase itself); shadow rays skip view models and NO_SHADOW; secondary rays skip view
// models, NO_SECONDARY and SHADOW_ONLY. Every kind also skips an instance whose opacity is not
// above `walk_opacity_threshold`.
fn inst_passes_filter(inst: GpuMeshInst, job_kind: u32) -> bool {
  let reject = select(
    select(INST_REJECT_SECONDARY, INST_REJECT_SHADOW, job_kind == JOB_KIND_SHADOW),
    INST_REJECT_PRIMARY,
    job_kind == JOB_KIND_PRIMARY,
  );
  return (inst.inst_info.z & reject) == 0u && mesh_inst_opacity(inst) > walk_opacity_threshold;
}

// Whether a ray of `job_kind` passes through triangle `tri` because its material is masked from
// that kind (`TRI_FLAG_NO_SHADOW` / `TRI_FLAG_NO_SECONDARY`; camera rays see every triangle).
// CPU twin: `manifold_assets::bvh::tri_passes_filter`.
fn tri_kind_rejected(tri: GpuMeshTri, job_kind: u32) -> bool {
  let reject = select(
    select(TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW, job_kind == JOB_KIND_SHADOW),
    0u,
    job_kind == JOB_KIND_PRIMARY,
  );
  return (tri.material & reject) != 0u;
}

// Whether a ray of `job_kind` that reaches triangle `tri` at barycentrics `bary` (weights of
// vertices 1 and 2) stops there. Every job kind treats alpha cut-outs alike; shadow and secondary
// rays also pass through a material masked from them (`tri_kind_rejected`).
fn leaf_accept(tri: GpuMeshTri, bary: vec2<f32>, job_kind: u32) -> bool {
  if (tri_kind_rejected(tri, job_kind)) {
    return false;
  }
  return !mesh_tri_cut_out(tri, bary.x, bary.y);
}

// One segment of a line, read back from a face of its proxy prism: each corner lies the prism's
// circumradius `rc` from its ring's centre along its normal, and the rings stand `rc` beyond the
// segment's ends. CPU twin: `manifold_assets::line::line_segment`.
struct LineSeg {
  a: vec3<f32>,
  b: vec3<f32>,
  r: f32,
  r_max: f32,
}

fn line_tri_segment(tri: GpuMeshTri) -> LineSeg {
  let rc = tri.uv01.y;
  let c0 = tri.v0 - oct_decode_snorm16(tri.normals.x) * rc;
  let c1 = tri.v0 + tri.e1 - oct_decode_snorm16(tri.normals.y) * rc;
  let c2 = tri.v0 + tri.e2 - oct_decode_snorm16(tri.normals.z) * rc;
  let d01 = dot(c1 - c0, c1 - c0);
  let d02 = dot(c2 - c0, c2 - c0);
  let d12 = dot(c2 - c1, c2 - c1);
  var a = c0;
  var b = c1;
  if (d02 >= d01 && d02 >= d12) {
    b = c2;
  } else if (d12 >= d01 && d12 >= d02) {
    a = c1;
    b = c2;
  }
  let axis = (b - a) * inverseSqrt(max(dot(b - a, b - a), 1.0e-30));
  return LineSeg(a + axis * rc, b - axis * rc, tri.uv01.x, LINE_PROXY_FIT * rc);
}

// Entry distance along the unit direction `rd` from `o` into the capsule of radius `r` around
// `a`-`b` (negative when the entry is behind `o`); `BIG_T` when the line misses it. Solved across
// the axis, so a radius far below the distances involved stays exact.
fn ray_capsule_entry(o: vec3<f32>, rd: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
  let ba = b - a;
  let len = length(ba);
  let u = ba / max(len, 1.0e-30);
  let oa = o - a;
  let ou = dot(oa, u);
  let du = dot(rd, u);
  let op = oa - u * ou;
  let dp = rd - u * du;
  let qa = dot(dp, dp);
  let qb = dot(op, dp);
  let qc = dot(op, op) - r * r;
  if (qa > 1.0e-12) {
    let h = qb * qb - qa * qc;
    if (h < 0.0) { return BIG_T; }
    let t = (-qb - sqrt(h)) / qa;
    let y = ou + t * du;
    if (y > 0.0 && y < len) { return t; }
  }
  var best = BIG_T;
  let oc_a = o - a;
  let tb_a = dot(rd, oc_a);
  let pa = oc_a - rd * tb_a;
  let ha = r * r - dot(pa, pa);
  if (ha >= 0.0) { best = -tb_a - sqrt(ha); }
  let oc_b = o - b;
  let tb_b = dot(rd, oc_b);
  let pb = oc_b - rd * tb_b;
  let hb = r * r - dot(pb, pb);
  if (hb >= 0.0) { best = min(best, -tb_b - sqrt(hb)); }
  return best;
}

// The radius a camera ray draws line segment `seg` with where one traced pixel is `pixel` wide
// (local units): half a pixel, at least the true radius, at most what the proxy prism holds. The
// line's coverage of the pixel is `seg.r` over it. CPU twin: `manifold_assets::line::line_drawn_radius`.
fn line_drawn_radius(seg: LineSeg, pixel: f32) -> f32 {
  return min(max(0.5 * pixel, seg.r), max(seg.r_max, seg.r));
}

// A ray `o + t d` (local mesh space) that met line triangle `tri`'s proxy face at `t_face`: the
// `t` at which it enters the segment's capsule, or -1. Camera rays (`px_angle` > 0: the width of
// one traced pixel per unit of distance, `t_base` the distance walked before this cell) see the
// capsule widened by `line_drawn_radius`, so a line is at least one pixel wide and never breaks
// into dots (the light pass then blends it with what is behind by its coverage); every other ray
// sees the true radius. CPU twin: `manifold_assets::line::ray_line_hit`.
fn line_hit_t(
  tri: GpuMeshTri,
  o: vec3<f32>,
  d: vec3<f32>,
  t_face: f32,
  t_max: f32,
  px_angle: f32,
  t_base: f32,
) -> f32 {
  let seg = line_tri_segment(tri);
  let dl = length(d);
  var r = seg.r;
  if (px_angle > 0.0) {
    r = line_drawn_radius(seg, px_angle * (t_base + t_face) * dl);
  }
  let rd = d / dl;
  let tc = ray_capsule_entry(o + d * t_face, rd, seg.a, seg.b, r);
  if (tc >= BIG_T * 0.5) { return -1.0; }
  let t = t_face + tc / dl;
  if (t <= 1.0e-5 || t >= t_max) { return -1.0; }
  return t;
}

// The mesh triangle test of every walk: `ray_tri_hit` with the alpha cut-out (`leaf_accept`), or
// for a line triangle its capsule (`line_hit_t`; `px_angle` and `t_base` as there, 0 for anything
// but camera rays). Returns vec3(t, u, v); t <= 0 = miss.
fn mesh_leaf_hit(
  tri: GpuMeshTri,
  o: vec3<f32>,
  d: vec3<f32>,
  t_max: f32,
  job_kind: u32,
  px_angle: f32,
  t_base: f32,
) -> vec3<f32> {
  let th = ray_tri_hit(o, d, tri.v0, tri.e1, tri.e2, t_max);
  if (th.x <= 0.0) { return th; }
  if ((tri.material & TRI_FLAG_LINE) != 0u) {
    // A line has no cut-out, but its material's ray masks still apply.
    if (tri_kind_rejected(tri, job_kind)) { return vec3<f32>(-1.0); }
    return vec3<f32>(line_hit_t(tri, o, d, th.x, t_max, px_angle, t_base), th.yz);
  }
  if (!leaf_accept(tri, th.yz, job_kind)) { return vec3<f32>(-1.0); }
  return th;
}

// Shading normal (cell chart, facing the ray `d`) of a hit `th` from `mesh_leaf_hit` on `tri`,
// for a ray `o_local + t d_local`: a line's capsule normal (away from its segment), otherwise
// `mesh_shading_normal`.
fn mesh_hit_normal(inst: GpuMeshInst, tri: GpuMeshTri, th: vec3<f32>, o_local: vec3<f32>, d_local: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
  if ((tri.material & TRI_FLAG_LINE) != 0u) {
    let seg = line_tri_segment(tri);
    let p = o_local + d_local * th.x;
    let ba = seg.b - seg.a;
    let s = clamp(dot(p - seg.a, ba) / max(dot(ba, ba), 1.0e-30), 0.0, 1.0);
    var n = mesh_local_to_cell_n(inst, p - (seg.a + ba * s));
    if (dot(n, d) > 0.0) { n = -n; }
    return n;
  }
  return mesh_shading_normal(inst, tri, th.y, th.z, d);
}

fn mesh_local_to_cell_n(inst: GpuMeshInst, n: vec3<f32>) -> vec3<f32> {
  return normalize(inst.c2l_row0.xyz * n.x + inst.c2l_row1.xyz * n.y + inst.c2l_row2.xyz * n.z);
}

// Shading normal in the cell chart, facing the ray `d`. A flat triangle keeps its normal flipped
// toward the ray; a smooth one interpolates its vertex normals and is oriented by its geometric
// normal. CPU twin: `shading_normal_facing` in `manifold_assets::bvh`.
fn mesh_shading_normal(inst: GpuMeshInst, tri: GpuMeshTri, u: f32, v: f32, d: vec3<f32>) -> vec3<f32> {
  let n0 = oct_decode_snorm16(tri.normals.x);
  if (tri.normals.x == tri.normals.y && tri.normals.y == tri.normals.z) {
    var nf = mesh_local_to_cell_n(inst, n0);
    if (dot(nf, d) > 0.0) { nf = -nf; }
    return nf;
  }
  var ng = mesh_local_to_cell_n(inst, cross(tri.e1, tri.e2));
  if (dot(ng, d) > 0.0) { ng = -ng; }
  let nl = n0 * (1.0 - u - v) + oct_decode_snorm16(tri.normals.y) * u + oct_decode_snorm16(tri.normals.z) * v;
  if (dot(nl, nl) < 1.0e-12) { return ng; }
  var ns = mesh_local_to_cell_n(inst, nl);
  if (dot(ns, ng) < 0.0) { ns = -ns; }
  return ns;
}

// Barycentrics (u, v) of a point on the triangle's plane (local mesh space).
fn mesh_tri_bary(tri: GpuMeshTri, p: vec3<f32>) -> vec2<f32> {
  let r = p - tri.v0;
  let d00 = dot(tri.e1, tri.e1);
  let d01 = dot(tri.e1, tri.e2);
  let d11 = dot(tri.e2, tri.e2);
  let d20 = dot(r, tri.e1);
  let d21 = dot(r, tri.e2);
  let den = max(d00 * d11 - d01 * d01, 1.0e-20);
  let uv = vec2<f32>(d11 * d20 - d01 * d21, d00 * d21 - d01 * d20) / den;
  return clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
}

// One packed RGB777 vertex colour (`manifold_assets::vertex_color`).
fn unpack_rgb777(p: u32) -> vec3<f32> {
  return vec3<f32>(f32(p & 127u), f32((p >> 7u) & 127u), f32((p >> 14u) & 127u)) / 127.0;
}

// sRGB-encoded base colour of a mesh triangle at barycentrics (u, v): its three vertex colours
// interpolated when it carries them, its flat `rgba` colour otherwise. CPU twin:
// `manifold_assets::GpuMeshTri::color_at`.
fn mesh_tri_color(tri: GpuMeshTri, u: f32, v: f32) -> vec3<f32> {
  if ((tri.material & TRI_FLAG_VERTEX_COLOR) == 0u) {
    return unpack_rgba8_wgsl(tri.rgba).rgb;
  }
  let c0 = unpack_rgb777(tri.omm & 0x1FFFFFu);
  let c1 = unpack_rgb777((tri.omm >> 21u) | ((tri.tangents & 0x3FFu) << 11u));
  let c2 = unpack_rgb777((tri.tangents >> 10u) & 0x1FFFFFu);
  return c0 * (1.0 - u - v) + c1 * u + c2 * v;
}

fn unpack_rgba8_wgsl(p: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(p & 0xFFu) / 255.0,
    f32((p >> 8u) & 0xFFu) / 255.0,
    f32((p >> 16u) & 0xFFu) / 255.0,
    f32((p >> 24u) & 0xFFu) / 255.0,
  );
}

fn edge_box_lo(e: u32, d0: f32, d1: f32, f0: f32, f1: f32, z0: f32) -> vec3<f32> {
  let p = edge_point(e, d0, f0);
  let q = edge_point(e, d1, f1);
  return vec3<f32>(min(p.x, q.x), min(p.y, q.y), z0);
}

fn edge_box_hi(e: u32, d0: f32, d1: f32, f0: f32, f1: f32, z1: f32) -> vec3<f32> {
  let p = edge_point(e, d0, f0);
  let q = edge_point(e, d1, f1);
  return vec3<f32>(max(p.x, q.x), max(p.y, q.y), z1);
}

// Open world boundary (`flag::OPEN_BOUNDARY`; CPU twins `open_boundary_edge` / `open_boundary_slab`
// in `manifold_core::solid`): a ray leaving the cell through an unlinked edge marked as the world's
// edge ends in sky...
fn edge_open_sky(c: Cell, e: u32) -> bool {
  let m = FLAG_OPEN_BOUNDARY | (FLAG_OPEN_BOUNDARY_EDGE0 << e);
  return (cell_flags(c) & m) == m && c.e_to[e] == NO_CELL;
}

// ...and an unlinked `Wall` edge has no slab for rays (openings keep their jambs and lintels).
fn edge_open_slab(c: Cell, e: u32) -> bool {
  return edge_open_sky(c, e) && edge_kind(c.e_info[e]) == KIND_WALL;
}

fn test_solid_box(
  o: vec3<f32>,
  d: vec3<f32>,
  just_crossed: bool,
  inside_xy: vec2<f32>,
  back_n: vec3<f32>,
  lo: vec3<f32>,
  hi: vec3<f32>,
  b_surf: u32,
  b_index: u32,
  b_part: u32,
  res: ptr<function, CellStepOut>,
) {
  if ((*res).hit_entry) {
    return;
  }
  if (just_crossed && point_in_box(inside_xy, o.z, lo, hi)) {
    (*res).hit_entry = true;
    (*res).surf = b_surf;
    (*res).index = b_index;
    (*res).part = b_part;
    (*res).n = back_n;
    return;
  }
  let rb = ray_box_hit(o, d, lo, hi);
  if (rb.x >= 0.0 && rb.x < (*res).best_t) {
    (*res).best_t = rb.x;
    (*res).hit_inside = true;
    (*res).surf = b_surf;
    (*res).index = b_index;
    (*res).part = b_part;
    (*res).n = rb.yzw;
  }
}

// `manifold_core::consts::{FLOOR_CONTINUES_MAX_STEP, TWIST_RISER_MAX}`.
const FLOOR_CONTINUES_MAX_STEP: f32 = 0.02;
const TWIST_RISER_MAX: f32 = 0.25;

// True when the floor continues across edge e2 of cell b (index b_id): open edge, linked back
// through the same edge pair, same floor height at the shared edge's midpoint. Twin of
// `manifold_core::solid::entry_floor_continues`.
fn entry_floor_continues(b_id: u32, b: Cell, e2: u32) -> bool {
  let to = b.e_to[e2];
  if (to == NO_CELL || to >= arrayLength(&cells)) {
    return false;
  }
  let info = b.e_info[e2];
  if (edge_kind(info) != KIND_OPEN) {
    return false;
  }
  let e = edge_to_edge(info);
  let a = cells[to];
  let a_info = a.e_info[e];
  if (a.e_to[e] != b_id || edge_kind(a_info) != KIND_OPEN || edge_to_edge(a_info) != e2
      || edge_flip(a_info) != edge_flip(info)) {
    return false;
  }
  return abs(edge_floor_z(b, e2) + b.e_dz[e2] - edge_floor_z(a, e)) <= FLOOR_CONTINUES_MAX_STEP;
}

// Where secondary rays (shadow, reflection, GI) leave a hit on `surf` at `p` in cell `cell_idx`,
// before the offset along the normal. A floor hit on a twist wedge lies on the entry edge up to
// TWIST_RISER_MAX below the cell's floor plane; a ray started there could leave the cell still
// under the floor and stop on the next wedge or riser, so it starts on the plane instead. Other
// hits are unchanged. Twin of `manifold_core::march::secondary_ray_base`.
fn wedge_ray_base(cell_idx: u32, surf: u32, p: vec3<f32>) -> vec3<f32> {
  if (surf != SURF_FLOOR || cell_idx >= arrayLength(&cells)) {
    return p;
  }
  return vec3<f32>(p.xy, max(p.z, plane_at(cells[cell_idx].floor, p.xy)));
}

fn march_cell_step(
  cell_idx: u32,
  o: vec3<f32>,
  d: vec3<f32>,
  just_crossed: bool,
  entry_edge: u32,
  back_n: vec3<f32>,
  check_sprites: bool,
  view_player: u32,
  sprite_count: u32,
  t_total: f32,
  mirrored: bool,
) -> CellStepOut {
  var res: CellStepOut;
  res.hit_inside = false;
  res.hit_entry = false;
  res.surf = SURF_MISS;
  res.index = 255u;
  res.part = 0u;
  res.extra = 0u;
  res.n = vec3<f32>(0.0);

  let c = cells[cell_idx];
  let fl = c.floor;
  let cl = c.ceil;
  let is_sky = cell_ceil_mat(c) == MAT_SKY;

  if (just_crossed) {
    let fz_at = plane_at(fl, o.xy);
    if (o.z < fz_at - GEO_EPS) {
      res.hit_entry = true;
      if (fz_at - o.z <= TWIST_RISER_MAX && entry_floor_continues(cell_idx, c, entry_edge)) {
        // The wedge between two twisted terrain planes: this cell's floor, not a riser
        // (`manifold_core::march::entry_below_floor`).
        res.surf = SURF_FLOOR;
        res.n = plane_normal_wgsl(fl.y, fl.z, 1.0);
        return res;
      }
      res.surf = SURF_RISER;
      res.index = entry_edge;
      res.n = back_n;
      return res;
    }
    if (!is_sky) {
      let cz_at = plane_at(cl, o.xy);
      if (o.z > cz_at + GEO_EPS) {
        res.hit_entry = true;
        res.surf = SURF_SOFFIT;
        res.index = entry_edge;
        res.n = back_n;
        return res;
      }
    }
  }

  var tx: f32 = BIG_T;
  if (d.x > 0.0) {
    tx = (1.0 - o.x) / d.x;
  } else if (d.x < 0.0) {
    tx = -o.x / d.x;
  }
  var ty: f32 = BIG_T;
  if (d.y > 0.0) {
    ty = (1.0 - o.y) / d.y;
  } else if (d.y < 0.0) {
    ty = -o.y / d.y;
  }
  if (tx < ty) {
    res.t_exit = max(tx, 0.0);
    res.exit_edge = select(2u, 0u, d.x > 0.0);
  } else {
    res.t_exit = max(ty, 0.0);
    res.exit_edge = select(3u, 1u, d.y > 0.0);
  }
  res.best_t = res.t_exit;

  let f_den = d.z - fl.y * d.x - fl.z * d.y;
  if (f_den < 0.0) {
    let tf = max((plane_at(fl, o.xy) - o.z) / f_den, 0.0);
    if (tf < res.best_t) {
      res.best_t = tf;
      res.hit_inside = true;
      res.surf = SURF_FLOOR;
      res.index = 255u;
      res.part = 0u;
      res.n = plane_normal_wgsl(fl.y, fl.z, 1.0);
    }
  }

  let c_den = d.z - cl.y * d.x - cl.z * d.y;
  if (c_den > 0.0) {
    // At or above the ceiling plane and rising relative to it: a hit at t = 0, also for a sky lid
    // (a rising ray that enters a sky-ceiling cell above its lid becomes sky right there).
    let tc = max((plane_at(cl, o.xy) - o.z) / c_den, 0.0);
    if (tc < res.best_t) {
      res.best_t = tc;
      res.hit_inside = true;
      res.surf = select(SURF_CEIL, SURF_SKY, is_sky);
      res.index = 255u;
      res.part = 0u;
      res.n = plane_normal_wgsl(cl.y, cl.z, -1.0);
    }
  }

  let inside_xy = o.xy - back_n.xy * GEO_EPS;

  // 4 cardinal wall slabs / openings
  for (var e: u32 = 0u; e < 4u; e = e + 1u) {
    let info = c.e_info[e];
    let kind = edge_kind(info);
    if (kind == KIND_OPEN) {
      continue;
    }
    // No slab on an open world boundary: neither the box test nor the entry test sees it.
    if (edge_open_slab(c, e)) {
      continue;
    }
    let efz = edge_floor_z(c, e);
    let op = kind_opening(kind);
    if (op.x > op.y) {
      test_solid_box(o, d, just_crossed, inside_xy, back_n,
        edge_box_lo(e, 0.0, WALL_T, 0.0, 1.0, -Z_FAR),
        edge_box_hi(e, 0.0, WALL_T, 0.0, 1.0, Z_FAR),
        SURF_WALL, e, 0u, &res);
    } else {
      test_solid_box(o, d, just_crossed, inside_xy, back_n,
        edge_box_lo(e, 0.0, WALL_T, 0.0, op.x, -Z_FAR),
        edge_box_hi(e, 0.0, WALL_T, 0.0, op.x, Z_FAR),
        SURF_WALL, e, 1u, &res);
      test_solid_box(o, d, just_crossed, inside_xy, back_n,
        edge_box_lo(e, 0.0, WALL_T, op.y, 1.0, -Z_FAR),
        edge_box_hi(e, 0.0, WALL_T, op.y, 1.0, Z_FAR),
        SURF_WALL, e, 2u, &res);
      if (op.z > 0.0) {
        test_solid_box(o, d, just_crossed, inside_xy, back_n,
          edge_box_lo(e, 0.0, WALL_T, op.x, op.y, -Z_FAR),
          edge_box_hi(e, 0.0, WALL_T, op.x, op.y, efz + op.z),
          SURF_WALL, e, 3u, &res);
      }
      test_solid_box(o, d, just_crossed, inside_xy, back_n,
        edge_box_lo(e, 0.0, WALL_T, op.x, op.y, efz + op.w),
        edge_box_hi(e, 0.0, WALL_T, op.x, op.y, Z_FAR),
        SURF_WALL, e, 4u, &res);
      if (kind == KIND_EXIT) {
        test_solid_box(o, d, just_crossed, inside_xy, back_n,
          edge_box_lo(e, 0.0, EXIT_PANEL_T, op.x, op.y, -Z_FAR),
          edge_box_hi(e, 0.0, EXIT_PANEL_T, op.x, op.y, efz + op.w),
          SURF_EXIT_PANEL, e, 0u, &res);
      }
    }
  }

  // 4 corner pillars
  let pbits = cell_pillars(c);
  if (pbits != 0u) {
    for (var corner: u32 = 0u; corner < 4u; corner = corner + 1u) {
      if ((pbits & (1u << corner)) != 0u) {
        let a = edge_a(corner);
        let lo = vec3<f32>(max(a.x - PILLAR_R, 0.0), max(a.y - PILLAR_R, 0.0), -Z_FAR);
        let hi = vec3<f32>(min(a.x + PILLAR_R, 1.0), min(a.y + PILLAR_R, 1.0), Z_FAR);
        test_solid_box(o, d, just_crossed, inside_xy, back_n, lo, hi, SURF_PILLAR, corner, 0u, &res);
      }
    }
  }

  // Inline architectural furniture/prop boxes
  let pk = cell_prop(c);
  if (pk != 0u) {
    let pcount = prop_part_count(pk);
    let turns = cell_prop_seed(c) & 3u;
    let fz = fl.x;
    for (var pi: i32 = 0; pi < PROP_MAX_PARTS; pi = pi + 1) {
      if (pi >= pcount) { break; }
      let sz = prop_part_size(pk, pi);
      let p_off = prop_part_offset(pk, pi);
      var hw = sz.x;
      var hd = sz.y;
      var ox = p_off.x;
      var oy = p_off.y;
      if (turns == 1u) {
        hw = sz.y; hd = sz.x; ox = -p_off.y; oy = p_off.x;
      } else if (turns == 2u) {
        ox = -p_off.x; oy = -p_off.y;
      } else if (turns == 3u) {
        hw = sz.y; hd = sz.x; ox = p_off.y; oy = -p_off.x;
      }
      let lo = vec3<f32>(0.5 + ox - hw, 0.5 + oy - hd, fz + sz.z);
      let hi = vec3<f32>(0.5 + ox + hw, 0.5 + oy + hd, fz + sz.w);
      test_solid_box(o, d, just_crossed, inside_xy, back_n, lo, hi, SURF_PROP, u32(pi), 0u, &res);
    }
  }

  // Optional alpha-tested upright billboard sprites: only this cell's run of the sorted list
  if (check_sprites && !res.hit_entry && sprite_count > 0u) {
    let sc = min(sprite_count, u32(MAX_SPRITES));
    let dir_xy_len2 = dot(d.xy, d.xy);
    if (dir_xy_len2 > 1.0e-8) {
      let fwd_xy = normalize(d.xy);
      let right_xy = vec2<f32>(fwd_xy.y, -fwd_xy.x) * select(1.0, -1.0, mirrored);
      for (var si: u32 = sprite_lower_bound(cell_idx, sc); si < sc; si = si + 1u) {
        let sp = sprites[si];
        if (sp.ids.x != cell_idx) { break; }
        let near_skip = bitcast<f32>(sp.ids.w);
        let denom = dot(d.xy, fwd_xy);
        let ts = dot(sp.pos.xy - o.xy, fwd_xy) / denom;
        if (ts <= 0.0 || ts >= res.best_t || (t_total + ts) < near_skip) { continue; }
        if (sprite_owner(sp) == view_player && (t_total + ts) < 0.6) { continue; }
        let hp = o + d * ts;
        let dz = hp.z - sp.pos.z;
        if (dz < 0.0 || dz > sp.pos.w) { continue; }
        let lat = dot(hp.xy - sp.pos.xy, right_xy);
        let hw = max(sp.shape.x, 1.0e-4);
        if (abs(lat) > hw) { continue; }

        let u_sp = clamp(0.5 + 0.5 * (lat / hw), 0.0, 0.999);
        let v_sp = clamp(1.0 - dz / max(sp.pos.w, 1.0e-4), 0.0, 0.999);
        let sp_fwd = vec2<f32>(cos(sp.shape.y), sin(sp.shape.y));
        let face_dot = dot(sp_fwd, -fwd_xy);
        let facing: u32 = select(select(1u, 2u, face_dot < -0.5), 0u, face_dot > 0.5);
        let texel = textureLoad(t_sprite_atlas, sprite_atlas_texel(sprite_kind(sp), facing, sprite_frame(sp), u_sp, v_sp), 0);
        if (texel.a * sp.shape.w > 0.5) {
          res.best_t = ts;
          res.hit_inside = true;
          res.surf = SURF_SPRITE;
          // Sprite payload (see gbuffer.wgsl): 16-bit index = index | (extra >> 10) << 8.
          res.index = si & 0xFFu;
          res.part = u32(clamp(u_sp * 255.0, 0.0, 255.0));
          res.extra = u32(clamp(v_sp * 255.0, 0.0, 255.0)) | (facing << 8u) | (((si >> 8u) & 0xFFu) << 10u);
          res.n = vec3<f32>(-fwd_xy.x, -fwd_xy.y, 0.0);
        }
      }
    }
  }

  return res;
}
