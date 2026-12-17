// Light-pass shared structs, bindings 0-19, PrimarySurface / PrimaryHit contracts, and utility helpers.
// Frozen after stage 0. Must not reference any symbol from manifold_assets::materials_wgsl().

struct RenderUniforms {
  cam_pos_tan: vec4<f32>,
  cam_fwd_aspect: vec4<f32>,
  cam_right_jx: vec4<f32>,
  cam_up_jy: vec4<f32>,
  prev_pos_tan: vec4<f32>,
  prev_fwd_aspect: vec4<f32>,
  prev_right: vec4<f32>,
  prev_up_valid: vec4<f32>,
  res_info: vec4<f32>,
  counts: vec4<u32>,
  mode_flags: vec4<u32>,
  fog_info: vec4<f32>,
  light_time: vec4<f32>,
  sky_zenith: vec4<f32>,
  sky_horizon: vec4<f32>,
  sun_dir: vec4<f32>,
  sun_color: vec4<f32>,
  // x = decal kinds in `decal_rects` (with NONE), y = placed decals after them, zw unused
  vfx_counts: vec4<u32>,
  view_player: vec4<u32>,
  // rgb = flashlight colour (linear), w = flashlight candela (physical shading)
  flash_color_cd: vec4<f32>,
}

struct AtlasRectGpu {
  uv: vec4<f32>,
  placement: vec4<f32>,
}

// One 64-byte record of the decal buffer (`decal_rects`, binding 11). First the decal table,
// `u.vfx_counts.x` entries (one per decal id): ids.x = wet (0/1), b = atlas UV rect, c = floor
// placement (u0, u1, v0, v1), d = (emissive strength, wet tint, 0, 0). Then `u.vfx_counts.y`
// placed decals sorted by cell: ids = (cell, surface code | decal id << 8, 0, 0), b = (centre u,
// centre v, half width, half height), c = (cos rotation, sin rotation, 0, 0), d = tint rgb +
// opacity (`Renderer::upload_placed_decals`).
struct DecalRecord {
  ids: vec4<u32>,
  b: vec4<f32>,
  c: vec4<f32>,
  d: vec4<f32>,
}

const MAX_GPU_DYN_LIGHTS: u32 = 4096u;
const LIGHT_SHAPE_POINT: u32 = 0u;
const LIGHT_SHAPE_SPHERE: u32 = 1u;
const LIGHT_SHAPE_RECT: u32 = 2u;
const LIGHT_SHAPE_DISC: u32 = 3u;
const LIGHT_FLAG_SHAPE_MASK: u32 = 7u;
const LIGHT_FLAG_TWO_SIDED: u32 = 8u;
const LIGHT_FLAG_CASTS_SHADOW: u32 = 16u;
const LIGHT_FLAG_SAMPLED_EMITTER: u32 = 32u;
const LIGHT_FLAG_PHYSICAL_CD: u32 = 64u;
const LIGHT_FLAG_REACTIVE: u32 = 128u;
const LIGHT_FLAG_PROFILE_SHIFT: u32 = 8u;
const LIGHT_FLAG_PROFILE_MASK: u32 = 0xFFFFu;

struct GpuDynamicLight {
  // xyz = light position in target cell's chart, w = reach radius in cells
  pos_radius: vec4<f32>,
  // rgb = color (sRGB for stylised, linear for physical candela), w = intensity (stylised units or candela)
  color_intensity: vec4<f32>,
  // xyz = normalized spotlight / emitter normal direction in target cell's chart, w = spot outer cos (<= 0 = none)
  spot_dir_cos: vec4<f32>,
  // x = target cell_id, y = LIGHT_FLAG_* | (profile_id << 8), z = source_id / flicker_seed, w = pad
  cell_flags: vec4<u32>,
  // xyz = unit tangent u in target cell's chart, w = half_width / sphere or disc radius in cells
  axis_u_half: vec4<f32>,
  // xyz = unit tangent v in target cell's chart, w = half_height in cells
  axis_v_half: vec4<f32>,
}

struct CustomPbrSlots {
  // per material id 0..255 (game ids 128..254 included), 4 per vec4; each entry is a 32-bit
  // tex_layer word (00 = 256, 10 = 1024, 11 = 2048; NO_MESH_TEX = none); albedo = word,
  // normal = word + 1, ORM = word + 2 in the same mesh texture array class (R46).
  slots: array<vec4<u32>, 64>,
  // rgb = linear emissive colour x strength (masked per texel by the ORM alpha), a = 1 when overridden
  emissive: array<vec4<f32>, 256>,
  // x = image size in cells (scale); y = normal convention, 0 = DirectX (green down, -Y; the engine's
  // own maps and the default), 1 = OpenGL (+Y) (R18a); z = image upright, 0 = today's orientation,
  // 1 = upright (R18a); w = image drift along u in image repeats per second (0 = still; #130).
  params: array<vec4<f32>, 256>,
  // x = world-UV scale in cells (0 = off, R19b); y = macro strength in 0..1 plus 2 * the 8-bit macro
  // hue (slot_macro unpacks it; without hue it is the strength itself, R19b); z = stochastic tiling
  // strength in 0..1 (0 = off; world-UV slots only); w = image drift along v in image repeats per
  // second (any overridden slot).
  params2: array<vec4<f32>, 256>,
  // rgb = mean linear base colour (exact sRGB EOTF), a = mean roughness (R24a1).
  mean: array<vec4<f32>, 256>,
}

// 64-byte mesh material record (`manifold_assets::GpuMeshMaterial`, filled by R11b).
struct GpuMeshMaterial {
  layers: vec4<u32>,
  emissive: vec4<f32>,
  params: vec4<f32>,
  flags: vec4<u32>,
}

struct MeshMaterials {
  m: array<GpuMeshMaterial, 1024>,
}

const MESH_MATERIAL_COUNT: u32 = 1024u;
const NO_MESH_MATERIAL: u32 = 0u;
const MESH_MAT_AUTHORED: u32 = 1u;
const MESH_MAT_THIN: u32 = 2u;
const MESH_MAT_DOUBLE_SIDED: u32 = 4u;
const MESH_MAT_TRANSMISSIVE: u32 = 8u;
const MESH_MAT_GRAIN_OFF: u32 = 16u;
const MESH_MAT_GRAIN_ON: u32 = 32u;
const MESH_MAT_NORMAL_GREEN_DOWN: u32 = 64u;
const MESH_MAT_SAMPLED_EMITTER: u32 = 128u;
const MESH_MAT_SUBSURFACE_SHIFT: u32 = 8u;
const MESH_MAT_TRANSLUCENT_FOLIAGE: u32 = 2048u;
const MESH_MAT_TRANSMISSION_SHIFT: u32 = 0u;
const MESH_MAT_TRANSLUCENCY_SHIFT: u32 = 8u;
const MESH_MAT_ALPHA_CUTOFF_SHIFT: u32 = 16u;

struct LightAcc {
  diff: vec3<f32>,
  spec: vec3<f32>,
}

// What primary shading produces. Stylised code fills albedo .. metallic and flag bit 0;
// physical code and stage A fill the rest.
struct PrimarySurface {
  albedo: vec3<f32>,    // sRGB-encoded albedo (decoded in resolve)
  rough: f32,
  emissive: vec3<f32>,  // stylised emission units
  gloss: f32,           // planar-mirror marker
  shade_n: vec3<f32>,   // shading normal, hit chart
  metallic: f32,
  emission: vec4<f32>,  // rgb cd/m2 when a = 1; a = 0: derived from `emissive`
  occlusion: f32,       // material occlusion for indirect light only; 1 = none
  flags: u32,           // PS_FLAG_* and the class in bits 4-6
  material: u32,        // mesh material id (GpuMeshTri.material bits 16-25) or cell material id
}

const PS_FLAG_VIEW_MODEL: u32 = 1u;
const PS_FLAG_SAMPLED_EMITTER: u32 = 2u;
const PS_FLAG_AUTHORED: u32 = 4u;
// Reserved, never set: every mesh triangle is shaded from both sides (`mesh_shading_normal`), and
// two-sided sheets are marked per triangle for the probes (`TRI_FLAG_DOUBLE_SIDED` in `march.wgsl`).
const PS_FLAG_TWO_SIDED: u32 = 8u;
const PS_CLASS_SHIFT: u32 = 4u;
const PS_CLASS_MASK: u32 = 7u;
const PS_FLAG_SMOOTH_FLOOR: u32 = 128u;
const SURFACE_CLASS_OPAQUE: u32 = 0u;
const SURFACE_CLASS_THIN_GLASS: u32 = 1u;
const SURFACE_CLASS_SOLID_GLASS: u32 = 2u;
const SURFACE_CLASS_WATER: u32 = 3u;
const SURFACE_CLASS_FOLIAGE: u32 = 4u;
// A mesh material with a subsurface class (skin, wax, marble) and no transmission or
// translucency: its diffuse response is `subsurface_response` (physical shading).
const SURFACE_CLASS_SUBSURFACE: u32 = 5u;

// Return codes for `phys_resolve_step` (shared by `light.wgsl` and `light_styl.wgsl` / `light_phys_jobs.wgsl`).
const PHYS_STEP_ADVANCE: u32 = 0u;
const PHYS_STEP_DONE: u32 = 1u;
const PHYS_STEP_CONTINUE: u32 = 2u;

// The decoded G-buffer hit a primary-shading function reads (built once in fs_light).
struct PrimaryHit {
  pos: vec3<f32>,          // hit_pos (hit chart)
  t: f32,                  // hit_t
  geom_n: vec3<f32>,       // decode_oct_normal(nm.xy)
  footprint: f32,          // max(hit_t * tan * 2 / rh, 0.0015) (grain band)
  primary_dir: vec3<f32>,  // camera chart
  tex_footprint: f32,      // hit_t * tan * 2 / rh (unfloored, texture LOD)
  cell: u32,
  surf: u32,
  index: u32,              // hit_index
  part: u32,               // hit_part
  extra: u32,              // hit_extra
  rot_code: u32,           // (ids.x >> 22u) & 3u
  view_flip: bool,         // hit_mirrored != camera mirror ((u.mode_flags.w & 1u) != 0u)
  mirrored: bool,          // hit_mirrored
}

fn primary_surface_default(geom_n: vec3<f32>) -> PrimarySurface {
  var ps: PrimarySurface;
  ps.albedo = vec3<f32>(0.5);
  ps.rough = 0.8;
  ps.emissive = vec3<f32>(0.0);
  ps.gloss = 0.04;
  ps.shade_n = geom_n;
  ps.metallic = 0.0;
  ps.emission = vec4<f32>(0.0);
  ps.occlusion = 1.0;
  ps.flags = 0u;
  ps.material = 0u;
  return ps;
}

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> sprites: array<Sprite>;
@group(0) @binding(3) var t_sprite_atlas: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> mesh_nodes: array<GpuBvhNode>;
@group(0) @binding(5) var<storage, read> mesh_tris: array<GpuMeshTri>;
@group(0) @binding(6) var<storage, read> mesh_insts: array<GpuMeshInst>;
@group(0) @binding(7) var t_mesh_tex: texture_2d_array<f32>;
@group(0) @binding(8) var t_decor_atlas: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> decor_rects: array<AtlasRectGpu>;
@group(0) @binding(10) var t_decal_atlas: texture_2d<f32>;
@group(0) @binding(11) var<storage, read> decal_rects: array<DecalRecord>;
@group(0) @binding(12) var t_g_pos_t: texture_2d<f32>;
@group(0) @binding(13) var t_g_ids: texture_2d<u32>;
@group(0) @binding(14) var t_g_norm_mot: texture_2d<f32>;
@group(0) @binding(15) var<storage, read> dyn_lights: array<GpuDynamicLight>;
@group(0) @binding(17) var<uniform> custom_pbr_slots: CustomPbrSlots;
// Repeat + trilinear sampler for mesh base-colour textures (primary hits only, outside the ray walk).
@group(0) @binding(18) var s_mesh_tex: sampler;
// Large (1024x1024) mesh texture layers, for triangles whose tex_layer has MESH_TEX_LARGE_BIT.
@group(0) @binding(19) var t_mesh_tex_large: texture_2d_array<f32>;
// Huge (2048x2048) mesh texture layers (R13c).
@group(0) @binding(22) var t_mesh_tex_huge: texture_2d_array<f32>;
// Mesh material table, 1,024 entries (R11b).
@group(0) @binding(23) var<uniform> mesh_materials: MeshMaterials;
// Per-cell mesh instance run table (R40).
@group(0) @binding(29) var t_cell_runs: texture_2d<u32>;

// Unpack 16-bit source cell id and 16-bit luminaire profile id from `Cell.light_src[k]`.
fn light_src_cell(raw: u32) -> u32 {
  return raw & 0xFFFFu;
}

fn light_src_profile(raw: u32) -> u32 {
  return (raw >> 16u) & 0xFFFFu;
}

// First index in `[0, count)` of `dyn_lights` whose `cell_flags.x >= cell` (`dyn_lights` is sorted by cell).
fn dyn_light_lower_bound(cell: u32, count: u32) -> u32 {
  var lo: u32 = 0u;
  var hi: u32 = count;
  for (var it: u32 = 0u; it < 16u; it = it + 1u) {
    if (lo >= hi) { break; }
    let mid = lo + (hi - lo) / 2u;
    if (dyn_lights[mid].cell_flags.x < cell) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// First index in the placed-decal range `[first, first + count)` of `decal_rects` whose cell is
// >= `cell` (the range is sorted by cell).
fn placed_decal_lower_bound(cell: u32, first: u32, count: u32) -> u32 {
  var lo = first;
  var hi = first + count;
  for (var it: u32 = 0u; it < 32u; it = it + 1u) {
    if (lo >= hi) { break; }
    let mid = lo + (hi - lo) / 2u;
    if (decal_rects[mid].ids.x < cell) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

fn decode_oct_normal(p: vec2<f32>) -> vec3<f32> {
  let nz = 1.0 - abs(p.x) - abs(p.y);
  var n = vec3<f32>(p.x, p.y, nz);
  if (nz < 0.0) {
    n.x = (1.0 - abs(p.y)) * select(-1.0, 1.0, p.x >= 0.0);
    n.y = (1.0 - abs(p.x)) * select(-1.0, 1.0, p.y >= 0.0);
  }
  return normalize(n);
}

fn light_flicker_level(light_kind: u32, cell_id: u32, time: f32) -> f32 {
  if (light_kind == LIGHT_ON) {
    return 1.0;
  }
  if (light_kind == LIGHT_FLICKER) {
    let tick = u32(floor(time * 22.0));
    let h = hash_f32(cell_id * 31u + 7u, tick);
    let slow = 0.75 + 0.25 * sin(time * 7.3 + f32(cell_id));
    return select(0.12, slow, h > 0.24);
  }
  return 0.0;
}

// Primary ray direction `d` (camera chart) in the hit cell's chart, using the portal rotation and
// mirror the G-buffer recorded (the same transform the lighting's incident direction uses).
fn dir_in_hit_chart(d: vec3<f32>, rot_code: u32, flip_x: bool) -> vec3<f32> {
  var xy = d.xy;
  if (flip_x) { xy.x = -xy.x; }
  if (rot_code == 1u) {
    xy = vec2<f32>(-xy.y, xy.x);
  } else if (rot_code == 2u) {
    xy = -xy;
  } else if (rot_code == 3u) {
    xy = vec2<f32>(xy.y, -xy.x);
  }
  return vec3<f32>(xy, d.z);
}

fn cosine_hemisphere(n: vec3<f32>, r1: f32, r2: f32) -> vec3<f32> {
  let phi = TAU * r1;
  let cos_theta = sqrt(clamp(1.0 - r2, 0.0, 1.0));
  let sin_theta = sqrt(clamp(r2, 0.0, 1.0));
  let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.9);
  let t = normalize(cross(up_ref, n));
  let b = cross(n, t);
  return normalize(t * (cos(phi) * sin_theta) + b * (sin(phi) * sin_theta) + n * cos_theta);
}

// Walk-cost view: the light loop's per-pixel iteration and cut-short counters (`DebugView::WalkCost`).
struct WalkCostCounts {
  total: u32,              // loop iterations started
  last_job: u32,           // the job of the last walking iteration
  cut: u32,                // bit j: job j cut short (cap or loop bound)
  exhausted: u32,          // 1: the loop used all its iterations without running out of jobs
  done: u32,               // 1: the loop left through "no job left" (so `total == bound` is not exhaustion)
  job: array<u32, 10>,     // iterations per job
}

fn walk_cost_half(n: u32) -> f32 {
  return f32(min(n, 2047u));
}

fn walk_cost_byte(n: u32) -> f32 {
  return f32(n & 255u) / 255.0;
}
