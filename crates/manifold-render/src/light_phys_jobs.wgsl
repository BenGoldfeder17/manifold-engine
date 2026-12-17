// Physical per-pixel state and job dispatcher hooks (`PhysPixel`, jobs 0-9, caps, valid bits,
// two compact pending-hit slots, and 4-target + sun_term stores).

const PHYS_OUTCOME_LIT: u32 = 0u;
const PHYS_OUTCOME_SHADOWED: u32 = 1u;
const PHYS_OUTCOME_HIT: u32 = 2u;
const PHYS_OUTCOME_ESCAPED: u32 = 3u;
const PHYS_OUTCOME_CUT: u32 = 4u;
const TRANS_EPS: f32 = 0.0005;
// Thin transmissive surfaces a camera-visible transmission ray crosses straight through,
// counting the one it started on (stacked or crossed glass and flame cards); the next
// transmissive surface after that is shaded as an opaque one.
const TRANS_MAX_THIN_LAYERS: u32 = 6u;
// Scale factor for packing reflection/transmission/shadow throughput in [0, 4] into 16-bit unorm.
const TP_PACK_SCALE: f32 = 0.25;
const TP_UNPACK_SCALE: f32 = 4.0;

// `PhysPixel.hit_meta` bit layout:
//   bits  0-15: primary cell id (0..65535)
//   bits 16-17: primary portal quarter-turn code (0..3)
//   bit     18: primary hit mirrored
//   bits 19-28: primary material id (0..1023)
//   bit     29: is_mirror (gloss > MIRROR_GLOSS && rough <= ROUGH_MIN)
//   bit     30: glass with a valid mesh material, at any roughness (the name is historical): its
//               reflection ray is the mirror direction weighted by Fresnel, never a random
//               GGX sample, and sampled emitters reach it through that ray
//   bit     31: is_view_model (PS_FLAG_VIEW_MODEL)
const PP_META_MIRRORED: u32 = 1u << 18u;
const PP_META_IS_MIRROR: u32 = 1u << 29u;
const PP_META_SMOOTH_GLASS: u32 = 1u << 30u;
const PP_META_VIEW_MODEL: u32 = 1u << 31u;

// `PhysPixel.state_bits` bit layout:
//   bits  0- 2: primary surface class (SURFACE_CLASS_*)
//   bit      3: direct_valid
//   bit      4: indirect_valid
//   bit      5: light_reactive
//   bit      6: ray_mirrored
//   bit      7: med_inside (shared by active shadow or transmission job)
//   bits  8-11: order_i (0..PHYS_ORDER_LEN)
//   bits 12-15: active job id (0..9, 15 = JOB_NONE)
//   bits 16-19: ray_count (shadow crossings / refl bounces / trans ifaces)
//   bits 20-23: job_light_flags (LLS_FLAG_*)
//   bits 24-25: ray_basis cardinal index (0=(1,0), 1=(0,1), 2=(-1,0), 3=(0,-1))
const PP_STATE_DIRECT_VALID: u32 = 1u << 3u;
const PP_STATE_INDIRECT_VALID: u32 = 1u << 4u;
const PP_STATE_LIGHT_REACTIVE: u32 = 1u << 5u;
const PP_STATE_RAY_MIRRORED: u32 = 1u << 6u;
const PP_STATE_MED_INSIDE: u32 = 1u << 7u;
const PP_JOB_NONE_NIBBLE: u32 = 15u;

// Compact pending-hit slot stored inside `PhysPixel` (11 scalars vs 20 in `PendingHit`).
// Uses only baseline WGSL integer/unorm/snorm packing (zero float16 capability required).
struct CompactSlot {
  pos_xy: u32,      // pack2x16unorm(clamp(pos.xy * 0.5 + 0.25, 0, 1))
  pos_z: f32,
  t: f32,
  n_oct: u32,       // pack2x16snorm(oct_encode_n(n))
  dir_oct: u32,     // pack2x16snorm(oct_encode_n(dir))
  packed_meta: u32, // bits 0-15 cell, 16-19 surf, 20-23 mirrored flags, 24-25 SLOT_*
  index: u32,
  extra: u32,
  tp_xy: u32,       // pack2x16unorm(clamp(throughput.xy * 0.25, 0, 1))
  tp_z_cone: u32,   // bits 0-15: unorm16(throughput.z * 0.25), bits 16-31: binary16(cone)
  sun_vis: f32,
}

struct PhysPixel {
  ip_packed: u32,
  shade_n_oct: u32,
  view_dir_oct: u32,
  albedo_rough: u32,     // pack4x8unorm(vec4(s.albedo, s.rough))
  mat_base_xy: u32,      // pack2x16unorm(mat.base.xy)
  mat_base_z_rough: u32, // pack2x16unorm(vec2(mat.base.z, mat.rough))
  mat_f0_xy: u32,        // pack2x16unorm(mat.f0.xy)
  mat_f0_z_kd_x: u32,    // pack2x16unorm(vec2(mat.f0.z, mat.kd.x))
  mat_kd_yz: u32,        // pack2x16unorm(mat.kd.yz)
  occ_gi_pad: u32,       // pack2x16unorm(vec2(s.occlusion, line_see_through(h)))
  hit_meta: u32,
  state_bits: u32,
  seed: u32,
  iters: u32,            // bits 0-15: active job iteration count; bits 16-31: per-pixel job_cap
  job_weight: vec3<f32>, // shared by JOB_SUN (sun_c) and JOB_LIGHT0/1 (light weight)
  job_dir_or_ior: u32,   // oct_snorm(job_ldir) during JOB_LIGHT0/1; bitcast<u32>(ior) during JOB_TRANSMIT
  ray_tp_xy: u32,        // pack2x16unorm(clamp(ray_tp.xy * 0.25, 0, 1))
  ray_tp_z: u32,         // pack2x16unorm(vec2(clamp(ray_tp.z * 0.25, 0, 1), 0.0))
  med_sigma: vec3<f32>,  // shared by active shadow or transmission job
  med_enter_t: f32,      // shared by active shadow or transmission job
  slot_a: CompactSlot,
  slot_b: CompactSlot,
  diff: vec3<f32>,
  spec: vec3<f32>,
  aux: vec3<f32>,
  gi_dir_oct: u32,
}

fn pack_cell_xy(xy: vec2<f32>) -> u32 {
  return pack2x16unorm(clamp(xy * 0.5 + vec2<f32>(0.25), vec2<f32>(0.0), vec2<f32>(1.0)));
}

fn unpack_cell_xy(p: u32) -> vec2<f32> {
  return unpack2x16unorm(p) * 2.0 - vec2<f32>(0.5);
}

fn pack_tp_z_cone(tp_z: f32, cone: f32) -> u32 {
  let tz_u16 = u32(clamp(round(clamp(tp_z * TP_PACK_SCALE, 0.0, 1.0) * 65535.0), 0.0, 65535.0));
  return tz_u16 | (pack_pending_state(0u, cone) & 0xFFFF0000u);
}

fn empty_compact_slot() -> CompactSlot {
  var cs: CompactSlot;
  cs.packed_meta = SLOT_EMPTY << 24u;
  cs.sun_vis = -1.0;
  return cs;
}

fn slot_state(cs: CompactSlot) -> u32 {
  return (cs.packed_meta >> 24u) & 3u;
}

fn slot_cell(cs: CompactSlot) -> u32 {
  return cs.packed_meta & 0xFFFFu;
}

fn slot_mirrored(cs: CompactSlot) -> u32 {
  return (cs.packed_meta >> 20u) & 0xFu;
}

fn slot_pos(cs: CompactSlot) -> vec3<f32> {
  let xy = unpack_cell_xy(cs.pos_xy);
  return vec3<f32>(xy.x, xy.y, cs.pos_z);
}

fn unpack_slot(cs: CompactSlot) -> PendingHit {
  let tp0 = unpack2x16unorm(cs.tp_xy) * TP_UNPACK_SCALE;
  let tp_z = f32(cs.tp_z_cone & 0xFFFFu) * (TP_UNPACK_SCALE / 65535.0);
  let xy = unpack_cell_xy(cs.pos_xy);
  var h: PendingHit;
  h.pos = vec3<f32>(xy.x, xy.y, cs.pos_z);
  h.t = cs.t;
  h.n = decode_oct_normal(unpack2x16snorm(cs.n_oct));
  h.cell = cs.packed_meta & 0xFFFFu;
  h.dir = decode_oct_normal(unpack2x16snorm(cs.dir_oct));
  h.surf = (cs.packed_meta >> 16u) & 0xFu;
  h.throughput = vec3<f32>(tp0.x, tp0.y, tp_z);
  h.index = cs.index;
  h.extra = cs.extra;
  h.state = ((cs.packed_meta >> 24u) & 3u) | (cs.tp_z_cone & 0xFFFF0000u);
  h.mirrored = (cs.packed_meta >> 20u) & 0xFu;
  h.sun_vis = cs.sun_vis;
  return h;
}

fn pp_ip(pp: ptr<function, PhysPixel>) -> vec2<i32> {
  let p = (*pp).ip_packed;
  return vec2<i32>(i32(p & 0xFFFFu), i32(p >> 16u));
}

fn pp_cell(pp: ptr<function, PhysPixel>) -> u32 {
  return (*pp).hit_meta & 0xFFFFu;
}

fn pp_rot_code(pp: ptr<function, PhysPixel>) -> u32 {
  return ((*pp).hit_meta >> 16u) & 3u;
}

fn pp_mirrored(pp: ptr<function, PhysPixel>) -> bool {
  return ((*pp).hit_meta & PP_META_MIRRORED) != 0u;
}

fn pp_material(pp: ptr<function, PhysPixel>) -> u32 {
  return ((*pp).hit_meta >> 19u) & 0x3FFu;
}

fn pp_surf_class(pp: ptr<function, PhysPixel>) -> u32 {
  return (*pp).state_bits & 7u;
}

fn pp_order_i(pp: ptr<function, PhysPixel>) -> u32 {
  return ((*pp).state_bits >> 8u) & 0xFu;
}

fn pp_set_order_i(pp: ptr<function, PhysPixel>, v: u32) {
  (*pp).state_bits = ((*pp).state_bits & ~(0xFu << 8u)) | ((v & 0xFu) << 8u);
}

fn pp_job(pp: ptr<function, PhysPixel>) -> u32 {
  let j = ((*pp).state_bits >> 12u) & 0xFu;
  return select(j, JOB_NONE, j == PP_JOB_NONE_NIBBLE);
}

fn pp_set_job(pp: ptr<function, PhysPixel>, j: u32) {
  let nib = select(j & 0xFu, PP_JOB_NONE_NIBBLE, j == JOB_NONE);
  (*pp).state_bits = ((*pp).state_bits & ~(0xFu << 12u)) | (nib << 12u);
}

fn pp_ray_count(pp: ptr<function, PhysPixel>) -> u32 {
  return ((*pp).state_bits >> 16u) & 0xFu;
}

fn pp_set_ray_count(pp: ptr<function, PhysPixel>, v: u32) {
  (*pp).state_bits = ((*pp).state_bits & ~(0xFu << 16u)) | ((v & 0xFu) << 16u);
}

fn pp_light_flags(pp: ptr<function, PhysPixel>) -> u32 {
  return ((*pp).state_bits >> 20u) & 0xFu;
}

fn pp_set_light_flags(pp: ptr<function, PhysPixel>, v: u32) {
  (*pp).state_bits = ((*pp).state_bits & ~(0xFu << 20u)) | ((v & 0xFu) << 20u);
}

fn encode_basis(b: vec2<f32>) -> u32 {
  var c = 0u;
  if (b.y > 0.5) { c = 1u; }
  else if (b.x < -0.5) { c = 2u; }
  else if (b.y < -0.5) { c = 3u; }
  return c;
}

fn decode_basis(c: u32) -> vec2<f32> {
  var r = vec2<f32>(1.0, 0.0);
  if (c == 1u) { r = vec2<f32>(0.0, 1.0); }
  else if (c == 2u) { r = vec2<f32>(-1.0, 0.0); }
  else if (c == 3u) { r = vec2<f32>(0.0, -1.0); }
  return r;
}

fn pp_ray_basis(pp: ptr<function, PhysPixel>) -> vec2<f32> {
  return decode_basis(((*pp).state_bits >> 24u) & 3u);
}

fn pp_set_ray_basis(pp: ptr<function, PhysPixel>, b: vec2<f32>) {
  (*pp).state_bits = ((*pp).state_bits & ~(3u << 24u)) | (encode_basis(b) << 24u);
}

fn pp_set_flag(pp: ptr<function, PhysPixel>, mask: u32, on: bool) {
  (*pp).state_bits = select((*pp).state_bits & ~mask, (*pp).state_bits | mask, on);
}

fn pp_mat_base(pp: ptr<function, PhysPixel>) -> vec3<f32> {
  let xy = unpack2x16unorm((*pp).mat_base_xy);
  let zr = unpack2x16unorm((*pp).mat_base_z_rough);
  return vec3<f32>(xy.x, xy.y, zr.x);
}

fn pp_mat_rough(pp: ptr<function, PhysPixel>) -> f32 {
  return unpack2x16unorm((*pp).mat_base_z_rough).y;
}

fn pp_mat_f0(pp: ptr<function, PhysPixel>) -> vec3<f32> {
  let xy = unpack2x16unorm((*pp).mat_f0_xy);
  let zk = unpack2x16unorm((*pp).mat_f0_z_kd_x);
  return vec3<f32>(xy.x, xy.y, zk.x);
}

fn pp_mat_kd(pp: ptr<function, PhysPixel>) -> vec3<f32> {
  let zk = unpack2x16unorm((*pp).mat_f0_z_kd_x);
  let yz = unpack2x16unorm((*pp).mat_kd_yz);
  return vec3<f32>(zk.y, yz.x, yz.y);
}

fn pp_ray_tp(pp: ptr<function, PhysPixel>) -> vec3<f32> {
  let xy = unpack2x16unorm((*pp).ray_tp_xy) * TP_UNPACK_SCALE;
  let z = unpack2x16unorm((*pp).ray_tp_z).x * TP_UNPACK_SCALE;
  return vec3<f32>(xy.x, xy.y, z);
}

fn pp_set_ray_tp(pp: ptr<function, PhysPixel>, tp: vec3<f32>) {
  let c = clamp(tp * TP_PACK_SCALE, vec3<f32>(0.0), vec3<f32>(1.0));
  (*pp).ray_tp_xy = pack2x16unorm(c.xy);
  (*pp).ray_tp_z = pack2x16unorm(vec2<f32>(c.z, 0.0));
}

fn phys_store_sun_term(pp: ptr<function, PhysPixel>, sun_rgb: vec3<f32>, vis: f32) {
  if (!WALK_COST) {
    let s = select(sun_rgb * (1.0 - pp_line_see(pp)), vec3<f32>(0.0), u.mode_flags.y == 11u);
    textureStore(sun_term, pp_ip(pp), vec4<f32>(f16_safe(s * env.exposure.x), vis));
  }
}

fn cell_may_have_local_lights(cell_id: u32) -> bool {
  if (((u.mode_flags.w >> 8u) & 0xFFFFu) != 0u) {
    return true;
  }
  if (cell_id >= u.counts.y) {
    return false;
  }
  let src = cells[cell_id].light_src;
  return (src[0] & src[1] & src[2] & src[3]) != NO_CELL;
}

// Fast-path RIS over baked ceiling-panel luminaires when no dynamic lights are present.
// Mathematically identical to `pick_local_light_ris` with `dyn_count == 0`, reading each
// source cell and light profile once per candidate instead of re-evaluating per helper call.
fn pick_baked_luminaire_ris(
  cell: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  xi: vec2<f32>,
  u_sel: f32,
  seed_sel: u32,
) -> LocalLightSample {
  let empty = LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false, 0u);
  if (cell >= u.counts.y) {
    return empty;
  }
  let c = cells[cell];
  let scene_tint = srgb_to_lin(u.light_time.rgb);
  let min_d2_m = MIN_LIGHT_DIST_M * MIN_LIGHT_DIST_M;
  let u_dith = fract(u_sel + (hash_f32(seed_sel, 99u) - 0.5) * (1.0 / 256.0));
  var sum_w = 0.0;
  var w_chosen = 0.0;
  var cand_count = 0u;
  var chosen_k = 0u;
  var chosen_src = NO_CELL;
  var chosen_prof_id = 0u;
  var chosen_rad = vec3<f32>(0.0);
  var chosen_flicker = false;

  for (var k: u32 = 0u; k < u32(LIGHTS_PER_CELL); k = k + 1u) {
    let raw = c.light_src[k];
    if (raw == NO_CELL) { continue; }
    let src = light_src_cell(raw);
    if (src >= u.counts.y) { continue; }
    let kind = cell_light(cells[src]);
    if (kind != LIGHT_ON && kind != LIGHT_FLICKER) { continue; }
    let flick = light_flicker_level(kind, src, u.light_time.w);
    if (flick <= 0.001) { continue; }

    let q_c = c.lights[k].xyz;
    let lv = q_c - pos;
    let d2_cells = dot(lv, lv);
    if (d2_cells < 1.0e-8) { continue; }
    let inv_d = inverseSqrt(d2_cells);
    let prof_id = light_src_profile(raw);
    let prof = light_profile_get(prof_id);
    let extent = length(prof.geom.xy) * 0.5;
    let plane_dist = dot(n, lv);
    if (plane_dist + extent <= 0.0) { continue; }

    let raw_cos = lv.z * inv_d;
    let two_sided = (prof.flags.x & LIGHT_PROFILE_FLAG_TWO_SIDED) != 0u;
    let emit_factor = select(max(raw_cos, 0.0), abs(raw_cos), two_sided);
    if (emit_factor <= 0.0) { continue; }

    var spot = 1.0;
    if (prof.geom.z > 0.01) {
      spot = smoothstep(prof.geom.z, min(prof.geom.z + 0.12, 0.999), raw_cos);
      if (spot <= 0.001) { continue; }
    }

    let tint = select(vec3<f32>(1.0), scene_tint, (prof.flags.x & LIGHT_PROFILE_FLAG_SCENE_TINT) != 0u);
    let rad = prof.radiance_lumens.rgb * tint * flick;
    let d2_m = max(d2_cells * (METRES_PER_CELL * METRES_PER_CELL), min_d2_m);
    let irr = rad * (prof.geom.w * emit_factor * spot / d2_m);
    let ndl_est = max(plane_dist * inv_d, 0.1 * clamp((plane_dist + extent) / max(extent, 1.0e-4), 0.0, 1.0));
    let w = max(phys_luminance(irr) * ndl_est, 0.0);
    if (w <= 0.0) { continue; }

    sum_w = sum_w + w;
    if (cand_count == 0u) {
      chosen_k = k;
      chosen_src = src;
      chosen_prof_id = prof_id;
      chosen_rad = rad;
      chosen_flicker = kind == LIGHT_FLICKER;
      w_chosen = w;
    } else {
      let r = select(hash_f32(seed_sel, cand_count), u_dith, cand_count == 1u);
      if (r * sum_w < w) {
        chosen_k = k;
        chosen_src = src;
        chosen_prof_id = prof_id;
        chosen_rad = rad;
        chosen_flicker = kind == LIGHT_FLICKER;
        w_chosen = w;
      }
    }
    cand_count = cand_count + 1u;
  }

  if (cand_count == 0u || w_chosen <= 0.0) {
    return empty;
  }
  let prof = light_profile_get(chosen_prof_id);
  let q = c.lights[chosen_k].xyz + vec3<f32>((xi.x - 0.5) * prof.geom.x, (xi.y - 0.5) * prof.geom.y, 0.0);
  let lv = q - pos;
  let d2_cells = dot(lv, lv);
  if (d2_cells <= 1.0e-8) {
    return empty;
  }
  let inv_d = inverseSqrt(d2_cells);
  let raw_cos = lv.z * inv_d;
  let two_sided = (prof.flags.x & LIGHT_PROFILE_FLAG_TWO_SIDED) != 0u;
  let emit_factor = select(max(raw_cos, 0.0), abs(raw_cos), two_sided);
  if (emit_factor <= 0.0) {
    return empty;
  }
  var spot = 1.0;
  if (prof.geom.z > 0.01) {
    spot = smoothstep(prof.geom.z, min(prof.geom.z + 0.12, 0.999), raw_cos);
    if (spot <= 0.001) {
      return empty;
    }
  }
  let d2_m = max(d2_cells * (METRES_PER_CELL * METRES_PER_CELL), min_d2_m);
  let irr = chosen_rad * (prof.geom.w * emit_factor * spot / d2_m);
  if (irr.x <= 0.0 && irr.y <= 0.0 && irr.z <= 0.0) {
    return empty;
  }
  var flags = LLS_FLAG_SAMPLED_EMITTER | select(0u, LLS_FLAG_STOCHASTIC, cand_count > 1u);
  if (chosen_flicker) {
    flags = flags | LLS_FLAG_REACTIVE;
  }
  return LocalLightSample(q, chosen_src, irr * (sum_w / w_chosen), true, flags);
}

fn phys_pick_local_light(
  cell: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  xi: vec2<f32>,
  u_sel: f32,
  seed_sel: u32,
  only_shadow_dyn: bool,
) -> LocalLightSample {
  if (((u.mode_flags.w >> 8u) & 0xFFFFu) == 0u) {
    return pick_baked_luminaire_ris(cell, pos, n, xi, u_sel, seed_sel);
  }
  return pick_local_light_ris(cell, pos, n, xi, u_sel, seed_sel, only_shadow_dyn);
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
  return blue_noise2(pp_ip(pp), u.mode_flags.z, dim);
}

fn phys_emission(s: PrimarySurface) -> vec3<f32> {
  return select(
    max(s.emissive, vec3<f32>(0.0)) * STYL_TO_NITS,
    max(s.emission.rgb, vec3<f32>(0.0)),
    s.emission.a > 0.5,
  );
}

// Thin-sheet diffuse transmission factor of the pixel's surface (`MeshMaterial::translucency`,
// 0..1): the share of the light reaching its far side that leaves this side diffusely. 0 for
// every surface that is not a translucent sheet.
fn pp_translucency(pp: ptr<function, PhysPixel>) -> f32 {
  if (pp_surf_class(pp) != SURFACE_CLASS_FOLIAGE) {
    return 0.0;
  }
  let mid = pp_material(pp);
  if (mid == 0u || mid >= MESH_MATERIAL_COUNT) {
    return 0.0;
  }
  return f32((mesh_materials.m[mid].flags.y >> MESH_MAT_TRANSLUCENCY_SHIFT) & 0xFFu) / 255.0;
}

// Adds light that came through a translucent sheet from its far side: `through` is the far side's
// irradiance over pi, already times the sheet's factor, so the pixel sends out `base * through`
// (the CPU reference's back lobe: base colour, no Fresnel or metallic loss). The diffuse target is
// multiplied by `kd` and the albedo when the frame is put together, so it gets `through / kd`; a
// channel whose `kd` is about 0 (metallic) takes the light as radiance in the specular target.
// The near side's light is scaled by `1 - translucency` where it is added, so a sheet never sends
// out more than it receives.
fn pp_add_through(pp: ptr<function, PhysPixel>, through: vec3<f32>) {
  let kd = pp_mat_kd(pp);
  let ok = kd > vec3<f32>(1.0e-3);
  (*pp).diff = (*pp).diff + select(vec3<f32>(0.0), through / max(kd, vec3<f32>(1.0e-3)), ok);
  (*pp).spec = (*pp).spec + select(through * pp_mat_base(pp), vec3<f32>(0.0), ok);
}

// The share of the pixel a line hit leaves uncovered (`manifold_assets::line`): a camera ray
// draws a line at least a pixel wide, so a thinner one covers `true radius / drawn radius` of it;
// `phys_finish_pixel` fills the rest with the light the probes hold behind the line. 0 for every
// other hit.
fn line_see_through(h: PrimaryHit) -> f32 {
  if (h.surf != SURF_MESH) {
    return 0.0;
  }
  let inst = mesh_insts[min(h.index | ((h.extra & 0xFFu) << 8u), max(u.counts.w, 1u) - 1u)];
  let tri_idx = inst.inst_info.w + (h.part | (((h.extra >> 8u) & 0x7FFu) << 8u));
  if ((mesh_tris[tri_idx].material & TRI_FLAG_LINE) == 0u) {
    return 0.0;
  }
  let seg = line_tri_segment(mesh_tris[tri_idx]);
  let drawn = line_drawn_radius(seg, h.tex_footprint * length(inst.c2l_row0.xyz));
  return clamp(1.0 - seg.r / max(drawn, 1.0e-30), 0.0, 1.0);
}

fn pp_line_see(pp: ptr<function, PhysPixel>) -> f32 {
  return unpack2x16unorm((*pp).occ_gi_pad).y;
}

// Subsurface class of the pixel's surface (`SubsurfaceClass`: 1 skin, 2 wax, 3 marble), 0 for
// every surface without one. Its diffuse response is `subsurface_response`.
fn pp_subsurface(pp: ptr<function, PhysPixel>) -> u32 {
  if (pp_surf_class(pp) != SURFACE_CLASS_SUBSURFACE) {
    return 0u;
  }
  let mid = pp_material(pp);
  if (mid == 0u || mid >= MESH_MATERIAL_COUNT) {
    return 0u;
  }
  return (mesh_materials.m[mid].flags.x >> MESH_MAT_SUBSURFACE_SHIFT) & 7u;
}

fn phys_sun_term(pp: ptr<function, PhysPixel>, s_dir: vec3<f32>) -> vec3<f32> {
  if (!sun_enabled() || s_dir.z <= 0.01) {
    return vec3<f32>(0.0);
  }
  let n = decode_oct_normal(unpack2x16snorm((*pp).shade_n_oct));
  let ndl = dot(n, s_dir);
  let base = pp_mat_base(pp);
  let e = sun_irradiance_rgb(env.sun_radiance);
  // A translucent sheet sends the share `trans` of the sun on its far side out of this side, and
  // reflects `1 - trans` of the sun on this side (as the CPU reference integrator).
  let trans = pp_translucency(pp);
  if (ndl <= 0.0) {
    if (trans > 0.0) {
      return e * (base * (trans * abs(ndl) / PI));
    }
    return vec3<f32>(0.0);
  }
  let view_dir = decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
  let f0 = pp_mat_f0(pp);
  let kd = pp_mat_kd(pp);
  let rough = pp_mat_rough(pp);
  let front = base * kd * (subsurface_response(ndl, pp_subsurface(pp)) / PI) + brdf_spec(n, view_dir, s_dir, f0, rough);
  return e * front * (1.0 - trans);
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
  if (dir_root.z < 0.0 && env.fog.w > 0.0) {
    let far_t = select(160.0, env.ranges.x, env.ranges.x > 0.0);
    sky_col = fog_apply(sky_col, dir_root, far_t, u.cam_pos_tan.z, 1.0);
  }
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
  pp.ip_packed = (u32(ip.x) & 0xFFFFu) | ((u32(ip.y) & 0xFFFFu) << 16u);
  pp.shade_n_oct = pack2x16snorm(oct_encode_n(s.shade_n));
  let inc_dir = normalize(dir_in_hit_chart(h.primary_dir, h.rot_code, h.view_flip));
  let view_dir = -inc_dir;
  pp.view_dir_oct = pack2x16snorm(oct_encode_n(view_dir));
  pp.albedo_rough = pack4x8unorm(vec4<f32>(s.albedo, s.rough));

  var mat = phys_mat_from(s.albedo, s.rough, s.metallic, s.gloss);
  let start_cls = (s.flags >> PS_CLASS_SHIFT) & PS_CLASS_MASK;
  let start_glass = start_cls == SURFACE_CLASS_THIN_GLASS || start_cls == SURFACE_CLASS_SOLID_GLASS;
  if (start_glass && s.material != 0u && s.material < MESH_MATERIAL_COUNT) {
    let gm = mesh_materials.m[s.material];
    let g_ior = select(1.5, gm.params.w, gm.params.w >= 1.0001);
    mat.f0 = vec3<f32>(ior_to_f0(g_ior));
    mat.kd = vec3<f32>(0.0);
  }
  pp.mat_base_xy = pack2x16unorm(clamp(mat.base.xy, vec2<f32>(0.0), vec2<f32>(1.0)));
  pp.mat_base_z_rough = pack2x16unorm(vec2<f32>(clamp(mat.base.z, 0.0, 1.0), clamp(mat.rough, 0.0, 1.0)));
  pp.mat_f0_xy = pack2x16unorm(clamp(mat.f0.xy, vec2<f32>(0.0), vec2<f32>(1.0)));
  pp.mat_f0_z_kd_x = pack2x16unorm(vec2<f32>(clamp(mat.f0.z, 0.0, 1.0), clamp(mat.kd.x, 0.0, 1.0)));
  pp.mat_kd_yz = pack2x16unorm(clamp(mat.kd.yz, vec2<f32>(0.0), vec2<f32>(1.0)));
  pp.occ_gi_pad = pack2x16unorm(vec2<f32>(clamp(s.occlusion, 0.0, 1.0), line_see_through(h)));

  let hit_vm = (s.flags & PS_FLAG_VIEW_MODEL) != 0u;
  let is_mirror = s.gloss > MIRROR_GLOSS && s.rough <= ROUGH_MIN;
  // Every glass pixel reflects deterministically. A random GGX reflection sample per frame is
  // never averaged on glass (glass is reactive: the upscaler keeps no history for it), so rough
  // glass used to sparkle; its roughness now blurs toward the probes in `phys_finish_pixel`.
  let is_smooth_glass = start_glass && s.material != 0u && s.material < MESH_MATERIAL_COUNT;
  pp.hit_meta = (h.cell & 0xFFFFu)
    | ((h.rot_code & 3u) << 16u)
    | select(0u, PP_META_MIRRORED, h.mirrored)
    | ((min(s.material, 1023u) & 0x3FFu) << 19u)
    | select(0u, PP_META_IS_MIRROR, is_mirror)
    | select(0u, PP_META_SMOOTH_GLASS, is_smooth_glass)
    | select(0u, PP_META_VIEW_MODEL, hit_vm);

  let basis_code = encode_basis(chart_basis(h.rot_code, h.view_flip));
  pp.state_bits = (start_cls & 7u)
    | PP_STATE_DIRECT_VALID
    | PP_STATE_INDIRECT_VALID
    | select(0u, PP_STATE_RAY_MIRRORED, h.mirrored)
    | (PP_JOB_NONE_NIBBLE << 12u)
    | (basis_code << 24u);

  pp.seed = pixel_seed;
  pp.iters = 0u;
  pp.job_weight = vec3<f32>(0.0);
  pp.job_dir_or_ior = 0u;
  pp.ray_tp_xy = pack2x16unorm(vec2<f32>(TP_PACK_SCALE, TP_PACK_SCALE));
  pp.ray_tp_z = pack2x16unorm(vec2<f32>(TP_PACK_SCALE, 0.0));
  pp.med_sigma = vec3<f32>(0.0);
  pp.med_enter_t = 0.0;
  pp.slot_a = empty_compact_slot();
  pp.slot_b = empty_compact_slot();
  pp.diff = vec3<f32>(0.0);
  pp.spec = vec3<f32>(0.0);
  pp.aux = phys_emission(s);
  pp.gi_dir_oct = 0u;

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

  let quality = u.mode_flags.x;
  let all_unshadowed = quality == 0u || hit_vm;
  // A translucent sheet also takes the unshadowed lights on its far side (diffuse only; the near
  // side's light is scaled by `1 - translucency`), and a subsurface material takes them with its
  // softer response.
  let near_trans = pp_translucency(&pp);
  let near_sss = pp_subsurface(&pp);
  if ((u.mode_flags.w & 0x00FFFF04u) != 0u) {
    var dyn_through = vec3<f32>(0.0);
    let dyn_acc = phys_dynamic_lights(
      h.cell, h.pos, s.shade_n, view_dir, h.primary_dir, mat.f0, mat.rough, h.t, all_unshadowed, near_trans, near_sss,
      select(0.0, VIEW_MODEL_MIN_LIGHT_DIST, hit_vm), &dyn_through,
    );
    pp.diff = pp.diff + dyn_acc.diff;
    pp.spec = pp.spec + dyn_acc.spec;
    pp_add_through(&pp, dyn_through);
  }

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
      let ndl_raw = dot(s.shade_n, l);
      let ndl = max(ndl_raw, 0.0);
      if (ndl > 0.0) {
        let e = luminaire_point_irradiance(src, prof_id, q, h.pos) * (1.0 - near_trans);
        pp.diff = pp.diff + e * (subsurface_response(ndl, near_sss) / PI);
        pp.spec = pp.spec + e * brdf_spec(s.shade_n, view_dir, l, mat.f0, mat.rough);
      } else if (near_trans > 0.0 && ndl_raw < 0.0) {
        let e = luminaire_point_irradiance(src, prof_id, q, h.pos);
        pp_add_through(&pp, e * (near_trans * -ndl_raw / PI));
      }
    }
    var sun_c = vec3<f32>(0.0);
    if (sun_enabled()) {
      let sun_hit = dir_root_to_chart(sun_root(), h.rot_code, h.mirrored);
      sun_c = phys_sun_term(&pp, sun_hit);
    }
    phys_store_sun_term(&pp, sun_c, select(0.0, 1.0, sun_runout_lit(h.cell)));
    pp_set_order_i(&pp, PHYS_ORDER_LEN);
  }

  return pp;
}

fn end_job(pp: ptr<function, PhysPixel>, outcome: u32) {
  let j = pp_job(pp);
  if (j == JOB_LIGHT0 || j == JOB_LIGHT1) {
    if (outcome == PHYS_OUTCOME_LIT) {
      let p = env.exposure.x;
      let w = (*pp).job_weight * pp_ray_tp(pp);
      let n = decode_oct_normal(unpack2x16snorm((*pp).shade_n_oct));
      let ldir = decode_oct_normal(unpack2x16snorm((*pp).job_dir_or_ior));
      // A light behind a translucent sheet (the job was started for its far side, its weight
      // already scaled by the sheet's factor): diffuse only.
      let ndl_raw = dot(n, ldir);
      let through = ndl_raw < 0.0 && pp_surf_class(pp) == SURFACE_CLASS_FOLIAGE;
      let ndl = select(max(ndl_raw, 0.0), -ndl_raw, through);
      let lflags = pp_light_flags(pp);
      let stoch = (lflags & LLS_FLAG_STOCHASTIC) != 0u;
      if (through) {
        pp_add_through(pp, scrub_nonfinite_pos(w * (ndl / PI)));
      } else {
        let d_add = w * (subsurface_response(ndl, pp_subsurface(pp)) / PI);
        (*pp).diff = (*pp).diff + scrub_nonfinite_pos(d_add);
      }
      let rough = pp_mat_rough(pp);
      // The highlight of a sampled emitter comes from this light sample on rough surfaces and
      // from the reflection ray on smooth ones and on glass (whose reflection ray is the mirror
      // direction at every roughness).
      let emitter_by_ray = rough < EMITTER_SPEC_SPLIT || ((*pp).hit_meta & PP_META_SMOOTH_GLASS) != 0u;
      if (!through && ((lflags & LLS_FLAG_SAMPLED_EMITTER) == 0u || !emitter_by_ray)) {
        let view_dir = decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
        let s_add = w * brdf_spec(n, view_dir, ldir, pp_mat_f0(pp), rough);
        (*pp).spec = (*pp).spec + select(scrub_nonfinite_pos(s_add), firefly_clamp(s_add, p), stoch);
      }
    } else if (outcome == PHYS_OUTCOME_CUT) {
      pp_set_flag(pp, PP_STATE_DIRECT_VALID, false);
    }
  } else if (j == JOB_SUN) {
    if (outcome == PHYS_OUTCOME_LIT) {
      phys_store_sun_term(pp, (*pp).job_weight * pp_ray_tp(pp), 1.0);
    } else if (outcome == PHYS_OUTCOME_SHADOWED) {
      phys_store_sun_term(pp, (*pp).job_weight, 0.0);
    } else if (outcome == PHYS_OUTCOME_CUT) {
      phys_store_sun_term(pp, (*pp).job_weight, -1.0);
    }
  } else if (j == JOB_REFLECT) {
    if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_a.packed_meta = ((*pp).slot_a.packed_meta & ~(3u << 24u)) | (SLOT_UNKNOWN << 24u);
    }
  } else if (j == JOB_SLOT_B || j == JOB_TRANSMIT) {
    if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_b.packed_meta = ((*pp).slot_b.packed_meta & ~(3u << 24u)) | (SLOT_UNKNOWN << 24u);
      pp_set_flag(pp, PP_STATE_INDIRECT_VALID, false);
    }
  } else if (j == JOB_SUN_A) {
    if (outcome == PHYS_OUTCOME_LIT) {
      (*pp).slot_a.sun_vis = clamp(phys_luminance(pp_ray_tp(pp)), 0.0, 1.0);
    } else if (outcome == PHYS_OUTCOME_SHADOWED) {
      (*pp).slot_a.sun_vis = 0.0;
    } else if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_a.sun_vis = -1.0;
    }
  } else if (j == JOB_SUN_B) {
    if (outcome == PHYS_OUTCOME_LIT) {
      (*pp).slot_b.sun_vis = clamp(phys_luminance(pp_ray_tp(pp)), 0.0, 1.0);
    } else if (outcome == PHYS_OUTCOME_SHADOWED) {
      (*pp).slot_b.sun_vis = 0.0;
    } else if (outcome == PHYS_OUTCOME_CUT) {
      (*pp).slot_b.sun_vis = -1.0;
    }
  }
  pp_set_job(pp, JOB_NONE);
}

fn phys_reset_shadow(pp: ptr<function, PhysPixel>) {
  (*pp).ray_tp_xy = pack2x16unorm(vec2<f32>(TP_PACK_SCALE, TP_PACK_SCALE));
  (*pp).ray_tp_z = pack2x16unorm(vec2<f32>(TP_PACK_SCALE, 0.0));
  (*pp).med_sigma = vec3<f32>(0.0);
  (*pp).med_enter_t = 0.0;
  pp_set_flag(pp, PP_STATE_MED_INSIDE, false);
  pp_set_ray_count(pp, 0u);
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
  let st = select(slot_state((*pp).slot_b), slot_state((*pp).slot_a), is_a);
  if (st != SLOT_HIT) {
    return false;
  }
  if (!sun_enabled()) {
    if (is_a) { (*pp).slot_a.sun_vis = 0.0; } else { (*pp).slot_b.sun_vis = 0.0; }
    return false;
  }
  let sn_oct = select((*pp).slot_b.n_oct, (*pp).slot_a.n_oct, is_a);
  let sd_oct = select((*pp).slot_b.dir_oct, (*pp).slot_a.dir_oct, is_a);
  let sn = decode_oct_normal(unpack2x16snorm(sn_oct));
  let sdir_hit = decode_oct_normal(unpack2x16snorm(sd_oct));
  let smir = select(slot_mirrored((*pp).slot_b), slot_mirrored((*pp).slot_a), is_a);
  let sc = vec2<u32>(smir & 1u, (smir >> 1u) & 3u);
  let slot_m = sc.x != 0u;
  var n_f = select(sn, -sn, (dot(sn, sdir_hit) > 0.0));
  let s_dir = dir_root_to_chart(sun_root(), sc.y, slot_m);
  // The slot hit's surface (`packed_meta` bits 16-19).
  let s_surf = (select((*pp).slot_b.packed_meta, (*pp).slot_a.packed_meta, is_a) >> 16u) & 0xFu;
  if (s_dir.z > 0.01 && dot(n_f, s_dir) <= 0.0) {
    // The hit faces away from the sun. A translucent sheet is lit through from behind, so its
    // sun ray starts on the far side (`shade_secondary` adds what comes through); any other
    // surface is unlit.
    let s_tri = select((*pp).slot_b.extra, (*pp).slot_a.extra, is_a);
    if (s_surf == SURF_MESH && mesh_tri_translucency(s_tri) > 0.0) {
      n_f = -n_f;
    }
  }
  if (s_dir.z <= 0.01 || dot(n_f, s_dir) <= 0.0) {
    if (is_a) { (*pp).slot_a.sun_vis = 0.0; } else { (*pp).slot_b.sun_vis = 0.0; }
    return false;
  }
  let d = sun_disc_dir(s_dir, env.sun_dir_radius.w, phys_rand2(pp, dim));
  if (dot(d, n_f) <= 0.001) {
    if (is_a) { (*pp).slot_a.sun_vis = 0.0; } else { (*pp).slot_b.sun_vis = 0.0; }
    return false;
  }
  let scell = select(slot_cell((*pp).slot_b), slot_cell((*pp).slot_a), is_a);
  // A twist-wedge floor hit's sun ray starts on the floor plane (`wedge_ray_base`).
  let spos = wedge_ray_base(scell, s_surf, select(slot_pos((*pp).slot_b), slot_pos((*pp).slot_a), is_a));
  if (is_a) { (*pp).slot_a.sun_vis = -1.0; } else { (*pp).slot_b.sun_vis = -1.0; }
  phys_reset_shadow(pp);
  pp_set_job(pp, jid);
  let cap = min(CAP_SLOT_SUN, sun_cap(scell, spos, d));
  (*pp).iters = (cap & 0xFFFFu) << 16u;
  *r_cell = scell;
  *r_o = spos + n_f * SUN_RAY_EPS;
  *r_d = d;
  *r_tmax = env.ranges.z;
  *r_mirrored = slot_m;
  let start_mirrored = (u.mode_flags.w & 1u) != 0u;
  pp_set_ray_basis(pp, chart_basis(sc.y, slot_m != start_mirrored));
  pp_set_flag(pp, PP_STATE_RAY_MIRRORED, slot_m);
  return true;
}

// Per-feature switches of this frame (`EnvUniforms.flags.w`, from `RenderConfig::physical`).
fn phys_reflections_on() -> bool {
  return (env.flags.w & 1u) != 0u;
}

fn phys_near_gi_on() -> bool {
  return (env.flags.w & 2u) != 0u;
}

// Weight (0..1) of the sky map in the specular of a pixel that traced no reflection ray: 0 unless
// the switch is on (`env.flags.w` bit 2), the sky is on and `cell` is open to the sky (a sky lid
// or `FLAG_OPEN_BOUNDARY`, the rule the sun's runout uses); it fades out as the mirror direction
// `r_root` (root frame) drops to the horizon, as `rough` approaches the roughness where
// reflections stop, and where the light probe sees less than the sky in that direction
// (`probe_lum` against the diffuse sky level, so cover the probes know about darkens it).
fn sky_reflection_weight(cell: u32, r_root: vec3<f32>, rough: f32, probe_lum: f32) -> f32 {
  if ((env.flags.w & 4u) == 0u || (env.flags.y & 4u) == 0u || u.mode_flags.y == 11u) {
    return 0.0;
  }
  if (!sun_runout_lit(cell)) {
    return 0.0;
  }
  let up = smoothstep(0.0, 0.15, r_root.z);
  let gloss = 1.0 - smoothstep(0.35, REFLECT_MAX_ROUGHNESS, rough);
  if (up * gloss <= 0.0) {
    return 0.0;
  }
  let sky_lum = dot(sky_radiance(r_root, SKY_LEVEL_DIFFUSE), vec3<f32>(0.2126, 0.7152, 0.0722));
  let open = clamp(probe_lum / max(sky_lum, 1.0e-6), 0.0, 1.0);
  return up * gloss * open;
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
  if (pp_order_i(pp) >= PHYS_ORDER_LEN) {
    return false;
  }
  let quality = u.mode_flags.x;
  let start_mirrored = (u.mode_flags.w & 1u) != 0u;
  let ip = pp_ip(pp);
  let h_cell = pp_cell(pp);
  let h_rot = pp_rot_code(pp);
  let h_mir = pp_mirrored(pp);
  let shade_n = decode_oct_normal(unpack2x16snorm((*pp).shade_n_oct));
  let cls = pp_surf_class(pp);
  var loaded_geom = false;
  var h_pos = vec3<f32>(0.0);
  var h_geom_n = vec3<f32>(0.0, 0.0, 1.0);
  loop {
    let ord = pp_order_i(pp);
    if (ord >= PHYS_ORDER_LEN) {
      return false;
    }
    var jid = phys_order(ord);
    pp_set_order_i(pp, ord + 1u);

    if (jid == JOB_SLOT_B) {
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

    if (!loaded_geom) {
      // Secondary rays of a twist-wedge floor hit start on the floor plane (`wedge_ray_base`).
      h_pos = wedge_ray_base(h_cell, textureLoad(t_g_ids, ip, 0).y & 0xFu, textureLoad(t_g_pos_t, ip, 0).xyz);
      h_geom_n = decode_oct_normal(textureLoad(t_g_norm_mot, ip, 0).xy);
      loaded_geom = true;
    }

    var started = false;
    var cap = phys_job_cap(jid);
    if (jid == JOB_SUN) {
      var sun_c = vec3<f32>(0.0);
      if (sun_enabled()) {
        let sun_hit = dir_root_to_chart(sun_root(), h_rot, h_mir);
        sun_c = phys_sun_term(pp, sun_hit);
        if (sun_c.x > 0.0 || sun_c.y > 0.0 || sun_c.z > 0.0) {
          let sdir = sun_disc_dir(sun_hit, env.sun_dir_radius.w, phys_rand2(pp, 2u));
          let backlit_leaf = cls == SURFACE_CLASS_FOLIAGE && dot(shade_n, sun_hit) < 0.0;
          if (backlit_leaf) {
            if (dot(sdir, h_geom_n) < -0.001) {
              (*pp).job_weight = sun_c;
              phys_reset_shadow(pp);
              *r_o = h_pos - h_geom_n * SUN_RAY_EPS;
              *r_d = sdir;
              *r_tmax = env.ranges.z;
              cap = sun_cap(h_cell, h_pos, sdir);
              started = true;
            }
          } else if (dot(sdir, h_geom_n) > 0.001) {
            (*pp).job_weight = sun_c;
            phys_reset_shadow(pp);
            *r_o = h_pos + h_geom_n * SUN_RAY_EPS;
            *r_d = sdir;
            *r_tmax = env.ranges.z;
            cap = sun_cap(h_cell, h_pos, sdir);
            started = true;
          }
        }
      }
      if (!started) {
        phys_store_sun_term(pp, sun_c, 0.0);
      }
    } else if (jid == JOB_LIGHT0 || jid == JOB_LIGHT1) {
      if ((jid == JOB_LIGHT0 || quality >= 3u) && cell_may_have_local_lights(h_cell)) {
        let xi = phys_rand2(pp, jid);
        let u_pick = phys_rand2(pp, select(11u, 10u, jid == JOB_LIGHT0));
        let u_sel = u_pick.x;
        let seed_sel = hash_u32((*pp).seed, select(0x20002u, 0x10001u, jid == JOB_LIGHT0));
        // A translucent sheet takes local light on both sides: with probability `p_far` this
        // sample is spent on the far side (a light behind the sheet, diffuse only, scaled by the
        // sheet's factor), otherwise on the near side as for any surface, scaled by
        // `1 - translucency` (the share the sheet does not pass on). Each side gets the share of
        // the samples it gets of the light, so both weights are 1.
        let l_trans = pp_translucency(pp);
        let p_far = l_trans;
        let far_side = l_trans > 0.0 && u_pick.y < p_far;
        let light_n = select(shade_n, -shade_n, far_side);
        let side_weight = select((1.0 - l_trans) / max(1.0 - p_far, 1.0e-6), l_trans / max(p_far, 1.0e-6), far_side);
        let ls = phys_pick_local_light(h_cell, h_pos, light_n, xi, u_sel, seed_sel, true);
        if (ls.valid) {
          let shade_lv = ls.pos - h_pos;
          let shade_d = length(shade_lv);
          let origin = h_pos + h_geom_n * select(0.004, -0.004, far_side);
          let lv = ls.pos - origin;
          let ldist = length(lv);
          if (shade_d >= 1.0e-3 && ldist >= 1.0e-3) {
            let shade_ldir = shade_lv / shade_d;
            let ndl = max(dot(light_n, shade_ldir), 0.0);
            if (ndl > 0.0) {
              let picks = select(1.0, 2.0, quality >= 3u);
              (*pp).job_weight = ls.weight * select(1.0, side_weight, l_trans > 0.0) / picks;
              (*pp).job_dir_or_ior = pack2x16snorm(oct_encode_n(shade_ldir));
              pp_set_light_flags(pp, ls.flags);
              if ((ls.flags & LLS_FLAG_REACTIVE) != 0u) {
                pp_set_flag(pp, PP_STATE_LIGHT_REACTIVE, true);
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
      let rough = pp_mat_rough(pp);
      if (phys_reflections_on() && rough < REFLECT_MAX_ROUGHNESS) {
        let view_dir = decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
        let ndv_r = dot(shade_n, view_dir);
        if (ndv_r > 1.0e-4) {
          let is_mirror = ((*pp).hit_meta & PP_META_IS_MIRROR) != 0u;
          let is_smooth_glass = ((*pp).hit_meta & PP_META_SMOOTH_GLASS) != 0u;
          if (is_mirror || is_smooth_glass) {
            let refl_d = reflect(-view_dir, shade_n);
            if (dot(refl_d, h_geom_n) > 0.001) {
              if (is_smooth_glass) {
                let gm = mesh_materials.m[pp_material(pp)];
                let g_ior = select(1.5, gm.params.w, gm.params.w >= 1.0001);
                pp_set_ray_tp(pp, vec3<f32>(fresnel_dielectric(ndv_r, 1.0 / g_ior)));
              } else {
                pp_set_ray_tp(pp, fresnel_schlick(pp_mat_f0(pp), ndv_r));
              }
              pp_set_ray_count(pp, 0u);
              *r_o = h_pos + h_geom_n * 0.005;
              *r_d = refl_d;
              *r_tmax = env.ranges.y;
              started = true;
            }
          } else {
            let onb = brdf_onb(shade_n);
            let v_local = vec3<f32>(
              dot(view_dir, onb.t),
              dot(view_dir, onb.b),
              ndv_r,
            );
            let h_local = sample_ggx_vndf(v_local, rough * rough, phys_rand2(pp, 3u));
            let h_vec = normalize(h_local.x * onb.t + h_local.y * onb.b + h_local.z * shade_n);
            let vdh = dot(view_dir, h_vec);
            let refl_d = normalize(2.0 * vdh * h_vec - view_dir);
            let ndl = dot(shade_n, refl_d);
            if (vdh > 1.0e-5 && ndl > 1.0e-4 && dot(refl_d, h_geom_n) > 0.001) {
              pp_set_ray_tp(pp, vndf_spec_weight(pp_mat_f0(pp), rough, ndv_r, ndl, vdh));
              pp_set_ray_count(pp, 0u);
              *r_o = h_pos + h_geom_n * 0.005;
              *r_d = refl_d;
              *r_tmax = env.ranges.y;
              started = true;
            }
          }
        }
      }
    } else if (jid == JOB_TRANSMIT) {
      let mid = pp_material(pp);
      if (quality >= 1u && mid != 0u && mid < MESH_MATERIAL_COUNT) {
        let gm = mesh_materials.m[mid];
        let tr = f32((gm.flags.y >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFFu) / 255.0;
        if (tr > 0.0) {
          let view_dir = decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
          let g_ior = select(1.5, gm.params.w, gm.params.w >= 1.0001);
          let cos_i = clamp(dot(shade_n, view_dir), 0.0, 1.0);
          let f_entry = fresnel_dielectric(cos_i, 1.0 / g_ior);
          let entry_tp = pp_mat_base(pp) * (tr * (1.0 - f_entry));
          if (cls == SURFACE_CLASS_THIN_GLASS) {
            pp_set_ray_tp(pp, entry_tp);
            (*pp).job_dir_or_ior = bitcast<u32>(g_ior);
            (*pp).med_sigma = vec3<f32>(0.0);
            (*pp).med_enter_t = 0.0;
            pp_set_flag(pp, PP_STATE_MED_INSIDE, false);
            pp_set_ray_count(pp, 1u);
            *r_o = h_pos - h_geom_n * TRANS_EPS;
            *r_d = -view_dir;
            *r_tmax = env.ranges.y;
            started = true;
          } else {
            let refr = refract_dir(view_dir, shade_n, 1.0 / g_ior);
            if (refr.w > 0.5) {
              pp_set_ray_tp(pp, entry_tp);
              (*pp).job_dir_or_ior = bitcast<u32>(g_ior);
              (*pp).med_sigma = mesh_mat_sigma(gm);
              (*pp).med_enter_t = -TRANS_EPS;
              pp_set_flag(pp, PP_STATE_MED_INSIDE, true);
              pp_set_ray_count(pp, 1u);
              *r_o = h_pos - h_geom_n * TRANS_EPS;
              *r_d = refr.xyz;
              *r_tmax = env.ranges.y;
              started = true;
            }
          }
        }
      }
    } else if (jid == JOB_SLOT_B) {
      let probes_active = (env.probe_grid.w & 1u) != 0u;
      let want_near = phys_near_gi_on() && (probes_active || WALK_COST);
      let want_full = quality >= 3u && !probes_active && !WALK_COST;
      if (want_near || want_full) {
        let xi = phys_rand2(pp, 4u);
        let gi_d = cosine_hemisphere(shade_n, xi.x, xi.y);
        if (dot(gi_d, h_geom_n) > 0.001) {
          (*pp).gi_dir_oct = pack2x16snorm(oct_encode_n(gi_d));
          *r_o = h_pos + h_geom_n * 0.006;
          *r_d = gi_d;
          *r_tmax = select(env.ranges.y, near_field_reach(quality), want_near);
          started = true;
        }
      }
    }

    if (started) {
      pp_set_job(pp, jid);
      (*pp).iters = (cap & 0xFFFFu) << 16u;
      *r_cell = h_cell;
      *r_mirrored = h_mir;
      pp_set_ray_basis(pp, chart_basis(h_rot, h_mir != start_mirrored));
      pp_set_flag(pp, PP_STATE_RAY_MIRRORED, h_mir);
      return true;
    }
  }
  return false;
}

fn phys_active_job(pp: ptr<function, PhysPixel>) -> u32 {
  return pp_job(pp);
}

fn phys_tick(pp: ptr<function, PhysPixel>) -> bool {
  let it = ((*pp).iters & 0xFFFFu) + 1u;
  let cap = (*pp).iters >> 16u;
  (*pp).iters = (cap << 16u) | it;
  if (it >= cap) {
    if (WALK_COST) { walk_cost_counts.cut = walk_cost_counts.cut | (1u << pp_job(pp)); }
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
  let j = pp_job(pp);
  let med_inside = ((*pp).state_bits & PP_STATE_MED_INSIDE) != 0u;
  if (phys_job_is_shadow(j)) {
    let hit_mesh = step.hit_inside && step.surf == SURF_MESH && (*r_t + step.best_t) < r_tmax;
    if (hit_mesh && (mesh_tris[step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u) {
      let sec_t = *r_t + step.best_t;
      let hit_pos = *r_o + *r_d * step.best_t;
      let crossings = pp_ray_count(pp);
      if (crossings < 8u) {
        let gstep = glass_shadow_step(
          step.index,
          step.extra,
          hit_pos,
          *r_d,
          sec_t,
          pp_ray_tp(pp),
          med_inside,
          (*pp).med_sigma,
          (*pp).med_enter_t,
        );
        if (gstep.transmitted) {
          pp_set_ray_count(pp, crossings + 1u);
          pp_set_ray_tp(pp, gstep.tp);
          pp_set_flag(pp, PP_STATE_MED_INSIDE, gstep.inside);
          (*pp).med_sigma = gstep.sigma;
          (*pp).med_enter_t = gstep.enter_t;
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
        if (med_inside) {
          let end_t = select(r_tmax, *r_t + step.best_t, step.hit_inside);
          pp_set_ray_tp(pp, pp_ray_tp(pp) * beer_lambert((*pp).med_sigma, max(end_t - (*pp).med_enter_t, 0.0)));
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
        if (med_inside) {
          pp_set_ray_tp(pp, pp_ray_tp(pp) * beer_lambert((*pp).med_sigma, max(r_tmax - (*pp).med_enter_t, 0.0)));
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
      if (j == JOB_TRANSMIT && !med_inside && step.surf == SURF_MESH
          && (mesh_tris[step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u
          && pp_ray_count(pp) < TRANS_MAX_THIN_LAYERS
          && mesh_tri_is_thin_glass(step.extra)) {
        // Another thin card behind the first: pass straight through it (thin materials do not
        // refract), attenuated by its tint, transmission and Fresnel loss, and pick up its own
        // glow on the way, instead of ending the ray on it as on an opaque surface.
        let tp_in = pp_ray_tp(pp);
        let gstep = glass_shadow_step(step.index, step.extra, sec_pos, *r_d, sec_t, tp_in, false, vec3<f32>(0.0), 0.0);
        if (gstep.transmitted) {
          (*pp).spec = (*pp).spec + tp_in * mesh_tri_material_emission(step.index, step.extra, sec_pos);
          let n2 = dot(step.n, step.n);
          let cos_i = select(1.0, clamp(abs(dot(step.n, *r_d)) * inverseSqrt(n2), 0.0, 1.0), n2 > 1.0e-12);
          let tp_out = gstep.tp * thin_card_fresnel_scale(step.extra, cos_i);
          pp_set_ray_count(pp, pp_ray_count(pp) + 1u);
          pp_set_ray_tp(pp, tp_out);
          if (max(tp_out.r, max(tp_out.g, tp_out.b)) < 0.01) {
            // Nothing visible gets through the stack: end with no hit behind it.
            (*pp).slot_b.packed_meta = ((*pp).slot_b.packed_meta & ~(3u << 24u)) | (SLOT_EMPTY << 24u);
            end_job(pp, PHYS_OUTCOME_SHADOWED);
            return PHYS_STEP_DONE;
          }
          *r_o = sec_pos + *r_d * 0.002;
          *r_t = sec_t + 0.002;
          *r_crossed = false;
          *w_state = WALK_CELL;
          return PHYS_STEP_CONTINUE;
        }
      }
      if (j == JOB_TRANSMIT && med_inside) {
        let seg_cells = max(sec_t - (*pp).med_enter_t, 0.0);
        let cur_tp = pp_ray_tp(pp) * beer_lambert((*pp).med_sigma, seg_cells);
        pp_set_ray_tp(pp, cur_tp);
        let ifaces = pp_ray_count(pp);
        if (step.surf == SURF_MESH
            && (mesh_tris[step.extra].material & TRI_FLAG_TRANSMISSIVE) != 0u
            && ifaces < 4u) {
          let n_out = step.n;
          let cos_e = clamp(dot(-*r_d, n_out), 0.0, 1.0);
          let trans_ior = bitcast<f32>((*pp).job_dir_or_ior);
          let refr_out = refract_dir(-*r_d, n_out, trans_ior);
          pp_set_ray_count(pp, ifaces + 1u);
          if (refr_out.w > 0.5) {
            let f_exit = fresnel_dielectric(cos_e, trans_ior);
            pp_set_ray_tp(pp, cur_tp * (1.0 - f_exit));
            pp_set_flag(pp, PP_STATE_MED_INSIDE, false);
            *r_o = sec_pos - n_out * TRANS_EPS;
            *r_d = refr_out.xyz;
            *r_t = sec_t;
            *r_crossed = false;
            *w_state = WALK_CELL;
            return PHYS_STEP_CONTINUE;
          } else {
            let refl_in = reflect(*r_d, n_out);
            (*pp).med_enter_t = sec_t - TRANS_EPS;
            *r_o = sec_pos + n_out * TRANS_EPS;
            *r_d = refl_in;
            *r_t = sec_t;
            *r_crossed = false;
            *w_state = WALK_CELL;
            return PHYS_STEP_CONTINUE;
          }
        }
        pp_set_flag(pp, PP_STATE_MED_INSIDE, false);
      }
      if (j == JOB_REFLECT && step.surf != SURF_SKY && step.surf != SURF_MESH) {
        let bounces = pp_ray_count(pp);
        if (bounces < 2u) {
          let uvm2 = surface_uv_and_mat(cells[r_cell], step.surf, sec_pos, step.n, step.index);
          if (u32(uvm2.z) == MAT_MIRROR) {
            pp_set_ray_count(pp, bounces + 1u);
            pp_set_ray_tp(pp, pp_ray_tp(pp) * vec3<f32>(0.93, 0.95, 0.97));
            *r_o = wedge_ray_base(r_cell, step.surf, sec_pos) + step.n * 0.005;
            *r_d = reflect(*r_d, step.n);
            *r_t = sec_t;
            *r_crossed = false;
            *w_state = WALK_CELL;
            return PHYS_STEP_CONTINUE;
          }
        }
      }
      let hit_t_prim = textureLoad(t_g_pos_t, pp_ip(pp), 0).w;
      let tex_foot = hit_t_prim * u.cam_pos_tan.w * 2.0 / max(u.res_info.y, 1.0);
      let rough = unpack4x8unorm((*pp).albedo_rough).w;
      let spread = select(0.5, max(rough * rough, 0.002), (j == JOB_REFLECT || j == JOB_TRANSMIT));
      let cone = tex_foot + spread * sec_t;
      let start_mirrored = (u.mode_flags.w & 1u) != 0u;
      let r_mir = ((*pp).state_bits & PP_STATE_RAY_MIRRORED) != 0u;
      let mir_flags = pack_pending_chart(
        r_mir,
        chart_code(pp_ray_basis(pp), r_mir, start_mirrored),
      ) | select(0u, PENDING_FLAG_DIFFUSE_GI, (j == JOB_SLOT_B));
      let tp = select(vec3<f32>(1.0), pp_ray_tp(pp), (j == JOB_REFLECT || j == JOB_TRANSMIT));
      let st_kind = select(SLOT_HIT, SLOT_ESCAPED, (step.surf == SURF_SKY));
      var cs: CompactSlot;
      cs.pos_xy = pack_cell_xy(sec_pos.xy);
      cs.pos_z = sec_pos.z;
      cs.t = sec_t;
      cs.n_oct = pack2x16snorm(oct_encode_n(step.n));
      cs.dir_oct = pack2x16snorm(oct_encode_n(*r_d));
      cs.packed_meta = (r_cell & 0xFFFFu) | ((step.surf & 0xFu) << 16u) | ((mir_flags & 0xFu) << 20u) | (st_kind << 24u);
      cs.index = step.index;
      cs.extra = step.extra;
      cs.tp_xy = pack2x16unorm(clamp(tp.xy * TP_PACK_SCALE, vec2<f32>(0.0), vec2<f32>(1.0)));
      cs.tp_z_cone = pack_tp_z_cone(tp.z, cone);
      cs.sun_vis = -1.0;
      if (j == JOB_REFLECT) {
        (*pp).slot_a = cs;
      } else {
        (*pp).slot_b = cs;
      }
      end_job(pp, PHYS_OUTCOME_HIT);
      return PHYS_STEP_DONE;
    }
    if ((*r_t + step.t_exit) > r_tmax) {
      let hit_t_prim = textureLoad(t_g_pos_t, pp_ip(pp), 0).w;
      let tex_foot = hit_t_prim * u.cam_pos_tan.w * 2.0 / max(u.res_info.y, 1.0);
      let rough = unpack4x8unorm((*pp).albedo_rough).w;
      let spread = select(0.5, max(rough * rough, 0.002), (j == JOB_REFLECT || j == JOB_TRANSMIT));
      let cone = tex_foot + spread * r_tmax;
      let start_mirrored = (u.mode_flags.w & 1u) != 0u;
      let r_mir = ((*pp).state_bits & PP_STATE_RAY_MIRRORED) != 0u;
      let mir_flags = pack_pending_chart(
        r_mir,
        chart_code(pp_ray_basis(pp), r_mir, start_mirrored),
      ) | select(0u, PENDING_FLAG_DIFFUSE_GI, (j == JOB_SLOT_B));
      let tp = select(vec3<f32>(1.0), pp_ray_tp(pp), (j == JOB_REFLECT || j == JOB_TRANSMIT));
      let esc_surf = select(SURF_MISS, SURF_SKY, sun_runout_lit(r_cell));
      let esc_pos = *r_o + *r_d * max(r_tmax - *r_t, 0.0);
      var cs: CompactSlot;
      cs.pos_xy = pack_cell_xy(esc_pos.xy);
      cs.pos_z = esc_pos.z;
      cs.t = r_tmax;
      cs.n_oct = pack2x16snorm(oct_encode_n(vec3<f32>(0.0, 0.0, 1.0)));
      cs.dir_oct = pack2x16snorm(oct_encode_n(*r_d));
      cs.packed_meta = (r_cell & 0xFFFFu) | ((esc_surf & 0xFu) << 16u) | ((mir_flags & 0xFu) << 20u) | (SLOT_ESCAPED << 24u);
      cs.index = 0u;
      cs.extra = 0u;
      cs.tp_xy = pack2x16unorm(clamp(tp.xy * TP_PACK_SCALE, vec2<f32>(0.0), vec2<f32>(1.0)));
      cs.tp_z_cone = pack_tp_z_cone(tp.z, cone);
      cs.sun_vis = -1.0;
      if (j == JOB_REFLECT) {
        (*pp).slot_a = cs;
      } else {
        (*pp).slot_b = cs;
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
      pp_set_job(pp, JOB_NONE);
    }
    return PHYS_STEP_DONE;
  }
  let pinfo = pc.e_info[pe];
  let pe2 = edge_to_edge(pinfo);
  let pflip = edge_flip(pinfo);
  pp_set_ray_basis(pp, cross_dir(pe, pe2, pflip, pp_ray_basis(pp)));
  let r_mir = ((*pp).state_bits & PP_STATE_RAY_MIRRORED) != 0u;
  pp_set_flag(pp, PP_STATE_RAY_MIRRORED, r_mir != pflip);
  return PHYS_STEP_ADVANCE;
}

// True when `hit` is an emitter this pixel's local-light jobs sample (a lit panel counts only if
// it is one of the primary cell's usable luminaires).
fn emitter_sampled_here(h_cell: u32, hit: PendingHit) -> bool {
  if (!hit_is_sampled_emitter(hit)) {
    return false;
  }
  if (hit.surf != SURF_CEIL) {
    return true;
  }
  let pc = cells[h_cell];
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
  if (pp_job(pp) != JOB_NONE) {
    end_job(pp, PHYS_OUTCOME_CUT);
  }

  let p = env.exposure.x;
  let quality = u.mode_flags.x;
  let probes_active = (env.probe_grid.w & 1u) != 0u;
  let cls = pp_surf_class(pp);
  let is_glass = cls == SURFACE_CLASS_THIN_GLASS || cls == SURFACE_CLASS_SOLID_GLASS;
  let h_cell = pp_cell(pp);
  let rough = pp_mat_rough(pp);
  // A translucent sheet reflects `1 - translucency` of the light on its near side (reflection ray,
  // bounce and probe light alike); the share `translucency` of its far side's light comes through.
  let sheet_trans = pp_translucency(pp);
  let front_scale = 1.0 - sheet_trans;
  let no_light = LocalLightSample(vec3<f32>(0.0), NO_CELL, vec3<f32>(0.0), false, 0u);
  // How far rough glass is blurred toward the probes: none up to roughness 0.06, all at 0.6.
  let frost = select(0.0, smoothstep(0.06, REFLECT_MAX_ROUGHNESS, rough), is_glass);
  var frost_pos = vec3<f32>(0.0);
  var frost_n = vec3<f32>(0.0, 0.0, 1.0);
  var frost_view = vec3<f32>(0.0, 0.0, 1.0);
  if (frost > 0.0) {
    frost_pos = textureLoad(t_g_pos_t, pp_ip(pp), 0).xyz;
    frost_n = decode_oct_normal(unpack2x16snorm((*pp).shade_n_oct));
    frost_view = decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
  }

  let st_a = slot_state((*pp).slot_a);
  var refl_dist = select(-1.0, -2.0, st_a == SLOT_UNKNOWN);
  if (st_a == SLOT_HIT || st_a == SLOT_ESCAPED) {
    refl_dist = (*pp).slot_a.t;
  }
  var gi_sum = vec3<f32>(0.0);
  var gi_done = false;

  for (var k: u32 = 0u; k < 2u; k = k + 1u) {
    var cs = (*pp).slot_b;
    if (k == 0u) {
      cs = (*pp).slot_a;
    }
    let st = slot_state(cs);
    let skip_slot_b_escape = k == 1u && !is_glass && probes_active && st == SLOT_ESCAPED;
    if ((st == SLOT_HIT || st == SLOT_ESCAPED) && !skip_slot_b_escape) {
      let slot = unpack_slot(cs);
      var ls = no_light;
      if (st == SLOT_HIT) {
        if (cell_may_have_local_lights(slot.cell)) {
          let n_f = select(slot.n, -slot.n, dot(slot.n, slot.dir) > 0.0);
          let xi_s = phys_rand2(pp, select(9u, 8u, k == 0u));
          let u_sel_s = phys_rand2(pp, select(13u, 12u, k == 0u)).x;
          let seed_sel_s = hash_u32((*pp).seed, select(0x40004u, 0x30003u, k == 0u));
          ls = phys_pick_local_light(slot.cell, slot.pos, n_f, xi_s, u_sel_s, seed_sel_s, false);
        }
        if (slot.sun_vis < 0.0) {
          if (k == 0u || is_glass) {
            refl_dist = -2.0;
          }
          if (k == 1u) {
            pp_set_flag(pp, PP_STATE_INDIRECT_VALID, false);
          }
        }
      }
      var excl = false;
      let glass_mirror = ((*pp).hit_meta & PP_META_SMOOTH_GLASS) != 0u;
      if (st == SLOT_HIT && select(!is_glass, rough >= EMITTER_SPEC_SPLIT && !glass_mirror, k == 0u)) {
        excl = emitter_sampled_here(h_cell, slot);
      }
      var rad = shade_secondary(slot, ls, 1.0, excl);
      if (is_glass && frost > 0.0) {
        // Frosted glass: the sharp reflection and the sharp view through the pane fade into the
        // blurred light the probes hold for the same direction, by the pane's roughness. This is
        // steady from frame to frame (it is not a microfacet transmission lobe).
        let frost_dir = select(-frost_view, reflect(-frost_view, frost_n), k == 0u);
        rad = mix(rad, probe_radiance_dir(h_cell, frost_pos, frost_dir), frost);
      }
      if (k == 0u || is_glass) {
        let is_delta = (k == 1u && is_glass)
          || (k == 0u && (((*pp).hit_meta & (PP_META_IS_MIRROR | PP_META_SMOOTH_GLASS)) != 0u));
        let contrib = rad * slot.throughput * front_scale;
        (*pp).spec = (*pp).spec + select(firefly_clamp(contrib, p), contrib, is_delta);
      } else {
        gi_sum = firefly_clamp(rad * slot.throughput, p);
        gi_done = true;
      }
    }
  }

  let ip = pp_ip(pp);
  let h_pos = textureLoad(t_g_pos_t, ip, 0).xyz;
  let shade_n = decode_oct_normal(unpack2x16snorm((*pp).shade_n_oct));
  let occlusion = unpack2x16unorm((*pp).occ_gi_pad).x;
  // A view model takes its indirect light from the probes around the camera that holds it:
  // its own surface may lie outside the camera's cell or beyond a wall, where strict probe
  // visibility would reject every probe.
  let hit_vm = ((*pp).hit_meta & PP_META_VIEW_MODEL) != 0u;
  let pr_cell = select(h_cell, min(u.counts.x, max(u.counts.y, 1u) - 1u), hit_vm);
  let pr_pos = select(h_pos, u.cam_pos_tan.xyz, hit_vm);

  // Glass whose reflection ray was never started (roughness at or above REFLECT_MAX_ROUGHNESS,
  // where the frost is complete, or reflection rays off: ray quality below High, or switched off)
  // reflects what a fully frosted reflection would: the probes' light along the mirror direction,
  // by the Fresnel weight. Without it such glass reflected nothing, a jump at roughness 0.6.
  // With reflection rays off, under open sky that light moves toward the sky map along the mirror
  // direction by `sky_reflection_weight`, as for opaque surfaces below.
  if (is_glass && st_a == SLOT_EMPTY && ((*pp).hit_meta & PP_META_SMOOTH_GLASS) != 0u) {
    let g_view = decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
    let g_ndv = dot(shade_n, g_view);
    if (g_ndv > 1.0e-4) {
      let gm = mesh_materials.m[pp_material(pp)];
      let g_ior = select(1.5, gm.params.w, gm.params.w >= 1.0001);
      let g_dir = reflect(-g_view, shade_n);
      var g_refl = probe_radiance_dir(pr_cell, pr_pos, g_dir);
      if (quality >= 1u && !phys_reflections_on() && !hit_vm) {
        let camera_mirrored = (u.mode_flags.w & 1u) != 0u;
        let g_root = dir_hit_to_root(g_dir, pp_rot_code(pp), pp_mirrored(pp) != camera_mirrored);
        let g_lum = dot(g_refl, vec3<f32>(0.2126, 0.7152, 0.0722));
        let sky_w = sky_reflection_weight(h_cell, g_root, rough, g_lum);
        if (sky_w > 0.0) {
          g_refl = mix(g_refl, sky_radiance(g_root, sky_level_for_roughness(rough)), sky_w);
        }
      }
      (*pp).spec = (*pp).spec + g_refl * fresnel_dielectric(g_ndv, 1.0 / g_ior);
    }
  }
  var diff_out = vec3<f32>(0.0);
  if (!is_glass) {
    let primary_sh = probe_atlas_sh(pr_cell, pr_pos, shade_n, true);
    // A subsurface material softens the sky and bounce light too: the probes' irradiance through
    // `subsurface_irradiance`, a cosine-distributed bounce ray by `subsurface_ratio`.
    let sss = pp_subsurface(pp);
    let gi_cos = dot(shade_n, decode_oct_normal(unpack2x16snorm((*pp).gi_dir_oct)));
    let gi_weight = subsurface_ratio(gi_cos, sss);
    var indirect: vec3<f32>;
    if (probes_active) {
      let has_near = phys_near_gi_on() && gi_done && slot_state((*pp).slot_b) == SLOT_HIT;
      let gi_dir = select(shade_n, decode_oct_normal(unpack2x16snorm((*pp).gi_dir_oct)), has_near);
      var pr_irr: vec3<f32>;
      var pr_rad: vec3<f32>;
      if (primary_sh.w > 0.0) {
        pr_irr = probe_eval_sh_irradiance(primary_sh, shade_n);
        pr_rad = probe_eval_sh_radiance(primary_sh, gi_dir);
        if (sss != 0u) {
          pr_irr = subsurface_irradiance(pr_irr, probe_eval_sh_irradiance(primary_sh, -shade_n), sss);
        }
      } else {
        pr_irr = probe_fill_irradiance(pr_cell, pr_pos, shade_n);
        pr_rad = pr_irr / PI;
        if (sss != 0u) {
          pr_irr = subsurface_irradiance(pr_irr, probe_fill_irradiance(pr_cell, pr_pos, -shade_n), sss);
        }
      }
      indirect = select(pr_irr / PI, max(pr_irr / PI + (gi_sum - pr_rad) * gi_weight, vec3<f32>(0.0)), has_near);
    } else if (quality == 3u && gi_done) {
      indirect = gi_sum * gi_weight;
    } else {
      indirect = probe_fill_irradiance(pr_cell, pr_pos, shade_n) / PI;
      if (sss != 0u) {
        indirect = subsurface_irradiance(indirect, probe_fill_irradiance(pr_cell, pr_pos, -shade_n) / PI, sss);
      }
    }
    indirect = indirect * (occlusion * front_scale);
    // Sky and bounce light on the far side of a translucent sheet come through diffusely.
    if (sheet_trans > 0.0) {
      let back_sh = probe_atlas_sh(pr_cell, pr_pos, -shade_n, true);
      var back_irr: vec3<f32>;
      if (probes_active && back_sh.w > 0.0) {
        back_irr = probe_eval_sh_irradiance(back_sh, -shade_n);
      } else {
        back_irr = probe_fill_irradiance(pr_cell, pr_pos, -shade_n);
      }
      pp_add_through(pp, back_irr * (sheet_trans / PI));
    }
    diff_out = ((*pp).diff + indirect) * pp_mat_kd(pp);

    // Indirect specular from the probes for pixels that cast no reflection ray: rough surfaces,
    // every surface when reflection rays are off (below quality High, or switched off), and view
    // models at any roughness (they cast no rays).
    let refl_traced = phys_reflections_on();
    if (quality >= 1u && (hit_vm || rough >= REFLECT_MAX_ROUGHNESS || !refl_traced)) {
      let view_dir = decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
      let f0 = pp_mat_f0(pp);
      let ndv = clamp(dot(shade_n, view_dir), 0.0, 1.0);
      let r_dir = reflect(-view_dir, shade_n);
      let dfg = env_brdf_approx(f0, rough, ndv) * spec_energy_comp(f0, rough, ndv);
      let spec_occ = lagarde_spec_occlusion(ndv, occlusion, rough);
      var probe_rad: vec3<f32>;
      if (primary_sh.w > 0.0) {
        let k1 = mix(1.0, 2.0 / 3.0, clamp(rough * rough, 0.0, 1.0));
        probe_rad = probe_eval_sh_spec(primary_sh, r_dir, k1);
      } else {
        probe_rad = probe_fill_irradiance(pr_cell, pr_pos, r_dir) / PI;
      }
      // The sky map along the mirror direction under open sky (not for view models, whose probe
      // light is looked up at the holding camera).
      if (!refl_traced && !hit_vm) {
        let camera_mirrored = (u.mode_flags.w & 1u) != 0u;
        let r_root = dir_hit_to_root(r_dir, pp_rot_code(pp), pp_mirrored(pp) != camera_mirrored);
        let probe_lum = dot(probe_rad, vec3<f32>(0.2126, 0.7152, 0.0722));
        let sky_w = sky_reflection_weight(h_cell, r_root, rough, probe_lum);
        if (sky_w > 0.0) {
          probe_rad = mix(probe_rad, sky_radiance(r_root, sky_level_for_roughness(rough)), sky_w);
        }
      }
      (*pp).spec = (*pp).spec + dfg * probe_rad * (spec_occ * front_scale);
    }
  }

  // A line thinner than the pixel it was drawn across covers only part of it: the rest is what
  // lies behind the line, taken as the light the probes hold along the view ray (steady from frame
  // to frame, so the temporal upscaler keeps the line).
  let own_aux = (*pp).aux;
  let line_see = pp_line_see(pp);
  if (line_see > 0.0) {
    let behind = -decode_oct_normal(unpack2x16snorm((*pp).view_dir_oct));
    diff_out = diff_out * (1.0 - line_see);
    (*pp).spec = (*pp).spec * (1.0 - line_see);
    (*pp).aux = (*pp).aux * (1.0 - line_see) + probe_radiance_dir(pr_cell, pr_pos, behind) * line_see;
  }

  if (u.mode_flags.y == 11u) {
    diff_out = probe_debug_radiance(h_cell, h_pos, shade_n);
    (*pp).spec = vec3<f32>(0.0);
    (*pp).aux = vec3<f32>(0.0);
  }

  let direct_valid = ((*pp).state_bits & PP_STATE_DIRECT_VALID) != 0u;
  let indirect_valid = ((*pp).state_bits & PP_STATE_INDIRECT_VALID) != 0u;
  if (is_glass && (slot_state((*pp).slot_b) == SLOT_UNKNOWN || !indirect_valid)) {
    refl_dist = -2.0;
  }
  var out: LightOut;
  out.diff_irrad = vec4<f32>(f16_safe(diff_out * p), pack_diff_alpha(shade_n, indirect_valid));
  out.spec_emissive = vec4<f32>(f16_safe((*pp).spec * p), refl_dist);
  out.albedo_rough = unpack4x8unorm((*pp).albedo_rough);
  let is_emissive = own_aux.r > 0.0 || own_aux.g > 0.0 || own_aux.b > 0.0;
  var reactive = is_glass || is_emissive || ((*pp).state_bits & PP_STATE_LIGHT_REACTIVE) != 0u;
  if (!reactive) {
    reactive = cell_has_flicker_luminaire(h_cell);
  }
  let aux_flags = select(0u, AUX_FLAG_REACTIVE, reactive);
  out.aux = vec4<f32>(f16_safe((*pp).aux * p), pack_aux_alpha_flags(direct_valid, cls, aux_flags));
  return out;
}
