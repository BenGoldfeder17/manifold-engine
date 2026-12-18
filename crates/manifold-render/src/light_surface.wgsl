// Cell surface coordinates, corner ambient, and triplanar micro-grain helpers.
// Stage A: world fills this file. Must not reference manifold_assets::materials_wgsl().

fn triplanar_micro(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
  let w = abs(n);
  let uv = select(select(p.xy, p.xz, w.y > w.x && w.y > w.z), p.yz, w.x >= w.y && w.x >= w.z);
  let g1 = sky_noise2(uv * 22.0) - 0.5;
  let g2 = sky_noise2(uv * 54.0 + vec2<f32>(7.3, 2.9)) - 0.5;
  return vec2<f32>(g1, g2);
}

fn eval_corner_ambient(c: Cell, p: vec2<f32>) -> f32 {
  // Corners: 0=SE(1,0), 1=NE(1,1), 2=NW(0,1), 3=SW(0,0)
  let s_south = mix(c.ambient.w, c.ambient.x, clamp(p.x, 0.0, 1.0));
  let s_north = mix(c.ambient.z, c.ambient.y, clamp(p.x, 0.0, 1.0));
  return mix(s_south, s_north, clamp(p.y, 0.0, 1.0));
}

fn surface_uv_and_mat(
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  hit_index: u32,
) -> vec3<f32> {
  // Returns vec3(u, v, mat_id_as_f32)
  if (surf == SURF_FLOOR) {
    // The heaviest floor material at `pos` (primary hits mix the layers in shade_cell_primary).
    return vec3<f32>(fract(pos.x), fract(pos.y), f32(floor_mat_at(c, pos.xy)));
  }
  if (surf == SURF_CEIL) {
    return vec3<f32>(fract(pos.x), fract(pos.y), f32(cell_ceil_mat(c)));
  }
  if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    let ec = edge_coords(e, pos.xy);
    let fz = plane_at(c.floor, pos.xy);
    // A wall slab and an exit panel may carry their edge's material override; risers and soffits keep the cell's.
    let m = select(cell_wall_mat(c), edge_wall_mat(c, e), surf == SURF_WALL || surf == SURF_EXIT_PANEL);
    return vec3<f32>(clamp(ec.y, 0.0, 1.0), max(pos.z - fz, 0.0), f32(m));
  }
  let u_box = select(fract(pos.x + pos.y), fract(pos.y), abs(n.x) > 0.5);
  let v_box = fract(max(pos.z - c.floor.x, 0.0));
  return vec3<f32>(u_box, v_box, f32(cell_wall_mat(c)));
}

// Per-axis signs that lay override slot m's image upright (params.z = 1) on a surface of kind surf
// with geometric normal n: rows top-down and columns left to right as seen from the front
// (floors: north at the top). (1, 1) = legacy layout.
fn slot_upright_signs(surf: u32, n: vec3<f32>, m: u32) -> vec2<f32> {
  if (custom_pbr_slots.params[m].z < 0.5) { return vec2<f32>(1.0, 1.0); }
  if (surf == SURF_FLOOR) { return vec2<f32>(1.0, -1.0); }
  if (surf == SURF_CEIL) { return vec2<f32>(-1.0, -1.0); }
  if (surf == SURF_PILLAR || surf == SURF_PROP) {
    // Box projection: u runs along +y on x-facing sides and along +x on y-facing sides.
    let flip_u = select((n.y > 0.0), (n.x < 0.0), abs(n.x) > 0.5);
    return vec2<f32>(select(1.0, -1.0, flip_u), -1.0);
  }
  // Wall slabs, exit panels, risers and soffits: u runs counter-clockwise along the edge (right to
  // left seen from inside the cell) and v up the wall.
  return vec2<f32>(-1.0, -1.0);
}

// Sampling coordinates of override slot m at a cell-surface point (repeat sampler; not wrapped).
// uv_local is surface_uv_and_mat's uv. With upright off and world_uv off this is uv_local / scale bit-identically.
fn slot_uv(c: Cell, surf: u32, pos: vec3<f32>, n: vec3<f32>, hit_index: u32, uv_local: vec2<f32>, m: u32) -> vec2<f32> {
  var base = uv_local;
  if (custom_pbr_slots.params2[m].x > 0.0) { base = slot_world_coords(c, surf, pos, hit_index, uv_local); }
  return (base * slot_upright_signs(surf, n, m)) / max(custom_pbr_slots.params[m].x, 1.0e-3);
}

// slot_uv of a slot whose image drifts (params.w, params2.w = image repeats per second along the
// surface's u and v) at `time` seconds: the image moves towards +u / +v. Callers pass the frame
// time (this file is also part of the probe module, which has no frame uniform). The shift is
// wrapped to one repeat, and it is exactly zero for a slot that does not drift.
fn slot_uv_at(
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  hit_index: u32,
  uv_local: vec2<f32>,
  m: u32,
  time: f32,
) -> vec2<f32> {
  let uv = slot_uv(c, surf, pos, n, hit_index, uv_local, m);
  let rate = vec2<f32>(custom_pbr_slots.params[m].w, custom_pbr_slots.params2[m].w);
  if (rate.x == 0.0 && rate.y == 0.0) { return uv; }
  return uv - fract(rate * time) * slot_upright_signs(surf, n, m);
}

// The D4 element of a UV-origin code (cell_uv_code): mirror x (bit 2) first, then (code & 3)
// quarter turns counter-clockwise. CPU twin: manifold_core::world::UvOrigin::matrix.
fn uv_d4(code: u32, v: vec2<f32>) -> vec2<f32> {
  let r = select(v, vec2<f32>(-v.x, v.y), (code & 4u) != 0u);
  let k = code & 3u;
  let s0 = select(r, vec2<f32>(-r.y, r.x), k == 1u);
  let s1 = select(-r, vec2<f32>(r.y, -r.x), k == 3u);
  return select(s0, s1, (k & 2u) != 0u);
}

// Its inverse: turn back, then mirror.
fn uv_d4_inv(code: u32, v: vec2<f32>) -> vec2<f32> {
  let k = (4u - (code & 3u)) & 3u;
  let s0 = select(v, vec2<f32>(-v.y, v.x), k == 1u);
  let s1 = select(-v, vec2<f32>(v.y, -v.x), k == 3u);
  let r = select(s0, s1, (k & 2u) != 0u);
  return select(r, vec2<f32>(-r.x, r.y), (code & 4u) != 0u);
}

// Texture-space point (cells, 0..257) of cell-local floor point p: origin + M p.
fn cell_world_uv(c: Cell, p: vec2<f32>) -> vec2<f32> {
  return cell_uv_origin(c) + uv_d4(cell_uv_code(c), p);
}

// Unscaled texture-space coordinates of a cell-surface point for a world-UV slot: floors and
// ceilings cell_world_uv; walls, exit panels, risers and soffits (u = position along the wall in
// texture space, v = chart height, so courses stay level over sloped floors); others uv_local.
fn slot_world_coords(c: Cell, surf: u32, pos: vec3<f32>, hit_index: u32, uv_local: vec2<f32>) -> vec2<f32> {
  if (surf == SURF_FLOOR || surf == SURF_CEIL) {
    return cell_world_uv(c, pos.xy);
  }
  if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    let u_along = dot(cell_world_uv(c, pos.xy), uv_d4(cell_uv_code(c), edge_t(e)));
    return vec2<f32>(u_along, pos.z);
  }
  return uv_local;
}

// Triplanar projection of world-UV override slots on floors and ceilings (2 added to params2[m].z;
// issue #129). A steep floor seen only from above stretches its image down the slope, so such a
// slot blends up to three projections by the surface normal: from above (cell_world_uv, as without
// the flag) and from the two sides along the texture-space axes (u = texture y or x, v = chart
// height: the mapping risers and soffits facing the same way use, so a cliff meets terrain steps
// without a jump; wall slabs facing the same way run u the other way). A side projection tiles
// (slot_tiles_at) and drifts (slot_tri_uv_at) as such a riser does. CPU twin of the packing:
// surface_params::unpack_tiling.
fn slot_triplanar(m: u32) -> bool {
  let p2 = custom_pbr_slots.params2[m];
  return p2.x > 0.0 && p2.z >= 1.5;
}

// Stochastic tiling strength of slot m (0..1): params2.z without the triplanar flag.
fn slot_anti_tiling(m: u32) -> f32 {
  let z = custom_pbr_slots.params2[m].z;
  return select(z, z - 2.0, z >= 1.5);
}

// Share of each projection that is dropped, so gentle slopes (gradient below about 0.48) are
// drawn from above only and cost one sample set.
const TRI_CUTOFF: f32 = 0.05;

// Normal n of a cell surface with xy turned into texture space (uv_d4 is orthogonal).
fn slot_tri_normal(c: Cell, n: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(uv_d4(cell_uv_code(c), n.xy), n.z);
}

// Weights of the three projections for texture-space normal n_tex: x = the side projection along
// texture x, y = along texture y, z = from above. They sum to 1; (0, 0, 1) for a level surface.
fn slot_tri_weights(n_tex: vec3<f32>) -> vec3<f32> {
  let a2 = n_tex * n_tex;
  let p = a2 * a2;
  let s = p / max(p.x + p.y + p.z, 1.0e-6);
  let w = max(s - vec3<f32>(TRI_CUTOFF), vec3<f32>(0.0));
  // Drawn from above only: exactly (0, 0, 1). w.z / w.z can come out a little below 1 where the
  // shader compiler computes the division as a reciprocal multiply (fast math on Metal), and a
  // gentle slope must render bit for bit as it does without the flag.
  if (w.x == 0.0 && w.y == 0.0) { return vec3<f32>(0.0, 0.0, 1.0); }
  return w / max(w.x + w.y + w.z, 1.0e-6);
}

// Texture-space axis along which u of side projection proj (1 = along texture x, 2 = along
// texture y) grows: the direction a riser or soffit facing the same way runs its u. Those are
// reported in the cell on the far side of their edge, so their u is that cell's
// counter-clockwise edge tangent: the facing turned a quarter counter-clockwise seen from above
// in the chart (mirrored patches flip it). Wall slabs face into their own cell and run the other way.
fn slot_tri_u_tex(c: Cell, n_tex: vec3<f32>, proj: u32) -> vec2<f32> {
  let hand = select(1.0, -1.0, (cell_uv_code(c) & 4u) != 0u);
  let sx = select(-1.0, 1.0, n_tex.x >= 0.0);
  let sy = select(-1.0, 1.0, n_tex.y >= 0.0);
  return select(vec2<f32>(-sy * hand, 0.0), vec2<f32>(0.0, sx * hand), proj == 1u);
}

// Sign of both axes of a side projection: as on walls, upright slots run u and v the other way.
fn slot_tri_sign(m: u32) -> f32 { return select(1.0, -1.0, custom_pbr_slots.params[m].z > 0.5); }

// Unscaled texture-space coordinates (cells) of side projection proj (1 or 2) at pos: u along the
// projection's texture axis, v = chart height (what slot_world_coords gives a riser facing the
// same way; the stochastic tiling grid is evaluated here).
fn slot_tri_coords(c: Cell, pos: vec3<f32>, n_tex: vec3<f32>, proj: u32) -> vec2<f32> {
  return vec2<f32>(dot(cell_world_uv(c, pos.xy), slot_tri_u_tex(c, n_tex, proj)), pos.z);
}

// Sampling coordinates of triplanar slot m for side projection proj (1 or 2) at pos.
fn slot_tri_uv(c: Cell, pos: vec3<f32>, n_tex: vec3<f32>, proj: u32, m: u32) -> vec2<f32> {
  return slot_tri_coords(c, pos, n_tex, proj) * (slot_tri_sign(m) / max(custom_pbr_slots.params[m].x, 1.0e-3));
}

// slot_tri_uv of a slot whose image drifts, at `time` seconds: the image moves towards +u / +v of
// the side projection, as slot_uv_at moves it on a riser facing the same way.
fn slot_tri_uv_at(c: Cell, pos: vec3<f32>, n_tex: vec3<f32>, proj: u32, m: u32, time: f32) -> vec2<f32> {
  let uv = slot_tri_uv(c, pos, n_tex, proj, m);
  let rate = vec2<f32>(custom_pbr_slots.params[m].w, custom_pbr_slots.params2[m].w);
  if (rate.x == 0.0 && rate.y == 0.0) { return uv; }
  return uv - fract(rate * time) * slot_tri_sign(m);
}

// The one projection of slot m that rays taking a single sample use (reflections, glass, stylised
// GI): its sampling coordinates at `time` (uv, as slot_uv_at) and the unscaled texture-space point
// at which its stochastic tiling grid is evaluated (w, as slot_world_coords). A triplanar slot's
// floor or ceiling uses its heaviest projection.
struct SlotProj {
  uv: vec2<f32>,
  w: vec2<f32>,
}

fn slot_dominant_at(
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  hit_index: u32,
  uv_local: vec2<f32>,
  m: u32,
  time: f32,
) -> SlotProj {
  if ((surf == SURF_FLOOR || surf == SURF_CEIL) && slot_triplanar(m)) {
    let nt = slot_tri_normal(c, n);
    let w = slot_tri_weights(nt);
    if (max(w.x, w.y) > w.z) {
      let proj = select(2u, 1u, w.x >= w.y);
      return SlotProj(slot_tri_uv_at(c, pos, nt, proj, m, time), slot_tri_coords(c, pos, nt, proj));
    }
  }
  return SlotProj(
    slot_uv_at(c, surf, pos, n, hit_index, uv_local, m, time),
    slot_world_coords(c, surf, pos, hit_index, uv_local),
  );
}

// Periodic value noise in 0..1 on texture-space coordinates (cells): lattice spacing `spacing`
// (must divide 256, so n = 256 / spacing is a power of two), period 256 cells.
fn world_vnoise(w: vec2<f32>, spacing: f32, seed: u32) -> f32 {
  let mask = u32(256.0 / spacing) - 1u;
  let s = w / spacing;
  let i = floor(s);
  let f = s - i;
  let a = f * f * (3.0 - 2.0 * f);
  let x0 = bitcast<u32>(i32(i.x)) & mask;
  let x1 = (x0 + 1u) & mask;
  let y0 = bitcast<u32>(i32(i.y)) & mask;
  let y1 = (y0 + 1u) & mask;
  let v00 = hash_f32(x0 + y0 * 1031u, seed);
  let v10 = hash_f32(x1 + y0 * 1031u, seed);
  let v01 = hash_f32(x0 + y1 * 1031u, seed);
  let v11 = hash_f32(x1 + y1 * 1031u, seed);
  return mix(mix(v00, v10, a.x), mix(v01, v11, a.x), a.y);
}

// Two octaves (lattice 32 and 8 cells), centred: about -0.5..0.5.
fn world_macro_noise(w: vec2<f32>, seed: u32) -> f32 {
  return 0.6 * world_vnoise(w, 32.0, seed) + 0.4 * world_vnoise(w, 8.0, seed ^ 0x9E37u) - 0.5;
}

// params2.y taken apart: x = macro strength (0..1), y = macro hue (0..1, 8 bits). Without hue the
// strength is params2.y itself, bit for bit. CPU twin: surface_params::unpack_macro.
fn slot_macro(packed: f32) -> vec2<f32> {
  let q = floor(packed * 0.5);
  return vec2<f32>(packed - 2.0 * q, q / 255.0);
}

// Warm / cool tint of a world-UV slot's macro hue at texture-space point w: red and blue move in
// opposite directions by up to 30 % at hue 1 (green by 3 %), on the macro noise with its own seed.
fn slot_macro_tint(w: vec2<f32>, hue: f32) -> vec3<f32> {
  return vec3<f32>(1.0) + vec3<f32>(1.0, 0.1, -1.0) * (hue * 0.6 * world_macro_noise(w, 0x4855u));
}

// Stochastic tiling of a world-UV slot (strength slot_anti_tiling, from params2.z). Texture space
// is cut into a triangle grid: a square lattice of spacing h cells, each square split along one diagonal, h the
// power of two at or below the image size (clamped to 1/8..32 cells) so the lattice repeats every
// 256 cells like the texture space itself. Each lattice point carries a random offset of up to
// `strength` images, and a point inside a triangle blends the three copies of its corners:
// o0..o2 are their offsets in sampling coordinates and wt their weights (barycentric, sharpened,
// summing to 1; a corner's weight is zero on the opposite side, so the blend is continuous).
// CPU twin: reference::override_slot_tiles (at time 0; slot_tiles_at adds the drift).
struct SlotTiles {
  o0: vec2<f32>,
  o1: vec2<f32>,
  o2: vec2<f32>,
  wt: vec3<f32>,
}

fn slot_tile_offset(p: vec2<i32>, mask: u32, m: u32, strength: f32) -> vec2<f32> {
  let k = (bitcast<u32>(p.x) & mask) + (bitcast<u32>(p.y) & mask) * 1031u;
  return vec2<f32>(hash_f32(k, 0x5431u + m * 2u), hash_f32(k, 0x5432u + m * 2u)) * strength;
}

fn slot_tiles(w: vec2<f32>, m: u32) -> SlotTiles {
  let p2 = custom_pbr_slots.params2[m];
  let h = clamp(exp2(floor(log2(max(p2.x, 1.0e-3)) + 1.0e-4)), 0.125, 32.0);
  let mask = u32(256.0 / h) - 1u;
  let g = w / h;
  let i = floor(g);
  let f = g - i;
  let up = (f.x + f.y) > 1.0;
  // Corners: (0,0) below the diagonal or (1,1) above it, then (1,0) and (0,1).
  let wv = vec3<f32>(
    select(1.0 - f.x - f.y, f.x + f.y - 1.0, up),
    select(f.x, 1.0 - f.y, up),
    select(f.y, 1.0 - f.x, up),
  );
  let w2 = wv * wv;
  let w4 = w2 * w2;
  let ip = vec2<i32>(i);
  var t: SlotTiles;
  let strength = slot_anti_tiling(m);
  t.o0 = slot_tile_offset(ip + select(vec2<i32>(0, 0), vec2<i32>(1, 1), up), mask, m, strength);
  t.o1 = slot_tile_offset(ip + vec2<i32>(1, 0), mask, m, strength);
  t.o2 = slot_tile_offset(ip + vec2<i32>(0, 1), mask, m, strength);
  t.wt = w4 / max(w4.x + w4.y + w4.z, 1.0e-12);
  return t;
}

// Texture-space drift (cells) of world-UV slot m at `time` seconds (scroll in cells per second
// times time), wrapped to the 256-cell period of texture space. slot_uv_at moves the image by the
// same amount (modulo one repeat when the image size divides 256), so subtracting it from the
// point at which the triangle grid is evaluated makes the grid, its offsets and its blend move
// with the image instead of the image sliding under a still grid. Zero for a still slot.
fn slot_drift_cells(m: u32, time: f32) -> vec2<f32> {
  let rate = vec2<f32>(custom_pbr_slots.params[m].w, custom_pbr_slots.params2[m].w);
  if (rate.x == 0.0 && rate.y == 0.0) { return vec2<f32>(0.0); }
  return fract(rate * (custom_pbr_slots.params2[m].x / 256.0) * time) * 256.0;
}

// slot_tiles at texture-space point w of a slot whose image may drift (see slot_uv_at).
fn slot_tiles_at(w: vec2<f32>, m: u32, time: f32) -> SlotTiles {
  return slot_tiles(w - slot_drift_cells(m, time), m);
}

// The offset of the corner with the largest weight: one read instead of three, for paths that
// load single texels (reflections and GI in stylised shading, emission masks).
fn slot_tiles_nearest(t: SlotTiles) -> vec2<f32> {
  let a = select(t.o1, t.o0, t.wt.x >= t.wt.y);
  return select(t.o2, a, max(t.wt.x, t.wt.y) >= t.wt.z);
}

// Floor materials of a cell at cell-local p with their weights (they sum to 1): floor_mat, then
// the two layers of a floor splat (`FloorSplat`, issue #100) or the material of a floor blend.
// CPU twin: manifold_core::gpu::unpack_floor_weights.
struct FloorLayers {
  mats: vec3<u32>,
  w: vec3<f32>,
}

// The border noise of a splat layer of material m uses seed SPLAT_SEED + 2 m (^ 0x9E37 for its
// second octave): the noise belongs to the material, not the layer slot, so a material that sits
// in layer 0 of one cell and layer 1 of its neighbour meets itself across their shared edge.
const SPLAT_SEED: u32 = 0x535000u;
// Material m's height uses seeds SPLAT_HEIGHT_SEED + 2 m and the next one.
const SPLAT_HEIGHT_SEED: u32 = 0x484700u;

// Procedural height (0..1) of floor material m at texture-space point w (cells), which
// height-based splat blending compares (`FloorSplat::height_blend`): two octaves of value noise
// (lattice 0.25 and 0.0625 cells) seeded by the material id. CPU twin:
// manifold_core::splat::floor_material_height.
fn floor_mat_height(m: u32, w: vec2<f32>) -> f32 {
  let seed = SPLAT_HEIGHT_SEED + 2u * m;
  return 0.65 * world_vnoise(w, 0.25, seed) + 0.35 * world_vnoise(w, 0.0625, seed + 1u);
}

// Weight of one splat layer: its corner weights (word: SE, NE, NW, SW in bytes 0..3) mixed
// bilinearly, moved by a noise on texture-space coordinates and by dh (height-blend strength
// times the height of the layer's material less the height under it; 0 = no height blending),
// neither of which moves weights 0 and 1, so cells meet wholly painted and unpainted
// neighbours exactly, and sharpened around one half.
fn splat_layer_t(c: Cell, word: u32, p: vec2<f32>, seed: u32, dh: f32) -> f32 {
  if (word == 0u) { return 0.0; }
  let b = vec4<f32>(f32(word & 0xFFu), f32((word >> 8u) & 0xFFu), f32((word >> 16u) & 0xFFu), f32(word >> 24u)) / 255.0;
  let q = clamp(p, vec2<f32>(0.0), vec2<f32>(1.0));
  let a = mix(mix(b.w, b.x, q.x), mix(b.z, b.y, q.x), q.y);
  let x = c.floor_blend.x;
  let noise = f32((x >> 10u) & 0x3Fu) / 63.0;
  let h = max(0.5 * (1.0 - f32((x >> 16u) & 0xFFu) / 255.0), 0.002);
  let wuv = cell_world_uv(c, p);
  let nz = 0.5 * world_vnoise(wuv, 0.5, seed) + 0.5 * world_vnoise(wuv, 0.125, seed ^ 0x9E37u);
  var a2 = a + (nz - 0.5) * noise * 4.0 * a * (1.0 - a);
  if (dh != 0.0) { a2 = a2 + dh * 8.0 * a * (1.0 - a); }
  return smoothstep(0.5 - h, 0.5 + h, a2);
}

// Weight of a line layer (`FloorLine`; word: bits 0-9 angle, 10-20 offset, 21-26 half width,
// 27-31 soft): the half-plane d > 0 (half width 0) or the strip |d| < half width, with a soft
// band centred on each edge. CPU twin: manifold_core::splat::unpack_line_t.
fn splat_line_t(word: u32, p: vec2<f32>) -> f32 {
  let angle = (f32(word & 0x3FFu) - 512.0) / 512.0 * PI;
  let offset = (f32((word >> 10u) & 0x7FFu) - 1024.0) / 512.0;
  let hw = f32((word >> 21u) & 0x3Fu) / 63.0;
  let soft = f32(word >> 27u) / 62.0;
  let d = dot(p - vec2<f32>(0.5), vec2<f32>(cos(angle), sin(angle))) - offset;
  let s = select(d, hw - abs(d), hw > 0.0);
  return select(select(0.0, 1.0, s > 0.0), smoothstep(-0.5 * soft, 0.5 * soft, s), soft > 0.0);
}

fn cell_floor_layers(c: Cell, p: vec2<f32>) -> FloorLayers {
  var o: FloorLayers;
  o.mats = vec3<u32>(cell_floor_mat(c));
  o.w = vec3<f32>(1.0, 0.0, 0.0);
  if (cell_floor_splat_on(c)) {
    o.mats = vec3<u32>(cell_floor_mat(c), c.floor_blend.x & 0xFFu, c.floor_blend.x >> 24u);
    // Height-based blending: each corner layer's weight moves by how much higher its material
    // stands than what lies under it (floor_mat for layer 0, floor_mat and layer 0 mixed for
    // layer 1). Skipped, and the heights not evaluated, at strength 0.
    let hs = cell_splat_height_blend(c);
    var wuv = vec2<f32>(0.0);
    var h_base = 0.0;
    var h_a = 0.0;
    var dha = 0.0;
    if (hs > 0.0) {
      wuv = cell_world_uv(c, p);
      h_base = floor_mat_height(o.mats.x, wuv);
      h_a = floor_mat_height(o.mats.y, wuv);
      dha = hs * (h_a - h_base);
    }
    let ta = splat_layer_t(c, c.floor_blend.y, p, SPLAT_SEED + 2u * o.mats.y, dha);
    // Bit 8 of x: layer 1 is corner weights (set) or a line layer (clear).
    var tb: f32;
    if ((c.floor_blend.x & 0x100u) != 0u) {
      var dhb = 0.0;
      if (hs > 0.0) { dhb = hs * (floor_mat_height(o.mats.z, wuv) - (h_base * (1.0 - ta) + h_a * ta)); }
      tb = splat_layer_t(c, c.floor_blend.z, p, SPLAT_SEED + 2u * o.mats.z, dhb);
    } else {
      tb = splat_line_t(c.floor_blend.z, p);
    }
    o.w = vec3<f32>((1.0 - ta) * (1.0 - tb), ta * (1.0 - tb), tb);
  } else if (cell_floor_blend_on(c)) {
    let t = cell_floor_blend_t(c, p);
    o.mats.y = cell_floor_blend_mat(c);
    o.w = vec3<f32>(1.0 - t, t, 0.0);
  }
  return o;
}

// The heaviest floor material at p (the earlier layer on a tie): what rays that take one
// material see (reflections; the G-buffer's material id).
fn floor_mat_at(c: Cell, p: vec2<f32>) -> u32 {
  if (!cell_floor_splat_on(c)) { return cell_floor_mat_at(c, p); }
  let l = cell_floor_layers(c, p);
  var m = l.mats.x;
  var w = l.w.x;
  if (l.w.y > w) { m = l.mats.y; w = l.w.y; }
  if (l.w.z > w) { m = l.mats.z; }
  return m;
}

// Mean colour and roughness (custom_pbr_slots.mean) of the floor at p, mixed over its layers.
fn floor_mean_at(c: Cell, p: vec2<f32>) -> vec4<f32> {
  if (!cell_floor_splat_on(c)) {
    return mix(custom_pbr_slots.mean[cell_floor_mat(c)], custom_pbr_slots.mean[cell_floor_blend_mat(c)], cell_floor_blend_t(c, p));
  }
  let l = cell_floor_layers(c, p);
  return custom_pbr_slots.mean[l.mats.x] * l.w.x + custom_pbr_slots.mean[l.mats.y] * l.w.y + custom_pbr_slots.mean[l.mats.z] * l.w.z;
}

// Water surfaces (`Cell::water`, issue #131). A cell's water is a plane; whatever a ray hits
// below it is seen through the water. Nothing here changes what rays hit.

// Depth (cells) over which the surface's gloss fades in at the waterline.
const WATER_EDGE: f32 = 0.015;

struct WaterHit {
  cover: f32,        // share of the water colour over the hit: 1 - exp(-path / clarity)
  surface: f32,      // 1 where the ray came down through the surface (0 at the waterline, from below, or dry)
  entry: vec3<f32>,  // where the ray entered the water, hit chart (may lie outside the cell's square)
}

// Water between a ray and its hit at pos in cell c: dir is the ray's unit direction in the hit
// chart and t_max its length (a ray that starts under water is covered along all of it). A hit
// above the plane gets no cover, even from a camera under water (documented limit, AGENTS.md).
fn water_hit(c: Cell, pos: vec3<f32>, dir: vec3<f32>, t_max: f32) -> WaterHit {
  var o = WaterHit(0.0, 0.0, pos);
  if (!cell_water_on(c)) { return o; }
  let pl = cell_water_plane(c);
  let depth = plane_at(pl, pos.xy) - pos.z;
  if (depth <= 0.0) { return o; }
  // How fast the ray sinks below the surface per unit length; <= 0 for a ray that rises to it.
  let sink = pl.y * dir.x + pl.z * dir.y - dir.z;
  var path = t_max;
  if (sink > 1.0e-4 && depth / sink < t_max) {
    path = depth / sink;
    o.entry = pos - dir * path;
    o.surface = clamp(depth / WATER_EDGE, 0.0, 1.0);
  }
  o.cover = 1.0 - exp(-path / max(cell_water_clarity(c), 1.0e-3));
  return o;
}

// The water colour of cell c, linear: the mean colour of its water material.
fn water_colour_lin(c: Cell) -> vec3<f32> {
  return max(custom_pbr_slots.mean[cell_water_mat(c)].rgb, vec3<f32>(0.0));
}

// Height field of the ripples on texture-space coordinates w: two octaves of value noise that
// drift in different directions.
fn water_ripple_height(w: vec2<f32>, time: f32) -> f32 {
  return 0.6 * world_vnoise(w + time * vec2<f32>(0.11, 0.07), 0.25, 0x574131u)
    + 0.4 * world_vnoise(w + time * vec2<f32>(-0.09, 0.13), 0.125, 0x574132u);
}

// Unit normal of cell c's water surface at chart point p (on the surface), with ripples of
// strength amp (0 = the plane's own normal). Continuous across cells on texture space.
fn water_normal(c: Cell, p: vec2<f32>, amp: f32, time: f32) -> vec3<f32> {
  let pl = cell_water_plane(c);
  var n = vec3<f32>(-pl.y, -pl.z, 1.0);
  if (amp > 0.0) {
    let w = cell_world_uv(c, p);
    let e = 0.02;
    let h0 = water_ripple_height(w, time);
    let g_tex = vec2<f32>(water_ripple_height(w + vec2<f32>(e, 0.0), time) - h0, water_ripple_height(w + vec2<f32>(0.0, e), time) - h0) / e;
    n = n - vec3<f32>(uv_d4_inv(cell_uv_code(c), g_tex) * (0.035 * amp), 0.0);
  }
  return normalize(n);
}

// Albedo (linear) and roughness of a surface point of cell c as rays other than primary ones see
// it (reflections, bounce light, probes): tinted by the water straight above it.
fn water_secondary(c: Cell, pos: vec3<f32>, albedo_rough: vec4<f32>) -> vec4<f32> {
  let wh = water_hit(c, pos, vec3<f32>(0.0, 0.0, -1.0), 1.0e9);
  if (wh.cover <= 0.0) { return albedo_rough; }
  return vec4<f32>(mix(albedo_rough.rgb, water_colour_lin(c), wh.cover), mix(albedo_rough.a, 0.1, wh.surface));
}
