// Pass 2: Ray-Traced PBR Direct Lighting, Soft Area Shadows, Multi-Bounce Reflections & Diffuse GI.
// Precede with `manifold_core::wgsl::prelude()`, `manifold_assets::materials_wgsl()`, and `march.wgsl`.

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

struct GpuDynamicLight {
  // xyz = light position in target cell's chart, w = radius
  pos_radius: vec4<f32>,
  // rgb = linear light color, w = intensity
  color_intensity: vec4<f32>,
  // xyz = normalized spotlight direction, w = spot_cos (<= 0 means point light)
  spot_dir_cos: vec4<f32>,
  // x = target cell_id, y = flicker_seed, z = pad, w = pad
  cell_flags: vec4<u32>,
}

struct CustomPbrSlots {
  // per material id 0..255 (game ids 128..254 included), 4 per vec4
  slots: array<vec4<u32>, 64>,
  // rgb = linear emissive colour x strength (masked per texel by the ORM alpha), a = 1 when overridden
  emissive: array<vec4<f32>, 256>,
  // x = image size in cells (scale), yzw reserved (0)
  params: array<vec4<f32>, 256>,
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
@group(0) @binding(16) var t_custom_pbr: texture_2d_array<f32>;
@group(0) @binding(17) var<uniform> custom_pbr_slots: CustomPbrSlots;
// Repeat + trilinear sampler for mesh base-colour textures (primary hits only, outside the ray walk).
@group(0) @binding(18) var s_mesh_tex: sampler;
// Large (1024x1024) mesh texture layers, for triangles whose tex_layer has MESH_TEX_LARGE_BIT.
@group(0) @binding(19) var t_mesh_tex_large: texture_2d_array<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_light(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

struct LightOut {
  @location(0) diff_irrad: vec4<f32>,    // Rgba16Float: noisy diffuse irradiance (rgb) + hit_t (a)
  @location(1) spec_emissive: vec4<f32>, // Rgba16Float: specular + emissive (rgb)
  @location(2) albedo_rough: vec4<f32>,  // Rgba8Unorm:  surface albedo (rgb) + roughness (a)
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

fn srgb_to_lin(c: vec3<f32>) -> vec3<f32> {
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// Mip bias of mesh base-colour textures: slightly sharper than the footprint asks, since TSR
// accumulates jittered samples over frames. Chosen by eye on a receding tiled floor: -0.5 left a
// faint moire far away, 0 looked no cleaner than -0.25 but slightly softer mid-distance.
const MESH_TEX_LOD_BIAS: f32 = -0.25;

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

// Mip level of a `tdim`-texel mesh texture at a primary hit: texels per cell along the surface
// (sqrt of UV area over local area, times the texture size, times local units per cell from the
// instance's cell-to-local rows) times the pixel footprint in cells, stretched by the view angle
// (geometric mean of the two footprint axes, 1 and 1/cos), plus MESH_TEX_LOD_BIAS. No dpdx/dpdy.
fn mesh_tex_lod(inst: GpuMeshInst, tri: GpuMeshTri, tdim: f32, footprint: f32, cos_view: f32) -> f32 {
  let duv1 = tri.uv01.zw - tri.uv01.xy;
  let duv2 = tri.uv2.xy - tri.uv01.xy;
  let uv_area = abs(duv1.x * duv2.y - duv1.y * duv2.x);
  let geo_area = length(cross(tri.e1, tri.e2));
  let local_per_cell = length(inst.c2l_row0.xyz);
  let texels_per_cell = sqrt(uv_area / max(geo_area, 1.0e-20)) * tdim * local_per_cell;
  let texels_per_px = texels_per_cell * footprint / sqrt(clamp(cos_view, 0.02, 1.0));
  return log2(max(texels_per_px, 1.0e-6)) + MESH_TEX_LOD_BIAS;
}

// Filtered base-colour texel (sRGB-encoded rgb, alpha) of a textured mesh triangle at `uv`.
fn mesh_base_texel(inst: GpuMeshInst, tri: GpuMeshTri, uv: vec2<f32>, footprint: f32, cos_view: f32) -> vec4<f32> {
  if (mesh_tri_is_large(tri)) {
    let tdim = f32(textureDimensions(t_mesh_tex_large).x);
    let lod = mesh_tex_lod(inst, tri, tdim, footprint, cos_view);
    return textureSampleLevel(t_mesh_tex_large, s_mesh_tex, uv, mesh_tri_layer(tri), lod);
  }
  let tdim = f32(textureDimensions(t_mesh_tex).x);
  let lod = mesh_tex_lod(inst, tri, tdim, footprint, cos_view);
  return textureSampleLevel(t_mesh_tex, s_mesh_tex, uv, mesh_tri_layer(tri), lod);
}

fn custom_pbr_scale(m: u32) -> f32 { return max(custom_pbr_slots.params[m].x, 1.0e-3); }

// Mip level of a custom PBR override at a primary hit: texels per cell (array side / scale)
// times the true pixel footprint in cells, stretched by the view angle, plus MESH_TEX_LOD_BIAS.
fn custom_pbr_lod(sc: f32, tex_footprint: f32, cos_view: f32) -> f32 {
  let tdim = f32(textureDimensions(t_custom_pbr).x);
  let texels_per_px = tdim / sc * tex_footprint / sqrt(clamp(cos_view, 0.02, 1.0));
  return log2(max(texels_per_px, 1.0e-6)) + MESH_TEX_LOD_BIAS;
}

fn sky_noise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash_f32(u32(i32(i.x) & 1023) + u32(i32(i.y) & 1023) * 1031u, 19u);
  let b = hash_f32(u32(i32(i.x + 1.0) & 1023) + u32(i32(i.y) & 1023) * 1031u, 19u);
  let c = hash_f32(u32(i32(i.x) & 1023) + u32(i32(i.y + 1.0) & 1023) * 1031u, 19u);
  let d = hash_f32(u32(i32(i.x + 1.0) & 1023) + u32(i32(i.y + 1.0) & 1023) * 1031u, 19u);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_sky_radiance(ray_d: vec3<f32>) -> vec3<f32> {
  let zen = srgb_to_lin(u.sky_zenith.rgb);
  let hor = srgb_to_lin(u.sky_horizon.rgb);
  let elev = max(ray_d.z, 0.0);
  let up_t = pow(elev, 0.58);
  var sky = mix(hor, zen, up_t);

  // Subtle horizon atmospheric scattering band
  let horiz_glow = exp(-elev * 7.5);
  sky = sky + hor * horiz_glow * 0.28;

  // Rayleigh + Mie solar scattering halo & sharp sun disc
  let sun_d = normalize(u.sun_dir.xyz);
  let mu = max(dot(ray_d, sun_d), 0.0);
  let sun_lin = srgb_to_lin(u.sun_color.rgb) * u.sky_zenith.w;
  let mie_wide = pow(mu, 6.0) * 0.16;
  let mie_tight = pow(mu, 48.0) * 0.45;
  let disc = smoothstep(0.9986, 0.9996, mu) * 8.0;
  sky = sky + sun_lin * (mie_wide + mie_tight + disc);

  // Soft sunlit procedural cloud layer above horizon
  if (ray_d.z > 0.04) {
    let cuv = ray_d.xy / (ray_d.z + 0.18) * 1.45 + vec2<f32>(u.light_time.w * 0.006, 0.0);
    let cl = sky_noise2(cuv) * 0.58 + sky_noise2(cuv * 2.3 + vec2<f32>(4.1, 1.7)) * 0.28 + sky_noise2(cuv * 5.1) * 0.14;
    let density = smoothstep(0.54, 0.84, cl) * smoothstep(0.04, 0.28, ray_d.z) * 0.52;
    let cloud_lit = mix(hor * 0.85 + vec3<f32>(0.08), sun_lin * 0.95 + hor * 0.5, 0.45 + 0.55 * pow(mu, 2.0));
    sky = mix(sky, cloud_lit, density);
  }
  return max(sky, vec3<f32>(0.0));
}

// Physically-based Cook-Torrance GGX + Schlick Fresnel specular BRDF term (returns specular radiance)
fn ggx_specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
  let ndl = max(dot(n, l), 0.0);
  let ndv = max(dot(n, v), 0.001);
  if (ndl <= 0.0) { return vec3<f32>(0.0); }
  let h = normalize(l + v);
  let ndh = max(dot(n, h), 0.0);
  let vdh = max(dot(v, h), 0.0);
  let r = clamp(rough, 0.045, 1.0);
  let a = r * r;
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let d = a2 / max(PI * denom * denom, 1.0e-5);
  let k = (r + 1.0) * (r + 1.0) * 0.125;
  let gv = ndv / (ndv * (1.0 - k) + k);
  let gl = ndl / (ndl * (1.0 - k) + k);
  let g = gv * gl;
  let f = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);
  return min((d * g * f) / max(4.0 * ndv * ndl, 0.001), vec3<f32>(16.0)) * ndl;
}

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
    // The side of the cell's floor blend `pos` is on (primary hits blend across the band in fs_light).
    return vec3<f32>(fract(pos.x), fract(pos.y), f32(cell_floor_mat_at(c, pos.xy)));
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

fn cosine_hemisphere(n: vec3<f32>, r1: f32, r2: f32) -> vec3<f32> {
  let phi = TAU * r1;
  let cos_theta = sqrt(clamp(1.0 - r2, 0.0, 1.0));
  let sin_theta = sqrt(clamp(r2, 0.0, 1.0));
  let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.9);
  let t = normalize(cross(up_ref, n));
  let b = cross(n, t);
  return normalize(t * (cos(phi) * sin_theta) + b * (sin(phi) * sin_theta) + n * cos_theta);
}

struct CellSurfMat {
  albedo: vec3<f32>,
  rough: f32,
  gloss: f32,
  metallic: f32,
  emissive: vec3<f32>,
  bump: vec3<f32>,
}

// Procedural material plus the optional image override of one cell surface (primary hits).
// `tex_footprint` is the true pixel footprint in cells and `cos_view` the view cosine in the
// hit chart, both for the override's mip level. The only place primary hits on cell surfaces
// evaluate a material (fs_light calls it once, or twice inside a floor blend's band).
fn eval_cell_surface(mi: MatIn, m_surf: u32, tex_footprint: f32, cos_view: f32) -> CellSurfMat {
  var o: CellSurfMat;
  let s = evaluate_material(mi);
  o.albedo = s.albedo;
  o.rough = s.rough;
  o.gloss = s.gloss;
  o.metallic = clamp((s.gloss - 0.45) * 1.9, 0.0, 0.94);
  o.emissive = s.emissive * srgb_to_lin(u.light_time.rgb);
  o.bump = s.bump;
  // Optional custom image-based PBR texture override (`assets/textures/custom/<slug>_{albedo,normal,orm}.png`)
  if (mi.mat < 255u && m_surf != 6u) {
    let slot_v = custom_pbr_slots.slots[mi.mat >> 2u];
    let base_layer = slot_v[mi.mat & 3u];
    if (base_layer != NO_MESH_TEX) {
      // Filtered (bilinear up close, trilinear mips far away) at the level the true pixel
      // footprint and the view angle in the hit chart ask for; the repeat sampler tiles `uvs`.
      let sc = custom_pbr_scale(mi.mat);
      let uvs = mi.uv / sc;
      let lod = custom_pbr_lod(sc, tex_footprint, cos_view);
      let c_alb = textureSampleLevel(t_custom_pbr, s_mesh_tex, uvs, i32(base_layer), lod).rgb;
      let c_nrm = textureSampleLevel(t_custom_pbr, s_mesh_tex, uvs, i32(base_layer + 1u), lod).rgb * 2.0 - vec3<f32>(1.0);
      let c_orm4 = textureSampleLevel(t_custom_pbr, s_mesh_tex, uvs, i32(base_layer + 2u), lod);
      let c_orm = c_orm4.rgb;
      o.albedo = clamp(c_alb * mix(0.60, 1.0, c_orm.r), vec3<f32>(0.02), vec3<f32>(0.98));
      o.rough = clamp(c_orm.g, 0.04, 1.0);
      o.metallic = clamp(c_orm.b, 0.0, 0.98);
      o.gloss = clamp(mix((1.0 - o.rough) * 0.48, 0.94, o.metallic), 0.02, 0.96);
      o.bump = normalize(vec3<f32>(c_nrm.x, c_nrm.y, max(c_nrm.z, 0.25)));
      // The override's own emission replaces the procedural material's (a neon slot overridden
      // by a photo no longer glows); the ORM alpha masks it per texel.
      let ce = custom_pbr_slots.emissive[mi.mat];
      if (ce.a > 0.5) {
        o.emissive = ce.rgb * c_orm4.a * srgb_to_lin(u.light_time.rgb);
      }
    }
  }
  return o;
}

@fragment
fn fs_light(@builtin(position) frag: vec4<f32>) -> LightOut {
  let ip = vec2<i32>(frag.xy);
  let pos_t = textureLoad(t_g_pos_t, ip, 0);
  let ids = textureLoad(t_g_ids, ip, 0).xy;
  let nm = textureLoad(t_g_norm_mot, ip, 0);

  let hit_pos = pos_t.xyz;
  let hit_t = pos_t.w;

  let hit_cell = ids.x & 0xFFFFu;
  let hit_part = (ids.x >> 24u) & 0xFFu;
  let hit_surf = ids.y & 0xFu;
  let hit_index = (ids.y >> 4u) & 0xFFu;
  let hit_mirrored = ((ids.y >> 12u) & 1u) != 0u;
  let hit_extra = ids.y >> 13u;

  let rw = max(u.res_info.x, 1.0);
  let rh = max(u.res_info.y, 1.0);
  let sample_px = frag.xy + vec2<f32>(u.cam_right_jx.w, u.cam_up_jy.w);
  let ndc_x = (sample_px.x / rw) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sample_px.y / rh) * 2.0;
  let primary_dir = normalize(
    u.cam_fwd_aspect.xyz
    + (u.cam_right_jx.xyz * (ndc_x * u.cam_fwd_aspect.w) + u.cam_up_jy.xyz * ndc_y) * u.cam_pos_tan.w
  );

  var out: LightOut;
  if (hit_surf == SURF_MISS || hit_surf == SURF_VOID || hit_cell >= u.counts.y) {
    let bg = select(vec3<f32>(0.0), srgb_to_lin(u.fog_info.rgb), hit_surf == SURF_MISS);
    out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, hit_t);
    out.spec_emissive = vec4<f32>(bg, 1.0);
    out.albedo_rough = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return out;
  }

  if (hit_surf == SURF_SKY) {
    let sky_col = eval_sky_radiance(primary_dir);
    out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, hit_t);
    out.spec_emissive = vec4<f32>(sky_col, 1.0);
    out.albedo_rough = vec4<f32>(clamp(sky_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    return out;
  }

  let geom_n = decode_oct_normal(nm.xy);
  let c = cells[hit_cell];
  let time = u.light_time.w;
  let footprint = max(hit_t * u.cam_pos_tan.w * 2.0 / rh, 0.0015);

  var albedo = vec3<f32>(0.5);
  var rough = 0.8;
  var gloss = 0.04;
  var metallic = 0.0;
  var emissive = vec3<f32>(0.0);
  var shade_n = geom_n;
  // A view-model hit may lie beyond a wall: no shadow or bounce rays from it (see below).
  var hit_view_model = false;

  if (hit_surf == SURF_MESH) {
    // Unpack the mesh payload (see gbuffer.wgsl) and recompute the barycentrics from the hit
    // point in the instance's local space.
    let inst_idx = min(hit_index | ((hit_extra & 0xFFu) << 8u), max(u.counts.w, 1u) - 1u);
    let inst = mesh_insts[inst_idx];
    let rel_tri = hit_part | (((hit_extra >> 8u) & 0x7FFu) << 8u);
    let tri = mesh_tris[inst.inst_info.w + rel_tri];
    let p_local = vec3<f32>(
      dot(inst.c2l_row0.xyz, hit_pos) + inst.c2l_row0.w,
      dot(inst.c2l_row1.xyz, hit_pos) + inst.c2l_row1.w,
      dot(inst.c2l_row2.xyz, hit_pos) + inst.c2l_row2.w,
    );
    let bary = mesh_tri_bary(tri, p_local);
    // Base colour and texture are both sRGB-encoded albedo (decoded once, in the resolve pass).
    var col = unpack_rgba8_wgsl(tri.rgba).rgb;
    if (mesh_tri_has_texture(tri)) {
      let flip = hit_mirrored != ((u.mode_flags.w & 1u) != 0u);
      let d_hit = dir_in_hit_chart(primary_dir, (ids.x >> 22u) & 3u, flip);
      let cos_view = abs(dot(geom_n, normalize(d_hit)));
      // The true pixel footprint: `footprint` is floored for the micro-grain band, which would
      // set a minimum mip level on meshes close to the camera.
      let tex_footprint = hit_t * u.cam_pos_tan.w * 2.0 / rh;
      let tcol = mesh_base_texel(inst, tri, mesh_tri_uv(tri, bary.x, bary.y), tex_footprint, cos_view);
      col = col * tcol.rgb;
    }
    rough = clamp(f32(tri.rough_emit & 0xFFFFu) / 65535.0, 0.05, 0.98);
    let emit_s = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    // Tactile triplanar micro-grain & subtle normal detail so every 3D .glb looks physically milled/painted instead of flat plastic!
    let micro = triplanar_micro(hit_pos * 1.4, geom_n);
    // Textured triangles carry their own detail: the procedural grain is only for flat-coloured
    // props, and on textured surfaces it shimmers as noise under the jittered upscaler.
    let band = select(clamp(1.0 - footprint * 22.0, 0.0, 1.0), 0.0, mesh_tri_has_texture(tri));
    let grain_amp = mix(0.035, 0.09, rough) * band;
    albedo = clamp(col * (1.0 + micro.x * grain_amp), vec3<f32>(0.02), vec3<f32>(0.96));
    rough = clamp(rough + micro.y * 0.06 * band, 0.05, 0.98);
    // Infer metallic finish for low-roughness neutral/gold alloys vs painted dielectrics
    let max_c = max(albedo.r, max(albedo.g, albedo.b));
    let min_c = min(albedo.r, min(albedo.g, albedo.b));
    let sat = (max_c - min_c) / max(max_c, 0.01);
    let is_gold_like = albedo.r > 0.65 && albedo.g > 0.45 && albedo.b < 0.40;
    let inferred_metal = clamp(select(0.0, (0.45 - rough) * 2.2, rough < 0.42 && (sat < 0.22 || is_gold_like)), 0.0, 0.88);
    // Authored metallic (glTF metallicFactor) when set; the colour heuristic otherwise.
    metallic = max(inferred_metal, min(mesh_tri_metallic(tri), 0.94));
    gloss = clamp(mix((1.0 - rough) * 0.45, 0.88, metallic), 0.04, 0.90);
    let up_m = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(geom_n.z) < 0.9);
    let tm = normalize(cross(up_m, geom_n));
    let bm = cross(geom_n, tm);
    shade_n = normalize(geom_n + (tm * micro.x + bm * micro.y) * (0.09 * band));
    emissive = srgb_to_lin(albedo) * emit_s * 1.35;
    if ((inst.inst_info.z & 2u) != 0u) {
      emissive = emissive + vec3<f32>(0.12, 0.55, 0.95);
    }
    hit_view_model = (inst.inst_info.z & INST_FLAG_VIEWMODEL) != 0u;
  } else if (hit_surf == SURF_SPRITE) {
    let sp = sprites[min(hit_index | (((hit_extra >> 10u) & 0xFFu) << 8u), max(u.counts.z, 1u) - 1u)];
    let facing = (hit_extra >> 8u) & 3u;
    let u_sp = f32(hit_part) / 255.0;
    let v_sp = f32(hit_extra & 0xFFu) / 255.0;
    let texel = textureLoad(t_sprite_atlas, sprite_atlas_texel(sprite_kind(sp), facing, sprite_frame(sp), u_sp, v_sp), 0);
    // Per-sprite tint (white = unchanged) colours both the albedo and the glow.
    let tinted = texel.rgb * sprite_tint(sp);
    albedo = tinted;
    rough = 0.75;
    gloss = 0.05;
    emissive = srgb_to_lin(tinted) * sp.shape.z * 1.6;
  } else {
    let uvm = surface_uv_and_mat(c, hit_surf, hit_pos, geom_n, hit_index);
    let lk = cell_light(c);
    let ll = light_flicker_level(lk, hit_cell, time);
    var m_surf = 2u;
    if (hit_surf == SURF_FLOOR) { m_surf = 0u; }
    else if (hit_surf == SURF_CEIL) { m_surf = 1u; }
    else if (hit_surf == SURF_PILLAR) { m_surf = 4u; }
    else if (hit_surf == SURF_PROP) { m_surf = 5u; }
    else if (hit_surf == SURF_EXIT_PANEL) { m_surf = select(6u, 2u, edge_has_wall_mat(c.e_info[min(hit_index, 3u)])); }
    else if (hit_surf == SURF_RISER || hit_surf == SURF_SOFFIT) { m_surf = 7u; }

    var min_in: MatIn;
    min_in.mat = u32(uvm.z);
    min_in.surf = m_surf;
    min_in.uv = uvm.xy;
    min_in.cell_hash = cell_hash(c);
    min_in.zone = cell_zone(c);
    min_in.footprint = footprint;
    min_in.light_level = ll;
    min_in.light_kind = lk;
    min_in.time = time;

    // View cosine in the hit chart and the true pixel footprint (`footprint` is floored for the
    // procedural grain), for the mip level of image overrides.
    let d_hit = dir_in_hit_chart(primary_dir, (ids.x >> 22u) & 3u, hit_mirrored != ((u.mode_flags.w & 1u) != 0u));
    let cos_view_o = abs(dot(geom_n, normalize(d_hit)));
    let tex_fp = hit_t * u.cam_pos_tan.w * 2.0 / rh;
    // Inside a floor blend's band (`Cell::floor_blend`) the two floor materials are evaluated and
    // mixed by weight; everywhere else this runs once with `min_in` as it is.
    let bt = select(0.0, cell_floor_blend_t(c, hit_pos.xy), hit_surf == SURF_FLOOR);
    let two = bt > 0.0 && bt < 1.0;
    var acc: CellSurfMat;
    for (var k = 0u; k < select(1u, 2u, two); k = k + 1u) {
      var mi = min_in;
      var wk = 1.0;
      if (two) {
        mi.mat = select(cell_floor_mat(c), cell_floor_blend_mat(c), k == 1u);
        wk = select(1.0 - bt, bt, k == 1u);
      }
      let sm = eval_cell_surface(mi, m_surf, tex_fp, cos_view_o);
      acc.albedo = acc.albedo + sm.albedo * wk;
      acc.rough = acc.rough + sm.rough * wk;
      acc.gloss = acc.gloss + sm.gloss * wk;
      acc.metallic = acc.metallic + sm.metallic * wk;
      acc.emissive = acc.emissive + sm.emissive * wk;
      acc.bump = acc.bump + sm.bump * wk;
    }
    albedo = acc.albedo;
    rough = acc.rough;
    gloss = acc.gloss;
    metallic = acc.metallic;
    emissive = acc.emissive;
    var bump_ts = acc.bump;

    // Perturb shading normal gently from procedural or image-based tangent-space normal map
    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(geom_n.z) < 0.9);
    let tang = normalize(cross(up_ref, geom_n));
    let bitang = cross(geom_n, tang);
    shade_n = normalize(tang * bump_ts.x * 0.42 + bitang * bump_ts.y * 0.42 + geom_n * bump_ts.z);

    // Wall signage / decor overlay (32 built-in decors)
    if (hit_surf == SURF_WALL && hit_index < 4u) {
      let dec_id = edge_decor(c.e_info[hit_index]);
      if (dec_id > 0u && dec_id < 32u) {
        let dr = decor_rects[dec_id];
        let pl = dr.placement;
        if (uvm.x >= pl.x && uvm.x <= pl.y && uvm.y >= pl.z && uvm.y <= pl.w) {
          let lu = (uvm.x - pl.x) / max(pl.y - pl.x, 1.0e-4);
          let lv = 1.0 - (uvm.y - pl.z) / max(pl.w - pl.z, 1.0e-4);
          let auv = vec2<f32>(mix(dr.uv.x, dr.uv.z, lu), mix(dr.uv.y, dr.uv.w, lv));
          let ddim = vec2<i32>(textureDimensions(t_decor_atlas));
          let dp = clamp(vec2<i32>(auv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
          let dtex = textureLoad(t_decor_atlas, dp, 0);
          albedo = mix(albedo, dtex.rgb, dtex.a);
          if (dec_id == DECOR_EXIT_SIGN || dec_id == DECOR_FIRE_ALARM || dec_id == DECOR_NEON_SIGN || dec_id == DECOR_MEDBAY_CROSS || dec_id == DECOR_STAINED_ROSE || dec_id == DECOR_AIRLOCK_STATUS) {
            emissive = emissive + srgb_to_lin(dtex.rgb) * dtex.a * 2.2;
          }
        }
      }
    }

    // Floor decal of the cell (`Cell::decal`): reflective puddle, ice patch, oil slick, jump chevron,
    // glowing rune and any decal added from data. Wet and glow come from the decal table.
    if (hit_surf == SURF_FLOOR) {
      let dcl = cell_decal(c);
      if (dcl > 0u && dcl < u.vfx_counts.x) {
        let dr = decal_rects[dcl];
        let pl = dr.c;
        if (uvm.x >= pl.x && uvm.x <= pl.y && uvm.y >= pl.z && uvm.y <= pl.w) {
          let lu = (uvm.x - pl.x) / max(pl.y - pl.x, 1.0e-4);
          let lv = (uvm.y - pl.z) / max(pl.w - pl.z, 1.0e-4);
          let auv = vec2<f32>(mix(dr.b.x, dr.b.z, lu), mix(dr.b.y, dr.b.w, lv));
          let ddim = vec2<i32>(textureDimensions(t_decal_atlas));
          let dp = clamp(vec2<i32>(auv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
          let dtex = textureLoad(t_decal_atlas, dp, 0);
          let look = vec3<f32>(dr.d.x, f32(dr.ids.x), dr.d.y);
          if (look.y > 0.5 && dtex.a > 0.1) {
            let wet = dtex.a;
            albedo = mix(albedo * 0.72, dtex.rgb * 0.65, look.z * wet);
            rough = mix(rough, 0.03, wet);
            gloss = mix(gloss, 0.85, wet);
            shade_n = normalize(mix(shade_n, vec3<f32>(0.0, 0.0, 1.0), wet * 0.92));
          } else {
            albedo = mix(albedo, dtex.rgb, dtex.a * 0.88);
            if (look.x > 0.0) {
              emissive = emissive + srgb_to_lin(dtex.rgb) * dtex.a * look.x;
            }
          }
        }
      }
    }

    // Placed decals (bullet holes, blood, scorch marks) on this cell's floor, ceiling or walls:
    // binary-search the cell's run of the sorted list and blend every decal covering the hit.
    let placed_count = u.vfx_counts.y;
    // Only the wall's face toward the cell: the slab pieces' other faces (door and window jambs,
    // sill tops, lintel undersides) report the same wall but would show the decal stretched.
    let on_wall = hit_surf == SURF_WALL && hit_index < 4u && dot(geom_n.xy, edge_n(hit_index)) < -0.9;
    if (placed_count > 0u && (hit_surf == SURF_FLOOR || hit_surf == SURF_CEIL || on_wall)) {
      var code = 0u;
      if (hit_surf == SURF_CEIL) { code = 1u; } else if (on_wall) { code = 2u + hit_index; }
      let kinds = u.vfx_counts.x;
      let end = kinds + placed_count;
      let first = placed_decal_lower_bound(hit_cell, kinds, placed_count);
      let ddim = vec2<i32>(textureDimensions(t_decal_atlas));
      for (var k: u32 = 0u; k < MAX_DECALS_PER_CELL; k = k + 1u) {
        let idx = first + k;
        if (idx >= end) { break; }
        let pd = decal_rects[idx];
        if (pd.ids.x != hit_cell) { break; }
        let did = pd.ids.y >> 8u;
        if ((pd.ids.y & 0xFFu) != code || did == 0u || did >= kinds) { continue; }
        // Offset from the centre as seen from inside the cell (walls and ceilings are seen from
        // the side that runs their first coordinate the other way), turned by -rotation.
        var dlt = uvm.xy - pd.b.xy;
        if (code != 0u) { dlt.x = -dlt.x; }
        let lx = (pd.c.x * dlt.x + pd.c.y * dlt.y) / pd.b.z;
        let ly = (pd.c.x * dlt.y - pd.c.y * dlt.x) / pd.b.w;
        if (abs(lx) > 1.0 || abs(ly) > 1.0) { continue; }
        let kd = decal_rects[did];
        let auv = vec2<f32>(mix(kd.b.x, kd.b.z, 0.5 + 0.5 * lx), mix(kd.b.y, kd.b.w, 0.5 - 0.5 * ly));
        let dp = clamp(vec2<i32>(auv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
        let dtex = textureLoad(t_decal_atlas, dp, 0);
        let col = dtex.rgb * pd.d.rgb;
        let a = dtex.a * pd.d.w;
        if (kd.ids.x != 0u) {
          // Wet decal: smooth and glossy where it covers, keeping a share of its colour.
          if (a > 0.1) {
            albedo = mix(albedo * 0.72, col * 0.65, kd.d.y * a);
            rough = mix(rough, 0.03, a);
            gloss = mix(gloss, 0.85, a);
            shade_n = normalize(mix(shade_n, geom_n, a * 0.92));
          }
        } else {
          albedo = mix(albedo, col, a);
          if (kd.d.x > 0.0) {
            emissive = emissive + srgb_to_lin(col) * a * kd.d.x;
          }
        }
      }
    }
  }

  // Compute exact incident/view direction in hit_cell's local dihedral portal frame FIRST so all direct & dynamic lights use true GGX BRDF!
  let rot_code = (ids.x >> 22u) & 3u;
  var inc_xy = primary_dir.xy;
  if (hit_mirrored != ((u.mode_flags.w & 1u) != 0u)) {
    inc_xy.x = -inc_xy.x;
  }
  if (rot_code == 1u) {
    inc_xy = vec2<f32>(-inc_xy.y, inc_xy.x);
  } else if (rot_code == 2u) {
    inc_xy = vec2<f32>(-inc_xy.x, -inc_xy.y);
  } else if (rot_code == 3u) {
    inc_xy = vec2<f32>(inc_xy.y, -inc_xy.x);
  }
  let inc_dir = normalize(vec3<f32>(inc_xy.x, inc_xy.y, primary_dir.z));
  let view_dir = -inc_dir;
  let albedo_lin = srgb_to_lin(albedo);
  let f0 = mix(vec3<f32>(0.04), albedo_lin, metallic);
  let diff_energy = 1.0 - metallic * 0.85;

  // Architectural wall-floor / ceiling-wall crevice ambient occlusion!
  var arch_ao = 1.0;
  let fz_local = plane_at(c.floor, hit_pos.xy);
  let cz_local = plane_at(c.ceil, hit_pos.xy);
  if (hit_surf == SURF_WALL) {
    let h_floor = max(hit_pos.z - fz_local, 0.0);
    let h_ceil = max(cz_local - hit_pos.z, 0.0);
    arch_ao = smoothstep(0.0, 0.22, h_floor) * 0.36 + 0.64;
    arch_ao = arch_ao * (smoothstep(0.0, 0.16, h_ceil) * 0.22 + 0.78);
  } else if (hit_surf == SURF_FLOOR) {
    // Darken gently right against closed room walls for grounded architectural seams
    var wall_near = 1.0;
    // (An open world boundary has no wall there.)
    if (c.e_to[0] == NO_CELL && !edge_open_slab(c, 0u)) { wall_near = min(wall_near, 1.0 - hit_pos.x); }
    if (c.e_to[1] == NO_CELL && !edge_open_slab(c, 1u)) { wall_near = min(wall_near, 1.0 - hit_pos.y); }
    if (c.e_to[2] == NO_CELL && !edge_open_slab(c, 2u)) { wall_near = min(wall_near, hit_pos.x); }
    if (c.e_to[3] == NO_CELL && !edge_open_slab(c, 3u)) { wall_near = min(wall_near, hit_pos.y); }
    arch_ao = smoothstep(0.0, 0.24, wall_near) * 0.38 + 0.62;
  }

  // Physically grounded hemisphere ambient fill (kept rich & restrained so ray-traced shadows & GI sculpt the room!)
  let amb_level = eval_corner_ambient(c, hit_pos.xy);
  let sky_on = (u.mode_flags.w & 2u) != 0u;
  let light_lin = srgb_to_lin(u.light_time.rgb);
  let sky_top = select(light_lin * 0.55, srgb_to_lin(u.sky_zenith.rgb) * 0.85 + srgb_to_lin(u.sky_horizon.rgb) * 0.35, sky_on);
  let sky_bot = select(light_lin * 0.24, srgb_to_lin(u.sky_horizon.rgb) * 0.28 + vec3<f32>(0.03), sky_on);
  let hemi_t = clamp(shade_n.z * 0.5 + 0.5, 0.0, 1.0);
  var diff_irrad = mix(sky_bot, sky_top, hemi_t) * (amb_level * 0.48 * arch_ao * diff_energy);
  var spec_accum = vec3<f32>(0.0);

  // Camera spotlight / flashlight (Cook-Torrance GGX)
  if ((u.mode_flags.w & 4u) != 0u) {
    let spot_cos = dot(primary_dir, u.cam_fwd_aspect.xyz);
    let cone = smoothstep(u.sun_dir.w, min(u.sun_dir.w + 0.10, 0.999), spot_cos);
    if (cone > 0.0) {
      let atten = cone / (1.0 + 0.18 * hit_t * hit_t) * clamp(1.0 - hit_t / max(u.sky_horizon.w, 1.0), 0.0, 1.0);
      let ndl = max(dot(shade_n, view_dir), 0.0);
      let fl_col = vec3<f32>(1.0, 0.94, 0.82) * (u.sun_color.w * atten);
      diff_irrad = diff_irrad + fl_col * (ndl * diff_energy);
      spec_accum = spec_accum + fl_col * ggx_specular(shade_n, view_dir, view_dir, f0, rough);
    }
  }

  // Dynamic colored point & spotlights unfolded into `hit_cell`'s exact local chart (works across portals!)
  let dyn_count = (u.mode_flags.w >> 8u) & 0xFFFFu;
  if (dyn_count > 0u) {
    let max_d = min(dyn_count, 256u);
    for (var di: u32 = 0u; di < max_d; di = di + 1u) {
      let dl = dyn_lights[di];
      if (dl.cell_flags.x != hit_cell) { continue; }
      let lv = dl.pos_radius.xyz - hit_pos;
      let dist = length(lv);
      let rad = max(dl.pos_radius.w, 0.1);
      if (dist >= rad || dist < 1.0e-4) { continue; }
      let ldir = lv / dist;
      let ndl = max(dot(shade_n, ldir), 0.0);
      if (ndl <= 0.0) { continue; }
      var spot = 1.0;
      // A spot cone needs a direction; a zero direction means an omnidirectional point light.
      if (dl.spot_dir_cos.w > 0.01 && dot(dl.spot_dir_cos.xyz, dl.spot_dir_cos.xyz) > 1.0e-12) {
        let sc = dot(-ldir, normalize(dl.spot_dir_cos.xyz));
        spot = smoothstep(dl.spot_dir_cos.w, min(dl.spot_dir_cos.w + 0.12, 0.999), sc);
        if (spot <= 0.001) { continue; }
      }
      let win = clamp(1.0 - (dist / rad) * (dist / rad), 0.0, 1.0);
      let atten = (win * win * spot) / (0.28 + 0.65 * dist * dist);
      let lcol = srgb_to_lin(dl.color_intensity.rgb) * (dl.color_intensity.w * atten * 1.15);
      diff_irrad = diff_irrad + lcol * (ndl * diff_energy);
      spec_accum = spec_accum + lcol * ggx_specular(shade_n, view_dir, ldir, f0, rough);
    }
  }

  let quality = u.mode_flags.x;
  let pixel_seed = hash_u32(u32(ip.x) + u32(ip.y) * 4099u, u.mode_flags.z * 7919u + 17u);

  // If quality == 0 (Off), evaluate analytical unshadowed ceiling lights without secondary rays.
  // View models always take this path (plus the flashlight and dynamic lights above, and an
  // unshadowed sun term under open sky).
  if (quality == 0u || hit_view_model) {
    for (var li: i32 = 0; li < LIGHTS_PER_CELL; li = li + 1) {
      let lsrc = c.light_src[li];
      if (lsrc == NO_CELL || lsrc >= u.counts.y) { continue; }
      let linfo = c.lights[li];
      let lv = linfo.xyz - hit_pos;
      let ldist = length(lv);
      if (ldist < 1.0e-4) { continue; }
      let ldir = lv / ldist;
      let ndl = max(dot(shade_n, ldir), 0.0);
      if (ndl <= 0.0) { continue; }
      let src_lk = cell_light(cells[lsrc]);
      let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
      let rad = light_lin * (linfo.w * flick * 1.65 / (0.75 + 0.50 * ldist * ldist));
      diff_irrad = diff_irrad + rad * (ndl * diff_energy);
      spec_accum = spec_accum + rad * ggx_specular(shade_n, view_dir, ldir, f0, rough);
    }
    // A view model under open sky gets the sun, unshadowed (it casts no rays of its own), with
    // the weight the sun shadow job gives an unoccluded hit.
    if (hit_view_model && sky_on && cell_ceil_mat(c) == MAT_SKY) {
      let sdir = normalize(u.sun_dir.xyz);
      let ndl = max(dot(shade_n, sdir), 0.0);
      if (ndl > 0.0 && sdir.z > 0.01) {
        let sun_w = srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 1.15);
        diff_irrad = diff_irrad + sun_w * (ndl * diff_energy);
        spec_accum = spec_accum + sun_w * ggx_specular(shade_n, view_dir, sdir, f0, rough);
      }
    }
    out.diff_irrad = vec4<f32>(diff_irrad, hit_t);
    out.spec_emissive = vec4<f32>(spec_accum + emissive, 1.0);
    out.albedo_rough = vec4<f32>(albedo, rough);
    return out;
  }

  // ---- Single State-Machine Secondary Ray Tracer ----
  // Jobs:
  //   0..3 : Soft area-light shadow rays to `c.lights[0..4]`
  //   4    : Outdoor directional sun shadow ray (when `sky_on`)
  //   5    : Glossy / Mirror reflection ray (up to 2 mirror bounces, when `quality >= 2`)
  //   6    : 1-bounce diffuse Global Illumination ray (when `quality >= 3`)
  var job: u32 = 0u;
  var ray_active = false;
  var r_cell = hit_cell;
  var r_o = vec3<f32>(0.0);
  var r_d = vec3<f32>(0.0, 0.0, 1.0);
  var r_tmax = 0.0;
  var r_t = 0.0;
  var r_mirrored = hit_mirrored;
  var r_crossed = false;
  var r_entry_edge = 0u;
  var r_back_n = vec3<f32>(0.0);
  var r_steps = 0u;

  var job_weight = vec3<f32>(0.0);
  var job_ldir = vec3<f32>(0.0, 0.0, 1.0);
  var refl_throughput = vec3<f32>(1.0);
  var refl_bounces = 0u;

  var w_state = WALK_CELL;
  var cur_step: CellStepOut;
  var inst_cursor = 0u;
  var active_inst = 0u;
  var bvh_node = BVH_SENTINEL;
  var local_o = vec3<f32>(0.0);
  var local_d = vec3<f32>(0.0, 0.0, 1.0);
  let inst_count = u.counts.w;
  let cell_count = u.counts.y;

  for (var loop_i: i32 = 0; loop_i < 420; loop_i = loop_i + 1) {
    if (!ray_active) {
      if (job < 4u) {
        let li = job;
        job = job + 1u;
        let lsrc = c.light_src[li];
        if (lsrc == NO_CELL || lsrc >= cell_count) { continue; }
        let linfo = c.lights[li];
        let j1 = hash_f32(pixel_seed, li * 13u + 1u) - 0.5;
        let j2 = hash_f32(pixel_seed, li * 13u + 2u) - 0.5;
        // Area-light soft shadow jitter across the ceiling luminaire panel (`0.42 x 0.28`)
        let target_p = linfo.xyz + vec3<f32>(j1 * 0.40, j2 * 0.28, -0.015);
        let lv = target_p - (hit_pos + geom_n * 0.004);
        let ldist = length(lv);
        if (ldist < 1.0e-3) { continue; }
        let ldir = lv / ldist;
        let ndl = max(dot(shade_n, ldir), 0.0);
        if (ndl <= 0.0) { continue; }
        let src_lk = cell_light(cells[lsrc]);
        let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
        if (flick <= 0.001) { continue; }

        job_ldir = ldir;
        job_weight = light_lin * (linfo.w * flick * 1.95 / (0.65 + 0.52 * ldist * ldist));
        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.004;
        r_d = ldir;
        r_tmax = max(ldist - 0.025, 0.005);
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else if (job == 4u) {
        job = 5u;
        if (!sky_on) { continue; }
        let j1 = (hash_f32(pixel_seed, 71u) - 0.5) * 0.02;
        let j2 = (hash_f32(pixel_seed, 73u) - 0.5) * 0.02;
        let sdir = normalize(u.sun_dir.xyz + vec3<f32>(j1, j2, 0.0));
        let ndl = max(dot(shade_n, sdir), 0.0);
        if (ndl <= 0.0 || sdir.z <= 0.01) { continue; }

        job_ldir = sdir;
        job_weight = srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 1.15);
        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.005;
        r_d = sdir;
        r_tmax = 24.0;
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else if (job == 5u) {
        job = 6u;
        if (quality < 2u || (gloss < 0.06 && rough > 0.72)) { continue; }
        var refl_d = reflect(inc_dir, shade_n);
        if (rough > 0.04) {
          let r1 = hash_f32(pixel_seed, 97u) - 0.5;
          let r2 = hash_f32(pixel_seed, 101u) - 0.5;
          let r3 = hash_f32(pixel_seed, 103u) - 0.5;
          refl_d = normalize(refl_d + vec3<f32>(r1, r2, r3) * (rough * rough * 0.42));
        }
        if (dot(refl_d, geom_n) <= 0.001) { continue; }
        let ndv_r = max(dot(shade_n, view_dir), 0.0);
        let fresnel_rgb = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv_r, 5.0) * clamp(1.0 - rough * 0.85, 0.05, 1.0);
        refl_throughput = clamp(fresnel_rgb * mix(0.92, 1.0, metallic) * select(1.0, 0.96, gloss > 0.92), vec3<f32>(0.0), vec3<f32>(0.97));
        refl_bounces = 0u;

        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.005;
        r_d = refl_d;
        r_tmax = 32.0;
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else if (job == 6u) {
        job = 7u;
        if (quality < 3u) { continue; }
        let r1 = hash_f32(pixel_seed, 131u);
        let r2 = hash_f32(pixel_seed, 137u);
        let gi_d = cosine_hemisphere(shade_n, r1, r2);
        if (dot(gi_d, geom_n) <= 0.001) { continue; }

        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.006;
        r_d = gi_d;
        r_tmax = 12.0;
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else {
        break;
      }
    }

    if (r_cell >= cell_count) {
      ray_active = false;
      continue;
    }

    let active_job = job - 1u;
    let is_shadow = active_job <= 4u;

    if (w_state == WALK_CELL) {
      cur_step = march_cell_step(
        r_cell, r_o, r_d, r_crossed, r_entry_edge, r_back_n,
        !is_shadow, 255u, u.counts.z, r_t, r_mirrored
      );
      if (cur_step.hit_entry) {
        cur_step.best_t = 0.0;
        cur_step.hit_inside = true;
      } else if (inst_count > 0u) {
        inst_cursor = mesh_inst_lower_bound(r_cell, inst_count);
        w_state = WALK_SCAN_INST;
        continue;
      }
    } else if (w_state == WALK_SCAN_INST) {
      // Test this cell's contiguous run of instances, at most 16 per outer iteration.
      var found_inst = false;
      var scan_done = false;
      for (var sc: u32 = 0u; sc < 16u; sc = sc + 1u) {
        if (inst_cursor >= inst_count) { scan_done = true; break; }
        let idx = inst_cursor;
        let inst = mesh_insts[idx];
        if (inst.cell != r_cell) { scan_done = true; break; }
        inst_cursor = inst_cursor + 1u;
        let limit_t = min(cur_step.best_t, max(r_tmax - r_t, 0.0));
        // View models exist only for the camera's primary rays: no shadow, reflection or GI.
        // Instances that cast no shadow are skipped by shadow jobs only.
        if ((inst.inst_info.z & INST_FLAG_VIEWMODEL) == 0u
            && !(is_shadow && (inst.inst_info.z & INST_FLAG_NO_SHADOW) != 0u)
            && ray_aabb_overlap(r_o, r_d, inst.cell_aabb_min, inst.cell_aabb_max, limit_t)) {
          active_inst = idx;
          bvh_node = inst.bvh_root;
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
          w_state = WALK_MESH_BVH;
          found_inst = true;
          break;
        }
      }
      if (found_inst || !scan_done) { continue; }
    } else {
      let inst = mesh_insts[active_inst];
      let limit_t = min(cur_step.best_t, max(r_tmax - r_t, 0.0));
      // Shadow jobs walk closest-hit like the others: stopping them at the first blocking mesh
      // gives the same answer, but measured slower where few shadow rays are blocked and no
      // faster where many are (issue 82).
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
          // Test against the nearest hit so far, so a later triangle cannot replace a nearer one.
          let th = ray_tri_hit(local_o, local_d, tri.v0, tri.e1, tri.e2, min(cur_step.best_t, limit_t));
          if (th.x > 0.0 && !mesh_tri_cut_out(tri, th.y, th.z)) {
            cur_step.best_t = th.x;
            cur_step.hit_inside = true;
            cur_step.surf = SURF_MESH;
            cur_step.index = active_inst;
            cur_step.extra = tri_idx;
            cur_step.n = mesh_shading_normal(inst, tri, th.y, th.z, r_d);
          }
        }
        bvh_node = node.miss_skip;
      }
      continue;
    }

    // Resolve step result for `active_job`
    if (!cur_step.hit_inside && edge_open_sky(cells[r_cell], cur_step.exit_edge)) {
      // Open world boundary: leaving through this edge reaches the sky.
      cur_step.hit_inside = true;
      cur_step.surf = SURF_SKY;
      cur_step.best_t = cur_step.t_exit;
      cur_step.index = cur_step.exit_edge;
    }
    if (is_shadow) {
      if (active_job == 4u && cur_step.hit_inside && cur_step.surf == SURF_SKY) {
        // Sun shadow ray reached open sky ceiling -> unoccluded sunlight (Cook-Torrance GGX!)
        let ndl = max(dot(shade_n, job_ldir), 0.0);
        diff_irrad = diff_irrad + job_weight * (ndl * diff_energy);
        spec_accum = spec_accum + job_weight * ggx_specular(shade_n, view_dir, job_ldir, f0, rough);
        ray_active = false;
        continue;
      }
      if (cur_step.hit_inside && (r_t + cur_step.best_t) < r_tmax) {
        // Shadow ray occluded!
        ray_active = false;
        continue;
      }
      if ((r_t + cur_step.t_exit) >= r_tmax) {
        // Reached light target unoccluded! A sun ray (job 4) that runs out of range unblocked
        // counts as lit only in an open-sky area (`flag::OPEN_BOUNDARY`).
        if (active_job < 4u || (cell_flags(cells[r_cell]) & FLAG_OPEN_BOUNDARY) != 0u) {
          let ndl = max(dot(shade_n, job_ldir), 0.0);
          diff_irrad = diff_irrad + job_weight * (ndl * diff_energy);
          spec_accum = spec_accum + job_weight * ggx_specular(shade_n, view_dir, job_ldir, f0, rough);
        }
        ray_active = false;
        continue;
      }
    } else {
      // Reflection (job 5) or GI bounce (job 6)
      if (cur_step.hit_inside && (r_t + cur_step.best_t) <= r_tmax) {
        let sec_pos = r_o + r_d * cur_step.best_t;
        let sec_t = r_t + cur_step.best_t;
        let sec_c = cells[r_cell];
        var sec_rad = vec3<f32>(0.0);

        if (cur_step.surf == SURF_SKY) {
          sec_rad = eval_sky_radiance(r_d);
        } else if (cur_step.surf == SURF_MESH) {
          let tri = mesh_tris[cur_step.extra];
          let mc = srgb_to_lin(unpack_rgba8_wgsl(tri.rgba).rgb);
          let me = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
          let amb2 = eval_corner_ambient(sec_c, sec_pos.xy) * 1.1;
          sec_rad = mc * (amb2 + me * 1.35);
        } else {
          let uvm2 = surface_uv_and_mat(sec_c, cur_step.surf, sec_pos, cur_step.n, cur_step.index);
          let mat2 = u32(uvm2.z);
          // Multi-bounce planar mirror continuation!
          if (active_job == 5u && mat2 == MAT_MIRROR && refl_bounces < 2u) {
            refl_bounces = refl_bounces + 1u;
            refl_throughput = refl_throughput * vec3<f32>(0.93, 0.95, 0.97);
            r_o = sec_pos + cur_step.n * 0.005;
            r_d = reflect(r_d, cur_step.n);
            r_t = sec_t;
            r_crossed = false;
            w_state = WALK_CELL;
            continue;
          }
          var m2: MatIn;
          m2.mat = mat2;
          m2.surf = select(2u, 1u, cur_step.surf == SURF_CEIL);
          m2.uv = uvm2.xy;
          m2.cell_hash = cell_hash(sec_c);
          m2.zone = cell_zone(sec_c);
          m2.footprint = 0.02;
          let lk2 = cell_light(sec_c);
          m2.light_level = light_flicker_level(lk2, r_cell, time);
          m2.light_kind = lk2;
          m2.time = time;
          let s2 = evaluate_material(m2);

          var sec_irrad = light_lin * (eval_corner_ambient(sec_c, sec_pos.xy) * 0.55);
          for (var l2: i32 = 0; l2 < 2; l2 = l2 + 1) {
            let ls2 = sec_c.light_src[l2];
            if (ls2 == NO_CELL || ls2 >= cell_count) { continue; }
            let li2 = sec_c.lights[l2];
            let lv2 = li2.xyz - sec_pos;
            let ld2 = max(length(lv2), 1.0e-3);
            let ndl2 = max(dot(cur_step.n, lv2 / ld2), 0.0);
            sec_irrad = sec_irrad + light_lin * (li2.w * 1.65 * ndl2 / (0.65 + 0.52 * ld2 * ld2));
          }
          if (sky_on && cell_ceil_mat(sec_c) == MAT_SKY) {
            sec_irrad = sec_irrad + srgb_to_lin(u.sun_color.rgb) * (u.sky_zenith.w * 0.85 * max(dot(cur_step.n, normalize(u.sun_dir.xyz)), 0.0));
          }
          // Custom image-based override, as in the direct path: its albedo, and its own emission
          // in place of the procedural material's.
          var alb2 = s2.albedo;
          var em2 = s2.emissive * light_lin;
          if (mat2 < 255u && cur_step.surf != SURF_EXIT_PANEL) {
            let base2 = custom_pbr_slots.slots[mat2 >> 2u][mat2 & 3u];
            if (base2 != NO_MESH_TEX) {
              let pdim2 = vec2<i32>(textureDimensions(t_custom_pbr));
              let pp2 = clamp(vec2<i32>(fract(uvm2.xy / custom_pbr_scale(mat2)) * vec2<f32>(pdim2)), vec2<i32>(0), pdim2 - vec2<i32>(1));
              let orm2 = textureLoad(t_custom_pbr, pp2, i32(base2 + 2u), 0);
              alb2 = clamp(textureLoad(t_custom_pbr, pp2, i32(base2), 0).rgb * mix(0.60, 1.0, orm2.r), vec3<f32>(0.02), vec3<f32>(0.98));
              let ce2 = custom_pbr_slots.emissive[mat2];
              if (ce2.a > 0.5) {
                em2 = ce2.rgb * orm2.a * light_lin;
              }
            }
          }
          sec_rad = srgb_to_lin(alb2) * sec_irrad + em2;
          if (cur_step.surf == SURF_WALL && cur_step.index < 4u) {
            // Emissive frame tint around this edge's opening (linear light), as seen in reflections and GI.
            let tint2 = edge_frame_tint(sec_c, cur_step.index);
            sec_rad = sec_rad + tint2.rgb * (tint2.w * edge_frame_weight(sec_c, cur_step.index, sec_pos));
          }
          let fog2 = clamp(1.0 - exp(-sec_t * u.fog_info.w), 0.0, 1.0);
          sec_rad = mix(sec_rad, srgb_to_lin(u.fog_info.rgb), fog2);
        }

        if (active_job == 5u) {
          spec_accum = spec_accum + sec_rad * refl_throughput;
        } else {
          // Short-range GI ray distance gives real contact darkening in tight corners & under objects!
          let gi_occ = smoothstep(0.06, 0.52, sec_t) * 0.65 + 0.35;
          diff_irrad = diff_irrad + min(sec_rad, vec3<f32>(3.5)) * (0.52 * gi_occ * diff_energy);
        }
        ray_active = false;
        continue;
      }
      if ((r_t + cur_step.t_exit) > r_tmax || r_steps >= 24u) {
        if (active_job == 5u) {
          spec_accum = spec_accum + srgb_to_lin(u.fog_info.rgb) * refl_throughput;
        }
        ray_active = false;
        continue;
      }
    }

    // Advance secondary ray across portal edge
    r_t = r_t + cur_step.t_exit;
    r_o = r_o + r_d * cur_step.t_exit;
    let pe = cur_step.exit_edge;
    let pc = cells[r_cell];
    let p_to = pc.e_to[pe];
    if (p_to == NO_CELL) {
      ray_active = false;
      continue;
    }
    let pinfo = pc.e_info[pe];
    let pe2 = edge_to_edge(pinfo);
    let pflip = edge_flip(pinfo);
    let nxy = snap_to_edge(cross_point(pe, pe2, pflip, r_o.xy), pe2);
    let ndxy = cross_dir(pe, pe2, pflip, r_d.xy);
    r_o = vec3<f32>(nxy.x, nxy.y, r_o.z + pc.e_dz[pe]);
    r_d = vec3<f32>(ndxy.x, ndxy.y, r_d.z);
    r_mirrored = r_mirrored != pflip;
    r_cell = p_to;
    r_steps = r_steps + 1u;
    r_crossed = true;
    r_entry_edge = pe2;
    let pbn = edge_n(pe2);
    r_back_n = vec3<f32>(pbn.x, pbn.y, 0.0);
    w_state = WALK_CELL;
  }

  // Mirror surfaces replace diffuse base with pure reflection
  if (gloss > 0.92) {
    albedo = albedo * 0.06;
  }

  out.diff_irrad = vec4<f32>(max(diff_irrad, vec3<f32>(0.0)), hit_t);
  out.spec_emissive = vec4<f32>(max(spec_accum + emissive, vec3<f32>(0.0)), 1.0);
  out.albedo_rough = vec4<f32>(albedo, rough);
  return out;
}
