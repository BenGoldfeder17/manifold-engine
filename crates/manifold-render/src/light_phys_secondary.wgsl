// Physical secondary-hit shading, called once after the ray walk (shared by light and probe modules).

// Root frame -> the chart of a hit whose walk state there is `(code, walk_mirrored)`, the encoding
// of G-buffer `ids.x` bits 22-23 and `PendingHit.mirrored` (`pending_chart`). Exact inverse of
// `dir_hit_to_root(d, code, walk_mirrored != camera_mirrored)`.
fn dir_root_to_chart(d: vec3<f32>, code: u32, walk_mirrored: bool) -> vec3<f32> {
  let cam_m = (u.mode_flags.w & 1u) != 0u;
  var v = d;
  if (cam_m) {
    v.x = -v.x;
  }
  return dir_in_hit_chart(v, code, walk_mirrored != cam_m);
}

const SUN_RAY_EPS: f32 = 0.005;
const SUN_CAP_BVH: u32 = 192u;

fn sun_enabled() -> bool {
  return (env.flags.y & 4u) != 0u && env.sun_radiance.w > 0.0;
}

fn sun_root() -> vec3<f32> {
  let raw = env.sun_dir_radius.xyz;
  let l2 = dot(raw, raw);
  return select(vec3<f32>(0.0, 0.0, 1.0), raw * inverseSqrt(l2), (l2 > 1.0e-12));
}

fn sun_disc_dir(s: vec3<f32>, radius: f32, xi: vec2<f32>) -> vec3<f32> {
  let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (abs(s.z) < 0.9));
  let t = normalize(cross(up_ref, s));
  let b = cross(s, t);
  let r = tan(clamp(radius, 0.0, 0.5)) * sqrt(clamp(xi.x, 0.0, 1.0));
  let phi = TAU * xi.y;
  return normalize(s + (t * cos(phi) + b * sin(phi)) * r);
}

fn sun_runout_lit(cell: u32) -> bool {
  if (cell >= u.counts.y) {
    return false;
  }
  let c = cells[cell];
  return cell_ceil_mat(c) == MAT_SKY || (cell_flags(c) & FLAG_OPEN_BOUNDARY) != 0u;
}

fn sun_cap(cell: u32, pos: vec3<f32>, d: vec3<f32>) -> u32 {
  let has_meshes = u.counts.w > 0u;
  let bvh_base = select(16u, SUN_CAP_BVH, has_meshes);
  let per_cell = select(1u, 4u, has_meshes);
  let reach = env.ranges.z;
  var h = reach * d.z;
  if (cell < u.counts.y) {
    let c = cells[cell];
    if (cell_ceil_mat(c) == MAT_SKY) {
      h = max(plane_at(c.ceil, pos.xy) - pos.z, 0.0);
    }
  }
  let run = min(h / max(d.z, 1.0e-3), reach);
  let crossed = u32(ceil(run * (abs(d.x) + abs(d.y)))) + 1u;
  return min(CAP_SUN, bvh_base + per_cell * crossed);
}

// 1 = lit, 0 = shadow, -1 = keep walking (portal crossing).
fn sun_shadow_step(step: CellStepOut, r_t: f32, r_tmax: f32, r_cell: u32) -> i32 {
  if (step.hit_inside && step.surf == SURF_SKY) {
    return 1;
  }
  if (step.hit_inside && (r_t + step.best_t) < r_tmax) {
    return 0;
  }
  if ((r_t + step.t_exit) >= r_tmax) {
    return select(0, 1, sun_runout_lit(r_cell));
  }
  return -1;
}

// PendingHit.state packing: bits 0-15 = SLOT_*; bits 16-31 = ray-cone width at hit (cells, IEEE f16).
// Encodes/decodes non-negative binary16 via pure integer bit ops so baseline WGSL validation needs
// no float16 capability.
fn pending_state(h: PendingHit) -> u32 {
  return h.state & 0xFFFFu;
}

fn pending_cone(h: PendingHit) -> f32 {
  let bits = h.state >> 16u;
  if (bits == 0u) {
    return 0.0;
  }
  let e = (bits >> 10u) & 0x1Fu;
  let m = bits & 0x3FFu;
  if (e == 0u) {
    return f32(m) * 5.9604645e-8;
  }
  return bitcast<f32>(((e + 112u) << 23u) | (m << 13u));
}

fn pack_pending_state(state: u32, cone: f32) -> u32 {
  let c = clamp(cone, 0.0, 60000.0);
  let bits = bitcast<u32>(c);
  let exp = i32((bits >> 23u) & 0xFFu) - 127;
  var h: u32 = 0u;
  if (exp >= -14) {
    h = (u32(exp + 15) << 10u) | ((bits >> 13u) & 0x3FFu);
  } else if (exp >= -24) {
    let mant = (bits & 0x007FFFFFu) | 0x00800000u;
    h = mant >> u32(-1 - exp);
  }
  return (state & 0xFFFFu) | ((h & 0xFFFFu) << 16u);
}

const SECONDARY_SPRITE_ALBEDO: f32 = 0.5;

struct SecondarySurface {
  base: vec3<f32>,
  rough: f32,
  emission: vec3<f32>,
  metallic: f32,
  translucency: f32, // thin-sheet diffuse transmission factor (0 = opaque)
  subsurface: u32,    // subsurface class (0 = none; `subsurface_response`)
}

// Thin-sheet diffuse transmission factor (`MeshMaterial::translucency`, 0..1) of mesh triangle
// `tri_idx`; 0 for a triangle without a translucent material.
fn mesh_tri_translucency(tri_idx: u32) -> f32 {
  let mat_id = (mesh_tris[tri_idx].material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  if (mat_id == 0u || mat_id >= MESH_MATERIAL_COUNT) {
    return 0.0;
  }
  let m = mesh_materials.m[mat_id];
  if ((m.flags.x & MESH_MAT_TRANSLUCENT_FOLIAGE) == 0u) {
    return 0.0;
  }
  return f32((m.flags.y >> MESH_MAT_TRANSLUCENCY_SHIFT) & 0xFFu) / 255.0;
}

fn scrub_nonfinite_pos(c: vec3<f32>) -> vec3<f32> {
  let bad_x = (bitcast<u32>(c.x) & 0x7F800000u) == 0x7F800000u;
  let bad_y = (bitcast<u32>(c.y) & 0x7F800000u) == 0x7F800000u;
  let bad_z = (bitcast<u32>(c.z) & 0x7F800000u) == 0x7F800000u;
  return vec3<f32>(
    select(max(c.x, 0.0), 0.0, bad_x),
    select(max(c.y, 0.0), 0.0, bad_y),
    select(max(c.z, 0.0), 0.0, bad_z),
  );
}

fn sky_level(cone: f32, t: f32) -> f32 {
  if (cone <= 0.0) {
    return 0.0;
  }
  return sky_level_for_cone(cone / max(t, 1.0e-3));
}

// Base-colour texel (sRGB-encoded rgba) at a secondary mesh hit, covering all three mesh texture
// classes (256, 1024, 2048) with a ray-cone mip level. Uses only probe-layout bindings.
fn secondary_mesh_texel(inst: GpuMeshInst, tri: GpuMeshTri, uv: vec2<f32>, cone: f32) -> vec4<f32> {
  let w = tri.tex_layer;
  if (w == NO_MESH_TEX) {
    return vec4<f32>(1.0);
  }
  let cls = w & MESH_TEX_CLASS_MASK;
  let layer = w & MESH_TEX_INDEX_MASK;
  let duv1 = tri.uv01.zw - tri.uv01.xy;
  let duv2 = tri.uv2_xy - tri.uv01.xy;
  let uv_area = abs(duv1.x * duv2.y - duv1.y * duv2.x);
  let geo_area = length(cross(tri.e1, tri.e2));
  let density = sqrt(uv_area / max(geo_area, 1.0e-20)) * length(inst.c2l_row0.xyz) * max(cone, 0.0);
  if (cls == 0u) {
    if (layer >= textureNumLayers(t_mesh_tex)) {
      return vec4<f32>(1.0);
    }
    let tdim = f32(textureDimensions(t_mesh_tex).x);
    let level = log2(max(density * tdim, 1.0e-6));
    return textureSampleLevel(t_mesh_tex, s_mesh_tex, uv, i32(layer), level);
  }
  if (cls == MESH_TEX_LARGE_BIT) {
    if (layer >= textureNumLayers(t_mesh_tex_large)) {
      return vec4<f32>(1.0);
    }
    let tdim = f32(textureDimensions(t_mesh_tex_large).x);
    let level = log2(max(density * tdim, 1.0e-6));
    return textureSampleLevel(t_mesh_tex_large, s_mesh_tex, uv, i32(layer), level);
  }
  if (cls == MESH_TEX_HUGE_BITS) {
    if (layer >= textureNumLayers(t_mesh_tex_huge)) {
      return vec4<f32>(1.0);
    }
    let tdim = f32(textureDimensions(t_mesh_tex_huge).x);
    let level = log2(max(density * tdim, 1.0e-6));
    return textureSampleLevel(t_mesh_tex_huge, s_mesh_tex, uv, i32(layer), level);
  }
  return vec4<f32>(1.0);
}

fn secondary_mesh_surface(hit: PendingHit) -> SecondarySurface {
  let inst = mesh_insts[min(hit.index, max(u.counts.w, 1u) - 1u)];
  let tri = mesh_tris[hit.extra];
  let p_local = vec3<f32>(
    dot(inst.c2l_row0.xyz, hit.pos) + inst.c2l_row0.w,
    dot(inst.c2l_row1.xyz, hit.pos) + inst.c2l_row1.w,
    dot(inst.c2l_row2.xyz, hit.pos) + inst.c2l_row2.w,
  );
  let bary = mesh_tri_bary(tri, p_local);
  var col = mesh_tri_color(tri, bary.x, bary.y) * mesh_inst_tint(inst);
  if (tri.tex_layer != NO_MESH_TEX) {
    let uv = mesh_tri_uv(tri, bary.x, bary.y);
    col = col * secondary_mesh_texel(inst, tri, uv, pending_cone(hit)).rgb;
  }
  let base = srgb_eotf(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)));
  var rough = clamp(f32(tri.rough_emit & 0xFFFFu) / 65535.0, ROUGH_MIN, 1.0);
  var metallic = mesh_tri_metallic(tri);
  let mat_id = (tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  var emission: vec3<f32>;
  var translucency = 0.0;
  var subsurface = 0u;
  if (mat_id != 0u && mat_id < MESH_MATERIAL_COUNT) {
    // A table material replaces the triangle's roughness, metallic and emission, as on primary
    // hits (`shade_mesh_pbr`); its maps are not sampled here.
    let m = mesh_materials.m[mat_id];
    rough = clamp(m.params.x, ROUGH_MIN, 1.0);
    metallic = clamp(m.params.y, 0.0, 1.0);
    emission = max(m.emissive.rgb, vec3<f32>(0.0)) * STYL_TO_NITS;
    if ((m.flags.x & MESH_MAT_TRANSLUCENT_FOLIAGE) != 0u) {
      translucency = f32((m.flags.y >> MESH_MAT_TRANSLUCENCY_SHIFT) & 0xFFu) / 255.0;
    } else if ((m.flags.x & MESH_MAT_TRANSMISSIVE) == 0u) {
      subsurface = (m.flags.x >> MESH_MAT_SUBSURFACE_SHIFT) & 7u;
    }
  } else {
    let emit_s = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    emission = base * (emit_s * 1.35 * STYL_TO_NITS);
  }
  return SecondarySurface(base, rough, emission, metallic, translucency, subsurface);
}

// True when triangle `tri_idx` belongs to a thin-walled transmissive material (`MESH_MAT_THIN`).
fn mesh_tri_is_thin_glass(tri_idx: u32) -> bool {
  let mat_id = (mesh_tris[tri_idx].material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  if (mat_id == 0u || mat_id >= MESH_MATERIAL_COUNT) {
    return false;
  }
  let fx = mesh_materials.m[mat_id].flags.x;
  return (fx & MESH_MAT_TRANSMISSIVE) != 0u && (fx & MESH_MAT_THIN) != 0u;
}

// Emitted radiance (cd/m2) of triangle `tri_idx` of instance `inst_idx` at `hit_pos` (cell space),
// as primary shading gives it for a material-table triangle: the material's emissive factor times
// its emissive texture (sRGB, level 0 at the hit's UV) when it has one, so a flame-shaped glow
// keeps its shape. Zero for a triangle without a material entry.
fn mesh_tri_material_emission(inst_idx: u32, tri_idx: u32, hit_pos: vec3<f32>) -> vec3<f32> {
  let tri = mesh_tris[tri_idx];
  let mat_id = (tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  if (mat_id == 0u || mat_id >= MESH_MATERIAL_COUNT) {
    return vec3<f32>(0.0);
  }
  let m = mesh_materials.m[mat_id];
  var e = max(m.emissive.rgb, vec3<f32>(0.0));
  if (m.layers.w != NO_MESH_TEX && max(e.r, max(e.g, e.b)) > 0.0) {
    let inst = mesh_insts[inst_idx];
    let p_local = vec3<f32>(
      dot(inst.c2l_row0.xyz, hit_pos) + inst.c2l_row0.w,
      dot(inst.c2l_row1.xyz, hit_pos) + inst.c2l_row1.w,
      dot(inst.c2l_row2.xyz, hit_pos) + inst.c2l_row2.w,
    );
    let bary = mesh_tri_bary(tri, p_local);
    var tri_tex = tri;
    tri_tex.tex_layer = m.layers.w;
    e = e * srgb_to_lin(secondary_mesh_texel(inst, tri_tex, mesh_tri_uv(tri, bary.x, bary.y), 0.0).rgb);
  }
  return e * STYL_TO_NITS;
}

// `1 - F(cos_i)` over `1 - f0` for triangle `tri_idx`'s material: turns the normal-incidence
// Fresnel loss `glass_shadow_step` gives a thin card into the angle-dependent one the first card
// of a view gets in `phys_begin_pixel` (exactly 1 at normal incidence).
fn thin_card_fresnel_scale(tri_idx: u32, cos_i: f32) -> f32 {
  let mat_id = (mesh_tris[tri_idx].material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  if (mat_id == 0u || mat_id >= MESH_MATERIAL_COUNT) {
    return 1.0;
  }
  let p_ior = mesh_materials.m[mat_id].params.w;
  let ior = select(1.5, p_ior, p_ior >= 1.0001);
  return (1.0 - fresnel_dielectric(cos_i, 1.0 / ior)) / max(1.0 - ior_to_f0(ior), 1.0e-4);
}

struct GlassShadowStep {
  tp: vec3<f32>,
  sigma: vec3<f32>,
  enter_t: f32,
  inside: bool,
  transmitted: bool,
}

// Volumetric Beer-Lambert absorption coefficient `sigma` (1/m) decoded from `GpuMeshMaterial.flags.z/w`.
fn mesh_mat_sigma(m: GpuMeshMaterial) -> vec3<f32> {
  let dist_finite = (m.flags.w & 0x7F800000u) != 0x7F800000u;
  let att_dist = bitcast<f32>(m.flags.w);
  let att_col = unpack_rgba8_wgsl(m.flags.z).rgb;
  let has_att = dist_finite && att_dist > 0.0 && (att_col.r > 0.0 || att_col.g > 0.0 || att_col.b > 0.0);
  if (!has_att) {
    return vec3<f32>(0.0);
  }
  return -log(max(att_col, vec3<f32>(1.0e-4))) / max(att_dist, 1.0e-4);
}

// Evaluate one transmissive glass crossing during a physical shadow ray (light or probe walk).
// Returns `pass = false` when the hit material is not transmissive so the caller treats it as opaque.
fn glass_shadow_step(
  inst_idx: u32,
  tri_idx: u32,
  hit_pos: vec3<f32>,
  ray_d: vec3<f32>,
  sec_t: f32,
  tp_in: vec3<f32>,
  inside_in: bool,
  sigma_in: vec3<f32>,
  enter_t_in: f32,
) -> GlassShadowStep {
  let tri = mesh_tris[tri_idx];
  let mat_id = (tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  if (mat_id == 0u || mat_id >= MESH_MATERIAL_COUNT) {
    return GlassShadowStep(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false, false);
  }
  let m = mesh_materials.m[mat_id];
  if ((m.flags.x & MESH_MAT_TRANSMISSIVE) == 0u) {
    return GlassShadowStep(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false, false);
  }
  let transmission = f32((m.flags.y >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFFu) / 255.0;
  if (transmission <= 0.0) {
    return GlassShadowStep(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false, false);
  }
  let thin = (m.flags.x & MESH_MAT_THIN) != 0u;
  let ior = select(1.5, m.params.w, m.params.w >= 1.0001);
  let f0 = ior_to_f0(ior);
  let inst = mesh_insts[inst_idx];

  // The pane tints the light with the colour it is drawn with: per vertex where the triangle has
  // vertex colours (`mesh_tri_color`), times the instance tint and the base texture.
  let p_local = vec3<f32>(
    dot(inst.c2l_row0.xyz, hit_pos) + inst.c2l_row0.w,
    dot(inst.c2l_row1.xyz, hit_pos) + inst.c2l_row1.w,
    dot(inst.c2l_row2.xyz, hit_pos) + inst.c2l_row2.w,
  );
  let bary = mesh_tri_bary(tri, p_local);
  var col = mesh_tri_color(tri, bary.x, bary.y) * mesh_inst_tint(inst);
  let base_word = select(tri.tex_layer, m.layers.x, m.layers.x != NO_MESH_TEX);
  if (base_word != NO_MESH_TEX) {
    let uv = mesh_tri_uv(tri, bary.x, bary.y);
    var tri_tex = tri;
    tri_tex.tex_layer = base_word;
    col = col * secondary_mesh_texel(inst, tri_tex, uv, 0.0).rgb;
  }
  let base = srgb_eotf(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)));

  var tp = tp_in;
  var inside = inside_in;
  var sigma = sigma_in;
  var enter_t = enter_t_in;

  if (inside) {
    tp = tp * beer_lambert(sigma, max(sec_t - enter_t, 0.0));
  }

  if (thin) {
    tp = tp * base * (transmission * (1.0 - f0));
    return GlassShadowStep(tp, sigma, enter_t, inside, true);
  }

  let ng = mesh_local_to_cell_n(inst, cross(tri.e1, tri.e2));
  let entering = dot(ng, ray_d) < 0.0;
  if (entering) {
    tp = tp * base * (transmission * (1.0 - f0));
    let s = mesh_mat_sigma(m);
    if (s.x > 0.0 || s.y > 0.0 || s.z > 0.0) {
      inside = true;
      sigma = s;
      enter_t = sec_t;
    } else {
      inside = false;
      sigma = vec3<f32>(0.0);
    }
  } else {
    if (inside) {
      tp = tp * (1.0 - f0);
    } else {
      tp = tp * base * (transmission * (1.0 - f0));
    }
    inside = false;
    sigma = vec3<f32>(0.0);
  }
  return GlassShadowStep(tp, sigma, enter_t, inside, true);
}

// Radiance leaving `hit` toward the ray origin (cd/m2), before `hit.throughput`. `light` / `light_vis`
// carry a sampled local light and its visibility; `exclude_emitters` omits emission on sampled emitters.
fn shade_secondary(hit: PendingHit, light: LocalLightSample, light_vis: f32, exclude_emitters: bool) -> vec3<f32> {
  let st = pending_state(hit);
  if (st == SLOT_EMPTY || st == SLOT_UNKNOWN) {
    return vec3<f32>(0.0);
  }

  let chart = pending_chart(hit);
  let camera_mirrored = (u.mode_flags.w & 1u) != 0u;
  let dir_root = dir_hit_to_root(hit.dir, chart.y, (chart.x != 0u) != camera_mirrored);
  let cam_z = hit.pos.z - hit.dir.z * hit.t;
  let cone = pending_cone(hit);

  if (st == SLOT_ESCAPED) {
    if (hit.surf == SURF_SKY) {
      let sky_l = sky_radiance(dir_root, sky_level(cone, hit.t));
      return scrub_nonfinite_pos(fog_apply(sky_l, dir_root, hit.t, cam_z, 1.0));
    }
    let fallback = probe_radiance_dir(hit.cell, hit.pos, hit.dir);
    return scrub_nonfinite_pos(fog_apply(fallback, dir_root, hit.t, cam_z, 0.0));
  }

  var surf: SecondarySurface;
  if (hit.surf == SURF_MESH) {
    surf = secondary_mesh_surface(hit);
    // A submerged mesh is seen through the water straight above it, as cell surfaces are
    // (cell_surface_sample).
    if (hit.cell < u.counts.y) {
      let mw = water_secondary(cells[hit.cell], hit.pos, vec4<f32>(surf.base, surf.rough));
      surf.base = mw.rgb;
      surf.rough = clamp(mw.a, ROUGH_MIN, 1.0);
    }
  } else if (hit.surf == SURF_SPRITE) {
    surf = SecondarySurface(vec3<f32>(SECONDARY_SPRITE_ALBEDO), 0.9, vec3<f32>(0.0), 0.0, 0.0, 0u);
  } else {
    let sample_level = select(cone, -1.0, (hit.mirrored & PENDING_FLAG_DIFFUSE_GI) != 0u);
    let ss = cell_surface_sample(hit.cell, hit.surf, hit.pos, hit.n, hit.index, sample_level);
    surf = SecondarySurface(ss.albedo, ss.rough, ss.emission, ss.metallic, 0.0, 0u);
  }

  let n_f = select(hit.n, -hit.n, dot(hit.n, hit.dir) > 0.0);
  let f0 = mix(vec3<f32>(DIELECTRIC_F0), surf.base, surf.metallic);
  let rho = surf.base * diffuse_factor(f0, surf.metallic) + f0 * surf.metallic;

  var irr = secondary_probe_irradiance(hit.cell, hit.pos, n_f);
  // A subsurface material softens every light it takes (`subsurface_response`), the probes' too.
  if (surf.subsurface != 0u) {
    irr = subsurface_irradiance(irr, secondary_probe_irradiance_back(hit.cell, hit.pos, n_f), surf.subsurface);
  }
  // Light arriving on the far side of a translucent sheet (cloth, canvas, leaves): bounce and sky
  // light from the probes there, and the sun when it is behind the sheet (`sun_vis` was then
  // traced from the far side). It leaves this side diffusely, scaled by the sheet's factor, and the
  // light on this side by `1 - factor`.
  var irr_back = vec3<f32>(0.0);
  if (surf.translucency > 0.0) {
    irr_back = secondary_probe_irradiance(hit.cell, hit.pos, -n_f);
  }
  if (sun_enabled() && hit.sun_vis > 0.0) {
    let s_dir = dir_root_to_chart(sun_root(), chart.y, chart.x != 0u);
    let ndl_sun = dot(n_f, s_dir);
    irr = irr + sun_irradiance_rgb(env.sun_radiance) * (subsurface_response(ndl_sun, surf.subsurface) * hit.sun_vis);
    if (surf.translucency > 0.0) {
      irr_back = irr_back + sun_irradiance_rgb(env.sun_radiance) * (max(-ndl_sun, 0.0) * hit.sun_vis);
    }
  }
  if (light.valid && light_vis > 0.0) {
    let lv = light.pos - hit.pos;
    let l_len2 = dot(lv, lv);
    if (l_len2 > 1.0e-10) {
      let l_dir = lv * inverseSqrt(l_len2);
      irr = irr + light.weight * (subsurface_response(dot(n_f, l_dir), surf.subsurface) * light_vis);
    }
  }

  // A translucent sheet reflects `1 - translucency` of the light on this side and passes on the
  // share `translucency` of the light on its far side (as the CPU reference integrator), so it
  // never sends out more than it receives.
  var rad = rho * (irr * ((1.0 - surf.translucency) / PI));
  if (surf.translucency > 0.0) {
    rad = rad + surf.base * (irr_back * (surf.translucency / PI));
  }
  if (surf.emission.x > 0.0 || surf.emission.y > 0.0 || surf.emission.z > 0.0) {
    if (!exclude_emitters || !hit_is_sampled_emitter(hit)) {
      rad = rad + surf.emission;
    }
  }
  if (env.fog.w > 0.0) {
    let openness = fog_cell_open(hit.cell);
    rad = fog_apply(rad, dir_root, hit.t, cam_z, openness);
  }
  return scrub_nonfinite_pos(rad);
}
