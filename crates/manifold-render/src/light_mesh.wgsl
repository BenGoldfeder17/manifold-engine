// Primary shading of mesh hits and mesh texture LOD helpers (MESH_TEX_LOD_BIAS is also used by light_cell.wgsl).
// Stage A: mesh fills this file. Must not reference manifold_assets::materials_wgsl().

// Mip bias of mesh base-colour textures: slightly sharper than the footprint asks, since TSR
// accumulates jittered samples over frames. Chosen by eye on a receding tiled floor: -0.5 left a
// faint moire far away, 0 looked no cleaner than -0.25 but slightly softer mid-distance.
// Shared with custom_pbr_lod in light_cell.wgsl.
const MESH_TEX_LOD_BIAS: f32 = -0.25;

// Mip level of a `tdim`-texel mesh texture at a primary hit: texels per cell along the surface
// (sqrt of UV area over local area, times the texture size, times local units per cell from the
// instance's cell-to-local rows) times the pixel footprint in cells, stretched by the view angle
// (geometric mean of the two footprint axes, 1 and 1/cos), plus MESH_TEX_LOD_BIAS. No dpdx/dpdy.
fn mesh_tex_lod(inst: GpuMeshInst, tri: GpuMeshTri, tdim: f32, footprint: f32, cos_view: f32) -> f32 {
  let duv1 = tri.uv01.zw - tri.uv01.xy;
  let duv2 = tri.uv2_xy - tri.uv01.xy;
  let uv_area = abs(duv1.x * duv2.y - duv1.y * duv2.x);
  let geo_area = length(cross(tri.e1, tri.e2));
  let local_per_cell = length(inst.c2l_row0.xyz);
  let texels_per_cell = sqrt(uv_area / max(geo_area, 1.0e-20)) * tdim * local_per_cell;
  let texels_per_px = texels_per_cell * footprint / sqrt(clamp(cos_view, 0.02, 1.0));
  return log2(max(texels_per_px, 1.0e-6)) + MESH_TEX_LOD_BIAS;
}

// Filtered base-colour texel (sRGB-encoded rgb, alpha) of a textured mesh triangle at `uv`.
fn mesh_base_texel(inst: GpuMeshInst, tri: GpuMeshTri, uv: vec2<f32>, footprint: f32, cos_view: f32) -> vec4<f32> {
  if (mesh_word_class(tri.tex_layer) == 3u) {
    let tdim = mesh_word_dim(tri.tex_layer);
    let lod = mesh_tex_lod(inst, tri, tdim, footprint, cos_view);
    return textureSampleLevel(t_mesh_tex_huge, s_mesh_tex, uv, i32(tri.tex_layer & MESH_TEX_INDEX_MASK), lod);
  }
  if (mesh_tri_is_large(tri)) {
    let tdim = f32(textureDimensions(t_mesh_tex_large).x);
    let lod = mesh_tex_lod(inst, tri, tdim, footprint, cos_view);
    return textureSampleLevel(t_mesh_tex_large, s_mesh_tex, uv, mesh_tri_layer(tri), lod);
  }
  let tdim = f32(textureDimensions(t_mesh_tex).x);
  let lod = mesh_tex_lod(inst, tri, tdim, footprint, cos_view);
  return textureSampleLevel(t_mesh_tex, s_mesh_tex, uv, mesh_tri_layer(tri), lod);
}

// Layer words: bits 31-30 class (00 = 256, 10 = 1024, 11 = 2048, 01 reserved), bits 0-29 index.
fn mesh_word_class(w: u32) -> u32 {
  return w >> 30u;
}

// Class-aware presence check matching `mesh_tri_has_texture` for classes 00 and 10 and extending to class 11.
fn mesh_word_present(w: u32) -> bool {
  if (w == NO_MESH_TEX) { return false; }
  let cls = mesh_word_class(w);
  let idx = w & MESH_TEX_INDEX_MASK;
  if (cls == 0u) {
    return w < textureNumLayers(t_mesh_tex);
  }
  if (cls == 2u) {
    return idx < textureNumLayers(t_mesh_tex_large);
  }
  if (cls == 3u) {
    return idx < textureNumLayers(t_mesh_tex_huge);
  }
  return false;
}

// Side length (texels) of the array addressed by `w` (call only when `mesh_word_present(w)`).
fn mesh_word_dim(w: u32) -> f32 {
  let cls = mesh_word_class(w);
  if (cls == 3u) {
    return f32(textureDimensions(t_mesh_tex_huge).x);
  }
  if (cls == 2u) {
    return f32(textureDimensions(t_mesh_tex_large).x);
  }
  return f32(textureDimensions(t_mesh_tex).x);
}

// Filtered sample of the mesh texture array addressed by `w` at explicit `lod`.
fn mesh_word_sample(w: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
  let cls = mesh_word_class(w);
  let idx = i32(w & MESH_TEX_INDEX_MASK);
  if (cls == 3u) {
    return textureSampleLevel(t_mesh_tex_huge, s_mesh_tex, uv, idx, lod);
  }
  if (cls == 2u) {
    return textureSampleLevel(t_mesh_tex_large, s_mesh_tex, uv, idx, lod);
  }
  return textureSampleLevel(t_mesh_tex, s_mesh_tex, uv, idx, lod);
}

// `true` when `w` is a valid 3-layer cell material override triple (albedo = w, normal = w + 1,
// ORM = w + 2) within the addressed mesh texture pool class (256, 1024, or 2048).
fn cell_override_present(w: u32) -> bool {
  if (w == NO_MESH_TEX) { return false; }
  let cls = mesh_word_class(w);
  let idx = w & MESH_TEX_INDEX_MASK;
  if (cls == 0u) {
    return idx + 2u < textureNumLayers(t_mesh_tex);
  }
  if (cls == 2u) {
    return idx + 2u < textureNumLayers(t_mesh_tex_large);
  }
  if (cls == 3u) {
    return idx + 2u < textureNumLayers(t_mesh_tex_huge);
  }
  return false;
}

// Unfiltered level-0 texel load of the pool layer addressed by `w` at wrapped `uv` (stylised secondary hits).
fn mesh_word_load0(w: u32, uv: vec2<f32>) -> vec4<f32> {
  let cls = mesh_word_class(w);
  let idx = i32(w & MESH_TEX_INDEX_MASK);
  if (cls == 3u) {
    let pdim = vec2<i32>(textureDimensions(t_mesh_tex_huge));
    let pp = clamp(vec2<i32>(fract(uv) * vec2<f32>(pdim)), vec2<i32>(0), pdim - vec2<i32>(1));
    return textureLoad(t_mesh_tex_huge, pp, idx, 0);
  }
  if (cls == 2u) {
    let pdim = vec2<i32>(textureDimensions(t_mesh_tex_large));
    let pp = clamp(vec2<i32>(fract(uv) * vec2<f32>(pdim)), vec2<i32>(0), pdim - vec2<i32>(1));
    return textureLoad(t_mesh_tex_large, pp, idx, 0);
  }
  let pdim = vec2<i32>(textureDimensions(t_mesh_tex));
  let pp = clamp(vec2<i32>(fract(uv) * vec2<f32>(pdim)), vec2<i32>(0), pdim - vec2<i32>(1));
  return textureLoad(t_mesh_tex, pp, idx, 0);
}

// Packed per-vertex tangent layout in `GpuMeshTri.tangents` (`manifold_assets::tangents`).
const TANGENT_PRESENT_BIT: u32 = 0x80000000u;
const TANGENT_SIGN_BIT: u32 = 0x40000000u;
const TANGENT_ANGLE_MASK: u32 = 0x3FFu;
const TANGENT_ANGLE_STEP: f32 = 6.283185307179586 / 1024.0;
const TANGENT_BASIS_Z_SPLIT: f32 = -0.6137;

struct TangentBasis {
  b1: vec3<f32>,
  b2: vec3<f32>,
}

// Deterministic branchless orthonormal basis perpendicular to unit normal `n` (`b1 x b2 = +n`).
// Matches `manifold_assets::tangents::tangent_basis` bit-for-bit.
fn tangent_basis(n: vec3<f32>) -> TangentBasis {
  let sign = select(-1.0, 1.0, n.z >= TANGENT_BASIS_Z_SPLIT);
  let a = -1.0 / (sign + n.z);
  let b = n.x * n.y * a;
  let b1 = vec3<f32>(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
  let b2 = vec3<f32>(b, sign + n.y * n.y * a, -n.y);
  return TangentBasis(b1, b2);
}

fn decode_tangent_angle(n: vec3<f32>, q: u32) -> vec3<f32> {
  let angle = f32(q & TANGENT_ANGLE_MASK) * TANGENT_ANGLE_STEP;
  let basis = tangent_basis(n);
  return basis.b1 * cos(angle) + basis.b2 * sin(angle);
}

// Unit tangent and bitangent (hit chart) of a textured triangle for normal mapping; `ok = false`
// when UVs are degenerate. `n` is the interpolated, possibly back-face-flipped normal (`h.geom_n`).
struct MeshTangentFrame {
  t: vec3<f32>,
  b: vec3<f32>,
  ok: bool,
}

fn mesh_tangent_frame(inst: GpuMeshInst, tri: GpuMeshTri, bary: vec2<f32>, n: vec3<f32>) -> MeshTangentFrame {
  let packed = tri.tangents;
  if ((packed & TANGENT_PRESENT_BIT) != 0u) {
    let n0 = oct_decode_snorm16(tri.normals.x);
    let n1 = oct_decode_snorm16(tri.normals.y);
    let n2 = oct_decode_snorm16(tri.normals.z);
    let t0 = decode_tangent_angle(n0, packed & TANGENT_ANGLE_MASK);
    let t1 = decode_tangent_angle(n1, (packed >> 10u) & TANGENT_ANGLE_MASK);
    let t2 = decode_tangent_angle(n2, (packed >> 20u) & TANGENT_ANGLE_MASK);
    let w0 = 1.0 - bary.x - bary.y;
    let t_local = t0 * w0 + t1 * bary.x + t2 * bary.y;
    let t_c = inst.c2l_row0.xyz * t_local.x + inst.c2l_row1.xyz * t_local.y + inst.c2l_row2.xyz * t_local.z;
    let t_ortho = t_c - n * dot(n, t_c);
    let t_len = length(t_ortho);
    if (t_len > 1.0e-6) {
      let t = t_ortho / t_len;
      let nl = n0 * w0 + n1 * bary.x + n2 * bary.y;
      let n_raw_c = inst.c2l_row0.xyz * nl.x + inst.c2l_row1.xyz * nl.y + inst.c2l_row2.xyz * nl.z;
      let w_sign = select(1.0, -1.0, (packed & TANGENT_SIGN_BIT) != 0u);
      let det_sign = select(1.0, -1.0, dot(cross(inst.c2l_row0.xyz, inst.c2l_row1.xyz), inst.c2l_row2.xyz) < 0.0);
      let face_sign = select(1.0, -1.0, dot(n_raw_c, n_raw_c) > 1.0e-12 && dot(n, n_raw_c) < 0.0);
      let b = cross(n, t) * (w_sign * det_sign * face_sign);
      return MeshTangentFrame(t, b, true);
    }
  }
  let duv1 = tri.uv01.zw - tri.uv01.xy;
  let duv2 = tri.uv2_xy - tri.uv01.xy;
  let det = duv1.x * duv2.y - duv1.y * duv2.x;
  if (abs(det) <= 1.0e-12) {
    return MeshTangentFrame(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), false);
  }
  let inv_det = 1.0 / det;
  let dpdu = (tri.e1 * duv2.y - tri.e2 * duv1.y) * inv_det;
  let dpdv = (tri.e2 * duv1.x - tri.e1 * duv2.x) * inv_det;
  let dpdu_c = inst.c2l_row0.xyz * dpdu.x + inst.c2l_row1.xyz * dpdu.y + inst.c2l_row2.xyz * dpdu.z;
  let dpdv_c = inst.c2l_row0.xyz * dpdv.x + inst.c2l_row1.xyz * dpdv.y + inst.c2l_row2.xyz * dpdv.z;
  let t_ortho = dpdu_c - n * dot(n, dpdu_c);
  let t_len = length(t_ortho);
  if (t_len <= 1.0e-6) {
    return MeshTangentFrame(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), false);
  }
  let t = t_ortho / t_len;
  let c = cross(n, t);
  // Bitangent points against dpdv (glTF +Y is image up, v increases downward), invariant to UV
  // handedness, instance mirrors, portal mirrors, and back-face flips.
  let b = c * select(1.0, -1.0, dot(c, dpdv_c) > 0.0);
  return MeshTangentFrame(t, b, true);
}

// Primary PBR shading path for physical mode (always) and stylised mode when `MESH_MAT_AUTHORED`
// is set. `id` is the 10-bit mesh material index (0 = none), `m` its table entry.
fn shade_mesh_pbr(
  h: PrimaryHit,
  inst: GpuMeshInst,
  tri: GpuMeshTri,
  bary: vec2<f32>,
  id: u32,
  m: GpuMeshMaterial,
) -> PrimarySurface {
  var ps = primary_surface_default(h.geom_n);

  // 1. UV, analytic differentials (physical), or 1-texel base LOD with upscaling bias (stylised).
  let uv = mesh_tri_uv(tri, bary.x, bary.y);
  var uvg = UvGrads(vec2<f32>(0.0), vec2<f32>(0.0));
  var lod1 = 0.0;
  if (PHYSICAL) {
    let dp = primary_surface_diffs(h);
    uvg = mesh_uv_grads(inst, tri, dp);
  } else {
    let d_hit = dir_in_hit_chart(h.primary_dir, h.rot_code, h.view_flip);
    let cos_view = abs(dot(h.geom_n, normalize(d_hit)));
    lod1 = mesh_tex_lod(inst, tri, 1.0, h.tex_footprint, cos_view)
      + log2(max(u.res_info.y, 1.0) / max(u.res_info.w, 1.0));
  }

  // 2. Base colour (sRGB-encoded; decoded once in resolve), per vertex where the triangle has it,
  // times the instance tint.
  var col = mesh_tri_color(tri, bary.x, bary.y) * mesh_inst_tint(inst);
  let has_base = mesh_word_present(tri.tex_layer);
  if (has_base) {
    if (PHYSICAL) {
      col = col * mesh_word_sample_aniso(tri.tex_layer, uv, uvg.ddx, uvg.ddy).rgb;
    } else {
      let lod = lod1 + log2(mesh_word_dim(tri.tex_layer));
      col = col * mesh_word_sample(tri.tex_layer, uv, lod).rgb;
    }
  }
  var albedo = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));

  // 3. Roughness and metallic factors.
  var rough = f32(tri.rough_emit & 0xFFFFu) / 65535.0;
  var metal = mesh_tri_metallic(tri);
  if (id != 0u) {
    rough = m.params.x;
    metal = m.params.y;
  }

  // 4. ORM map (r = occlusion, g = roughness, b = metallic).
  if (id != 0u && mesh_word_present(m.layers.z)) {
    var orm: vec4<f32>;
    if (PHYSICAL) {
      orm = mesh_word_sample_aniso(m.layers.z, uv, uvg.ddx, uvg.ddy);
    } else {
      let lod = lod1 + log2(mesh_word_dim(m.layers.z));
      orm = mesh_word_sample(m.layers.z, uv, lod);
    }
    rough = rough * orm.g;
    metal = metal * orm.b;
    ps.occlusion = mix(1.0, orm.r, m.params.z);
  }

  // 5. Normal map and Toksvig mip-variance roughness widening.
  var shade_n = h.geom_n;
  if (id != 0u && mesh_word_present(m.layers.y)) {
    let frame = mesh_tangent_frame(inst, tri, bary, h.geom_n);
    if (frame.ok) {
      var s: vec4<f32>;
      if (PHYSICAL) {
        s = mesh_word_sample_aniso(m.layers.y, uv, uvg.ddx, uvg.ddy);
      } else {
        let lod = lod1 + log2(mesh_word_dim(m.layers.y));
        s = mesh_word_sample(m.layers.y, uv, lod);
      }
      var xy = (s.xy * 2.0 - vec2<f32>(1.0)) * m.emissive.w;
      if ((m.flags.x & MESH_MAT_NORMAL_GREEN_DOWN) != 0u) {
        xy.y = -xy.y;
      }
      let z = max(s.z * 2.0 - 1.0, 0.0);
      let n_raw = frame.t * xy.x + frame.b * xy.y + h.geom_n * z;
      let n_len = length(n_raw);
      if (n_len > 1.0e-6) {
        shade_n = n_raw / n_len;
      }
      // Mean-normal length in alpha widens GGX alpha^2 = rough^4 by 2 / kappa = 2(1 - r^2)/(3r - r^3).
      let r = clamp(s.a, 0.001, 1.0);
      let inv_kappa = (1.0 - r * r) / (3.0 * r - r * r * r);
      let r2 = rough * rough;
      let a2 = min(r2 * r2 + 2.0 * inv_kappa, 1.0);
      rough = sqrt(sqrt(a2));
    }
  }

  // 6. Clamped surface roughness, metallic, and stylised gloss marker.
  rough = clamp(rough, 0.05, 1.0);
  metal = clamp(metal, 0.0, 1.0);

  // 8. Procedural micro-grain: never in physical mode; stylised authored follows `grain` flags.
  if (!PHYSICAL) {
    let want_grain = select(
      !has_base,
      (m.flags.x & MESH_MAT_GRAIN_ON) != 0u,
      (m.flags.x & (MESH_MAT_GRAIN_OFF | MESH_MAT_GRAIN_ON)) != 0u,
    );
    if (want_grain) {
      let band = clamp(1.0 - h.footprint * 22.0, 0.0, 1.0);
      let micro = triplanar_micro(h.pos * 1.4, h.geom_n);
      let grain_amp = mix(0.035, 0.09, rough) * band;
      albedo = clamp(albedo * (1.0 + micro.x * grain_amp), vec3<f32>(0.0), vec3<f32>(1.0));
      rough = clamp(rough + micro.y * 0.06 * band, 0.05, 1.0);
      let up_m = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(shade_n.z) < 0.9);
      let tm = normalize(cross(up_m, shade_n));
      let bm = cross(shade_n, tm);
      shade_n = normalize(shade_n + (tm * micro.x + bm * micro.y) * (0.09 * band));
    }
  }
  let gloss = clamp(mix((1.0 - rough) * 0.45, 0.88, metal), 0.04, 0.90);

  // 7. Emission (cd/m2 via STYL_TO_NITS for physical id != 0; stylised units otherwise) & highlight.
  let highlighted = (inst.inst_info.z & 2u) != 0u;
  let hi_col = vec3<f32>(0.12, 0.55, 0.95);
  if (id != 0u) {
    var e = m.emissive.rgb;
    if (mesh_word_present(m.layers.w)) {
      var em_tex: vec3<f32>;
      if (PHYSICAL) {
        em_tex = mesh_word_sample_aniso(m.layers.w, uv, uvg.ddx, uvg.ddy).rgb;
      } else {
        let lod = lod1 + log2(mesh_word_dim(m.layers.w));
        em_tex = mesh_word_sample(m.layers.w, uv, lod).rgb;
      }
      e = e * srgb_to_lin(em_tex);
    }
    if (PHYSICAL) {
      var emit_nits = e * STYL_TO_NITS;
      if (highlighted) {
        emit_nits = emit_nits + hi_col * STYL_TO_NITS;
      }
      ps.emission = vec4<f32>(emit_nits, 1.0);
      // Mirror cd/m2 into `emissive` so pre-R5 physical dispatch reads the same nits while R5
      // reads `emission` directly when `emission.a > 0.5`.
      ps.emissive = emit_nits;
    } else {
      var emissive = e * 1.35;
      if (highlighted) {
        emissive = emissive + hi_col;
      }
      ps.emissive = emissive;
    }
  } else {
    let emit_s = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    var emissive = srgb_to_lin(albedo) * emit_s * 1.35;
    if (highlighted) {
      emissive = emissive + hi_col;
    }
    ps.emissive = emissive;
  }

  // 9. Surface fields and flags (glass / foliage class in physical mode; 0 = opaque).
  ps.albedo = albedo;
  ps.rough = rough;
  ps.gloss = gloss;
  ps.metallic = metal;
  ps.shade_n = shade_n;
  ps.material = id;
  if (PHYSICAL && id != 0u) {
    if ((m.flags.x & MESH_MAT_TRANSMISSIVE) != 0u) {
      let tr = f32((m.flags.y >> MESH_MAT_TRANSMISSION_SHIFT) & 0xFFu) / 255.0;
      if (tr > 0.0) {
        let gcls = select(SURFACE_CLASS_SOLID_GLASS, SURFACE_CLASS_THIN_GLASS, (m.flags.x & MESH_MAT_THIN) != 0u);
        ps.flags = ps.flags | ((gcls & PS_CLASS_MASK) << PS_CLASS_SHIFT);
      }
    } else if ((m.flags.x & MESH_MAT_TRANSLUCENT_FOLIAGE) != 0u) {
      ps.flags = ps.flags | ((SURFACE_CLASS_FOLIAGE & PS_CLASS_MASK) << PS_CLASS_SHIFT);
    } else if (((m.flags.x >> MESH_MAT_SUBSURFACE_SHIFT) & 7u) != 0u) {
      ps.flags = ps.flags | ((SURFACE_CLASS_SUBSURFACE & PS_CLASS_MASK) << PS_CLASS_SHIFT);
    }
  }
  if (id != 0u && (PHYSICAL || (m.flags.x & MESH_MAT_AUTHORED) != 0u)) {
    ps.flags = ps.flags | PS_FLAG_AUTHORED;
  }
  if ((inst.inst_info.z & INST_FLAG_VIEWMODEL) != 0u) {
    ps.flags = ps.flags | PS_FLAG_VIEW_MODEL;
  }
  return ps;
}

fn shade_mesh_primary(h: PrimaryHit) -> PrimarySurface {
  var ps = primary_surface_default(h.geom_n);
  // Unpack the mesh payload (see gbuffer.wgsl) and recompute the barycentrics from the hit
  // point in the instance's local space.
  let inst_idx = min(h.index | ((h.extra & 0xFFu) << 8u), max(u.counts.w, 1u) - 1u);
  let inst = mesh_insts[inst_idx];
  let rel_tri = h.part | (((h.extra >> 8u) & 0x7FFu) << 8u);
  let tri = mesh_tris[inst.inst_info.w + rel_tri];
  let p_local = vec3<f32>(
    dot(inst.c2l_row0.xyz, h.pos) + inst.c2l_row0.w,
    dot(inst.c2l_row1.xyz, h.pos) + inst.c2l_row1.w,
    dot(inst.c2l_row2.xyz, h.pos) + inst.c2l_row2.w,
  );
  let bary = mesh_tri_bary(tri, p_local);
  let raw_id = (tri.material >> TRI_MATERIAL_SHIFT) & TRI_MATERIAL_MASK;
  let id = select(0u, raw_id, raw_id < MESH_MATERIAL_COUNT);
  let m = mesh_materials.m[id];
  if (PHYSICAL || (id != 0u && (m.flags.x & MESH_MAT_AUTHORED) != 0u)) {
    return shade_mesh_pbr(h, inst, tri, bary, id, m);
  }
  // Base colour and texture are both sRGB-encoded albedo (decoded once, in the resolve pass).
  var col = mesh_tri_color(tri, bary.x, bary.y) * mesh_inst_tint(inst);
  if (mesh_word_present(tri.tex_layer)) {
    let d_hit = dir_in_hit_chart(h.primary_dir, h.rot_code, h.view_flip);
    let cos_view = abs(dot(h.geom_n, normalize(d_hit)));
    // The true pixel footprint: `footprint` is floored for the micro-grain band, which would
    // set a minimum mip level on meshes close to the camera.
    let tcol = mesh_base_texel(inst, tri, mesh_tri_uv(tri, bary.x, bary.y), h.tex_footprint, cos_view);
    col = col * tcol.rgb;
  }
  var rough = clamp(f32(tri.rough_emit & 0xFFFFu) / 65535.0, 0.05, 0.98);
  let emit_s = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
  // Tactile triplanar micro-grain & subtle normal detail so every 3D .glb looks physically milled/painted instead of flat plastic!
  let micro = triplanar_micro(h.pos * 1.4, h.geom_n);
  // Textured triangles carry their own detail: the procedural grain is only for flat-coloured
  // props, and on textured surfaces it shimmers as noise under the jittered upscaler.
  let band = select(clamp(1.0 - h.footprint * 22.0, 0.0, 1.0), 0.0, mesh_word_present(tri.tex_layer));
  let grain_amp = mix(0.035, 0.09, rough) * band;
  let albedo = clamp(col * (1.0 + micro.x * grain_amp), vec3<f32>(0.02), vec3<f32>(0.96));
  rough = clamp(rough + micro.y * 0.06 * band, 0.05, 0.98);
  // Infer metallic finish for low-roughness neutral/gold alloys vs painted dielectrics
  let max_c = max(albedo.r, max(albedo.g, albedo.b));
  let min_c = min(albedo.r, min(albedo.g, albedo.b));
  let sat = (max_c - min_c) / max(max_c, 0.01);
  let is_gold_like = albedo.r > 0.65 && albedo.g > 0.45 && albedo.b < 0.40;
  let inferred_metal = clamp(select(0.0, (0.45 - rough) * 2.2, rough < 0.42 && (sat < 0.22 || is_gold_like)), 0.0, 0.88);
  // Authored metallic (glTF metallicFactor) when set; the colour heuristic otherwise.
  let metallic = max(inferred_metal, min(mesh_tri_metallic(tri), 0.94));
  let gloss = clamp(mix((1.0 - rough) * 0.45, 0.88, metallic), 0.04, 0.90);
  let up_m = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(h.geom_n.z) < 0.9);
  let tm = normalize(cross(up_m, h.geom_n));
  let bm = cross(h.geom_n, tm);
  let shade_n = normalize(h.geom_n + (tm * micro.x + bm * micro.y) * (0.09 * band));
  var emissive = srgb_to_lin(albedo) * emit_s * 1.35;
  if ((inst.inst_info.z & 2u) != 0u) {
    emissive = emissive + vec3<f32>(0.12, 0.55, 0.95);
  }
  ps.albedo = albedo;
  ps.rough = rough;
  ps.gloss = gloss;
  ps.metallic = metallic;
  ps.shade_n = shade_n;
  ps.emissive = emissive;
  if ((inst.inst_info.z & INST_FLAG_VIEWMODEL) != 0u) {
    ps.flags = ps.flags | PS_FLAG_VIEW_MODEL;
  }
  return ps;
}
