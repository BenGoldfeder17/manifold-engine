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
  // Base colour and texture are both sRGB-encoded albedo (decoded once, in the resolve pass).
  var col = unpack_rgba8_wgsl(tri.rgba).rgb;
  if (mesh_tri_has_texture(tri)) {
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
  let band = select(clamp(1.0 - h.footprint * 22.0, 0.0, 1.0), 0.0, mesh_tri_has_texture(tri));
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
