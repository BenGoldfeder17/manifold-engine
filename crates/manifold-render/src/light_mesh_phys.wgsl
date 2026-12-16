// Physical-only mesh primary shading helpers: analytic ray differentials and anisotropic sampling (R47).

// exp2(MESH_TEX_LOD_BIAS) = 2^(-0.25), matching the -0.25 mip bias of `mesh_tex_lod` and `custom_pbr_lod`.
const ANISO_LOD_BIAS_SCALE: f32 = 0.8408964;

// Surface position differentials (dP/dx, dP/dy) in the hit cell's chart for one output pixel step.
struct PrimaryDiffs {
  dx: vec3<f32>,
  dy: vec3<f32>,
}

// Texture UV differentials (dUV/dx, dUV/dy) for one output pixel step, pre-scaled by ANISO_LOD_BIAS_SCALE.
struct UvGrads {
  ddx: vec2<f32>,
  ddy: vec2<f32>,
}

// Analytic primary ray differentials transferred into the hit cell's chart and intersected with
// the hit tangent plane `(h.pos, h.geom_n)`. Stepped by one output pixel (`res_info.zw`), which
// embeds the upscaling LOD bias (`render_size / output_size`) directly in `(dx, dy)`.
fn primary_surface_diffs(h: PrimaryHit) -> PrimaryDiffs {
  let out_w = max(u.res_info.z, 1.0);
  let out_h = max(u.res_info.w, 1.0);
  let tan_half = u.cam_pos_tan.w;
  let aspect = u.cam_fwd_aspect.w;
  // Camera basis (F, R, U) is orthonormal, so dot(unnorm_d, F) == 1 and 1/|unnorm_d| == dot(D, F).
  let inv_len = max(dot(h.primary_dir, u.cam_fwd_aspect.xyz), 1.0e-4);
  let vx = u.cam_right_jx.xyz * (2.0 * aspect * tan_half / out_w);
  let vy = u.cam_up_jy.xyz * (-2.0 * tan_half / out_h);
  let dd_x = (vx - h.primary_dir * dot(h.primary_dir, vx)) * inv_len;
  let dd_y = (vy - h.primary_dir * dot(h.primary_dir, vy)) * inv_len;

  // Portal crossings are rigid 2D isometries + Z shift; pinhole rays have dO/dx = dO/dy = 0.
  let d_hit = normalize(dir_in_hit_chart(h.primary_dir, h.rot_code, h.view_flip));
  let ddx_hit = dir_in_hit_chart(dd_x, h.rot_code, h.view_flip);
  let ddy_hit = dir_in_hit_chart(dd_y, h.rot_code, h.view_flip);

  // Intersect the tangent plane (h.pos, h.geom_n), clamping |dot(d_hit, n)| >= 0.05 at grazing.
  let t = max(h.t, 0.0);
  let ndotd = dot(d_hit, h.geom_n);
  let denom = select(1.0, -1.0, ndotd < 0.0) * max(abs(ndotd), 0.05);
  let tdx = t * ddx_hit;
  let tdy = t * ddy_hit;
  let dp_x = tdx - d_hit * (dot(tdx, h.geom_n) / denom);
  let dp_y = tdy - d_hit * (dot(tdy, h.geom_n) / denom);
  return PrimaryDiffs(dp_x, dp_y);
}

// Project hit-chart surface differentials `(dp.dx, dp.dy)` into mesh local space and onto
// triangle `(e1, e2)` UV gradients. Safe for degenerate UVs and degenerate triangles.
fn mesh_uv_grads(inst: GpuMeshInst, tri: GpuMeshTri, dp: PrimaryDiffs) -> UvGrads {
  let d00 = dot(tri.e1, tri.e1);
  let d01 = dot(tri.e1, tri.e2);
  let d11 = dot(tri.e2, tri.e2);
  let den = d00 * d11 - d01 * d01;
  if (den <= 1.0e-18) {
    return UvGrads(vec2<f32>(0.0), vec2<f32>(0.0));
  }
  let inv_den = 1.0 / den;
  let duv1 = tri.uv01.zw - tri.uv01.xy;
  let duv2 = tri.uv2_xy - tri.uv01.xy;

  let dpl_x = vec3<f32>(
    dot(inst.c2l_row0.xyz, dp.dx),
    dot(inst.c2l_row1.xyz, dp.dx),
    dot(inst.c2l_row2.xyz, dp.dx),
  );
  let dpl_y = vec3<f32>(
    dot(inst.c2l_row0.xyz, dp.dy),
    dot(inst.c2l_row1.xyz, dp.dy),
    dot(inst.c2l_row2.xyz, dp.dy),
  );

  let ax1 = dot(dpl_x, tri.e1);
  let ax2 = dot(dpl_x, tri.e2);
  let dbx1 = (d11 * ax1 - d01 * ax2) * inv_den;
  let dbx2 = (d00 * ax2 - d01 * ax1) * inv_den;

  let ay1 = dot(dpl_y, tri.e1);
  let ay2 = dot(dpl_y, tri.e2);
  let dby1 = (d11 * ay1 - d01 * ay2) * inv_den;
  let dby2 = (d00 * ay2 - d01 * ay1) * inv_den;

  return UvGrads(
    (dbx1 * duv1 + dbx2 * duv2) * ANISO_LOD_BIAS_SCALE,
    (dby1 * duv1 + dby2 * duv2) * ANISO_LOD_BIAS_SCALE,
  );
}

// Anisotropically filtered sample of the mesh texture array addressed by `w` (256 / 1024 / 2048).
fn mesh_word_sample_aniso(w: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> vec4<f32> {
  let cls = mesh_word_class(w);
  let idx = i32(w & MESH_TEX_INDEX_MASK);
  if (cls == 3u) {
    return textureSampleGrad(t_mesh_tex_huge, s_aniso, uv, idx, ddx, ddy);
  }
  if (cls == 2u) {
    return textureSampleGrad(t_mesh_tex_large, s_aniso, uv, idx, ddx, ddy);
  }
  return textureSampleGrad(t_mesh_tex, s_aniso, uv, idx, ddx, ddy);
}
