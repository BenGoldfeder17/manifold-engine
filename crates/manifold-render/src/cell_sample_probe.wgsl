// Physical probe-pass secondary cell surface sampling: per-material mean table (no material switch).

fn cell_surface_sample(cell: u32, surf: u32, pos: vec3<f32>, n: vec3<f32>, index: u32, level: f32) -> SurfaceSample {
  let m = u32(surface_uv_and_mat(cells[cell], surf, pos, n, index).z);
  let t = custom_pbr_slots.mean[min(m, 255u)];
  return SurfaceSample(t.rgb, t.a, vec3<f32>(0.0), 0.0);
}
