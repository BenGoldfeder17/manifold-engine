// Stylised stubs for physical mesh primary shading helpers (never reference binding 28 `s_aniso`).

struct PrimaryDiffs {
  dx: vec3<f32>,
  dy: vec3<f32>,
}

struct UvGrads {
  ddx: vec2<f32>,
  ddy: vec2<f32>,
}

fn primary_surface_diffs(h: PrimaryHit) -> PrimaryDiffs {
  return PrimaryDiffs(vec3<f32>(0.0), vec3<f32>(0.0));
}

fn mesh_uv_grads(inst: GpuMeshInst, tri: GpuMeshTri, dp: PrimaryDiffs) -> UvGrads {
  return UvGrads(vec2<f32>(0.0), vec2<f32>(0.0));
}

fn mesh_word_sample_aniso(w: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> vec4<f32> {
  return mesh_word_sample(w, uv, 0.0);
}
