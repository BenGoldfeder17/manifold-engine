// Stylised stubs for physical cell surface primary shading helpers.
fn phys_override_bump(raw: vec3<f32>, c: Cell, surf: u32, pos: vec3<f32>, n: vec3<f32>, hit_index: u32, m: u32) -> vec3<f32> { return raw; }
fn smooth_floor_normal(cell: u32, c: Cell, p: vec2<f32>) -> vec4<f32> { return vec4<f32>(0.0); }
fn cell_proc_metallic(m: u32, m_surf: u32) -> f32 { return 0.0; }
fn cell_slot_uv_grads(c: Cell, surf: u32, n: vec3<f32>, hit_index: u32, m: u32, dp: PrimaryDiffs) -> UvGrads {
  return UvGrads(vec2<f32>(0.0), vec2<f32>(0.0));
}
fn phys_tri_bump(raw: vec3<f32>, c: Cell, n: vec3<f32>, n_tex: vec3<f32>, proj: u32, m: u32) -> vec3<f32> { return raw; }
fn cell_slot_tri_uv_grads(c: Cell, n_tex: vec3<f32>, proj: u32, m: u32, dp: PrimaryDiffs) -> UvGrads {
  return UvGrads(vec2<f32>(0.0), vec2<f32>(0.0));
}
