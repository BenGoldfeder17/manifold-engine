// Diffuse irradiance probe trace and blend entry points (stage-0 stubs; filled by R24a/R24b/R30a).
// Probe-only bindings start at binding 32; shared bindings reuse light-pass indices.

struct ProbeVsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_probe(@builtin(vertex_index) vi: u32) -> ProbeVsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: ProbeVsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

@fragment
fn fs_probe_trace() -> @location(0) vec4<f32> {
  return vec4<f32>(0.0);
}

@fragment
fn fs_probe_blend() -> @location(0) vec4<f32> {
  return vec4<f32>(0.0);
}
