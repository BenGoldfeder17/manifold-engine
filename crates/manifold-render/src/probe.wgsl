// Diffuse irradiance probe trace and blend entry points.
// Probe-only bindings start at binding 32; shared bindings reuse light-pass indices.

const PROBE_RAYS: u32 = 8u;

fn probe_ray_dir(cell: u32, probe: u32, ray: u32, frame: u32) -> vec3<f32> {
  let v = vec3<f32>(
    select(-1.0, 1.0, (ray & 1u) != 0u),
    select(-1.0, 1.0, (ray & 2u) != 0u),
    select(-1.0, 1.0, (ray & 4u) != 0u),
  ) * 0.57735027;
  let s = cell * 16u + probe;
  let base = frame * 3u;
  let u0 = hash_f32(s, base);
  let u1 = hash_f32(s, base + 1u);
  let u2 = hash_f32(s, base + 2u);
  let a = sqrt(max(1.0 - u0, 0.0));
  let b = sqrt(max(u0, 0.0));
  let p1 = TAU * u1;
  let p2 = TAU * u2;
  let q = vec4<f32>(a * sin(p1), a * cos(p1), b * sin(p2), b * cos(p2));
  let t = 2.0 * cross(q.xyz, v);
  let d = v + q.w * t + cross(q.xyz, t);
  return normalize(d);
}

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
