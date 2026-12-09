// Pass 3: Edge-Aware Spatial À-Trous Denoiser, Upscaler Depth/Motion Extraction, and Debug Views.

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
}

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var t_g_pos_t: texture_2d<f32>;
@group(0) @binding(2) var t_g_ids: texture_2d<u32>;
@group(0) @binding(3) var t_g_norm_mot: texture_2d<f32>;
@group(0) @binding(4) var t_diff_irrad: texture_2d<f32>;
@group(0) @binding(5) var t_spec_emissive: texture_2d<f32>;
@group(0) @binding(6) var t_albedo_rough: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_resolve(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

struct ResolveOut {
  @location(0) hdr_color: vec4<f32>, // Rgba16Float (16b * 0.5 = 8B)
  @location(1) depth: f32,           // R32Float    (4B)
  @location(2) motion: vec2<f32>,    // Rg16Float   (4B) -> Total 16B/sample (well below 32B limit!)
}

fn decode_oct_n(p: vec2<f32>) -> vec3<f32> {
  let nz = 1.0 - abs(p.x) - abs(p.y);
  var n = vec3<f32>(p.x, p.y, nz);
  if (nz < 0.0) {
    n.x = (1.0 - abs(p.y)) * select(-1.0, 1.0, p.x >= 0.0);
    n.y = (1.0 - abs(p.x)) * select(-1.0, 1.0, p.y >= 0.0);
  }
  return normalize(n);
}

fn palette_id(v: u32) -> vec3<f32> {
  let h = v * 2654435761u;
  return vec3<f32>(
    0.2 + 0.75 * f32(h & 0xFFu) / 255.0,
    0.2 + 0.75 * f32((h >> 8u) & 0xFFu) / 255.0,
    0.2 + 0.75 * f32((h >> 16u) & 0xFFu) / 255.0,
  );
}

@fragment
fn fs_resolve(@builtin(position) frag: vec4<f32>) -> ResolveOut {
  let dim = vec2<i32>(textureDimensions(t_diff_irrad));
  let ip = clamp(vec2<i32>(frag.xy), vec2<i32>(0), dim - vec2<i32>(1));

  let pos_t = textureLoad(t_g_pos_t, ip, 0);
  let ids = textureLoad(t_g_ids, ip, 0).xy;
  let nm = textureLoad(t_g_norm_mot, ip, 0);
  let diff0 = textureLoad(t_diff_irrad, ip, 0).rgb;
  let spec_em0 = textureLoad(t_spec_emissive, ip, 0).rgb;
  let alb_r0 = textureLoad(t_albedo_rough, ip, 0);

  let hit_t = pos_t.w;
  let hit_cell = ids.x & 0xFFFFu;
  let portal_steps = (ids.x >> 16u) & 0x3Fu;
  let hit_surf = ids.y & 0xFu;
  let n0 = decode_oct_n(nm.xy);

  // Hyperbolic [0..1] depth for DLSS / TSR closest-depth velocity dilation
  let rw = max(u.res_info.x, 1.0);
  let rh = max(u.res_info.y, 1.0);
  let sample_px = frag.xy + vec2<f32>(u.cam_right_jx.w, u.cam_up_jy.w);
  let ndc_x = (sample_px.x / rw) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sample_px.y / rh) * 2.0;
  let ray_dir = normalize(
    u.cam_fwd_aspect.xyz
    + (u.cam_right_jx.xyz * (ndc_x * u.cam_fwd_aspect.w) + u.cam_up_jy.xyz * ndc_y) * u.cam_pos_tan.w
  );
  let view_z = max(hit_t * max(dot(ray_dir, u.cam_fwd_aspect.xyz), 0.1), 0.05);
  let near_z = 0.05;
  let far_z = 64.0;
  let depth_out = select(
    clamp((far_z / (far_z - near_z)) * (1.0 - near_z / view_z), 0.0, 1.0),
    1.0,
    hit_surf == 0u || hit_surf == 12u
  );

  let mv_raw = nm.zw;
  let mv_valid = abs(mv_raw.x) <= 2.0 && abs(mv_raw.y) <= 2.0;
  let mv_out = select(vec2<f32>(0.0, 0.0), mv_raw, mv_valid);

  // 5x5 Sparse Edge-Aware Spatial Bilateral Filter on diffuse irradiance
  var denoised_diff = diff0;
  if (hit_surf >= 2u && hit_surf != 12u && u.mode_flags.x > 0u) {
    var sum_d = diff0;
    var sum_w = 1.0;
    let offsets = array<vec2<i32>, 8>(
      vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1),
      vec2<i32>(-2, -2), vec2<i32>(2, -2), vec2<i32>(-2, 2), vec2<i32>(2, 2),
    );
    for (var k: i32 = 0; k < 8; k = k + 1) {
      let sp = clamp(ip + offsets[k], vec2<i32>(0), dim - vec2<i32>(1));
      let s_ids = textureLoad(t_g_ids, sp, 0).xy;
      if ((s_ids.y & 0xFu) < 2u || (s_ids.y & 0xFu) == 12u) { continue; }
      let s_t = textureLoad(t_g_pos_t, sp, 0).w;
      let s_n = decode_oct_n(textureLoad(t_g_norm_mot, sp, 0).xy);
      let w_depth = exp(-abs(s_t - hit_t) / max(0.08 * hit_t, 0.04));
      let w_norm = pow(max(dot(n0, s_n), 0.0), 16.0);
      let w = w_depth * w_norm * select(0.55, 0.85, k < 4);
      if (w > 0.01) {
        sum_d = sum_d + textureLoad(t_diff_irrad, sp, 0).rgb * w;
        sum_w = sum_w + w;
      }
    }
    denoised_diff = sum_d / sum_w;
  }

  var out: ResolveOut;
  out.depth = depth_out;
  out.motion = mv_out;

  // Diagnostic Debug Views for LLMs & developers (`u.mode_flags.y != 0`)
  let dbg_mode = u.mode_flags.y;
  if (dbg_mode != 0u) {
    var dbg = vec3<f32>(0.0);
    switch dbg_mode {
      case 1u { dbg = palette_id(hit_cell); }
      case 2u { let d = clamp(hit_t / 24.0, 0.0, 1.0); dbg = vec3<f32>(1.0 - d, 0.5 * (1.0 - d), d); }
      case 3u { dbg = n0 * 0.5 + vec3<f32>(0.5); }
      case 4u { let st = clamp(f32(portal_steps) / 10.0, 0.0, 1.0); dbg = vec3<f32>(st, 0.4 * (1.0 - st), 1.0 - st); }
      case 5u { dbg = alb_r0.rgb; }
      case 6u { dbg = denoised_diff; }
      case 7u { dbg = spec_em0; }
      case 8u { dbg = vec3<f32>(abs(mv_out.x) * 25.0, abs(mv_out.y) * 25.0, 0.25); }
      default { dbg = vec3<f32>(1.0 - depth_out); }
    }
    out.hdr_color = vec4<f32>(dbg, 1.0);
    return out;
  }

  if (hit_surf == 0u) {
    out.hdr_color = vec4<f32>(u.fog_info.rgb, 1.0);
    return out;
  }
  if (hit_surf == 1u) {
    out.hdr_color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return out;
  }
  if (hit_surf == 12u) {
    // Open sky dome
    out.hdr_color = vec4<f32>(spec_em0, 1.0);
    return out;
  }

  let lit = alb_r0.rgb * denoised_diff + spec_em0;
  let fog_f = clamp(1.0 - exp(-hit_t * u.fog_info.w), 0.0, 1.0);
  let hdr = mix(lit, u.fog_info.rgb, fog_f);
  out.hdr_color = vec4<f32>(max(hdr, vec3<f32>(0.0)), 1.0);
  return out;
}
