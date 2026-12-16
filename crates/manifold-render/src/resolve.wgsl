// Pass 3: Edge-Aware Spatial À-Trous Denoiser, Upscaler Depth/Motion Extraction, and Debug Views.
// Precede with `manifold_core::wgsl::prelude()` (cell record and per-edge visual helpers).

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
@group(0) @binding(7) var<storage, read> cells: array<Cell>;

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

// G-buffer motion of a view-model pixel (`VIEW_MODEL_MOTION` in gbuffer.wgsl).
const VIEW_MODEL_MOTION: f32 = -16.0;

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

// Walk-cost view: r = light-loop iterations (sqrt, 512 = 1), g = G-buffer iterations (sqrt,
// 384 = 1), b = 1 where a job was cut short or the light loop ran out. Inputs are raw in both
// models: binding 3 is the G-buffer's norm_mot, binding 6 the light pass's albedo_rough.
fn walk_cost_heat(nm: vec4<f32>, alb: vec4<f32>) -> vec3<f32> {
  let b = vec4<u32>(round(clamp(alb, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
  let light_iters = f32(b.z | (b.w << 8u));
  let cut = (b.x | (b.y & 3u)) != 0u || (b.y & 4u) != 0u;
  return vec3<f32>(
    sqrt(clamp(light_iters / 512.0, 0.0, 1.0)),
    sqrt(clamp(nm.z / 384.0, 0.0, 1.0)),
    select(0.0, 1.0, cut),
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
  let hit_index = (ids.y >> 4u) & 0xFFu;
  let n0 = decode_oct_n(nm.xy);

  // Emissive frame tint around a wall opening (per-edge visuals), and on an exit panel a band
  // just inside its opening. Added here at full resolution, after the spatial filter, so the thin
  // band is not blurred across the wall.
  var frame_tint = vec3<f32>(0.0);
  if ((hit_surf == 4u || hit_surf == 8u) && hit_index < 4u && hit_cell < u.counts.y) { // 4 = SURF_WALL, 8 = SURF_EXIT_PANEL
    let tc = cells[hit_cell];
    let tint = edge_frame_tint(tc, hit_index);
    if (tint.w > 0.0) {
      let fw = select(edge_frame_weight(tc, hit_index, pos_t.xyz), edge_panel_frame_weight(tc, hit_index, pos_t.xyz), hit_surf == 8u);
      frame_tint = tint.rgb * (tint.w * fw);
    }
  }

  // Depth [0..1] for DLSS / TSR closest-depth velocity dilation: hyperbolic in stylised mode,
  // linear normalized view depth in physical mode (`resolve_phys_depth`).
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
  let is_far = hit_surf == 0u || hit_surf == 12u || (PHYSICAL && hit_surf == 1u);
  var depth_out: f32;
  if (PHYSICAL) {
    depth_out = resolve_phys_depth(view_z, is_far);
  } else {
    let near_z = 0.05;
    let far_z = 64.0;
    depth_out = select(
      clamp((far_z / (far_z - near_z)) * (1.0 - near_z / view_z), 0.0, 1.0),
      1.0,
      is_far
    );
  }
  // Depth 0 is kept for view models (nearest, zero motion below): the TSR dilation uses it to
  // keep motion from crossing a view model's outline. The world's order is unchanged.
  let is_vm = nm.z == VIEW_MODEL_MOTION;
  depth_out = select(max(depth_out, 1.0e-30), 0.0, is_vm);

  let mv_raw = nm.zw;
  let mv_valid = abs(mv_raw.x) <= 2.0 && abs(mv_raw.y) <= 2.0;
  let mv_out = select(select(vec2<f32>(16.0, 16.0), mv_raw, mv_valid), vec2<f32>(0.0, 0.0), is_vm);

  // 12-Tap Edge-Aware Spatial Bilateral Filter on diffuse irradiance + roughness-adaptive specular
  // PLUS Screen-Space Ray-Guided Contact Ambient Occlusion (grounds every crate, NPC, pillar & wall seam!)
  var denoised_diff = diff0;
  var denoised_spec = spec_em0;
  var ss_ao = 1.0;
  if (!PHYSICAL && hit_surf >= 2u && hit_surf != 12u && u.mode_flags.x > 0u) {
    var sum_d = diff0;
    var sum_w = 1.0;
    var sum_s = spec_em0;
    var sum_ws = 1.0;
    var occ = 0.0;
    let rough0 = alb_r0.a;
    let spec_blur_w = smoothstep(0.08, 0.45, rough0);
    let offsets = array<vec2<i32>, 12>(
      vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1),
      vec2<i32>(-2, -1), vec2<i32>(2, 1), vec2<i32>(-1, 2), vec2<i32>(1, -2),
      vec2<i32>(-3, -3), vec2<i32>(3, -3), vec2<i32>(-3, 3), vec2<i32>(3, 3),
    );
    for (var k: i32 = 0; k < 12; k = k + 1) {
      let sp = clamp(ip + offsets[k], vec2<i32>(0), dim - vec2<i32>(1));
      let s_ids = textureLoad(t_g_ids, sp, 0).xy;
      let s_surf = s_ids.y & 0xFu;
      if (s_surf < 2u || s_surf == 12u) { continue; }
      let s_pos_t = textureLoad(t_g_pos_t, sp, 0);
      let s_t = s_pos_t.w;
      let s_nm = textureLoad(t_g_norm_mot, sp, 0);
      // A view model and the world behind it are never paired (no contact AO, no filtering).
      if ((s_nm.z == VIEW_MODEL_MOTION) != is_vm) { continue; }
      let s_n = decode_oct_n(s_nm.xy);

      // Screen-space contact occlusion when neighbor is closer than us along view (crevice / object contact!)
      let dt_occ = hit_t - s_t;
      if (dt_occ > 0.012 && dt_occ < 0.42) {
        let ang_w = clamp(1.0 - max(dot(n0, s_n), 0.0) * 0.65, 0.25, 1.0);
        let range_w = 1.0 - smoothstep(0.10, 0.42, dt_occ);
        occ = occ + ang_w * range_w;
      }

      let w_depth = exp(-abs(s_t - hit_t) / max(0.07 * hit_t, 0.035));
      let w_norm = pow(max(dot(n0, s_n), 0.0), 18.0);
      let w = w_depth * w_norm * select(0.50, 0.88, k < 4);
      if (w > 0.01) {
        sum_d = sum_d + textureLoad(t_diff_irrad, sp, 0).rgb * w;
        sum_w = sum_w + w;
        let ws = w * spec_blur_w * 0.72;
        if (ws > 0.01) {
          sum_s = sum_s + textureLoad(t_spec_emissive, sp, 0).rgb * ws;
          sum_ws = sum_ws + ws;
        }
      }
    }
    denoised_diff = sum_d / sum_w;
    denoised_spec = sum_s / sum_ws;
    ss_ao = clamp(1.0 - (occ / 12.0) * 1.15, 0.42, 1.0);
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
      case 7u { dbg = spec_em0 + frame_tint; }
      case 8u { dbg = vec3<f32>(abs(mv_out.x) * 25.0, abs(mv_out.y) * 25.0, 0.25); }
      case 10u { dbg = walk_cost_heat(nm, alb_r0); }
      case 11u { dbg = diff0; }
      default { dbg = vec3<f32>(1.0 - depth_out); }
    }
    out.hdr_color = vec4<f32>(dbg, 1.0);
    return out;
  }

  if (PHYSICAL) {
    out.hdr_color = resolve_phys_color(ip, ray_dir, ids, hit_t);
    return out;
  }

  // Fog colour (sRGB in the uniforms) decoded to linear, shared by misses and fogged surfaces.
  var fog_col = pow(max(u.fog_info.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  if ((u.mode_flags.w & 2u) != 0u) {
    // Subtle sun-scattered aerial perspective in outdoor spaces
    let sun_mu = max(dot(ray_dir, normalize(u.sun_dir.xyz)), 0.0);
    let scatter = pow(sun_mu, 6.0) * 0.25 * u.sky_zenith.w;
    fog_col = mix(fog_col, pow(max(u.sky_horizon.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)) * 0.45, 0.45)
      + pow(max(u.sun_color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)) * scatter * 0.22;
  }

  if (hit_surf == 0u) {
    // A ray that hit nothing within range is fully fogged.
    out.hdr_color = vec4<f32>(max(fog_col, vec3<f32>(0.0)), 1.0);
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

  // True linear-light composition: linearize sRGB albedo, apply screen-space contact AO + denoised GI/spec + atmospheric aerial perspective!
  let lin_albedo = pow(max(alb_r0.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  let lit = lin_albedo * (denoised_diff * ss_ao) + denoised_spec * mix(0.65, 1.0, ss_ao) + frame_tint;
  let fog_f = clamp(1.0 - exp(-hit_t * u.fog_info.w), 0.0, 1.0);
  let hdr = mix(lit, fog_col, fog_f);
  out.hdr_color = vec4<f32>(max(hdr, vec3<f32>(0.0)), 1.0);
  return out;
}
