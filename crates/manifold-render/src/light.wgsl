// Pass 2: Ray-Traced PBR Direct Lighting, Soft Area Shadows, Multi-Bounce Reflections & Diffuse GI.
// Precede with `manifold_core::wgsl::prelude()`, `manifold_assets::materials_wgsl()`, and `march.wgsl`.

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

struct AtlasRectGpu {
  uv: vec4<f32>,
  placement: vec4<f32>,
}

struct GpuDynamicLight {
  // xyz = light position in target cell's chart, w = radius
  pos_radius: vec4<f32>,
  // rgb = linear light color, w = intensity
  color_intensity: vec4<f32>,
  // xyz = normalized spotlight direction, w = spot_cos (<= 0 means point light)
  spot_dir_cos: vec4<f32>,
  // x = target cell_id, y = flicker_seed, z = pad, w = pad
  cell_flags: vec4<u32>,
}

struct CustomPbrSlots {
  slots: array<vec4<u32>, 32>,
}

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> sprites: array<Sprite>;
@group(0) @binding(3) var t_sprite_atlas: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> mesh_nodes: array<GpuBvhNode>;
@group(0) @binding(5) var<storage, read> mesh_tris: array<GpuMeshTri>;
@group(0) @binding(6) var<storage, read> mesh_insts: array<GpuMeshInst>;
@group(0) @binding(7) var t_mesh_tex: texture_2d_array<f32>;
@group(0) @binding(8) var t_decor_atlas: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> decor_rects: array<AtlasRectGpu>;
@group(0) @binding(10) var t_decal_atlas: texture_2d<f32>;
@group(0) @binding(11) var<storage, read> decal_rects: array<AtlasRectGpu>;
@group(0) @binding(12) var t_g_pos_t: texture_2d<f32>;
@group(0) @binding(13) var t_g_ids: texture_2d<u32>;
@group(0) @binding(14) var t_g_norm_mot: texture_2d<f32>;
@group(0) @binding(15) var<storage, read> dyn_lights: array<GpuDynamicLight>;
@group(0) @binding(16) var t_custom_pbr: texture_2d_array<f32>;
@group(0) @binding(17) var<uniform> custom_pbr_slots: CustomPbrSlots;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_light(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  var o: VsOut;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  return o;
}

struct LightOut {
  @location(0) diff_irrad: vec4<f32>,    // Rgba16Float: noisy diffuse irradiance (rgb) + hit_t (a)
  @location(1) spec_emissive: vec4<f32>, // Rgba16Float: specular + emissive (rgb)
  @location(2) albedo_rough: vec4<f32>,  // Rgba8Unorm:  surface albedo (rgb) + roughness (a)
}

fn decode_oct_normal(p: vec2<f32>) -> vec3<f32> {
  let nz = 1.0 - abs(p.x) - abs(p.y);
  var n = vec3<f32>(p.x, p.y, nz);
  if (nz < 0.0) {
    n.x = (1.0 - abs(p.y)) * select(-1.0, 1.0, p.x >= 0.0);
    n.y = (1.0 - abs(p.x)) * select(-1.0, 1.0, p.y >= 0.0);
  }
  return normalize(n);
}

fn light_flicker_level(light_kind: u32, cell_id: u32, time: f32) -> f32 {
  if (light_kind == LIGHT_ON) {
    return 1.0;
  }
  if (light_kind == LIGHT_FLICKER) {
    let tick = u32(floor(time * 22.0));
    let h = hash_f32(cell_id * 31u + 7u, tick);
    let slow = 0.75 + 0.25 * sin(time * 7.3 + f32(cell_id));
    return select(0.12, slow, h > 0.24);
  }
  return 0.0;
}

fn eval_sky_radiance(ray_d: vec3<f32>) -> vec3<f32> {
  let up_t = pow(clamp(ray_d.z * 0.5 + 0.5, 0.0, 1.0), 0.75);
  var sky = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, up_t);
  let sun_d = normalize(u.sun_dir.xyz);
  let mu = max(dot(ray_d, sun_d), 0.0);
  let halo = pow(mu, 24.0) * 0.35;
  let disc = smoothstep(0.9982, 0.9995, mu) * 6.0;
  sky = sky + u.sun_color.rgb * u.sky_zenith.w * (halo + disc);
  return max(sky, vec3<f32>(0.0));
}

fn eval_corner_ambient(c: Cell, p: vec2<f32>) -> f32 {
  // Corners: 0=SE(1,0), 1=NE(1,1), 2=NW(0,1), 3=SW(0,0)
  let s_south = mix(c.ambient.w, c.ambient.x, clamp(p.x, 0.0, 1.0));
  let s_north = mix(c.ambient.z, c.ambient.y, clamp(p.x, 0.0, 1.0));
  return mix(s_south, s_north, clamp(p.y, 0.0, 1.0));
}

fn surface_uv_and_mat(
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  n: vec3<f32>,
  hit_index: u32,
) -> vec3<f32> {
  // Returns vec3(u, v, mat_id_as_f32)
  if (surf == SURF_FLOOR) {
    return vec3<f32>(fract(pos.x), fract(pos.y), f32(cell_floor_mat(c)));
  }
  if (surf == SURF_CEIL) {
    return vec3<f32>(fract(pos.x), fract(pos.y), f32(cell_ceil_mat(c)));
  }
  if (surf == SURF_WALL || surf == SURF_EXIT_PANEL || surf == SURF_RISER || surf == SURF_SOFFIT) {
    let e = min(hit_index, 3u);
    let ec = edge_coords(e, pos.xy);
    let fz = plane_at(c.floor, pos.xy);
    return vec3<f32>(clamp(ec.y, 0.0, 1.0), max(pos.z - fz, 0.0), f32(cell_wall_mat(c)));
  }
  let u_box = select(fract(pos.x + pos.y), fract(pos.y), abs(n.x) > 0.5);
  let v_box = fract(max(pos.z - c.floor.x, 0.0));
  return vec3<f32>(u_box, v_box, f32(cell_wall_mat(c)));
}

fn cosine_hemisphere(n: vec3<f32>, r1: f32, r2: f32) -> vec3<f32> {
  let phi = TAU * r1;
  let cos_theta = sqrt(clamp(1.0 - r2, 0.0, 1.0));
  let sin_theta = sqrt(clamp(r2, 0.0, 1.0));
  let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.9);
  let t = normalize(cross(up_ref, n));
  let b = cross(n, t);
  return normalize(t * (cos(phi) * sin_theta) + b * (sin(phi) * sin_theta) + n * cos_theta);
}

@fragment
fn fs_light(@builtin(position) frag: vec4<f32>) -> LightOut {
  let ip = vec2<i32>(frag.xy);
  let pos_t = textureLoad(t_g_pos_t, ip, 0);
  let ids = textureLoad(t_g_ids, ip, 0).xy;
  let nm = textureLoad(t_g_norm_mot, ip, 0);

  let hit_pos = pos_t.xyz;
  let hit_t = pos_t.w;

  let hit_cell = ids.x & 0xFFFFu;
  let hit_part = (ids.x >> 24u) & 0xFFu;
  let hit_surf = ids.y & 0xFu;
  let hit_index = (ids.y >> 4u) & 0xFFu;
  let hit_mirrored = ((ids.y >> 12u) & 1u) != 0u;
  let hit_extra = ids.y >> 13u;

  let rw = max(u.res_info.x, 1.0);
  let rh = max(u.res_info.y, 1.0);
  let sample_px = frag.xy + vec2<f32>(u.cam_right_jx.w, u.cam_up_jy.w);
  let ndc_x = (sample_px.x / rw) * 2.0 - 1.0;
  let ndc_y = 1.0 - (sample_px.y / rh) * 2.0;
  let primary_dir = normalize(
    u.cam_fwd_aspect.xyz
    + (u.cam_right_jx.xyz * (ndc_x * u.cam_fwd_aspect.w) + u.cam_up_jy.xyz * ndc_y) * u.cam_pos_tan.w
  );

  var out: LightOut;
  if (hit_surf == SURF_MISS || hit_surf == SURF_VOID || hit_cell >= u.counts.y) {
    let bg = select(vec3<f32>(0.0), u.fog_info.rgb, hit_surf == SURF_MISS);
    out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, hit_t);
    out.spec_emissive = vec4<f32>(bg, 1.0);
    out.albedo_rough = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return out;
  }

  if (hit_surf == SURF_SKY) {
    let sky_col = eval_sky_radiance(primary_dir);
    out.diff_irrad = vec4<f32>(0.0, 0.0, 0.0, hit_t);
    out.spec_emissive = vec4<f32>(sky_col, 1.0);
    out.albedo_rough = vec4<f32>(clamp(sky_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    return out;
  }

  let geom_n = decode_oct_normal(nm.xy);
  let c = cells[hit_cell];
  let time = u.light_time.w;
  let footprint = max(hit_t * u.cam_pos_tan.w * 2.0 / rh, 0.0015);

  var albedo = vec3<f32>(0.5);
  var rough = 0.8;
  var gloss = 0.04;
  var emissive = vec3<f32>(0.0);
  var shade_n = geom_n;

  if (hit_surf == SURF_MESH) {
    let tri_idx = hit_extra >> 6u;
    let bu = f32(hit_part) / 255.0;
    let bv = f32(hit_extra & 0x3Fu) / 63.0;
    let bw = max(1.0 - bu - bv, 0.0);
    let tri = mesh_tris[tri_idx];
    var col = unpack_rgba8_wgsl(tri.rgba).rgb;
    if (tri.tex_layer != NO_MESH_TEX) {
      let uv = unpack_uv16(tri.uvs.x) * bw + unpack_uv16(tri.uvs.y) * bu + unpack_uv16(tri.uvs.z) * bv;
      let tdim = vec2<i32>(textureDimensions(t_mesh_tex));
      let tp = clamp(vec2<i32>(fract(uv) * vec2<f32>(tdim)), vec2<i32>(0), tdim - vec2<i32>(1));
      let tcol = textureLoad(t_mesh_tex, tp, i32(tri.tex_layer), 0);
      col = col * tcol.rgb;
    }
    albedo = clamp(col, vec3<f32>(0.02), vec3<f32>(0.98));
    rough = clamp(f32(tri.rough_emit & 0xFFFFu) / 65535.0, 0.04, 1.0);
    let emit_s = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
    gloss = clamp((1.0 - rough) * 0.55, 0.0, 0.85);
    emissive = albedo * emit_s;
    let inst = mesh_insts[hit_index];
    if ((inst.inst_info.z & 2u) != 0u) {
      emissive = emissive + vec3<f32>(0.15, 0.55, 0.85);
    }
  } else if (hit_surf == SURF_SPRITE) {
    let sp = sprites[min(hit_index, u32(MAX_SPRITES - 1))];
    let facing = (hit_extra >> 8u) & 3u;
    let u_sp = f32(hit_part) / 255.0;
    let v_sp = f32(hit_extra & 0xFFu) / 255.0;
    let row = sprite_kind(sp) * 3u + facing;
    let col_idx = sprite_frame(sp) & 3u;
    let sp_dim = vec2<i32>(textureDimensions(t_sprite_atlas));
    let tw = sp_dim.x / 4;
    let th_px = sp_dim.y / SPRITE_ATLAS_ROWS;
    let px = clamp(i32(col_idx) * tw + i32(u_sp * f32(tw)), 0, sp_dim.x - 1);
    let py = clamp(i32(row) * th_px + i32(v_sp * f32(th_px)), 0, sp_dim.y - 1);
    let texel = textureLoad(t_sprite_atlas, vec2<i32>(px, py), 0);
    albedo = texel.rgb;
    rough = 0.75;
    gloss = 0.05;
    emissive = texel.rgb * sp.shape.z * 1.6;
  } else {
    let uvm = surface_uv_and_mat(c, hit_surf, hit_pos, geom_n, hit_index);
    let lk = cell_light(c);
    let ll = light_flicker_level(lk, hit_cell, time);
    var m_surf = 2u;
    if (hit_surf == SURF_FLOOR) { m_surf = 0u; }
    else if (hit_surf == SURF_CEIL) { m_surf = 1u; }
    else if (hit_surf == SURF_PILLAR) { m_surf = 4u; }
    else if (hit_surf == SURF_PROP) { m_surf = 5u; }
    else if (hit_surf == SURF_EXIT_PANEL) { m_surf = 6u; }
    else if (hit_surf == SURF_RISER || hit_surf == SURF_SOFFIT) { m_surf = 7u; }

    var min_in: MatIn;
    min_in.mat = u32(uvm.z);
    min_in.surf = m_surf;
    min_in.uv = uvm.xy;
    min_in.cell_hash = cell_hash(c);
    min_in.zone = cell_zone(c);
    min_in.footprint = footprint;
    min_in.light_level = ll;
    min_in.light_kind = lk;
    min_in.time = time;

    let s = evaluate_material(min_in);
    albedo = s.albedo;
    rough = s.rough;
    gloss = s.gloss;
    emissive = s.emissive * u.light_time.rgb;

    var bump_ts = s.bump;
    // Optional custom image-based PBR texture override (`assets/textures/custom/<slug>_{albedo,normal,orm}.png`)
    if (min_in.mat < 128u && m_surf != 6u) {
      let slot_v = custom_pbr_slots.slots[min_in.mat >> 2u];
      let base_layer = slot_v[min_in.mat & 3u];
      if (base_layer != NO_MESH_TEX) {
        let pdim = vec2<i32>(textureDimensions(t_custom_pbr));
        let pp = clamp(vec2<i32>(fract(min_in.uv) * vec2<f32>(pdim)), vec2<i32>(0), pdim - vec2<i32>(1));
        let c_alb = textureLoad(t_custom_pbr, pp, i32(base_layer), 0).rgb;
        let c_nrm = textureLoad(t_custom_pbr, pp, i32(base_layer + 1u), 0).rgb * 2.0 - vec3<f32>(1.0);
        let c_orm = textureLoad(t_custom_pbr, pp, i32(base_layer + 2u), 0).rgb;
        albedo = clamp(c_alb * mix(0.65, 1.0, c_orm.r), vec3<f32>(0.02), vec3<f32>(0.98));
        rough = clamp(c_orm.g, 0.04, 1.0);
        gloss = clamp(mix((1.0 - rough) * 0.45, 0.92, c_orm.b), 0.02, 0.95);
        bump_ts = normalize(vec3<f32>(c_nrm.x, c_nrm.y, max(c_nrm.z, 0.25)));
      }
    }

    // Perturb shading normal gently from procedural or image-based tangent-space normal map
    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(geom_n.z) < 0.9);
    let tang = normalize(cross(up_ref, geom_n));
    let bitang = cross(geom_n, tang);
    shade_n = normalize(tang * bump_ts.x * 0.42 + bitang * bump_ts.y * 0.42 + geom_n * bump_ts.z);

    // Wall signage / decor overlay (32 built-in decors)
    if (hit_surf == SURF_WALL && hit_index < 4u) {
      let dec_id = edge_decor(c.e_info[hit_index]);
      if (dec_id > 0u && dec_id < 32u) {
        let dr = decor_rects[dec_id];
        let pl = dr.placement;
        if (uvm.x >= pl.x && uvm.x <= pl.y && uvm.y >= pl.z && uvm.y <= pl.w) {
          let lu = (uvm.x - pl.x) / max(pl.y - pl.x, 1.0e-4);
          let lv = 1.0 - (uvm.y - pl.z) / max(pl.w - pl.z, 1.0e-4);
          let auv = vec2<f32>(mix(dr.uv.x, dr.uv.z, lu), mix(dr.uv.y, dr.uv.w, lv));
          let ddim = vec2<i32>(textureDimensions(t_decor_atlas));
          let dp = clamp(vec2<i32>(auv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
          let dtex = textureLoad(t_decor_atlas, dp, 0);
          albedo = mix(albedo, dtex.rgb, dtex.a);
          if (dec_id == DECOR_EXIT_SIGN || dec_id == DECOR_FIRE_ALARM || dec_id == DECOR_NEON_SIGN || dec_id == DECOR_MEDBAY_CROSS || dec_id == DECOR_STAINED_ROSE || dec_id == DECOR_AIRLOCK_STATUS) {
            emissive = emissive + dtex.rgb * dtex.a * 2.2;
          }
        }
      }
    }

    // Floor decal, reflective puddle, ice patch, oil slick, jump chevron & glowing rune overlay (28 built-in decals)
    if (hit_surf == SURF_FLOOR) {
      let dcl = cell_decal(c);
      if (dcl > 0u && dcl < 28u) {
        let dr = decal_rects[dcl];
        let pl = dr.placement;
        if (uvm.x >= pl.x && uvm.x <= pl.y && uvm.y >= pl.z && uvm.y <= pl.w) {
          let lu = (uvm.x - pl.x) / max(pl.y - pl.x, 1.0e-4);
          let lv = (uvm.y - pl.z) / max(pl.w - pl.z, 1.0e-4);
          let auv = vec2<f32>(mix(dr.uv.x, dr.uv.z, lu), mix(dr.uv.y, dr.uv.w, lv));
          let ddim = vec2<i32>(textureDimensions(t_decal_atlas));
          let dp = clamp(vec2<i32>(auv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
          let dtex = textureLoad(t_decal_atlas, dp, 0);
          if ((dcl == DECAL_PUDDLE || dcl == DECAL_OIL_SLICK || dcl == DECAL_ICE_PATCH) && dtex.a > 0.1) {
            let wet = dtex.a;
            albedo = mix(albedo * 0.72, dtex.rgb * 0.65, select(0.0, 0.55, dcl != DECAL_PUDDLE) * wet);
            rough = mix(rough, 0.03, wet);
            gloss = mix(gloss, 0.85, wet);
            shade_n = normalize(mix(shade_n, vec3<f32>(0.0, 0.0, 1.0), wet * 0.92));
          } else {
            albedo = mix(albedo, dtex.rgb, dtex.a * 0.88);
            if (dcl == DECAL_RUNE_CIRCLE || dcl == DECAL_SUMMON_SIGIL || dcl == DECAL_ENERGY_SCORCH || dcl == DECAL_ACID_POOL || dcl == DECAL_JUMP_CHEVRON || dcl == DECAL_MAGIC_ARRAY) {
              emissive = emissive + dtex.rgb * dtex.a * 2.0;
            }
          }
        }
      }
    }
  }

  // Base ambient fill from portal-baked vertex-ring corner ambient
  let amb_level = eval_corner_ambient(c, hit_pos.xy);
  let sky_on = (u.mode_flags.w & 2u) != 0u;
  let amb_tint = select(u.light_time.rgb * 0.85, mix(u.light_time.rgb, u.sky_horizon.rgb, 0.45), sky_on);
  var diff_irrad = amb_tint * amb_level;
  var spec_accum = vec3<f32>(0.0);

  // Camera spotlight / flashlight (zero secondary rays needed since primary ray already proved visibility!)
  if ((u.mode_flags.w & 4u) != 0u) {
    let spot_cos = dot(primary_dir, u.cam_fwd_aspect.xyz);
    let cone = smoothstep(u.sun_dir.w, min(u.sun_dir.w + 0.10, 0.999), spot_cos);
    if (cone > 0.0) {
      let atten = cone / (1.0 + 0.18 * hit_t * hit_t) * clamp(1.0 - hit_t / max(u.sky_horizon.w, 1.0), 0.0, 1.0);
      let ndl = max(dot(shade_n, -primary_dir), 0.0);
      let fl_col = vec3<f32>(1.0, 0.97, 0.90) * u.sun_color.w;
      diff_irrad = diff_irrad + fl_col * (ndl * atten);
      let spec_p = pow(max(dot(reflect(primary_dir, shade_n), -primary_dir), 0.0), mix(8.0, 96.0, 1.0 - rough));
      spec_accum = spec_accum + fl_col * (spec_p * atten * (0.15 + 0.5 * gloss));
    }
  }

  // Dynamic colored point & spotlights unfolded into `hit_cell`'s exact local chart (works across portals!)
  let dyn_count = (u.mode_flags.w >> 8u) & 0xFFFFu;
  if (dyn_count > 0u) {
    let max_d = min(dyn_count, 256u);
    for (var di: u32 = 0u; di < max_d; di = di + 1u) {
      let dl = dyn_lights[di];
      if (dl.cell_flags.x != hit_cell) { continue; }
      let lv = dl.pos_radius.xyz - hit_pos;
      let dist = length(lv);
      let rad = max(dl.pos_radius.w, 0.1);
      if (dist >= rad || dist < 1.0e-4) { continue; }
      let ldir = lv / dist;
      let ndl = max(dot(shade_n, ldir), 0.0);
      if (ndl <= 0.0) { continue; }
      var spot = 1.0;
      if (dl.spot_dir_cos.w > 0.01) {
        let sc = dot(-ldir, normalize(dl.spot_dir_cos.xyz));
        spot = smoothstep(dl.spot_dir_cos.w, min(dl.spot_dir_cos.w + 0.12, 0.999), sc);
        if (spot <= 0.001) { continue; }
      }
      let win = clamp(1.0 - (dist / rad) * (dist / rad), 0.0, 1.0);
      let atten = (win * win * spot) / (0.35 + 0.55 * dist * dist);
      let lcol = dl.color_intensity.rgb * (dl.color_intensity.w * atten);
      diff_irrad = diff_irrad + lcol * ndl;
      let h_vec = normalize(ldir - primary_dir);
      let ndh = max(dot(shade_n, h_vec), 0.0);
      let sp_pow = pow(ndh, mix(10.0, 96.0, 1.0 - rough)) * (0.08 + 0.65 * gloss);
      spec_accum = spec_accum + lcol * (sp_pow * ndl);
    }
  }

  let quality = u.mode_flags.x;
  let pixel_seed = hash_u32(u32(ip.x) + u32(ip.y) * 4099u, u.mode_flags.z * 7919u + 17u);

  // If quality == 0 (Off), evaluate analytical unshadowed ceiling lights without secondary rays
  if (quality == 0u) {
    for (var li: i32 = 0; li < LIGHTS_PER_CELL; li = li + 1) {
      let lsrc = c.light_src[li];
      if (lsrc == NO_CELL || lsrc >= u.counts.y) { continue; }
      let linfo = c.lights[li];
      let lv = linfo.xyz - hit_pos;
      let ldist = length(lv);
      if (ldist < 1.0e-4) { continue; }
      let ldir = lv / ldist;
      let ndl = max(dot(shade_n, ldir), 0.0);
      if (ndl <= 0.0) { continue; }
      let src_lk = cell_light(cells[lsrc]);
      let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
      let rad = u.light_time.rgb * (linfo.w * flick * 1.65 / (1.0 + 0.42 * ldist * ldist));
      diff_irrad = diff_irrad + rad * ndl;
    }
    out.diff_irrad = vec4<f32>(diff_irrad, hit_t);
    out.spec_emissive = vec4<f32>(spec_accum + emissive, 1.0);
    out.albedo_rough = vec4<f32>(albedo, rough);
    return out;
  }

  // ---- Single State-Machine Secondary Ray Tracer ----
  // Jobs:
  //   0..3 : Soft area-light shadow rays to `c.lights[0..4]`
  //   4    : Outdoor directional sun shadow ray (when `sky_on`)
  //   5    : Glossy / Mirror reflection ray (up to 2 mirror bounces, when `quality >= 2`)
  //   6    : 1-bounce diffuse Global Illumination ray (when `quality >= 3`)
  var job: u32 = 0u;
  var ray_active = false;
  var r_cell = hit_cell;
  var r_o = vec3<f32>(0.0);
  var r_d = vec3<f32>(0.0, 0.0, 1.0);
  var r_tmax = 0.0;
  var r_t = 0.0;
  var r_mirrored = hit_mirrored;
  var r_crossed = false;
  var r_entry_edge = 0u;
  var r_back_n = vec3<f32>(0.0);
  var r_steps = 0u;

  var job_weight = vec3<f32>(0.0);
  var job_ldir = vec3<f32>(0.0, 0.0, 1.0);
  var refl_throughput = vec3<f32>(1.0);
  var refl_bounces = 0u;

  // Approximate view vector in hit_cell's local frame (exact up to portal rotation; reconstruct via normal facing)
  // Wait: let's store incident ray direction or reconstruct view reflection safely!
  // Notice: for primary hits, `geom_n` faces `-ray_d_in_hit_cell`! For reflection & specular we want `inc_dir` in `hit_cell`'s frame!
  // Let's transport `primary_dir` or notice: we can compute `inc_dir` in `hit_cell` by walking OR even better:
  // wait - in a room without rotation `primary_dir` is already in `hit_cell`, and if rotated by 90/180/270 portals,
  // can we pack the 2-bit portal rotation + mirror into `ids`?!
  // HOLD ON! Look at `ids.y` in `gbuffer.wgsl`:
  // For non-mesh surfaces (`SURF_WALL`, `SURF_FLOOR`, `SURF_MIRROR`), `hit_extra` had 19 free bits!
  // Wait: even simpler, in `gbuffer.wgsl`, every portal crossing only changes `(x, y)` by one of the 8 dihedral symmetries `D_4` (4 quarter-turn rotations x 2 mirror states, 3 bits total)!!
  // Wait: we don't even need extra bits if we pack the 2-bit rotation `rot_quarters` in `gbuffer.wgsl`!
  // Let's check: in `gbuffer.wgsl`, `portal_steps` used 8 bits (`16..23` of `ids.x`) — 6 bits (`0..63`) is plenty for `portal_steps`, leaving bits `22..23` of `ids.x` for the EXACT 2-bit dihedral rotation of `primary_dir.xy` from `start_cell` to `hit_cell`!!
  // OH!! THINK HOW SMART THAT IS!! Let's decode those 2 bits + `hit_mirrored` right here so planar mirrors across rotated/flipped non-Euclidean portals reflect at the EXACT mathematical angle!!
  let rot_code = (ids.x >> 22u) & 3u;
  var inc_xy = primary_dir.xy;
  if (hit_mirrored != ((u.mode_flags.w & 1u) != 0u)) {
    inc_xy.x = -inc_xy.x;
  }
  if (rot_code == 1u) {
    inc_xy = vec2<f32>(-inc_xy.y, inc_xy.x);
  } else if (rot_code == 2u) {
    inc_xy = vec2<f32>(-inc_xy.x, -inc_xy.y);
  } else if (rot_code == 3u) {
    inc_xy = vec2<f32>(inc_xy.y, -inc_xy.x);
  }
  let inc_dir = normalize(vec3<f32>(inc_xy.x, inc_xy.y, primary_dir.z));
  let view_dir = -inc_dir;

  var w_state = WALK_CELL;
  var cur_step: CellStepOut;
  var inst_cursor = 0u;
  var active_inst = 0u;
  var bvh_node = BVH_SENTINEL;
  var local_o = vec3<f32>(0.0);
  var local_d = vec3<f32>(0.0, 0.0, 1.0);
  let inst_count = u.counts.w;
  let cell_count = u.counts.y;

  for (var loop_i: i32 = 0; loop_i < 420; loop_i = loop_i + 1) {
    if (!ray_active) {
      if (job < 4u) {
        let li = job;
        job = job + 1u;
        let lsrc = c.light_src[li];
        if (lsrc == NO_CELL || lsrc >= cell_count) { continue; }
        let linfo = c.lights[li];
        let j1 = hash_f32(pixel_seed, li * 13u + 1u) - 0.5;
        let j2 = hash_f32(pixel_seed, li * 13u + 2u) - 0.5;
        // Area-light soft shadow jitter across the ceiling luminaire panel (`0.42 x 0.28`)
        let target_p = linfo.xyz + vec3<f32>(j1 * 0.40, j2 * 0.28, -0.015);
        let lv = target_p - (hit_pos + geom_n * 0.004);
        let ldist = length(lv);
        if (ldist < 1.0e-3) { continue; }
        let ldir = lv / ldist;
        let ndl = max(dot(shade_n, ldir), 0.0);
        if (ndl <= 0.0) { continue; }
        let src_lk = cell_light(cells[lsrc]);
        let flick = select(1.0, light_flicker_level(src_lk, lsrc, time), src_lk != LIGHT_NONE);
        if (flick <= 0.001) { continue; }

        job_ldir = ldir;
        job_weight = u.light_time.rgb * (linfo.w * flick * 1.75 / (1.0 + 0.40 * ldist * ldist));
        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.004;
        r_d = ldir;
        r_tmax = max(ldist - 0.025, 0.005);
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else if (job == 4u) {
        job = 5u;
        if (!sky_on) { continue; }
        let j1 = (hash_f32(pixel_seed, 71u) - 0.5) * 0.02;
        let j2 = (hash_f32(pixel_seed, 73u) - 0.5) * 0.02;
        let sdir = normalize(u.sun_dir.xyz + vec3<f32>(j1, j2, 0.0));
        let ndl = max(dot(shade_n, sdir), 0.0);
        if (ndl <= 0.0 || sdir.z <= 0.01) { continue; }

        job_ldir = sdir;
        job_weight = u.sun_color.rgb * u.sky_zenith.w;
        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.005;
        r_d = sdir;
        r_tmax = 24.0;
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else if (job == 5u) {
        job = 6u;
        if (quality < 2u || gloss < 0.08) { continue; }
        var refl_d = reflect(inc_dir, shade_n);
        if (rough > 0.04) {
          let r1 = hash_f32(pixel_seed, 97u) - 0.5;
          let r2 = hash_f32(pixel_seed, 101u) - 0.5;
          let r3 = hash_f32(pixel_seed, 103u) - 0.5;
          refl_d = normalize(refl_d + vec3<f32>(r1, r2, r3) * (rough * 0.35));
        }
        if (dot(refl_d, geom_n) <= 0.001) { continue; }
        let fresnel = gloss + (1.0 - gloss) * pow(1.0 - max(dot(shade_n, view_dir), 0.0), 5.0) * (1.0 - rough);
        refl_throughput = mix(vec3<f32>(1.0), albedo, clamp(gloss * 0.6, 0.0, 1.0)) * clamp(fresnel, 0.0, 0.97);
        refl_bounces = 0u;

        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.005;
        r_d = refl_d;
        r_tmax = 32.0;
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else if (job == 6u) {
        job = 7u;
        if (quality < 3u) { continue; }
        let r1 = hash_f32(pixel_seed, 131u);
        let r2 = hash_f32(pixel_seed, 137u);
        let gi_d = cosine_hemisphere(shade_n, r1, r2);
        if (dot(gi_d, geom_n) <= 0.001) { continue; }

        r_cell = hit_cell;
        r_o = hit_pos + geom_n * 0.006;
        r_d = gi_d;
        r_tmax = 12.0;
        r_t = 0.0;
        r_mirrored = hit_mirrored;
        r_crossed = false;
        r_steps = 0u;
        w_state = WALK_CELL;
        ray_active = true;
      } else {
        break;
      }
    }

    if (r_cell >= cell_count) {
      ray_active = false;
      continue;
    }

    let active_job = job - 1u;
    let is_shadow = active_job <= 4u;

    if (w_state == WALK_CELL) {
      cur_step = march_cell_step(
        r_cell, r_o, r_d, r_crossed, r_entry_edge, r_back_n,
        !is_shadow, 255u, u.counts.z, r_t, r_mirrored
      );
      if (cur_step.hit_entry) {
        cur_step.best_t = 0.0;
        cur_step.hit_inside = true;
      } else if (inst_count > 0u) {
        inst_cursor = 0u;
        w_state = WALK_SCAN_INST;
        continue;
      }
    } else if (w_state == WALK_SCAN_INST) {
      var found_inst = false;
      for (var sc: u32 = 0u; sc < 16u; sc = sc + 1u) {
        if (inst_cursor >= inst_count) { break; }
        let idx = inst_cursor;
        inst_cursor = inst_cursor + 1u;
        let inst = mesh_insts[idx];
        if (inst.cell != r_cell) { continue; }
        let limit_t = min(cur_step.best_t, max(r_tmax - r_t, 0.0));
        if (ray_aabb_overlap(r_o, r_d, inst.cell_aabb_min, inst.cell_aabb_max, limit_t)) {
          active_inst = idx;
          bvh_node = inst.bvh_root;
          local_o = vec3<f32>(
            dot(inst.c2l_row0.xyz, r_o) + inst.c2l_row0.w,
            dot(inst.c2l_row1.xyz, r_o) + inst.c2l_row1.w,
            dot(inst.c2l_row2.xyz, r_o) + inst.c2l_row2.w,
          );
          local_d = vec3<f32>(
            dot(inst.c2l_row0.xyz, r_d),
            dot(inst.c2l_row1.xyz, r_d),
            dot(inst.c2l_row2.xyz, r_d),
          );
          w_state = WALK_MESH_BVH;
          found_inst = true;
          break;
        }
      }
      if (found_inst) { continue; }
    } else {
      let inst = mesh_insts[active_inst];
      let limit_t = min(cur_step.best_t, max(r_tmax - r_t, 0.0));
      for (var bi: u32 = 0u; bi < 8u; bi = bi + 1u) {
        if (bvh_node == BVH_SENTINEL) {
          w_state = WALK_SCAN_INST;
          break;
        }
        let node = mesh_nodes[bvh_node];
        if (!ray_aabb_overlap(local_o, local_d, node.aabb_min, node.aabb_max, limit_t)) {
          bvh_node = node.miss_skip;
          continue;
        }
        let tri_cnt = node.leaf_info >> 24u;
        if (tri_cnt == 0u) {
          bvh_node = bvh_node + 1u;
          continue;
        }
        let first_tri = node.leaf_info & 0x00FFFFFFu;
        for (var ti: u32 = 0u; ti < 2u; ti = ti + 1u) {
          if (ti >= tri_cnt) { break; }
          let tri_idx = first_tri + ti;
          let tri = mesh_tris[tri_idx];
          let th = ray_tri_hit(local_o, local_d, tri.v0, tri.e1, tri.e2, limit_t);
          if (th.x > 0.0) {
            cur_step.best_t = th.x;
            cur_step.hit_inside = true;
            cur_step.surf = SURF_MESH;
            cur_step.index = active_inst;
            cur_step.extra = tri_idx;
            let ln = oct_decode_snorm16(tri.uvs.w);
            var wn = normalize(vec3<f32>(
              inst.c2l_row0.x * ln.x + inst.c2l_row1.x * ln.y + inst.c2l_row2.x * ln.z,
              inst.c2l_row0.y * ln.x + inst.c2l_row1.y * ln.y + inst.c2l_row2.y * ln.z,
              inst.c2l_row0.z * ln.x + inst.c2l_row1.z * ln.y + inst.c2l_row2.z * ln.z,
            ));
            if (dot(wn, r_d) > 0.0) { wn = -wn; }
            cur_step.n = wn;
          }
        }
        bvh_node = node.miss_skip;
      }
      continue;
    }

    // Resolve step result for `active_job`
    if (is_shadow) {
      if (active_job == 4u && cur_step.hit_inside && cur_step.surf == SURF_SKY) {
        // Sun shadow ray reached open sky ceiling -> unoccluded sunlight!
        let ndl = max(dot(shade_n, job_ldir), 0.0);
        diff_irrad = diff_irrad + job_weight * ndl;
        let h_vec = normalize(job_ldir + view_dir);
        let ndh = max(dot(shade_n, h_vec), 0.0);
        let sp_pow = pow(ndh, mix(12.0, 128.0, 1.0 - rough)) * (0.08 + 0.75 * gloss);
        spec_accum = spec_accum + job_weight * sp_pow * ndl;
        ray_active = false;
        continue;
      }
      if (cur_step.hit_inside && (r_t + cur_step.best_t) < r_tmax) {
        // Shadow ray occluded!
        ray_active = false;
        continue;
      }
      if ((r_t + cur_step.t_exit) >= r_tmax) {
        // Reached light target unoccluded!
        if (active_job < 4u) {
          let ndl = max(dot(shade_n, job_ldir), 0.0);
          diff_irrad = diff_irrad + job_weight * ndl;
          let h_vec = normalize(job_ldir + view_dir);
          let ndh = max(dot(shade_n, h_vec), 0.0);
          let sp_pow = pow(ndh, mix(10.0, 96.0, 1.0 - rough)) * (0.06 + 0.55 * gloss);
          spec_accum = spec_accum + job_weight * sp_pow * ndl;
        }
        ray_active = false;
        continue;
      }
    } else {
      // Reflection (job 5) or GI bounce (job 6)
      if (cur_step.hit_inside && (r_t + cur_step.best_t) <= r_tmax) {
        let sec_pos = r_o + r_d * cur_step.best_t;
        let sec_t = r_t + cur_step.best_t;
        let sec_c = cells[r_cell];
        var sec_rad = vec3<f32>(0.0);

        if (cur_step.surf == SURF_SKY) {
          sec_rad = eval_sky_radiance(r_d);
        } else if (cur_step.surf == SURF_MESH) {
          let tri = mesh_tris[cur_step.extra];
          let mc = unpack_rgba8_wgsl(tri.rgba).rgb;
          let me = (f32((tri.rough_emit >> 16u) & 0xFFFFu) / 65535.0) * 4.0;
          let amb2 = eval_corner_ambient(sec_c, sec_pos.xy) * 1.4;
          sec_rad = mc * (amb2 + me);
        } else {
          let uvm2 = surface_uv_and_mat(sec_c, cur_step.surf, sec_pos, cur_step.n, cur_step.index);
          let mat2 = u32(uvm2.z);
          // Multi-bounce planar mirror continuation!
          if (active_job == 5u && mat2 == MAT_MIRROR && refl_bounces < 2u) {
            refl_bounces = refl_bounces + 1u;
            refl_throughput = refl_throughput * vec3<f32>(0.93, 0.95, 0.97);
            r_o = sec_pos + cur_step.n * 0.005;
            r_d = reflect(r_d, cur_step.n);
            r_t = sec_t;
            r_crossed = false;
            w_state = WALK_CELL;
            continue;
          }
          var m2: MatIn;
          m2.mat = mat2;
          m2.surf = select(2u, 1u, cur_step.surf == SURF_CEIL);
          m2.uv = uvm2.xy;
          m2.cell_hash = cell_hash(sec_c);
          m2.zone = cell_zone(sec_c);
          m2.footprint = 0.02;
          let lk2 = cell_light(sec_c);
          m2.light_level = light_flicker_level(lk2, r_cell, time);
          m2.light_kind = lk2;
          m2.time = time;
          let s2 = evaluate_material(m2);

          var sec_irrad = u.light_time.rgb * eval_corner_ambient(sec_c, sec_pos.xy);
          for (var l2: i32 = 0; l2 < 2; l2 = l2 + 1) {
            let ls2 = sec_c.light_src[l2];
            if (ls2 == NO_CELL || ls2 >= cell_count) { continue; }
            let li2 = sec_c.lights[l2];
            let lv2 = li2.xyz - sec_pos;
            let ld2 = max(length(lv2), 1.0e-3);
            let ndl2 = max(dot(cur_step.n, lv2 / ld2), 0.0);
            sec_irrad = sec_irrad + u.light_time.rgb * (li2.w * 1.5 * ndl2 / (1.0 + 0.45 * ld2 * ld2));
          }
          if (sky_on && cell_ceil_mat(sec_c) == MAT_SKY) {
            sec_irrad = sec_irrad + u.sun_color.rgb * (u.sky_zenith.w * 0.65 * max(dot(cur_step.n, normalize(u.sun_dir.xyz)), 0.0));
          }
          sec_rad = s2.albedo * sec_irrad + s2.emissive * u.light_time.rgb;
          let fog2 = clamp(1.0 - exp(-sec_t * u.fog_info.w), 0.0, 1.0);
          sec_rad = mix(sec_rad, u.fog_info.rgb, fog2);
        }

        if (active_job == 5u) {
          spec_accum = spec_accum + sec_rad * refl_throughput;
        } else {
          diff_irrad = diff_irrad + min(sec_rad, vec3<f32>(3.0)) * 0.42;
        }
        ray_active = false;
        continue;
      }
      if ((r_t + cur_step.t_exit) > r_tmax || r_steps >= 24u) {
        if (active_job == 5u) {
          spec_accum = spec_accum + u.fog_info.rgb * refl_throughput;
        }
        ray_active = false;
        continue;
      }
    }

    // Advance secondary ray across portal edge
    r_t = r_t + cur_step.t_exit;
    r_o = r_o + r_d * cur_step.t_exit;
    let pe = cur_step.exit_edge;
    let pc = cells[r_cell];
    let p_to = pc.e_to[pe];
    if (p_to == NO_CELL) {
      ray_active = false;
      continue;
    }
    let pinfo = pc.e_info[pe];
    let pe2 = edge_to_edge(pinfo);
    let pflip = edge_flip(pinfo);
    let nxy = snap_to_edge(cross_point(pe, pe2, pflip, r_o.xy), pe2);
    let ndxy = cross_dir(pe, pe2, pflip, r_d.xy);
    r_o = vec3<f32>(nxy.x, nxy.y, r_o.z + pc.e_dz[pe]);
    r_d = vec3<f32>(ndxy.x, ndxy.y, r_d.z);
    r_mirrored = r_mirrored != pflip;
    r_cell = p_to;
    r_steps = r_steps + 1u;
    r_crossed = true;
    r_entry_edge = pe2;
    let pbn = edge_n(pe2);
    r_back_n = vec3<f32>(pbn.x, pbn.y, 0.0);
    w_state = WALK_CELL;
  }

  // Mirror surfaces replace diffuse base with pure reflection
  if (gloss > 0.92) {
    albedo = albedo * 0.06;
  }

  out.diff_irrad = vec4<f32>(max(diff_irrad, vec3<f32>(0.0)), hit_t);
  out.spec_emissive = vec4<f32>(max(spec_accum + emissive, vec3<f32>(0.0)), 1.0);
  out.albedo_rough = vec4<f32>(albedo, rough);
  return out;
}
