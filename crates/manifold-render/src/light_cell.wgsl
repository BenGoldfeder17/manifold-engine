// Primary shading of cell surfaces and custom PBR override helpers (uses MESH_TEX_LOD_BIAS from light_mesh.wgsl).
// Stage A: world fills this file.

fn custom_pbr_scale(m: u32) -> f32 { return max(custom_pbr_slots.params[m].x, 1.0e-3); }

// Mip level of a `tdim`-texel custom PBR override: texels per cell (array side / scale) times the
// footprint in cells, stretched by the view angle, plus MESH_TEX_LOD_BIAS (defined in light_mesh.wgsl).
fn custom_pbr_lod(sc: f32, tex_footprint: f32, cos_view: f32, tdim: f32) -> f32 {
  let texels_per_px = tdim / sc * tex_footprint / sqrt(clamp(cos_view, 0.02, 1.0));
  return log2(max(texels_per_px, 1.0e-6)) + MESH_TEX_LOD_BIAS;
}

struct CellSurfMat {
  albedo: vec3<f32>,
  rough: f32,
  gloss: f32,
  metallic: f32,
  emissive: vec3<f32>,
  bump: vec3<f32>,
  occlusion: f32,
  authored: f32,
}

// The three maps of an override triple at sampling coordinates uv: anisotropic from analytic ray
// differentials in physical shading, trilinear at `lod` in stylised shading.
struct OverrideTexels {
  alb: vec3<f32>,
  nrm: vec3<f32>,
  orm: vec4<f32>,
}

fn cell_override_texels(base_layer: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>, lod: f32) -> OverrideTexels {
  var t: OverrideTexels;
  if (PHYSICAL) {
    t.alb = mesh_word_sample_aniso(base_layer, uv, ddx, ddy).rgb;
    t.nrm = mesh_word_sample_aniso(base_layer + 1u, uv, ddx, ddy).rgb;
    t.orm = mesh_word_sample_aniso(base_layer + 2u, uv, ddx, ddy);
  } else {
    t.alb = mesh_word_sample(base_layer, uv, lod).rgb;
    t.nrm = mesh_word_sample(base_layer + 1u, uv, lod).rgb;
    t.orm = mesh_word_sample(base_layer + 2u, uv, lod);
  }
  return t;
}

// Procedural material plus the optional image override of one cell surface (primary hits).
// `tex_footprint` is the true pixel footprint in cells and `cos_view` the view cosine in the
// hit chart, both for the override's mip level. The only place primary hits on cell surfaces
// evaluate a material (shade_cell_primary calls it once, or once per floor material where a
// floor blend or floor splat mixes two or three).
// An image override is sampled once, or up to three times on a steep triplanar floor.
fn eval_cell_surface(
  mi: MatIn,
  m_surf: u32,
  tex_footprint: f32,
  cos_view: f32,
  c: Cell,
  surf: u32,
  pos: vec3<f32>,
  frame_n: vec3<f32>,
  hit_index: u32,
  dp: PrimaryDiffs,
) -> CellSurfMat {
  var o: CellSurfMat;
  let s = evaluate_material(mi);
  o.albedo = s.albedo;
  o.rough = s.rough;
  o.gloss = s.gloss;
  o.metallic = select(clamp((s.gloss - 0.45) * 1.9, 0.0, 0.94), cell_proc_metallic(mi.mat, m_surf), PHYSICAL);
  o.emissive = s.emissive * srgb_to_lin(u.light_time.rgb);
  o.bump = select(s.bump, vec3<f32>(s.bump.xy * 0.42, s.bump.z), PHYSICAL);
  o.occlusion = 1.0;
  o.authored = 0.0;
  // Optional custom image-based PBR texture override (`assets/textures/custom/<slug>_{albedo,normal,orm}.png`)
  if (mi.mat < 255u && m_surf != 6u) {
    let slot_v = custom_pbr_slots.slots[mi.mat >> 2u];
    let base_layer = slot_v[mi.mat & 3u];
    if (cell_override_present(base_layer)) {
      // Physical mode samples anisotropically via analytic ray differentials (s_aniso, binding 28);
      // stylised mode keeps isotropic trilinear LOD from the pixel footprint and view cosine.
      // A triplanar slot's floor or ceiling (slot_triplanar) blends up to three projections by
      // the normal; every other surface runs the loop once, from above, with weight 1.
      var tri_w = vec3<f32>(0.0, 0.0, 1.0);
      var n_tex = vec3<f32>(0.0, 0.0, 1.0);
      if ((surf == SURF_FLOOR || surf == SURF_CEIL) && slot_triplanar(mi.mat)) {
        n_tex = slot_tri_normal(c, frame_n);
        tri_w = slot_tri_weights(n_tex);
      }
      let p2 = custom_pbr_slots.params2[mi.mat];
      let tiled = p2.x > 0.0 && slot_anti_tiling(mi.mat) > 0.0;
      var lod = 0.0;
      if (!PHYSICAL) {
        let sc = custom_pbr_scale(mi.mat);
        let tdim = mesh_word_dim(base_layer);
        lod = custom_pbr_lod(sc, tex_footprint, cos_view, tdim);
      }
      var c_alb = vec3<f32>(0.0);
      var c_orm4 = vec4<f32>(0.0);
      var c_bump = vec3<f32>(0.0);
      for (var proj = 0u; proj < 3u; proj = proj + 1u) {
        // proj 0 = from above (the only one off triplanar), 1 and 2 = the two side projections.
        let wp = select(select(tri_w.y, tri_w.x, proj == 1u), tri_w.z, proj == 0u);
        if (wp <= 0.0) { continue; }
        // Sampling coordinates (drifting with the image) and the unscaled texture-space point at
        // which the stochastic tiling grid is evaluated.
        var uvs: vec2<f32>;
        var w_tile: vec2<f32>;
        if (proj == 0u) {
          uvs = slot_uv_at(c, surf, pos, frame_n, hit_index, mi.uv, mi.mat, mi.time);
          w_tile = slot_world_coords(c, surf, pos, hit_index, mi.uv);
        } else {
          uvs = slot_tri_uv_at(c, pos, n_tex, proj, mi.mat, mi.time);
          w_tile = slot_tri_coords(c, pos, n_tex, proj);
        }
        var ddx = vec2<f32>(0.0);
        var ddy = vec2<f32>(0.0);
        if (PHYSICAL) {
          var uvg: UvGrads;
          if (proj == 0u) {
            uvg = cell_slot_uv_grads(c, surf, frame_n, hit_index, mi.mat, dp);
          } else {
            uvg = cell_slot_tri_uv_grads(c, n_tex, proj, mi.mat, dp);
          }
          ddx = uvg.ddx;
          ddy = uvg.ddy;
        }
        var tx: OverrideTexels;
        if (tiled) {
          // Stochastic tiling: three shifted copies blended over the triangle grid, which drifts
          // with the image (a shift does not change the gradients).
          let tl = slot_tiles_at(w_tile, mi.mat, mi.time);
          let t0 = cell_override_texels(base_layer, uvs + tl.o0, ddx, ddy, lod);
          let t1 = cell_override_texels(base_layer, uvs + tl.o1, ddx, ddy, lod);
          let t2 = cell_override_texels(base_layer, uvs + tl.o2, ddx, ddy, lod);
          tx.alb = t0.alb * tl.wt.x + t1.alb * tl.wt.y + t2.alb * tl.wt.z;
          tx.nrm = t0.nrm * tl.wt.x + t1.nrm * tl.wt.y + t2.nrm * tl.wt.z;
          tx.orm = t0.orm * tl.wt.x + t1.orm * tl.wt.y + t2.orm * tl.wt.z;
        } else {
          tx = cell_override_texels(base_layer, uvs, ddx, ddy, lod);
        }
        let p_nrm = tx.nrm * 2.0 - vec3<f32>(1.0);
        var p_bump = normalize(vec3<f32>(p_nrm.x, p_nrm.y, max(p_nrm.z, 0.25)));
        if (PHYSICAL) {
          if (proj == 0u) {
            p_bump = phys_override_bump(tx.nrm, c, surf, pos, frame_n, hit_index, mi.mat);
          } else {
            p_bump = phys_tri_bump(tx.nrm, c, frame_n, n_tex, proj, mi.mat);
          }
        }
        c_alb = c_alb + tx.alb * wp;
        c_orm4 = c_orm4 + tx.orm * wp;
        c_bump = c_bump + p_bump * wp;
      }
      let c_orm = c_orm4.rgb;
      o.albedo = select(
        clamp(c_alb * mix(0.60, 1.0, c_orm.r), vec3<f32>(0.02), vec3<f32>(0.98)),
        clamp(c_alb, vec3<f32>(0.02), vec3<f32>(0.98)),
        PHYSICAL
      );
      o.rough = clamp(c_orm.g, 0.04, 1.0);
      o.metallic = clamp(c_orm.b, 0.0, 0.98);
      if (p2.x > 0.0 && p2.y > 0.0) {
        let w = slot_world_coords(c, surf, pos, hit_index, mi.uv);
        let mac = slot_macro(p2.y);
        o.albedo = clamp(o.albedo * (1.0 + mac.x * 0.5 * world_macro_noise(w, 0x4D41u)), vec3<f32>(0.02), vec3<f32>(0.98));
        o.rough = clamp(o.rough + mac.x * 0.2 * world_macro_noise(w, 0x5247u), 0.04, 1.0);
        if (mac.y > 0.0) {
          o.albedo = clamp(o.albedo * slot_macro_tint(w, mac.y), vec3<f32>(0.02), vec3<f32>(0.98));
        }
      }
      o.gloss = clamp(mix((1.0 - o.rough) * 0.48, 0.94, o.metallic), 0.02, 0.96);
      o.bump = c_bump;
      o.occlusion = c_orm.r;
      o.authored = 1.0;
      // The override's own emission replaces the procedural material's (a neon slot overridden
      // by a photo no longer glows); the ORM alpha masks it per texel.
      let ce = custom_pbr_slots.emissive[mi.mat];
      if (ce.a > 0.5) {
        o.emissive = ce.rgb * c_orm4.a * srgb_to_lin(u.light_time.rgb);
      }
    }
  }
  return o;
}

fn shade_cell_primary(h: PrimaryHit, c: Cell) -> PrimarySurface {
  var ps = primary_surface_default(h.geom_n);
  let time = u.light_time.w;
  let uvm = surface_uv_and_mat(c, h.surf, h.pos, h.geom_n, h.index);
  let lk = cell_light(c);
  let ll = light_flicker_level(lk, h.cell, time);
  var m_surf = 2u;
  if (h.surf == SURF_FLOOR) { m_surf = 0u; }
  else if (h.surf == SURF_CEIL) { m_surf = 1u; }
  else if (h.surf == SURF_PILLAR) { m_surf = 4u; }
  else if (h.surf == SURF_PROP) { m_surf = 5u; }
  else if (h.surf == SURF_EXIT_PANEL) { m_surf = select(6u, 2u, edge_has_wall_mat(c.e_info[min(h.index, 3u)])); }
  else if (h.surf == SURF_RISER || h.surf == SURF_SOFFIT) { m_surf = 7u; }

  var min_in: MatIn;
  min_in.mat = u32(uvm.z);
  min_in.surf = m_surf;
  min_in.uv = uvm.xy;
  min_in.cell_hash = cell_hash(c);
  min_in.zone = cell_zone(c);
  min_in.footprint = h.footprint;
  min_in.light_level = ll;
  min_in.light_kind = lk;
  min_in.time = time;

  // View cosine in the hit chart and the true pixel footprint (`footprint` is floored for the
  // procedural grain), for the mip level of image overrides.
  let d_hit = dir_in_hit_chart(h.primary_dir, h.rot_code, h.view_flip);
  let cos_view_o = abs(dot(h.geom_n, normalize(d_hit)));
  let tex_fp = h.tex_footprint;
  // Where a floor shows more than one material (inside a floor blend's band, `Cell::floor_blend`,
  // or where the layers of a floor splat mix, `Cell::floor_splat`) each is evaluated and they are
  // mixed by weight; everywhere else this runs once with `min_in` as it is.
  var fl: FloorLayers;
  fl.w = vec3<f32>(1.0, 0.0, 0.0);
  if (h.surf == SURF_FLOOR) { fl = cell_floor_layers(c, h.pos.xy); }
  let mixed = max(fl.w.x, max(fl.w.y, fl.w.z)) < 1.0;
  var frame_n = h.geom_n;
  var smoothed = false;
  if (PHYSICAL && h.surf == SURF_FLOOR) {
    let sn = smooth_floor_normal(h.cell, c, h.pos.xy);
    if (sn.w > 0.5) { frame_n = sn.xyz; smoothed = true; }
  }
  let dp = primary_surface_diffs(h);
  var acc: CellSurfMat;
  for (var k = 0u; k < select(1u, 3u, mixed); k = k + 1u) {
    var mi = min_in;
    var wk = 1.0;
    if (mixed) {
      wk = fl.w[k];
      if (wk <= 0.0) { continue; }
      mi.mat = fl.mats[k];
    }
    let sm = eval_cell_surface(mi, m_surf, tex_fp, cos_view_o, c, h.surf, h.pos, frame_n, h.index, dp);
    acc.albedo = acc.albedo + sm.albedo * wk;
    acc.rough = acc.rough + sm.rough * wk;
    acc.gloss = acc.gloss + sm.gloss * wk;
    acc.metallic = acc.metallic + sm.metallic * wk;
    acc.emissive = acc.emissive + sm.emissive * wk;
    acc.bump = acc.bump + sm.bump * wk;
    acc.occlusion = acc.occlusion + sm.occlusion * wk;
    acc.authored = acc.authored + sm.authored * wk;
  }
  var albedo = acc.albedo;
  var rough = acc.rough;
  var gloss = acc.gloss;
  let metallic = acc.metallic;
  var emissive = acc.emissive;
  let bump_ts = acc.bump;

  // Perturb shading normal from procedural (0.42 strength) or physical override (full strength in
  // true texture frame, re-expressed in the legacy frame so both blend cleanly) tangent-space map.
  let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(frame_n.z) < 0.9);
  let tang = normalize(cross(up_ref, frame_n));
  let bitang = cross(frame_n, tang);
  var shade_n = select(
    normalize(tang * bump_ts.x * 0.42 + bitang * bump_ts.y * 0.42 + h.geom_n * bump_ts.z),
    normalize(tang * bump_ts.x + bitang * bump_ts.y + frame_n * bump_ts.z),
    PHYSICAL
  );

  // Wall signage / decor overlay (32 built-in decors)
  if (h.surf == SURF_WALL && h.index < 4u) {
    let dec_id = edge_decor(c.e_info[h.index]);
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
          emissive = emissive + srgb_to_lin(dtex.rgb) * dtex.a * 2.2;
        }
      }
    }
  }

  // Floor decal of the cell (`Cell::decal`): reflective puddle, ice patch, oil slick, jump chevron,
  // glowing rune and any decal added from data. Wet and glow come from the decal table.
  if (h.surf == SURF_FLOOR) {
    let dcl = cell_decal(c);
    if (dcl > 0u && dcl < u.vfx_counts.x) {
      let dr = decal_rects[dcl];
      let pl = dr.c;
      if (uvm.x >= pl.x && uvm.x <= pl.y && uvm.y >= pl.z && uvm.y <= pl.w) {
        let lu = (uvm.x - pl.x) / max(pl.y - pl.x, 1.0e-4);
        let lv = (uvm.y - pl.z) / max(pl.w - pl.z, 1.0e-4);
        let auv = vec2<f32>(mix(dr.b.x, dr.b.z, lu), mix(dr.b.y, dr.b.w, lv));
        let ddim = vec2<i32>(textureDimensions(t_decal_atlas));
        let dp = clamp(vec2<i32>(auv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
        let dtex = textureLoad(t_decal_atlas, dp, 0);
        let look = vec3<f32>(dr.d.x, f32(dr.ids.x), dr.d.y);
        if (look.y > 0.5 && dtex.a > 0.1) {
          let wet = dtex.a;
          albedo = mix(albedo * 0.72, dtex.rgb * 0.65, look.z * wet);
          rough = mix(rough, 0.03, wet);
          gloss = mix(gloss, 0.85, wet);
          shade_n = normalize(mix(shade_n, select(vec3<f32>(0.0, 0.0, 1.0), frame_n, PHYSICAL), wet * 0.92));
        } else {
          albedo = mix(albedo, dtex.rgb, dtex.a * 0.88);
          if (look.x > 0.0) {
            emissive = emissive + srgb_to_lin(dtex.rgb) * dtex.a * look.x;
          }
        }
      }
    }
  }

  // Placed decals (bullet holes, blood, scorch marks) on this cell's floor, ceiling or walls:
  // binary-search the cell's run of the sorted list and blend every decal covering the hit.
  let placed_count = u.vfx_counts.y;
  // Only the wall's face toward the cell: the slab pieces' other faces (door and window jambs,
  // sill tops, lintel undersides) report the same wall but would show the decal stretched.
  let on_wall = h.surf == SURF_WALL && h.index < 4u && dot(h.geom_n.xy, edge_n(h.index)) < -0.9;
  if (placed_count > 0u && (h.surf == SURF_FLOOR || h.surf == SURF_CEIL || on_wall)) {
    var code = 0u;
    if (h.surf == SURF_CEIL) { code = 1u; } else if (on_wall) { code = 2u + h.index; }
    let kinds = u.vfx_counts.x;
    let end = kinds + placed_count;
    let first = placed_decal_lower_bound(h.cell, kinds, placed_count);
    let ddim = vec2<i32>(textureDimensions(t_decal_atlas));
    for (var k: u32 = 0u; k < MAX_DECALS_PER_CELL; k = k + 1u) {
      let idx = first + k;
      if (idx >= end) { break; }
      let pd = decal_rects[idx];
      if (pd.ids.x != h.cell) { break; }
      let did = pd.ids.y >> 8u;
      if ((pd.ids.y & 0xFFu) != code || did == 0u || did >= kinds) { continue; }
      // Offset from the centre as seen from inside the cell (walls and ceilings are seen from
      // the side that runs their first coordinate the other way), turned by -rotation.
      var dlt = uvm.xy - pd.b.xy;
      if (code != 0u) { dlt.x = -dlt.x; }
      let lx = (pd.c.x * dlt.x + pd.c.y * dlt.y) / pd.b.z;
      let ly = (pd.c.x * dlt.y - pd.c.y * dlt.x) / pd.b.w;
      if (abs(lx) > 1.0 || abs(ly) > 1.0) { continue; }
      let kd = decal_rects[did];
      let auv = vec2<f32>(mix(kd.b.x, kd.b.z, 0.5 + 0.5 * lx), mix(kd.b.y, kd.b.w, 0.5 - 0.5 * ly));
      let dp = clamp(vec2<i32>(auv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
      let dtex = textureLoad(t_decal_atlas, dp, 0);
      let col = dtex.rgb * pd.d.rgb;
      let a = dtex.a * pd.d.w;
      if (kd.ids.x != 0u) {
        // Wet decal: smooth and glossy where it covers, keeping a share of its colour.
        if (a > 0.1) {
          albedo = mix(albedo * 0.72, col * 0.65, kd.d.y * a);
          rough = mix(rough, 0.03, a);
          gloss = mix(gloss, 0.85, a);
          shade_n = normalize(mix(shade_n, select(h.geom_n, frame_n, PHYSICAL), a * 0.92));
        }
      } else {
        albedo = mix(albedo, col, a);
        if (kd.d.x > 0.0) {
          emissive = emissive + srgb_to_lin(col) * a * kd.d.x;
        }
      }
    }
  }

  ps.albedo = albedo;
  ps.rough = rough;
  ps.gloss = gloss;
  ps.metallic = metallic;
  ps.emissive = emissive;
  ps.shade_n = shade_n;
  ps.occlusion = acc.occlusion;
  ps.flags = ps.flags | select(0u, PS_FLAG_AUTHORED, acc.authored >= 0.5) | select(0u, PS_FLAG_SMOOTH_FLOOR, smoothed);
  ps.material = min_in.mat;
  return ps;
}

// Water over a primary hit (`Cell::water`): a cell-surface or mesh point below the cell's water
// plane is tinted toward the water colour by the length of the view ray's path under the surface
// (so the bank fades in along the true waterline), and where the ray came down through the
// surface it takes the surface's gloss and rippled normal, which the reflection ray and the BRDF
// turn into reflections and Fresnel. `c` is the hit's cell.
fn apply_water_primary(ps_in: PrimarySurface, h: PrimaryHit, c: Cell) -> PrimarySurface {
  var ps = ps_in;
  if (!cell_water_on(c) || (ps.flags & PS_FLAG_VIEW_MODEL) != 0u) { return ps; }
  let d_hit = normalize(dir_in_hit_chart(h.primary_dir, h.rot_code, h.view_flip));
  let wh = water_hit(c, h.pos, d_hit, h.t);
  if (wh.cover <= 0.0) { return ps; }
  // The albedo is sRGB-encoded here (decoded in resolve); the mean table is linear.
  let col = pow(water_colour_lin(c), vec3<f32>(1.0 / 2.2));
  // A wet bed is darker than a dry one.
  ps.albedo = mix(ps.albedo * mix(1.0, 0.8, wh.surface), col, wh.cover);
  ps.emissive = ps.emissive * (1.0 - wh.cover);
  ps.emission = vec4<f32>(ps.emission.rgb * (1.0 - wh.cover), ps.emission.a);
  ps.rough = mix(ps.rough, 0.04, wh.surface);
  ps.gloss = mix(ps.gloss, 0.85, wh.surface);
  ps.metallic = mix(ps.metallic, 0.0, wh.surface);
  ps.occlusion = mix(ps.occlusion, 1.0, wh.surface);
  // Ripples fade out before a pixel is as wide as their finest waves, so they never alias.
  let amp = cell_water_ripple(c) * clamp(1.0 - h.tex_footprint / 0.06, 0.0, 1.0);
  let nw = water_normal(c, wh.entry.xy, amp, u.light_time.w);
  ps.shade_n = normalize(mix(ps.shade_n, nw, wh.surface));
  return ps;
}
