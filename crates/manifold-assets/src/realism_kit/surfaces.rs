//! Tileable 2048 PBR surface sets (`gravel-soil`, `brick`, `oak-planks`, `concrete`) derived from
//! the built-in pattern bakers with consistent height, OpenGL normal, occlusion, and roughness maps.

use super::manifest::KitSurfaceEntry;
use super::maps::{encode_png_gray16, encode_png_rgba8, height_to_normal_map};
use super::noise::{box_blur_wrap, fbm2_periodic, value_noise2_periodic, value_noise2_periodic_xy};
use super::{KitGroup, KitOptions, KitProfile, KitSink, group_rng};
use crate::materials::{bake_pbr_texture_maps, builtin_material_defs};
use crate::math::{linear_to_srgb, srgb_to_linear};
use manifold_core::rng::hash3;
use std::collections::BTreeMap;

/// The four base procedural surface sets in generation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    GravelSoil,
    Brick,
    OakPlanks,
    Concrete,
}

impl SurfaceKind {
    pub const ALL: [SurfaceKind; 4] = [Self::GravelSoil, Self::Brick, Self::OakPlanks, Self::Concrete];

    pub fn name(self) -> &'static str {
        match self {
            Self::GravelSoil => "kit_gravel_soil",
            Self::Brick => "kit_brick",
            Self::OakPlanks => "kit_oak_planks",
            Self::Concrete => "kit_concrete",
        }
    }

    pub fn base_slug(self) -> &'static str {
        match self {
            Self::GravelSoil => "dirt_gravel",
            Self::Brick => "brick",
            Self::OakPlanks => "wood_planks",
            Self::Concrete => "concrete",
        }
    }

    /// Physical width and height of one square tile repeat in metres (`tile_m / 2` divides `256`).
    pub fn tile_m(self) -> f32 {
        match self {
            Self::GravelSoil => 8.0,
            Self::Brick => 0.64,
            Self::OakPlanks => 1.0,
            Self::Concrete => 4.0,
        }
    }

    /// Physical relief span of `height in [0, 1]` in metres.
    pub fn height_range_m(self) -> f32 {
        match self {
            Self::GravelSoil => 0.04,
            Self::Brick => 0.02,
            Self::OakPlanks => 0.004,
            Self::Concrete => 0.006,
        }
    }

    fn role_tag(self) -> &'static str {
        match self {
            Self::GravelSoil | Self::Concrete => "ground",
            Self::Brick => "wall",
            Self::OakPlanks => "floor",
        }
    }

    fn base_pattern_note(self) -> &'static str {
        match self {
            Self::GravelSoil => {
                "dirt_gravel base with procedural pebbles on an 8-texel grid; OpenGL normal and 16-bit height agree"
            }
            Self::Brick => {
                "brick base (8 courses of 4 bricks per 0.64 m tile) with bevelled mortar relief; OpenGL normal and 16-bit height agree"
            }
            Self::OakPlanks => {
                "wood_planks base (6 boards per 1.0 m tile) with bevelled seams and vertical wood grain; OpenGL normal and 16-bit height agree"
            }
            Self::Concrete => {
                "concrete base with stains and 8-texel grid air pores; OpenGL normal and 16-bit height agree"
            }
        }
    }
}

/// Generated maps for one tileable surface set (row 0 = top).
#[derive(Clone, Debug)]
pub struct SurfaceSet {
    pub kind: SurfaceKind,
    pub size: u32,
    /// sRGB RGBA8.
    pub albedo: Vec<u8>,
    /// Linear RGBA8 OpenGL ("green up") tangent-space normal map derived from `height`.
    pub normal: Vec<u8>,
    /// Linear RGBA8 ORM (`R = occlusion`, `G = roughness`, `B = metallic`, `A = 255`).
    pub orm: Vec<u8>,
    /// Normalised height in `[0, 1]` spanning `kind.height_range_m()` metres.
    pub height: Vec<f32>,
}

/// Map side in texels for `profile` (`2048` Full, `128` Quick).
pub fn surface_size(profile: KitProfile) -> u32 {
    match profile {
        KitProfile::Full => 2048,
        KitProfile::Quick => 128,
    }
}

const PEBBLE_PALETTE: [[f32; 3]; 6] = [
    [0.38, 0.36, 0.33],
    [0.45, 0.42, 0.38],
    [0.30, 0.29, 0.28],
    [0.50, 0.47, 0.40],
    [0.35, 0.30, 0.26],
    [0.27, 0.27, 0.29],
];

/// Build one tileable surface set at `size x size` (`size` must be a power of two in `64..=4096`).
pub fn build_surface(kind: SurfaceKind, size: u32, seed: u32) -> Result<SurfaceSet, String> {
    if !size.is_power_of_two() || !(64..=4096).contains(&size) {
        return Err(format!("surface size {size} must be a power of two in 64..=4096"));
    }
    let defs = builtin_material_defs();
    let def = defs
        .iter()
        .find(|d| d.slug == kind.base_slug())
        .ok_or_else(|| format!("built-in material slug '{}' not found", kind.base_slug()))?;

    let base = bake_pbr_texture_maps(def, size);
    let n = (size as usize) * (size as usize);
    let size_f = size as f32;
    let texel_m = kind.tile_m() / size_f;

    // Step 2: groove mask from baker occlusion (< 179 = 0.70) and bevelled structure field.
    let mut structure = Vec::new();
    match kind {
        SurfaceKind::Brick | SurfaceKind::OakPlanks => {
            let mut is_groove = vec![false; n];
            structure.resize(n, 1.0f32);
            for i in 0..n {
                if base.orm_rgba[i * 4] < 179 {
                    is_groove[i] = true;
                    structure[i] = 0.0;
                }
            }
            let bevel_m = match kind {
                SurfaceKind::Brick => 0.004_f32,
                SurfaceKind::OakPlanks => 0.0015_f32,
                _ => 0.0,
            };
            let bevel_r = (bevel_m / texel_m).round().max(1.0) as u32;
            box_blur_wrap(&mut structure, size, bevel_r, 2);
            // Keep mortar/seam floors recessed even when the groove is only 1-2 texels wide at
            // Quick resolution, while preserving the smooth bevel on brick/plank shoulders.
            for (i, s) in structure.iter_mut().enumerate() {
                if is_groove[i] {
                    *s *= 0.25;
                }
            }
        }
        SurfaceKind::GravelSoil | SurfaceKind::Concrete => {}
    }

    // Step 3: height field H in [0, 1] (and per-texel pebble id for GravelSoil).
    let mut height = vec![0.0f32; n];
    let mut pebble_ids = if kind == SurfaceKind::GravelSoil { vec![u32::MAX; n] } else { Vec::new() };

    let grid = size / 8;
    let grid_i = grid as i32;
    let grid_f = grid as f32;

    for y in 0..size {
        let v = (y as f32 + 0.5) / size_f;
        let row = (y as usize) * (size as usize);
        for x in 0..size {
            let u = (x as f32 + 0.5) / size_f;
            let idx = row + x as usize;
            let h = match kind {
                SurfaceKind::Brick => {
                    let d = fbm2_periodic(u, v, 16, 5, 0.55, seed);
                    0.1 + 0.7 * structure[idx] + 0.2 * (0.5 + 0.5 * d)
                }
                SurfaceKind::OakPlanks => {
                    let mut sum = 0.0f32;
                    let mut amp = 1.0f32;
                    for k in 0..3u32 {
                        let nv = value_noise2_periodic_xy(u, v, 192u32 << k, 6u32 << k, seed.wrapping_add(k));
                        sum += amp * (2.0 * nv - 1.0);
                        amp *= 0.5;
                    }
                    let gr = 0.5 + 0.5 * sum;
                    0.05 + 0.8 * structure[idx] + 0.15 * gr
                }
                SurfaceKind::Concrete => {
                    let mut hc = 0.5 + 0.35 * fbm2_periodic(u, v, 8, 7, 0.5, seed);
                    let fx = x as f32 + 0.5;
                    let fy = y as f32 + 0.5;
                    let bcx = (x / 8) as i32;
                    let bcy = (y / 8) as i32;
                    for dy in -1..=1i32 {
                        let cy = (bcy + dy).rem_euclid(grid_i) as u32;
                        for dx in -1..=1i32 {
                            let cx = (bcx + dx).rem_euclid(grid_i) as u32;
                            let hh = hash3(cx, cy, seed);
                            if (hh & 0xFF) < 77 {
                                let jx = (((hh >> 8) & 0xFF) as f32 / 255.0 - 0.5) * 4.0;
                                let jy = (((hh >> 16) & 0xFF) as f32 / 255.0 - 0.5) * 4.0;
                                let px = (cx as f32 + 0.5) * 8.0 + jx;
                                let py = (cy as f32 + 0.5) * 8.0 + jy;
                                let mut ddx = fx - px;
                                if ddx > 0.5 * size_f {
                                    ddx -= size_f;
                                } else if ddx < -0.5 * size_f {
                                    ddx += size_f;
                                }
                                let mut ddy = fy - py;
                                if ddy > 0.5 * size_f {
                                    ddy -= size_f;
                                } else if ddy < -0.5 * size_f {
                                    ddy += size_f;
                                }
                                let radius = 0.6 + 1.2 * ((hh >> 24) as f32 / 255.0);
                                let d2 = ddx * ddx + ddy * ddy;
                                let r2 = radius * radius;
                                if d2 < r2 {
                                    hc -= 0.5 * (1.0 - d2 / r2);
                                }
                            }
                        }
                    }
                    hc
                }
                SurfaceKind::GravelSoil => {
                    let hs = 0.2 + 0.15 * (0.5 + 0.5 * fbm2_periodic(u, v, 32, 4, 0.5, seed));
                    let fx = (x as f32 + 0.5) / 8.0;
                    let fy = (y as f32 + 0.5) / 8.0;
                    let bcx = (x / 8) as i32;
                    let bcy = (y / 8) as i32;
                    let mut best_h = -1.0f32;
                    let mut best_id = u32::MAX;
                    for dy in -1..=1i32 {
                        let cy = (bcy + dy).rem_euclid(grid_i) as u32;
                        for dx in -1..=1i32 {
                            let cx = (bcx + dx).rem_euclid(grid_i) as u32;
                            let h0 = hash3(cx, cy, seed);
                            if (h0 & 0xFF) < 140 {
                                let jx = ((((h0 >> 8) & 0xFF) as f32 / 255.0) * 2.0 - 1.0) * 0.2;
                                let jy = ((((h0 >> 16) & 0xFF) as f32 / 255.0) * 2.0 - 1.0) * 0.2;
                                let h1 = hash3(cx, cy, seed ^ 1);
                                let rx = 0.32 + 0.16 * ((h1 & 0xFF) as f32 / 255.0);
                                let ry = 0.32 + 0.16 * (((h1 >> 8) & 0xFF) as f32 / 255.0);
                                let theta = std::f32::consts::TAU * (((h1 >> 16) & 0xFF) as f32 / 255.0);
                                let pcx = cx as f32 + 0.5 + jx;
                                let pcy = cy as f32 + 0.5 + jy;
                                let mut ddx = fx - pcx;
                                if ddx > 0.5 * grid_f {
                                    ddx -= grid_f;
                                } else if ddx < -0.5 * grid_f {
                                    ddx += grid_f;
                                }
                                let mut ddy = fy - pcy;
                                if ddy > 0.5 * grid_f {
                                    ddy -= grid_f;
                                } else if ddy < -0.5 * grid_f {
                                    ddy += grid_f;
                                }
                                let (sin_t, cos_t) = theta.sin_cos();
                                let xp = ddx * cos_t + ddy * sin_t;
                                let yp = -ddx * sin_t + ddy * cos_t;
                                let q = (xp / rx) * (xp / rx) + (yp / ry) * (yp / ry);
                                if q < 1.0 {
                                    let ph = 0.35 + 0.65 * (1.0 - q).sqrt();
                                    if ph > best_h {
                                        best_h = ph;
                                        best_id = cy * grid + cx;
                                    }
                                }
                            }
                        }
                    }
                    if best_id != u32::MAX && best_h >= hs {
                        pebble_ids[idx] = best_id;
                        best_h
                    } else {
                        hs
                    }
                }
            };
            height[idx] = h.clamp(0.0, 1.0);
        }
    }

    // Step 4: occlusion from blurred height minus height.
    let mut blurred = height.clone();
    let ao_r = (size / 256).max(2);
    box_blur_wrap(&mut blurred, size, ao_r, 2);

    // Steps 5 & 6: Albedo (sRGB RGBA8) and ORM (linear RGBA8).
    let mut albedo = vec![255u8; n * 4];
    let mut orm = vec![255u8; n * 4];
    for y in 0..size {
        let v = (y as f32 + 0.5) / size_f;
        let row = (y as usize) * (size as usize);
        for x in 0..size {
            let u = (x as f32 + 0.5) / size_f;
            let idx = row + x as usize;
            let o = idx * 4;

            let ao = (1.0 - 2.5 * (blurred[idx] - height[idx]).max(0.0)).clamp(0.35, 1.0);

            let mut lin = if kind == SurfaceKind::GravelSoil && pebble_ids[idx] != u32::MAX {
                let pal_idx = (hash3(pebble_ids[idx], 7, seed) % 6) as usize;
                let p = PEBBLE_PALETTE[pal_idx];
                [srgb_to_linear(p[0]), srgb_to_linear(p[1]), srgb_to_linear(p[2])]
            } else {
                [
                    srgb_to_linear(base.albedo_rgba[o] as f32 / 255.0),
                    srgb_to_linear(base.albedo_rgba[o + 1] as f32 / 255.0),
                    srgb_to_linear(base.albedo_rgba[o + 2] as f32 / 255.0),
                ]
            };

            if kind == SurfaceKind::Concrete {
                let stain = 1.0 + 0.12 * fbm2_periodic(u, v, 4, 3, 0.5, seed ^ 0x51);
                lin[0] *= stain;
                lin[1] *= stain;
                lin[2] *= stain;
            }

            let ao_mul = 0.55 + 0.45 * ao;
            albedo[o] = (linear_to_srgb((lin[0] * ao_mul).clamp(0.0, 1.0)) * 255.0).round() as u8;
            albedo[o + 1] = (linear_to_srgb((lin[1] * ao_mul).clamp(0.0, 1.0)) * 255.0).round() as u8;
            albedo[o + 2] = (linear_to_srgb((lin[2] * ao_mul).clamp(0.0, 1.0)) * 255.0).round() as u8;
            albedo[o + 3] = 255;

            let base_rough = if kind == SurfaceKind::GravelSoil && pebble_ids[idx] != u32::MAX {
                let b = (hash3(pebble_ids[idx], 13, seed) & 0xFF) as f32 / 255.0;
                0.6 + 0.1 * b
            } else {
                base.orm_rgba[o + 1] as f32 / 255.0
            };
            let rough_jitter = 0.04 * (2.0 * value_noise2_periodic(u, v, 64, seed ^ 0x77) - 1.0);
            let rough = (base_rough + rough_jitter).clamp(0.04, 1.0);

            orm[o] = (ao * 255.0).round() as u8;
            orm[o + 1] = (rough * 255.0).round() as u8;
            orm[o + 2] = base.orm_rgba[o + 2];
            orm[o + 3] = 255;
        }
    }

    // Step 7: OpenGL tangent-space normal map from height in metres (wrap = true).
    let height_range = kind.height_range_m();
    let heights_m: Vec<f32> = height.iter().map(|&h| h * height_range).collect();
    let normal = height_to_normal_map(&heights_m, size, size, texel_m, true);

    Ok(SurfaceSet { kind, size, albedo, normal, orm, height })
}

/// Encode `set`'s four PNG files (`albedo`, `normal`, `orm`, `height`) with their kit-relative paths.
pub fn encode_surface(set: &SurfaceSet) -> Result<Vec<(String, Vec<u8>)>, String> {
    let name = set.kind.name();
    let albedo_png = encode_png_rgba8(set.size, set.size, &set.albedo)?;
    let normal_png = encode_png_rgba8(set.size, set.size, &set.normal)?;
    let orm_png = encode_png_rgba8(set.size, set.size, &set.orm)?;
    let height_u16: Vec<u16> = set.height.iter().map(|&h| (h.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
    let height_png = encode_png_gray16(set.size, set.size, &height_u16)?;
    Ok(vec![
        (format!("surfaces/{name}/albedo.png"), albedo_png),
        (format!("surfaces/{name}/normal.png"), normal_png),
        (format!("surfaces/{name}/orm.png"), orm_png),
        (format!("surfaces/{name}/height.png"), height_png),
    ])
}

/// Generate the `surfaces` kit group, streaming each set to `sink` before dropping it.
pub(crate) fn generate_surfaces(opts: &KitOptions, sink: &mut dyn KitSink) -> Result<Vec<KitSurfaceEntry>, String> {
    let size = surface_size(opts.profile);
    let mut rng = group_rng(opts.seed, KitGroup::Surfaces);
    let mut entries = Vec::with_capacity(SurfaceKind::ALL.len());

    for kind in SurfaceKind::ALL {
        let seed = rng.next_u32();
        let set = build_surface(kind, size, seed)?;
        let encoded = encode_surface(&set)?;
        for (path, bytes) in &encoded {
            sink.put(path, bytes)?;
        }

        let name = kind.name();
        let tile_m = f64::from(kind.tile_m());
        let height_range_m = f64::from(kind.height_range_m());
        let mut facts = BTreeMap::new();
        facts.insert("world_uv_scale_cells".to_string(), tile_m / 2.0);
        facts.insert("texel_mm".to_string(), tile_m / f64::from(size) * 1000.0);

        entries.push(KitSurfaceEntry {
            name: name.to_string(),
            group: KitGroup::Surfaces.name().to_string(),
            base_material: kind.base_slug().to_string(),
            size_px: size,
            tile_m,
            height_range_m,
            albedo: format!("surfaces/{name}/albedo.png"),
            normal: format!("surfaces/{name}/normal.png"),
            orm: format!("surfaces/{name}/orm.png"),
            height: Some(format!("surfaces/{name}/height.png")),
            normal_convention: "opengl".to_string(),
            upright: true,
            variant_of: None,
            tags: vec!["surface".to_string(), kind.role_tag().to_string()],
            facts,
            notes: kind.base_pattern_note().to_string(),
        });
    }

    Ok(entries)
}
