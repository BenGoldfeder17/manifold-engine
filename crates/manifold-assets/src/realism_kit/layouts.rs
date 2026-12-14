//! Placement layouts (`kit_budget`, `kit_density`) in the kit's TOML format and exact per-mesh
//! triangle counting across groups.

use super::calibration::generate_calibration;
use super::cover::{cover_variant_count, grass_clump, pebble_clump};
use super::creature::creature_triangle_count;
use super::rock::RockParams;
use super::spheres::{decimated_sphere, smooth_sphere};
use super::trees::{TreeParams, grow_tree, proxy_scene, tree_triangle_count, tree_variant_count};
use super::{KIT_FORMAT_VERSION, KitGroup, KitOptions, KitProfile, MemorySink, group_rng};
use manifold_core::Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// One TOML placement layout over a rectangular region in metres (`x` east, `y` north).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitLayout {
    pub kit_version: u32,
    pub name: String,
    pub region_m: [f64; 2],
    pub clear_rects_m: Vec<[f64; 4]>,
    pub placements: Vec<KitPlacement>,
}

/// One placed mesh instance in a [`KitLayout`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KitPlacement {
    pub mesh: String,
    pub x_m: f64,
    pub y_m: f64,
    pub z_m: f64,
    pub yaw_deg: f64,
    pub scale: f64,
}

#[inline]
fn point_in_rect(x: f64, y: f64, r: [f64; 4]) -> bool {
    x >= r[0] && x < r[2] && y >= r[1] && y < r[3]
}

#[inline]
fn point_in_any_rect(x: f64, y: f64, rects: &[[f64; 4]]) -> bool {
    rects.iter().any(|&r| point_in_rect(x, y, r))
}

impl KitLayout {
    pub fn to_toml_string(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("failed to serialise layout '{}': {e}", self.name))
    }

    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        let layout: Self = toml::from_str(s).map_err(|e| format!("failed to parse layout TOML: {e}"))?;
        if layout.kit_version != KIT_FORMAT_VERSION {
            return Err(format!(
                "unsupported layout kit_version {} (expected {KIT_FORMAT_VERSION})",
                layout.kit_version
            ));
        }
        Ok(layout)
    }

    /// Return a copy keeping only placements whose `(x_m, y_m)` lie outside every half-open rect
    /// `[x0, x1) x [y0, y1)` in `rects`.
    pub fn retain_outside(&self, rects: &[[f64; 4]]) -> KitLayout {
        let placements = self.placements.iter().filter(|p| !point_in_any_rect(p.x_m, p.y_m, rects)).cloned().collect();
        KitLayout {
            kit_version: self.kit_version,
            name: self.name.clone(),
            region_m: self.region_m,
            clear_rects_m: self.clear_rects_m.clone(),
            placements,
        }
    }

    /// Sorted distinct mesh names referenced by this layout.
    pub fn distinct_meshes(&self) -> Vec<String> {
        let set: BTreeSet<&str> = self.placements.iter().map(|p| p.mesh.as_str()).collect();
        set.into_iter().map(str::to_string).collect()
    }
}

/// Parameters defining a procedural [`KitLayout`].
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutSpec {
    pub name: &'static str,
    pub trees: usize,
    pub cover: usize,
    pub min_tree_spacing_m: f64,
    /// `(mesh_name, x_m, y_m, yaw_deg)`.
    pub rocks: Vec<(&'static str, f64, f64, f64)>,
}

/// Budget demo layout: 20 trees, 4,000 ground-cover clumps, `kit_rock_a` and `kit_rock_large`.
pub fn budget_spec() -> LayoutSpec {
    LayoutSpec {
        name: "kit_budget",
        trees: 20,
        cover: 4_000,
        min_tree_spacing_m: 6.0,
        rocks: vec![("kit_rock_a", 40.0, 22.0, 30.0), ("kit_rock_large", 18.0, 44.0, 110.0)],
    }
}

/// Density demo layout: 200 trees, 20,000 ground-cover clumps, all five rocks (>= 2M unique tris).
pub fn density_spec() -> LayoutSpec {
    LayoutSpec {
        name: "kit_density",
        trees: 200,
        cover: 20_000,
        min_tree_spacing_m: 3.0,
        rocks: vec![
            ("kit_rock_a", 40.0, 22.0, 30.0),
            ("kit_rock_large", 18.0, 44.0, 110.0),
            ("kit_rock_b", 50.0, 50.0, 0.0),
            ("kit_rock_c", 12.0, 14.0, 200.0),
            ("kit_rock_d", 52.0, 10.0, 75.0),
        ],
    }
}

fn rock_horizontal_radius_m(name: &str) -> f64 {
    let p = match name {
        "kit_rock_a" => RockParams::rock_a(KitProfile::Full, 0),
        "kit_rock_large" => RockParams::rock_large(KitProfile::Full, 0),
        "kit_rock_b" => RockParams::rock_variant(KitProfile::Full, 'b', 0),
        "kit_rock_c" => RockParams::rock_variant(KitProfile::Full, 'c', 0),
        "kit_rock_d" => RockParams::rock_variant(KitProfile::Full, 'd', 0),
        _ => return 1.0,
    };
    f64::from(p.radius_m * p.squash[0].max(p.squash[1]))
}

/// Generate a deterministic placement layout from `spec` in a 64×64 m region with a 2 m border.
pub fn build_layout(spec: &LayoutSpec, profile: KitProfile, rng: &mut Rng) -> Result<KitLayout, String> {
    let region_m = [64.0_f64, 64.0_f64];
    let clear_rects_m = vec![
        [0.0, 0.0, 64.0, 2.0],
        [0.0, 62.0, 64.0, 64.0],
        [0.0, 0.0, 2.0, 64.0],
        [62.0, 0.0, 64.0, 64.0],
    ];
    let tree_variants = tree_variant_count(profile) as usize;
    let cover_variants = cover_variant_count(profile) as usize;

    let mut placements = Vec::with_capacity(spec.rocks.len() + spec.trees + spec.cover);

    // 1. Rocks at fixed positions.
    let mut rock_circles: Vec<(f64, f64, f64)> = Vec::with_capacity(spec.rocks.len());
    for &(mesh, x_m, y_m, yaw_deg) in &spec.rocks {
        let r = rock_horizontal_radius_m(mesh);
        rock_circles.push((x_m, y_m, r));
        placements.push(KitPlacement { mesh: mesh.to_string(), x_m, y_m, z_m: 0.0, yaw_deg, scale: 1.0 });
    }

    // 2. Trees by dart throwing.
    let mut tree_positions: Vec<(f64, f64)> = Vec::with_capacity(spec.trees);
    let min_tree_sq = spec.min_tree_spacing_m * spec.min_tree_spacing_m;
    let max_attempts = spec.trees.saturating_mul(200);
    for _ in 0..max_attempts {
        if tree_positions.len() == spec.trees {
            break;
        }
        let x = f64::from(rng.f32()) * region_m[0];
        let y = f64::from(rng.f32()) * region_m[1];
        if point_in_any_rect(x, y, &clear_rects_m) {
            continue;
        }
        if rock_circles.iter().any(|&(rx, ry, rr)| {
            let lim = rr + 2.0;
            let dx = x - rx;
            let dy = y - ry;
            dx * dx + dy * dy < lim * lim
        }) {
            continue;
        }
        if tree_positions.iter().any(|&(tx, ty)| {
            let dx = x - tx;
            let dy = y - ty;
            dx * dx + dy * dy < min_tree_sq
        }) {
            continue;
        }
        let i = tree_positions.len();
        tree_positions.push((x, y));
        let yaw_deg = f64::from(rng.f32()) * 360.0;
        let scale = 0.85 + 0.30 * f64::from(rng.f32());
        placements.push(KitPlacement {
            mesh: format!("kit_tree_{:02}", i % tree_variants),
            x_m: x,
            y_m: y,
            z_m: 0.0,
            yaw_deg,
            scale,
        });
    }
    if tree_positions.len() < spec.trees {
        return Err(format!(
            "layout '{}' placed only {}/{} trees after {} dart attempts",
            spec.name,
            tree_positions.len(),
            spec.trees,
            max_attempts
        ));
    }

    // 3. Ground cover on a jittered grid shrunk deterministically until >= spec.cover points pass.
    let free_area = (region_m[0] - 4.0) * (region_m[1] - 4.0);
    let mut cell = if spec.cover > 0 { (free_area / spec.cover as f64).sqrt() } else { 1.0 };
    let mut kept: Vec<(f64, f64)> = Vec::new();
    let mut grid_rounds = 0u32;
    if spec.cover > 0 {
        loop {
            kept.clear();
            let nx = (region_m[0] / cell).ceil() as usize;
            let ny = (region_m[1] / cell).ceil() as usize;
            for cy in 0..ny {
                for cx in 0..nx {
                    let jx = (f64::from(rng.f32()) * 2.0 - 1.0) * 0.4 * cell;
                    let jy = (f64::from(rng.f32()) * 2.0 - 1.0) * 0.4 * cell;
                    let x = (cx as f64 + 0.5) * cell + jx;
                    let y = (cy as f64 + 0.5) * cell + jy;
                    if x < 0.0 || x >= region_m[0] || y < 0.0 || y >= region_m[1] {
                        continue;
                    }
                    if point_in_any_rect(x, y, &clear_rects_m) {
                        continue;
                    }
                    if tree_positions.iter().any(|&(tx, ty)| {
                        let dx = x - tx;
                        let dy = y - ty;
                        dx * dx + dy * dy < 1.0
                    }) {
                        continue;
                    }
                    if rock_circles.iter().any(|&(rx, ry, rr)| {
                        let lim = rr + 0.5;
                        let dx = x - rx;
                        let dy = y - ry;
                        dx * dx + dy * dy < lim * lim
                    }) {
                        continue;
                    }
                    kept.push((x, y));
                }
            }
            if kept.len() >= spec.cover {
                break;
            }
            cell *= 0.98;
            grid_rounds += 1;
            if grid_rounds > 200 {
                return Err(format!(
                    "layout '{}' cover grid reached only {}/{} points",
                    spec.name,
                    kept.len(),
                    spec.cover
                ));
            }
        }
    }

    rng.shuffle(&mut kept);
    kept.truncate(spec.cover);
    for (x, y) in kept {
        let is_grass = rng.chance(0.7);
        let variant = rng.below(cover_variants);
        let yaw_deg = f64::from(rng.f32()) * 360.0;
        let scale = 0.80 + 0.45 * f64::from(rng.f32());
        let mesh = if is_grass { format!("kit_grass_{variant:02}") } else { format!("kit_pebbles_{variant:02}") };
        placements.push(KitPlacement { mesh, x_m: x, y_m: y, z_m: 0.0, yaw_deg, scale });
    }

    Ok(KitLayout { kit_version: KIT_FORMAT_VERSION, name: spec.name.to_string(), region_m, clear_rects_m, placements })
}

/// Exact triangle count for kit mesh `name` under `opts` without writing files or encoding large
/// rock/tree images.
pub fn mesh_triangle_count(name: &str, opts: &KitOptions) -> Result<u64, String> {
    match name {
        "kit_rock_a" => return Ok(RockParams::rock_a(opts.profile, 0).triangle_count()),
        "kit_rock_large" => return Ok(RockParams::rock_large(opts.profile, 0).triangle_count()),
        "kit_rock_b" => return Ok(RockParams::rock_variant(opts.profile, 'b', 0).triangle_count()),
        "kit_rock_c" => return Ok(RockParams::rock_variant(opts.profile, 'c', 0).triangle_count()),
        "kit_rock_d" => return Ok(RockParams::rock_variant(opts.profile, 'd', 0).triangle_count()),
        "kit_decimated_sphere" | "kit_decimated_sphere_no_tangents" => {
            let (s, _) = decimated_sphere(KitProfile::Quick, true)?;
            return Ok(s.triangle_count());
        }
        "kit_smooth_sphere" => return Ok(smooth_sphere().triangle_count()),
        _ => {}
    }

    if let Some(rest) = name.strip_prefix("kit_tree_") {
        let (idx_str, is_proxy) = match rest.strip_suffix("_proxy") {
            Some(s) => (s, true),
            None => (rest, false),
        };
        let target: u32 = idx_str.parse().map_err(|_| format!("invalid tree index in '{name}'"))?;
        let max_v = tree_variant_count(opts.profile);
        if target >= max_v {
            return Err(format!("tree '{name}' out of range for profile {:?} (count {max_v})", opts.profile));
        }
        let mut rng = group_rng(opts.seed, KitGroup::Trees);
        for idx in 0..=target {
            let params = TreeParams::variant(opts.profile, idx, &mut rng);
            if idx == target {
                let tree = grow_tree(&params);
                return if is_proxy {
                    Ok(proxy_scene(&tree)?.triangle_count())
                } else {
                    Ok(tree_triangle_count(&tree))
                };
            }
        }
    }

    if let Some(idx_str) = name.strip_prefix("kit_grass_") {
        let target: u32 = idx_str.parse().map_err(|_| format!("invalid grass index in '{name}'"))?;
        let count = cover_variant_count(opts.profile);
        if target >= count {
            return Err(format!("grass '{name}' out of range for profile {:?} (count {count})", opts.profile));
        }
        let mut rng = group_rng(opts.seed, KitGroup::Cover);
        for idx in 0..=target {
            let seed = rng.next_u32();
            if idx == target {
                return Ok(grass_clump(opts.profile, idx, seed)?.triangle_count());
            }
        }
    }

    if let Some(idx_str) = name.strip_prefix("kit_pebbles_") {
        let target: u32 = idx_str.parse().map_err(|_| format!("invalid pebbles index in '{name}'"))?;
        let count = cover_variant_count(opts.profile);
        if target >= count {
            return Err(format!("pebbles '{name}' out of range for profile {:?} (count {count})", opts.profile));
        }
        let mut rng = group_rng(opts.seed, KitGroup::Cover);
        for _ in 0..count {
            let _ = rng.next_u32();
        }
        for idx in 0..=target {
            let seed = rng.next_u32();
            if idx == target {
                return Ok(pebble_clump(opts.profile, idx, seed)?.triangle_count());
            }
        }
    }

    if let Some(idx_str) = name.strip_prefix("kit_creature_") {
        let _: u32 = idx_str.parse().map_err(|_| format!("invalid creature index in '{name}'"))?;
        return Ok(creature_triangle_count(opts.profile));
    }

    // Fallback: calibration group meshes.
    let mut scratch = MemorySink::default();
    let (cal_meshes, _) = generate_calibration(opts, &mut scratch)?;
    if let Some(entry) = cal_meshes.into_iter().find(|m| m.name == name) {
        return Ok(entry.triangles);
    }

    Err(format!("unknown kit mesh '{name}'"))
}
