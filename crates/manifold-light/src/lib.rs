//! Portal-aware area-light and outdoor skylight baker for Euclidean and Non-Euclidean manifolds.
//!
//! Floods outward through see-through portals (`unfold_all`) to gather the strongest visible
//! ceiling light panels (and open-sky daylight portals) in each cell's local coordinate chart,
//! plus smooth `vertex_ring`-averaged corner ambient occlusion/fill.

#![forbid(unsafe_code)]

use manifold_core::consts::{EPS, EYE, mat};
use manifold_core::gpu::{LIGHTS_PER_CELL, LightBake, LightRef};
use manifold_core::march::clear_line;
use manifold_core::solid::solid_at;
use manifold_core::topo::{pass_sight, unfold_all, vertex_ring};
use manifold_core::world::{CellId, EdgeKind, Light, World};
use std::cmp::Ordering;
use std::collections::{HashSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakeConfig {
    pub max_depth: u32,
    pub max_cells: usize,
    pub ambient_range: u32,
    pub ambient_base: f32,
    pub ambient_lit: f32,
    pub ambient_sky: f32,
    pub intensity_on: f32,
    pub intensity_flicker: f32,
    pub intensity_sky_portal: f32,
    pub panel_drop: f32,
    pub dist_atten: f32,
}

impl Default for BakeConfig {
    fn default() -> Self {
        Self {
            max_depth: 6,
            max_cells: 128,
            ambient_range: 6,
            ambient_base: 0.045,
            ambient_lit: 0.26,
            ambient_sky: 0.58,
            intensity_on: 1.0,
            intensity_flicker: 0.75,
            intensity_sky_portal: 0.85,
            panel_drop: 0.02,
            dist_atten: 0.08,
        }
    }
}

/// Default ceiling panel luminous flux in lumens (`PI * (0.52 * 0.32 * 4.0) * (3.8 * 614.4)`),
/// matching `LightProfile::default()` in `manifold-render`.
pub const DEFAULT_LUMINAIRE_LUMENS: f32 = std::f32::consts::PI * (0.52 * 0.32 * 4.0) * (3.8 * 614.4);

/// Bake unfolded light references and corner ambient fill for every cell in `world`.
pub fn bake(world: &World, cfg: &BakeConfig) -> LightBake {
    bake_with_profiles(world, cfg, &[])
}

/// Like [`bake`], weighting candidate luminaire ranking by per-profile lumens (`profile_lumens[cell.light_profile]`).
/// When `profile_lumens` is empty, every lit cell uses weight `1.0` (identical to [`bake`]).
pub fn bake_with_profiles(world: &World, cfg: &BakeConfig, profile_lumens: &[f32]) -> LightBake {
    let n = world.len();
    if n == 0 {
        return LightBake::flat(0, cfg.ambient_base);
    }
    let lights = (0..n as CellId).map(|c| bake_cell_lights(world, c, cfg, profile_lumens)).collect();
    let cell_amb = compute_cell_ambients(world, cfg);
    let ambient = (0..n as CellId).map(|c| bake_cell_ambient(world, c, &cell_amb, cfg)).collect();
    LightBake { lights, ambient }
}

/// Incrementally rebake cells affected by dynamic light state changes in `changed`, returning dirty `CellId`s.
pub fn rebake_around(world: &World, bake: &mut LightBake, changed: &[CellId], cfg: &BakeConfig) -> Vec<CellId> {
    rebake_around_with_profiles(world, bake, changed, cfg, &[])
}

/// Like [`rebake_around`], weighting luminaire candidate selection by `profile_lumens`.
pub fn rebake_around_with_profiles(
    world: &World,
    bake: &mut LightBake,
    changed: &[CellId],
    cfg: &BakeConfig,
    profile_lumens: &[f32],
) -> Vec<CellId> {
    let n = world.len();
    if n == 0 {
        bake.lights.clear();
        bake.ambient.clear();
        return Vec::new();
    }
    if bake.lights.len() != n {
        bake.lights.resize(n, [LightRef::NONE; LIGHTS_PER_CELL]);
    }
    if bake.ambient.len() != n {
        bake.ambient.resize(n, [cfg.ambient_base; 4]);
    }

    let valid_changed: Vec<CellId> = changed.iter().copied().filter(|&c| (c as usize) < n).collect();
    if valid_changed.is_empty() {
        return Vec::new();
    }

    let changed_set: HashSet<CellId> = valid_changed.iter().copied().collect();
    let rev = reverse_sight_graph(world);

    let mut light_affected = reverse_bfs_within(&rev, &valid_changed, cfg.max_depth);
    for (c, slots) in bake.lights.iter().enumerate() {
        if slots.iter().any(|l| changed_set.contains(&l.src)) {
            light_affected.insert(c as CellId);
        }
    }

    let ambient_core = reverse_bfs_within(&rev, &valid_changed, cfg.ambient_range);
    let mut ambient_affected = HashSet::new();
    for &c in &ambient_core {
        for corner in 0..4u8 {
            for (c2, _) in vertex_ring(world, c, corner).0 {
                ambient_affected.insert(c2);
            }
        }
    }

    let mut union: Vec<CellId> = light_affected.iter().chain(ambient_affected.iter()).copied().collect();
    union.sort_unstable();
    union.dedup();

    let cell_amb = if ambient_affected.is_empty() { Vec::new() } else { compute_cell_ambients(world, cfg) };

    let mut dirty = Vec::new();
    for c in union {
        let idx = c as usize;
        let mut cell_dirty = false;
        if light_affected.contains(&c) {
            let next_lights = bake_cell_lights(world, c, cfg, profile_lumens);
            if next_lights != bake.lights[idx] {
                bake.lights[idx] = next_lights;
                cell_dirty = true;
            }
        }
        if ambient_affected.contains(&c) {
            let next_ambient = bake_cell_ambient(world, c, &cell_amb, cfg);
            if next_ambient != bake.ambient[idx] {
                bake.ambient[idx] = next_ambient;
                cell_dirty = true;
            }
        }
        if cell_dirty {
            dirty.push(c);
        }
    }
    dirty
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    light: LightRef,
    rank: f32,
    depth: u32,
}

fn profile_lumen_weight(world: &World, cid: CellId, profile_lumens: &[f32]) -> f32 {
    if profile_lumens.is_empty() {
        return 1.0;
    }
    let c = world.cell(cid);
    if !c.light.lit() {
        return 1.0;
    }
    let lumens = profile_lumens.get(c.light_profile as usize).copied().unwrap_or(DEFAULT_LUMINAIRE_LUMENS);
    if !lumens.is_finite() || lumens <= 0.0 {
        return 0.0;
    }
    lumens / DEFAULT_LUMINAIRE_LUMENS
}

fn source_intensity(world: &World, cid: CellId, is_self: bool, cfg: &BakeConfig) -> f32 {
    let c = world.cell(cid);
    match c.light {
        Light::On => cfg.intensity_on,
        Light::Flicker => cfg.intensity_flicker,
        Light::None | Light::Dead => {
            // Open-sky cells spill daylight into neighboring indoor cells!
            if c.ceil_mat == mat::SKY && !is_self { cfg.intensity_sky_portal } else { 0.0 }
        }
    }
}

fn edge_transmission(kind: EdgeKind) -> f32 {
    match kind {
        EdgeKind::Open => 1.0,
        EdgeKind::Wide => 0.95,
        EdgeKind::Arch => 0.92,
        EdgeKind::Door => 0.85,
        EdgeKind::Window => 0.75,
        EdgeKind::Vent => 0.55,
        EdgeKind::Slit => 0.40,
        EdgeKind::Wall | EdgeKind::Exit => 0.0,
    }
}

fn bake_cell_lights(world: &World, c: CellId, cfg: &BakeConfig, profile_lumens: &[f32]) -> [LightRef; LIGHTS_PER_CELL] {
    let mut out = [LightRef::NONE; LIGHTS_PER_CELL];
    if cfg.max_cells == 0 {
        return out;
    }

    let target_is_sky = world.cell(c).ceil_mat == mat::SKY;
    let unfolded = unfold_all(world, c, cfg.max_depth, cfg.max_cells, pass_sight);
    let mut trans = vec![1.0f32; unfolded.len()];
    for (i, u) in unfolded.iter().enumerate() {
        if u.parent != u32::MAX {
            let p_cell = unfolded[u.parent as usize].cell;
            let kind = world.cell(p_cell).edges[u.via_edge as usize].kind;
            trans[i] = trans[u.parent as usize] * edge_transmission(kind);
        }
    }

    let ref_z = world.cell(c).ceil.at(0.5, 0.5) - cfg.panel_drop;
    let max_r = (cfg.max_depth as f32) + 1.0;

    let mut candidates = Vec::new();
    for (i, u) in unfolded.iter().enumerate() {
        let src_cell = world.cell(u.cell);
        if target_is_sky && src_cell.ceil_mat == mat::SKY && !src_cell.light.lit() {
            continue;
        }
        let base = source_intensity(world, u.cell, u.cell == c && u.depth == 0, cfg);
        let lumen_w = profile_lumen_weight(world, u.cell, profile_lumens);
        if !base.is_finite() || base <= 0.0 || !lumen_w.is_finite() || lumen_w <= 0.0 || trans[i] <= 0.0 {
            continue;
        }
        let own_z = src_cell.ceil.at(0.5, 0.5) - cfg.panel_drop;
        let xy = u.to_root.point([0.5, 0.5]);
        let pos = [xy[0], xy[1], own_z + u.to_root.dz];
        let dx = pos[0] - 0.5;
        let dy = pos[1] - 0.5;
        let dz = pos[2] - ref_z;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let depth_t = (u.depth as f32) / max_r;
        let range_fade = (1.0 - depth_t * depth_t).max(0.0);
        let raw_strength = base * trans[i] * range_fade / (1.0 + cfg.dist_atten * dist);
        let strength = raw_strength.clamp(0.0, 1.0);
        let rank = raw_strength * lumen_w;
        if !raw_strength.is_finite()
            || !strength.is_finite()
            || !rank.is_finite()
            || !pos.iter().all(|v| v.is_finite())
            || strength <= 0.0
            || rank <= 0.0
        {
            continue;
        }
        candidates.push(Candidate { light: LightRef { pos, strength, src: u.cell }, rank, depth: u.depth });
    }

    if candidates.is_empty() {
        return out;
    }

    candidates.sort_by(|a, b| {
        b.rank
            .total_cmp(&a.rank)
            .then_with(|| b.light.strength.total_cmp(&a.light.strength))
            .then_with(|| a.depth.cmp(&b.depth))
            .then_with(|| a.light.src.cmp(&b.light.src))
            .then_with(|| compare_pos(a.light.pos, b.light.pos))
    });

    let samples = cell_sample_points(world, c);
    if samples.is_empty() {
        return out;
    }

    let mut count = 0usize;
    for cand in candidates {
        let already_kept =
            out[..count].iter().any(|k| k.src == cand.light.src && dist_sq(k.pos, cand.light.pos) <= 1.0e-4);
        if already_kept {
            continue;
        }
        if samples.iter().any(|&s| clear_line(world, c, s, cand.light.pos)) {
            out[count] = cand.light;
            count += 1;
            if count == LIGHTS_PER_CELL {
                break;
            }
        }
    }
    out
}

fn compare_pos(a: [f32; 3], b: [f32; 3]) -> Ordering {
    a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])).then_with(|| a[2].total_cmp(&b[2]))
}

fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn cell_sample_points(world: &World, c: CellId) -> Vec<[f32; 3]> {
    let cell = world.cell(c);
    let mut out = Vec::with_capacity(5);
    for (x, y) in [(0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
        let fz = cell.floor.at(x, y);
        let cz = if cell.ceil_mat == mat::SKY { fz + 3.0 } else { cell.ceil.at(x, y) };
        let z = (fz + EYE).min(cz - 0.08).max(fz + 0.08);
        if solid_at(cell, [x, y], z - EPS, z + EPS).is_none() {
            out.push([x, y, z]);
        }
    }
    if out.is_empty() {
        let fz = cell.floor.at(0.5, 0.5);
        out.push([0.5, 0.5, fz + 0.2]);
    }
    out
}

/// Per-cell ambient fill: the maximum over every source (lit or open-sky cell) of its ambient
/// level faded by graph distance, within `ambient_range` steps along reverse sight edges.
fn compute_cell_ambients(world: &World, cfg: &BakeConfig) -> Vec<f32> {
    let n = world.len();
    let rev = reverse_sight_graph(world);
    let mut peak = vec![cfg.ambient_base; n];
    // Per-source BFS scratch: `stamp[c] == src + 1` marks `c` as visited for source `src`.
    let mut stamp = vec![0u32; n];
    let mut dist = vec![0u32; n];
    let mut q = VecDeque::new();

    for cid in 0..n as CellId {
        let cell = world.cell(cid);
        let src_amb = if cell.ceil_mat == mat::SKY {
            Some(cfg.ambient_sky)
        } else if cell.light.lit() {
            let scale = if cell.light == Light::Flicker { 0.85 } else { 1.0 };
            Some(cfg.ambient_base + (cfg.ambient_lit - cfg.ambient_base) * scale)
        } else {
            None
        };
        let Some(a) = src_amb else { continue };
        let mark = cid + 1;
        stamp[cid as usize] = mark;
        dist[cid as usize] = 0;
        peak[cid as usize] = peak[cid as usize].max(a);
        q.clear();
        q.push_back(cid);
        // Fade compounds per step: v(d+1) = base + (v(d) - base) * t(d+1)^2, v(0) = a.
        let steps = (cfg.ambient_range as usize).min(n.saturating_sub(1));
        let mut level = Vec::with_capacity(steps + 1);
        level.push(a);
        let denom = cfg.ambient_range.saturating_add(1) as f32;
        for d in 0..steps {
            let t = 1.0 - ((d + 1) as f32 / denom);
            let prev_v = level[d];
            level.push(cfg.ambient_base + (prev_v - cfg.ambient_base) * t * t);
        }
        while let Some(cur) = q.pop_front() {
            let d = dist[cur as usize];
            if d >= cfg.ambient_range {
                continue;
            }
            for &prev in &rev[cur as usize] {
                if stamp[prev as usize] != mark {
                    stamp[prev as usize] = mark;
                    dist[prev as usize] = d + 1;
                    let v = level[(d + 1) as usize];
                    if v > peak[prev as usize] {
                        peak[prev as usize] = v;
                    }
                    q.push_back(prev);
                }
            }
        }
    }
    peak
}

fn bake_cell_ambient(world: &World, c: CellId, cell_amb: &[f32], cfg: &BakeConfig) -> [f32; 4] {
    let mut corners = [cfg.ambient_base; 4];
    for (k, slot) in corners.iter_mut().enumerate() {
        let (ring, _) = vertex_ring(world, c, k as u8);
        if ring.is_empty() {
            *slot = cell_amb.get(c as usize).copied().unwrap_or(cfg.ambient_base);
        } else {
            let sum: f32 =
                ring.iter().map(|&(rc, _)| cell_amb.get(rc as usize).copied().unwrap_or(cfg.ambient_base)).sum();
            *slot = sum / (ring.len() as f32);
        }
    }
    corners
}

fn reverse_sight_graph(world: &World) -> Vec<Vec<CellId>> {
    let mut rev = vec![Vec::new(); world.len()];
    for c in 0..world.len() as CellId {
        for e in 0..4u8 {
            let edge = &world.cell(c).edges[e as usize];
            if pass_sight(edge) && (edge.to as usize) < world.len() {
                rev[edge.to as usize].push(c);
            }
        }
    }
    rev
}

fn reverse_bfs_within(rev: &[Vec<CellId>], seeds: &[CellId], max_steps: u32) -> HashSet<CellId> {
    let mut out = HashSet::new();
    let mut q = VecDeque::new();
    for &s in seeds {
        if out.insert(s) {
            q.push_back((s, 0u32));
        }
    }
    while let Some((c, d)) = q.pop_front() {
        if d >= max_steps {
            continue;
        }
        for &p in &rev[c as usize] {
            if out.insert(p) {
                q.push_back((p, d + 1));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::consts::CEIL;
    use manifold_core::{LevelMeta, WorldBuilder};

    #[test]
    fn bake_and_rebake_propagate_across_portals_and_sky() {
        let mut b = WorldBuilder::new();
        let sky_court = b.euclidean_room(2, 2, 0.0, CEIL, mat::COBBLESTONE, mat::CONCRETE, mat::SKY, true, 0);
        let indoor = b.euclidean_room(2, 2, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 0);
        b.link(sky_court.at(1, 0), 0, indoor.at(0, 0), 2, EdgeKind::Arch);
        let mut world = b.finish(LevelMeta::default());

        let cfg = BakeConfig::default();
        let mut baked = bake(&world, &cfg);
        assert!(baked.ambient[sky_court.at(0, 0) as usize][0] > 0.4);
        assert!(baked.lights[indoor.at(0, 0) as usize][0].strength > 0.0);

        world.cell_mut(indoor.at(1, 1)).light = Light::On;
        let dirty = rebake_around(&world, &mut baked, &[indoor.at(1, 1)], &cfg);
        assert!(dirty.contains(&indoor.at(1, 1)));
    }

    #[test]
    fn bake_handles_nan_intensity_and_max_ambient_range() {
        let mut b = WorldBuilder::new();
        let room = b.euclidean_room(2, 2, 0.0, CEIL, mat::WHITE_TILE, mat::PLASTER, mat::CEIL_TILE, false, 1);
        b.cell_mut(room.at(0, 0)).light = Light::On;
        b.cell_mut(room.at(1, 0)).light = Light::Flicker;
        let world = b.finish(LevelMeta::default());

        let cfg = BakeConfig { intensity_on: f32::NAN, ambient_range: u32::MAX, ..Default::default() };
        let baked = bake(&world, &cfg);
        for slots in &baked.lights {
            for l in slots {
                assert!(l.strength.is_finite(), "non-finite strength: {l:?}");
                assert!(l.pos.iter().all(|v| v.is_finite()), "non-finite pos: {l:?}");
            }
        }
        for amb in &baked.ambient {
            assert!(amb.iter().all(|v| v.is_finite()), "non-finite ambient: {amb:?}");
        }
    }
}
