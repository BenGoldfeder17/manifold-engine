//! Diffuse irradiance probe atlas, geometry, material means, update schedule, and GPU trace/blend passes.

use crate::env::F16_SAFE_MAX;
use crate::passes::{PassCtx, SharedBindings};
use crate::shading::{ShadingModel, light_layout_entries, probe_shader_source};
use crate::{DebugView, FrameScene};
use bytemuck::{Pod, Zeroable};
use manifold_assets::{AssetRegistry, bake_pbr_texture_maps, builtin_material_defs};
use manifold_core::gpu::GpuCell;
use manifold_core::world::EdgeKind;
use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};
use std::num::NonZeroU64;
use std::sync::OnceLock;
use std::time::Instant;

pub const PROBES_PER_CELL: u32 = 16;
/// Texels per probe: SH red, SH green, SH blue, visibility 0, visibility 1.
pub const PROBE_TEXELS: u32 = 5;
/// A cell's block in the atlas: probes along x, texel kinds along y.
pub const PROBE_BLOCK_W: u32 = 16;
pub const PROBE_BLOCK_H: u32 = 5;
pub const PROBE_ATLAS_CELLS_PER_ROW: u32 = 512;
pub const PROBE_RAYS: u32 = 8;
/// Probe radiance is stored times this (2^-6), not pre-exposed.
pub const PROBE_SCALE: f32 = 1.0 / 64.0;
pub const PROBE_HYSTERESIS: f32 = 0.97;
/// Updates after which `probe_blend_constant` reaches `PROBE_HYSTERESIS` (33 / 34 >= 0.97 > 32 / 33).
pub const PROBE_RAMP_FULL: u8 = 33;
/// Visibility softness in cells (`EnvUniforms.probe.z`).
pub const PROBE_VIS_SOFTNESS: f32 = 0.08;
/// Highest probe layer above the floor, cells (`EnvUniforms.probe.w`).
pub const PROBE_TOP_CELLS: f32 = 6.0;
/// Lowest layer above the floor and gap below the ceiling or lid, cells.
pub const PROBE_FLOOR_OFFSET: f32 = 0.15;
pub const PROBE_NEAR_MAX: usize = 512;
pub const PROBE_NEAR_DEPTH: u32 = 24;
pub const PROBE_ROUND_ROBIN: usize = 128;
/// Cells per frame the batch uniform can hold (binding 32: 16-byte header + 256 x vec4<u32> cells + 256 x vec4<f32> blends).
pub const PROBE_BATCH_MAX: usize = 1024;
const PROBE_PREV_CELLS_PER_ROW: u32 = 32;
const PROBE_PREV_ROWS: u32 = 32;
const _: () = assert!((PROBE_PREV_CELLS_PER_ROW * PROBE_PREV_ROWS) as usize == PROBE_BATCH_MAX);
/// Side of the procedural bake the material means average.
pub const MATERIAL_MEAN_BAKE_SIZE: u32 = 32;
/// Samples per axis taken from an override layer for its mean.
pub const OVERRIDE_MEAN_SAMPLES: u32 = 64;
/// Maximum reach of a probe ray in cells (matches `PROBE_RAY_REACH` in `probe.wgsl`).
pub const PROBE_RAY_REACH: f32 = 32.0;
/// Sentinel stored in `.a` of `probe_rays` when a probe ray outcome is unknown.
pub const PROBE_DIST_UNKNOWN: f32 = -65_000.0;
/// Maximum back-face fraction for a probe to be considered valid (outside closed geometry).
pub const PROBE_BACKFACE_MAX: f32 = 0.3;

const PROBE_SH_Y0: f32 = 0.282_095;
const PROBE_SH_Y1: f32 = 0.488_603;

const PROBE_TRACE_LIGHT_INDICES: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 7, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29];

/// Two-dimensional `Rgba16Float` atlas layout: `PROBE_BLOCK_W` x `PROBE_BLOCK_H` texels per cell.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeAtlasLayout {
    pub width_cells: u32,
    pub rows: u32,
    pub capacity: u32,
}

impl ProbeAtlasLayout {
    /// Layout for `cells` cells on a device whose `max_texture_dimension_2d` is `max_dim`.
    pub fn for_cells(cells: u32, max_dim: u32) -> Self {
        let per_row = PROBE_ATLAS_CELLS_PER_ROW.min(max_dim / PROBE_BLOCK_W).max(1);
        let width_cells = cells.clamp(1, per_row);
        let max_rows = (max_dim / PROBE_BLOCK_H).max(1);
        let rows = cells.max(1).div_ceil(width_cells).min(max_rows);
        let capacity = cells.min(width_cells.saturating_mul(rows));
        Self { width_cells, rows, capacity }
    }

    /// Texel dimensions: `(width_cells * 16, rows * 5)`.
    pub fn extent(&self) -> (u32, u32) {
        (self.width_cells * PROBE_BLOCK_W, self.rows * PROBE_BLOCK_H)
    }

    /// Byte footprint (`Rgba16Float` = 8 bytes per texel).
    pub fn bytes(&self) -> u64 {
        let (w, h) = self.extent();
        u64::from(w) * u64::from(h) * 8
    }

    /// Atlas texel of `(cell, probe, kind)`; `None` when `cell >= capacity`, `probe >= 16`, or `kind >= 5`.
    pub fn texel(&self, cell: u32, probe: u32, kind: u32) -> Option<(u32, u32)> {
        if cell >= self.capacity || probe >= PROBES_PER_CELL || kind >= PROBE_TEXELS {
            return None;
        }
        Some(((cell % self.width_cells) * PROBE_BLOCK_W + probe, (cell / self.width_cells) * PROBE_BLOCK_H + kind))
    }
}

/// CPU twin of WGSL `probe_pos`: position of `probe` (0..16) in `cell`'s own chart.
#[doc(hidden)]
pub fn probe_position(cell: &GpuCell, probe: u32, top: f32) -> [f32; 3] {
    let ix = probe & 1;
    let iy = (probe >> 1) & 1;
    let layer = (probe >> 2) & 3;
    let x = 0.25 + 0.5 * ix as f32;
    let y = 0.25 + 0.5 * iy as f32;
    let zf = cell.floor[0] + cell.floor[1] * (x - 0.5) + cell.floor[2] * (y - 0.5);
    let zc = cell.ceil[0] + cell.ceil[1] * (x - 0.5) + cell.ceil[2] * (y - 0.5);
    let cap = if top > 0.0 { top } else { PROBE_TOP_CELLS };
    let lo_raw = zf + PROBE_FLOOR_OFFSET;
    let hi_raw = (zc - PROBE_FLOOR_OFFSET).min(zf + cap);
    let (lo, hi) = if hi_raw < lo_raw {
        let mid = 0.5 * (zf + zc);
        (mid, mid)
    } else {
        (lo_raw, hi_raw)
    };
    let z = lo + (hi - lo) * layer as f32 / 3.0;
    [x, y, z]
}

fn hash_u32_twin(a: u32, b: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA6B).rotate_left(13);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

fn hash_f32_twin(a: u32, b: u32) -> f32 {
    (hash_u32_twin(a, b) >> 8) as f32 / 16_777_216.0
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// CPU twin of WGSL `probe_ray_dir`: vertex `ray` (0..8) of a randomly rotated cube.
#[doc(hidden)]
pub fn probe_ray_dir(cell: u32, probe: u32, ray: u32, frame: u32) -> [f32; 3] {
    let c = 0.577_350_27_f32;
    let v = [
        if (ray & 1) != 0 { c } else { -c },
        if (ray & 2) != 0 { c } else { -c },
        if (ray & 4) != 0 { c } else { -c },
    ];
    let s = cell.wrapping_mul(16).wrapping_add(probe);
    let base = frame.wrapping_mul(3);
    let u0 = hash_f32_twin(s, base);
    let u1 = hash_f32_twin(s, base.wrapping_add(1));
    let u2 = hash_f32_twin(s, base.wrapping_add(2));
    let a = (1.0 - u0).max(0.0).sqrt();
    let b = u0.max(0.0).sqrt();
    let p1 = TAU * u1;
    let p2 = TAU * u2;
    let qxyz = [a * p1.sin(), a * p1.cos(), b * p2.sin()];
    let qw = b * p2.cos();
    let c1 = cross3(qxyz, v);
    let t = [2.0 * c1[0], 2.0 * c1[1], 2.0 * c1[2]];
    let c2 = cross3(qxyz, t);
    let d = [v[0] + qw * t[0] + c2[0], v[1] + qw * t[1] + c2[1], v[2] + qw * t[2] + c2[2]];
    let inv_len = 1.0 / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] * inv_len, d[1] * inv_len, d[2] * inv_len]
}

/// CPU twin of L1 SH irradiance evaluation for one colour channel (unscaled `(L00, L1x, L1y, L1z)`).
#[doc(hidden)]
pub fn sh_irradiance(sh: [f32; 4], n: [f32; 3]) -> f32 {
    let e = PI * PROBE_SH_Y0 * sh[0] + (2.0 * PI / 3.0) * PROBE_SH_Y1 * (sh[1] * n[0] + sh[2] * n[1] + sh[3] * n[2]);
    e.max(0.0)
}

fn scrub_signed_f16(v: f32) -> f32 {
    if !v.is_finite() || v.abs() >= 3.0e38 { 0.0 } else { v.clamp(-F16_SAFE_MAX, F16_SAFE_MAX) }
}

/// CPU twin of `fs_probe_blend`'s fold for one probe: the 5 texels before blending, or `None` when
/// no ray is usable (the GPU fragment discards). `rays[r]` is the decoded ray texel `r`.
#[doc(hidden)]
pub fn fold_probe_rays(cell: u32, probe: u32, frame: u32, rays: &[[f32; 4]; 8]) -> Option<[[f32; 4]; 5]> {
    let mut n = 0u32;
    let mut nb = 0u32;
    let mut sh = [[0.0f32; 4]; 3];
    let mut dp = [0.0f32; 3];
    let mut dn = [0.0f32; 3];
    let mut swp = [0.0f32; 3];
    let mut swn = [0.0f32; 3];
    let mut dsum = 0.0f32;

    for (r, &t) in rays.iter().enumerate() {
        if t[3].is_nan() || t[3] <= -60_000.0 {
            continue;
        }
        let d = probe_ray_dir(cell, probe, r as u32, frame);
        n += 1;
        let dist = t[3].abs();
        if t[3] < 0.0 {
            nb += 1;
        }
        let y = [PROBE_SH_Y0, PROBE_SH_Y1 * d[0], PROBE_SH_Y1 * d[1], PROBE_SH_Y1 * d[2]];
        for ch in 0..3 {
            for k in 0..4 {
                sh[ch][k] += y[k] * t[ch];
            }
        }
        for axis in 0..3 {
            let wp = d[axis].max(0.0);
            let wn = (-d[axis]).max(0.0);
            let wp2 = wp * wp;
            let wn2 = wn * wn;
            let wp4 = wp2 * wp2;
            let wn4 = wn2 * wn2;
            dp[axis] += wp4 * dist;
            dn[axis] += wn4 * dist;
            swp[axis] += wp4;
            swn[axis] += wn4;
        }
        dsum += dist;
    }

    if n == 0 {
        return None;
    }

    let nf = n as f32;
    let sh_scale = 4.0 * PI / nf;
    let mut out = [[0.0f32; 4]; 5];
    for ch in 0..3 {
        for k in 0..4 {
            out[ch][k] = scrub_signed_f16(sh[ch][k] * sh_scale);
        }
    }
    let dmean = dsum / nf;
    let mut mp = [dmean; 3];
    let mut mn = [dmean; 3];
    for axis in 0..3 {
        if swp[axis] > 1.0e-4 {
            mp[axis] = dp[axis] / swp[axis];
        }
        if swn[axis] > 1.0e-4 {
            mn[axis] = dn[axis] / swn[axis];
        }
    }
    out[3] = [mp[0], mn[0], mp[1], mn[1]].map(scrub_signed_f16);
    out[4] = [mp[2], mn[2], nb as f32 / nf, 1.0].map(scrub_signed_f16);
    Some(out)
}

/// CPU twin of WGSL `probe_is_valid`.
#[doc(hidden)]
pub fn probe_texels_valid(vis1: [f32; 4]) -> bool {
    vis1[3] > 0.5 && vis1[2] <= PROBE_BACKFACE_MAX
}

fn srgb_eotf(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn builtin_material_means() -> &'static [[f32; 4]; 128] {
    static MEANS: OnceLock<[[f32; 4]; 128]> = OnceLock::new();
    MEANS.get_or_init(|| {
        let mut out = [[0.214f32, 0.214, 0.214, 0.8]; 128];
        let n = (MATERIAL_MEAN_BAKE_SIZE * MATERIAL_MEAN_BAKE_SIZE) as usize;
        let inv = 1.0 / n as f64;
        for def in builtin_material_defs() {
            let id = def.id as usize;
            if id >= 128 {
                continue;
            }
            let maps = bake_pbr_texture_maps(&def, MATERIAL_MEAN_BAKE_SIZE);
            let (mut r, mut g, mut b, mut rough) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..n {
                let o = i * 4;
                r += f64::from(srgb_eotf(maps.albedo_rgba[o] as f32 / 255.0));
                g += f64::from(srgb_eotf(maps.albedo_rgba[o + 1] as f32 / 255.0));
                b += f64::from(srgb_eotf(maps.albedo_rgba[o + 2] as f32 / 255.0));
                rough += f64::from(maps.orm_rgba[o + 1] as f32 / 255.0);
            }
            out[id] = [(r * inv) as f32, (g * inv) as f32, (b * inv) as f32, (rough * inv) as f32];
        }
        out
    })
}

fn square_rgba_side(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let texels = bytes.len() / 4;
    let side = (texels as f64).sqrt().round() as usize;
    if side == 0 || side * side != texels {
        return None;
    }
    Some(side as u32)
}

fn override_mean_slices(albedo: &[u8], orm: &[u8]) -> Option<[f32; 4]> {
    let a_side = square_rgba_side(albedo)?;
    let o_side = square_rgba_side(orm)?;

    let a_step = (a_side / OVERRIDE_MEAN_SAMPLES).max(1) as usize;
    let a_stride = a_side as usize;
    let (mut r, mut g, mut b, mut a_count) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let mut y = 0usize;
    while y < a_stride {
        let mut x = 0usize;
        while x < a_stride {
            let o = (y * a_stride + x) * 4;
            r += f64::from(srgb_eotf(albedo[o] as f32 / 255.0));
            g += f64::from(srgb_eotf(albedo[o + 1] as f32 / 255.0));
            b += f64::from(srgb_eotf(albedo[o + 2] as f32 / 255.0));
            a_count += 1;
            x += a_step;
        }
        y += a_step;
    }

    let o_step = (o_side / OVERRIDE_MEAN_SAMPLES).max(1) as usize;
    let o_stride = o_side as usize;
    let (mut rough, mut o_count) = (0.0f64, 0usize);
    let mut y = 0usize;
    while y < o_stride {
        let mut x = 0usize;
        while x < o_stride {
            let o = (y * o_stride + x) * 4;
            rough += f64::from(orm[o + 1] as f32 / 255.0);
            o_count += 1;
            x += o_step;
        }
        y += o_step;
    }

    if a_count == 0 || o_count == 0 {
        return None;
    }
    let inv_a = 1.0 / a_count as f64;
    let inv_o = 1.0 / o_count as f64;
    Some([
        (r * inv_a) as f32,
        (g * inv_a) as f32,
        (b * inv_a) as f32,
        (rough * inv_o) as f32,
    ])
}

/// Mean linear base colour (rgb, exact sRGB EOTF) and mean roughness (a) per cell material id
/// 0..=255: the `CustomPbrSlots.mean` table the probe pass shades its hits with.
pub fn material_means(assets: &AssetRegistry) -> [[f32; 4]; 256] {
    let builtin = builtin_material_means();
    let mut out = [[0.0f32; 4]; 256];
    for (id, slot_out) in out.iter_mut().enumerate().take(255) {
        let base_mean = builtin[id.min(127)];
        let slot = assets.custom_pbr_slots[id];
        *slot_out = if slot != u32::MAX {
            assets
                .custom_pbr_layer_slices(slot)
                .and_then(|(albedo, _normal, orm, _side)| override_mean_slices(albedo, orm))
                .unwrap_or(base_mean)
        } else {
            base_mean
        };
    }
    out[255] = [0.0; 4];
    out
}

/// Blend constant `C` of a cell folded `updates` times before (`new = ray * (1 - C) + old * C`).
pub fn probe_blend_constant(updates: u8) -> f32 {
    (f32::from(updates) / (f32::from(updates) + 1.0)).min(PROBE_HYSTERESIS)
}

/// Contiguous slice of a [`ProbeBatchPlan`] sharing one temporal blend constant.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeBlendGroup {
    pub first: u32,
    pub count: u32,
    pub blend: f32,
}

/// Ordered cells and blend groups selected for one probe update frame.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProbeBatchPlan {
    pub cells: Vec<u32>,
    pub groups: Vec<ProbeBlendGroup>,
    pub rr_first: u32,
    /// The cache is still filling here (a near cell has had fewer than `PROBE_RAMP_FULL` folds, or
    /// a planned cell none): `PhysicalOptions::probe_interval` does not skip frames yet.
    pub warming: bool,
}

/// Per-frame cell update scheduler: BFS near camera over sight-passable uploaded links plus round robin.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct ProbeSchedule {
    links: Vec<[u32; 4]>,
    updates: Vec<u8>,
    rr_next: u32,
    stamp: Vec<u32>,
    stamp_now: u32,
    generation: u64,
    folded_since_reset: bool,
}

impl ProbeSchedule {
    /// New level: links from the cells, every count 0, round robin from cell 0, generation + 1.
    pub fn reset(&mut self, cells: &[GpuCell]) {
        let len = cells.len();
        self.links.clear();
        self.links.reserve(len);
        for c in cells {
            let mut adj = [u32::MAX; 4];
            for e in 0..4 {
                let to = c.e_to[e];
                let kind = (c.e_info[e] >> 8) & 0xFF;
                let passable = kind != EdgeKind::Wall as u32 && kind != EdgeKind::Exit as u32;
                if to != u32::MAX && (to as usize) < len && passable {
                    adj[e] = to;
                }
            }
            self.links.push(adj);
        }
        self.updates = vec![0u8; len];
        self.stamp = vec![0u32; len];
        self.stamp_now = 0;
        self.rr_next = 0;
        self.generation = self.generation.wrapping_add(1);
        self.folded_since_reset = false;
    }

    pub fn cell_count(&self) -> u32 {
        self.updates.len() as u32
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn folded_since_reset(&self) -> bool {
        self.folded_since_reset
    }

    pub fn updated_cells(&self) -> u32 {
        self.updates.iter().filter(|&&u| u > 0).count() as u32
    }

    /// Number of folds committed for `cell` (0 for an unknown cell).
    pub fn updates(&self, cell: u32) -> u8 {
        self.updates.get(cell as usize).copied().unwrap_or(0)
    }

    /// This frame's cells: near cells first, then the round-robin slice; only cells `< capacity`.
    pub fn plan(&mut self, camera_cell: u32, capacity: u32) -> ProbeBatchPlan {
        self.plan_with(camera_cell, capacity, PROBE_NEAR_MAX, PROBE_ROUND_ROBIN)
    }

    /// [`ProbeSchedule::plan`] with its own limits: at most `near_max` cells from the walk outward
    /// from the camera and `rr_max` round-robin cells (`RenderConfig::physical` budgets). Both 0
    /// gives an empty plan and leaves the round-robin position alone.
    pub fn plan_with(&mut self, camera_cell: u32, capacity: u32, near_max: usize, rr_max: usize) -> ProbeBatchPlan {
        let len = self.links.len();
        if len == 0 || (near_max == 0 && rr_max == 0) {
            return ProbeBatchPlan::default();
        }
        self.stamp_now = self.stamp_now.wrapping_add(1);
        if self.stamp_now == 0 {
            self.stamp.fill(0);
            self.stamp_now = 1;
        }
        let mark = self.stamp_now;

        let mut cells = Vec::with_capacity(near_max + rr_max);
        if (camera_cell as usize) < len && near_max > 0 {
            let mut queue = VecDeque::with_capacity(near_max);
            self.stamp[camera_cell as usize] = mark;
            queue.push_back((camera_cell, 0u32));
            let mut enqueued = 1usize;
            while let Some((c, depth)) = queue.pop_front() {
                if c < capacity {
                    cells.push(c);
                }
                if depth < PROBE_NEAR_DEPTH && enqueued < near_max {
                    for next in self.links[c as usize] {
                        if next != u32::MAX && self.stamp[next as usize] != mark {
                            self.stamp[next as usize] = mark;
                            queue.push_back((next, depth + 1));
                            enqueued += 1;
                            if enqueued >= near_max {
                                break;
                            }
                        }
                    }
                }
            }
        }

        let near_count = cells.len();
        let len_u32 = len as u32;
        let rr_first = self.rr_next % len_u32;
        let mut rr_added = 0usize;
        let mut examined = 0u32;
        while rr_added < rr_max && examined < len_u32 {
            let c = (rr_first + examined) % len_u32;
            examined += 1;
            if c < capacity && self.stamp[c as usize] != mark {
                self.stamp[c as usize] = mark;
                cells.push(c);
                rr_added += 1;
            }
        }
        self.rr_next = (rr_first + examined) % len_u32;

        cells.truncate(PROBE_BATCH_MAX);
        // Still filling: a near cell below the full blend ramp, or any planned cell never folded.
        let warming = cells.iter().enumerate().any(|(i, &c)| {
            let u = self.updates[c as usize];
            u == 0 || (i < near_count && u < PROBE_RAMP_FULL)
        });
        cells.sort_by_key(|&c| self.updates[c as usize]);

        let mut groups = Vec::new();
        let mut i = 0usize;
        while i < cells.len() {
            let u = self.updates[cells[i] as usize];
            let first = i;
            while i < cells.len() && self.updates[cells[i] as usize] == u {
                i += 1;
            }
            groups.push(ProbeBlendGroup {
                first: first as u32,
                count: (i - first) as u32,
                blend: probe_blend_constant(u),
            });
        }
        ProbeBatchPlan { cells, groups, rr_first, warming }
    }

    /// After the cells of `plan` were folded: count each one (saturating at `PROBE_RAMP_FULL`).
    pub fn commit(&mut self, plan: &ProbeBatchPlan) {
        let mut any = false;
        for &c in &plan.cells {
            if let Some(slot) = self.updates.get_mut(c as usize) {
                *slot = slot.saturating_add(1).min(PROBE_RAMP_FULL);
                any = true;
            }
        }
        if any {
            self.folded_since_reset = true;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ProbeBatchUniform {
    info: [u32; 4],
    cells: [[u32; 4]; 256],
    blends: [[f32; 4]; 256],
}

const _: () = assert!(std::mem::size_of::<ProbeBatchUniform>() == 8208);

struct ProbeAtlas {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    layout: ProbeAtlasLayout,
    generation: u64,
    cells: u32,
}

struct ProbeRays {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

struct ProbePrev {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

struct ProbePipelines {
    trace_bgl: wgpu::BindGroupLayout,
    trace_pipe: wgpu::RenderPipeline,
    snapshot_bgl: wgpu::BindGroupLayout,
    snapshot_pipe: wgpu::RenderPipeline,
    blend_bgl: wgpu::BindGroupLayout,
    blend_pipe: wgpu::RenderPipeline,
}

/// CPU readback of the probe atlas (`manifold-probe-atlas`).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct ProbeAtlasReadback {
    pub layout: ProbeAtlasLayout,
    pub texels: Vec<[f32; 4]>,
}

impl ProbeAtlasReadback {
    pub fn probe(&self, cell: u32, probe: u32) -> [[f32; 4]; 5] {
        let (w, _) = self.layout.extent();
        let mut out = [[0.0f32; 4]; 5];
        for (k, slot) in out.iter_mut().enumerate() {
            if let Some((x, y)) = self.layout.texel(cell, probe, k as u32) {
                *slot = self.texels[(y * w + x) as usize];
            }
        }
        out
    }
}

/// CPU readback of the last probe trace pass (`probe_rays`).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct ProbeRaysReadback {
    pub frame: u32,
    pub cells: Vec<u32>,
    pub texels: Vec<[f32; 4]>,
}

impl ProbeRaysReadback {
    pub fn ray(&self, batch_index: usize, probe: u32, ray: u32) -> [f32; 4] {
        let stride = (PROBES_PER_CELL * PROBE_RAYS) as usize;
        self.texels[batch_index * stride + (probe * PROBE_RAYS + ray) as usize]
    }

    pub fn batch_index(&self, cell: u32) -> Option<usize> {
        self.cells.iter().position(|&c| c == cell)
    }
}

/// Snapshot of the renderer's probe atlas and last batch state.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct ProbeStats {
    pub cells: u32,
    pub capacity: u32,
    pub width_cells: u32,
    pub atlas_bytes: u64,
    pub last_batch: Vec<u32>,
    pub last_frame: u32,
    pub updated_cells: u32,
    pub valid: bool,
}

pub(crate) struct Probes {
    dummy_tex: wgpu::Texture,
    dummy_view: wgpu::TextureView,
    atlas: Option<ProbeAtlas>,
    rays: Option<ProbeRays>,
    prev: Option<ProbePrev>,
    batch_buf: Option<wgpu::Buffer>,
    pipelines: Option<ProbePipelines>,
    max_dim: u32,
    schedule: ProbeSchedule,
    last_plan: ProbeBatchPlan,
    last_frame: Option<u32>,
    last_rr_first: u32,
    warned_capacity: bool,
    updates_enabled: bool,
    /// Frames left before the next probe trace (`PhysicalOptions::probe_interval`).
    interval_wait: u32,
}

impl Probes {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-probe-atlas"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let max_dim = device.limits().max_texture_dimension_2d;
        Self {
            dummy_tex,
            dummy_view,
            atlas: None,
            rays: None,
            prev: None,
            batch_buf: None,
            pipelines: None,
            max_dim,
            schedule: ProbeSchedule::default(),
            last_plan: ProbeBatchPlan::default(),
            last_frame: None,
            last_rr_first: 0,
            warned_capacity: false,
            updates_enabled: true,
            interval_wait: 0,
        }
    }

    pub(crate) fn atlas_view(&self) -> &wgpu::TextureView {
        self.atlas.as_ref().map_or(&self.dummy_view, |a| &a.view)
    }

    /// Called by `Renderer::upload_cells` with the uploaded cells (empty = no level).
    pub(crate) fn cells_uploaded(&mut self, cells: &[GpuCell]) {
        self.schedule.reset(cells);
        self.atlas = None;
        self.last_plan = ProbeBatchPlan::default();
        self.interval_wait = 0;
        self.last_frame = None;
        self.last_rr_first = 0;
    }

    /// `EnvUniforms` bytes 240-271 for `env.rs` `probe_block`.
    pub(crate) fn env_block(&self) -> ([f32; 4], [u32; 4]) {
        let layout = self
            .atlas
            .as_ref()
            .map_or_else(|| ProbeAtlasLayout::for_cells(self.schedule.cell_count(), self.max_dim), |a| a.layout);
        (
            [PROBE_SCALE, PROBE_HYSTERESIS, PROBE_VIS_SOFTNESS, PROBE_TOP_CELLS],
            [
                layout.width_cells,
                layout.capacity,
                self.last_rr_first,
                u32::from(self.schedule.folded_since_reset()),
            ],
        )
    }

    pub(crate) fn encode(&mut self, ctx: &mut PassCtx<'_>, shared: &SharedBindings<'_>) {
        if ctx.shading != ShadingModel::Physical
            || self.pipelines.is_none()
            || self.schedule.cell_count() == 0
            || ctx.config.debug_view == DebugView::WalkCost
        {
            return;
        }
        let cell_count = self.schedule.cell_count();
        let generation = self.schedule.generation();
        if self.atlas.as_ref().is_none_or(|a| a.generation != generation || a.cells != cell_count) {
            let layout = ProbeAtlasLayout::for_cells(cell_count, self.max_dim);
            if layout.capacity < cell_count && !self.warned_capacity {
                self.warned_capacity = true;
                eprintln!(
                    "manifold-render: warning: {} cell(s) have no probes: the probe atlas holds {} \
                     (device max_texture_dimension_2d {}) (warned once)",
                    cell_count - layout.capacity,
                    layout.capacity,
                    self.max_dim,
                );
            }
            let (w, h) = layout.extent();
            let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("manifold-probe-atlas"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.atlas = Some(ProbeAtlas { tex, view, layout, generation, cells: cell_count });
        }
        if self.rays.is_none() {
            let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("manifold-probe-rays"),
                size: wgpu::Extent3d {
                    width: PROBES_PER_CELL * PROBE_RAYS,
                    height: PROBE_BATCH_MAX as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.rays = Some(ProbeRays { tex, view });
        }
        if self.prev.is_none() {
            let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("manifold-probe-prev"),
                size: wgpu::Extent3d {
                    width: PROBE_PREV_CELLS_PER_ROW * PROBE_BLOCK_W,
                    height: PROBE_PREV_ROWS * PROBE_BLOCK_H,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.prev = Some(ProbePrev { tex, view });
        }
        if self.batch_buf.is_none() {
            let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("manifold-probe-batch"),
                size: std::mem::size_of::<ProbeBatchUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.batch_buf = Some(buf);
        }

        let options = ctx.config.physical;
        let (near_max, rr_max) = options.probe_budget();
        // A shorter interval set at run time applies at once, not after the old wait.
        self.interval_wait = self.interval_wait.min(options.probe_interval_frames() - 1);
        // The camera stands in a cell the cache has not filled (it moved there without a scene
        // reset, e.g. a teleport): the last plan's `warming` describes where it was, so trace now.
        let cam = ctx.camera.cell;
        let camera_cold = cam < self.schedule.cell_count()
            && self.atlas.as_ref().is_some_and(|a| cam < a.layout.capacity)
            && self.schedule.updates(cam) < PROBE_RAMP_FULL;
        // A frame between two traces of `probe_interval`: reuse the cache. Never while it fills.
        let interval_skip = self.interval_wait > 0 && !self.last_plan.warming && !ctx.scene_reset && !camera_cold;
        if interval_skip {
            self.interval_wait -= 1;
        }
        if !self.updates_enabled || interval_skip || near_max + rr_max == 0 {
            let (probe, probe_grid) = self.env_block();
            let mut env_bytes = [0u8; 32];
            env_bytes[..16].copy_from_slice(bytemuck::bytes_of(&probe));
            env_bytes[16..].copy_from_slice(bytemuck::bytes_of(&probe_grid));
            ctx.queue.write_buffer(ctx.env.buffer(), 240, &env_bytes);
            return;
        }

        let atlas = self.atlas.as_ref().unwrap();
        let layout = atlas.layout;
        let plan = self.schedule.plan_with(ctx.camera.cell, layout.capacity, near_max, rr_max);
        self.interval_wait = options.probe_interval_frames() - 1;
        if plan.cells.is_empty() {
            self.last_plan = plan;
            return;
        }

        let (aw, ah) = layout.extent();
        let mut uniform = ProbeBatchUniform::zeroed();
        uniform.info = [plan.cells.len() as u32, aw, ah, 0];
        for (i, &cell_id) in plan.cells.iter().enumerate() {
            uniform.cells[i >> 2][i & 3] = cell_id;
        }
        for g in &plan.groups {
            for b in g.first..g.first + g.count {
                let idx = b as usize;
                uniform.blends[idx >> 2][idx & 3] = g.blend;
            }
        }
        let batch_buf = self.batch_buf.as_ref().unwrap();
        ctx.queue.write_buffer(batch_buf, 0, bytemuck::bytes_of(&uniform));

        let pipes = self.pipelines.as_ref().unwrap();
        let rays = self.rays.as_ref().unwrap();
        let trace_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-probe-trace-bg"),
            layout: &pipes.trace_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: shared.cells.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: shared.sprites.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(shared.sprite_atlas) },
                wgpu::BindGroupEntry { binding: 4, resource: shared.mesh_nodes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: shared.mesh_tris.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: shared.mesh_insts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(shared.mesh_tex) },
                wgpu::BindGroupEntry { binding: 15, resource: shared.dyn_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: shared.custom_pbr_slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::Sampler(shared.mesh_sampler) },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: wgpu::BindingResource::TextureView(shared.mesh_tex_large),
                },
                wgpu::BindGroupEntry { binding: 20, resource: ctx.env.buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::TextureView(shared.blue_noise) },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: wgpu::BindingResource::TextureView(shared.mesh_tex_huge),
                },
                wgpu::BindGroupEntry { binding: 23, resource: shared.mesh_materials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 24, resource: wgpu::BindingResource::TextureView(shared.env_map) },
                wgpu::BindGroupEntry { binding: 25, resource: wgpu::BindingResource::Sampler(shared.env_sampler) },
                wgpu::BindGroupEntry { binding: 26, resource: wgpu::BindingResource::TextureView(&atlas.view) },
                wgpu::BindGroupEntry { binding: 27, resource: shared.light_profiles.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 29, resource: wgpu::BindingResource::TextureView(shared.cell_runs) },
                wgpu::BindGroupEntry { binding: 32, resource: batch_buf.as_entire_binding() },
            ],
        });

        let trace_w = PROBES_PER_CELL * PROBE_RAYS;
        let trace_h = plan.cells.len() as u32;
        {
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-probe-trace"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &rays.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, trace_w as f32, trace_h as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, trace_w, trace_h);
            pass.set_pipeline(&pipes.trace_pipe);
            pass.set_bind_group(0, &trace_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        let prev = self.prev.as_ref().unwrap();
        let batch_count = plan.cells.len() as u32;
        let snapshot_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-probe-snapshot-bg"),
            layout: &pipes.snapshot_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 26, resource: wgpu::BindingResource::TextureView(&atlas.view) },
                wgpu::BindGroupEntry { binding: 32, resource: batch_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-probe-snapshot"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &prev.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.snapshot_pipe);
            pass.set_bind_group(0, &snapshot_bg, &[]);
            pass.draw(0..6, 0..batch_count);
        }

        let blend_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("manifold-probe-blend-bg"),
            layout: &pipes.blend_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 32, resource: batch_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 33, resource: wgpu::BindingResource::TextureView(&rays.view) },
                wgpu::BindGroupEntry { binding: 34, resource: wgpu::BindingResource::TextureView(&prev.view) },
            ],
        });
        {
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("manifold-probe-blend"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &atlas.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipes.blend_pipe);
            pass.set_bind_group(0, &blend_bg, &[]);
            pass.draw(0..6, 0..batch_count);
        }

        self.schedule.commit(&plan);
        self.last_rr_first = plan.rr_first;
        self.last_plan = plan;
        self.last_frame = Some(ctx.frame_index);

        let (probe, probe_grid) = self.env_block();
        let mut env_bytes = [0u8; 32];
        env_bytes[..16].copy_from_slice(bytemuck::bytes_of(&probe));
        env_bytes[16..].copy_from_slice(bytemuck::bytes_of(&probe_grid));
        ctx.queue.write_buffer(ctx.env.buffer(), 240, &env_bytes);
    }

    pub(crate) fn create_pipelines(&mut self, device: &wgpu::Device) -> (f64, f64) {
        let t0 = Instant::now();
        let src = probe_shader_source();
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("manifold-probe-wgsl"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let t1 = Instant::now();

        let mut trace_entries: Vec<wgpu::BindGroupLayoutEntry> = light_layout_entries(ShadingModel::Physical)
            .into_iter()
            .filter(|e| PROBE_TRACE_LIGHT_INDICES.contains(&e.binding))
            .collect();
        trace_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 32,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(std::mem::size_of::<ProbeBatchUniform>() as u64),
            },
            count: None,
        });
        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-probe-trace-bgl"),
            entries: &trace_entries,
        });
        let trace_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-probe-trace-pl"),
            bind_group_layouts: &[Some(&trace_bgl)],
            immediate_size: 0,
        });
        let trace_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-probe-trace-pipe"),
            layout: Some(&trace_pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_probe_trace"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_probe_trace"),
                compilation_options: Default::default(),
                targets: &[Some(crate::color_target(wgpu::TextureFormat::Rgba16Float))],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let snapshot_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-probe-snapshot-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 26,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 32,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<ProbeBatchUniform>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let snapshot_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-probe-snapshot-pl"),
            bind_group_layouts: &[Some(&snapshot_bgl)],
            immediate_size: 0,
        });
        let snapshot_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-probe-snapshot-pipe"),
            layout: Some(&snapshot_pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_probe_snapshot"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_probe_snapshot"),
                compilation_options: Default::default(),
                targets: &[Some(crate::color_target(wgpu::TextureFormat::Rgba16Float))],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let blend_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("manifold-probe-blend-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 32,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<ProbeBatchUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 33,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 34,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let blend_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("manifold-probe-blend-pl"),
            bind_group_layouts: &[Some(&blend_bgl)],
            immediate_size: 0,
        });
        let blend_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("manifold-probe-blend-pipe"),
            layout: Some(&blend_pl),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_probe_blend"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_probe_blend"),
                compilation_options: Default::default(),
                targets: &[Some(crate::color_target(wgpu::TextureFormat::Rgba16Float))],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let t2 = Instant::now();

        self.pipelines =
            Some(ProbePipelines { trace_bgl, trace_pipe, snapshot_bgl, snapshot_pipe, blend_bgl, blend_pipe });
        ((t1 - t0).as_secs_f64() * 1000.0, (t2 - t1).as_secs_f64() * 1000.0)
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        let mut out = Vec::with_capacity(4);
        let atlas_tex = self.atlas.as_ref().map_or(&self.dummy_tex, |a| &a.tex);
        out.push(("manifold-probe-atlas", crate::memory::texture_bytes(atlas_tex)));
        if let Some(ref rays) = self.rays {
            out.push(("manifold-probe-rays", crate::memory::texture_bytes(&rays.tex)));
        }
        if let Some(ref prev) = self.prev {
            out.push(("manifold-probe-prev", crate::memory::texture_bytes(&prev.tex)));
        }
        if let Some(ref batch) = self.batch_buf {
            out.push(("manifold-probe-batch", batch.size()));
        }
        out
    }
}

impl crate::Renderer {
    /// Read back the last probe trace pass's rays (`None` in stylised mode or before the first trace).
    /// Blocks until the GPU readback finishes.
    #[doc(hidden)]
    pub fn read_probe_rays(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<ProbeRaysReadback> {
        let frame = self.probes.last_frame?;
        let rays = self.probes.rays.as_ref()?;
        let h = self.probes.last_plan.cells.len() as u32;
        if h == 0 {
            return None;
        }
        let w = PROBES_PER_CELL * PROBE_RAYS;
        let raw = crate::readback::read_texture(device, queue, &rays.tex, w, h, 8);
        let f16_at = |o: usize| crate::readback::f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]));
        let n = (w * h) as usize;
        let texels = (0..n)
            .map(|i| {
                let o = i * 8;
                [f16_at(o), f16_at(o + 2), f16_at(o + 4), f16_at(o + 6)]
            })
            .collect();
        Some(ProbeRaysReadback { frame, cells: self.probes.last_plan.cells.clone(), texels })
    }

    /// Read back the probe atlas as the GPU holds it (`None` in stylised mode, before the first
    /// physical frame, or after a level upload until the next physical frame allocates it).
    /// Blocks until the GPU readback finishes.
    #[doc(hidden)]
    pub fn read_probe_atlas(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<ProbeAtlasReadback> {
        let atlas = self.probes.atlas.as_ref()?;
        let (w, h) = atlas.layout.extent();
        let raw = crate::readback::read_texture(device, queue, &atlas.tex, w, h, 8);
        let f16_at = |o: usize| crate::readback::f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]));
        let n = (w * h) as usize;
        let texels = (0..n)
            .map(|i| {
                let o = i * 8;
                [f16_at(o), f16_at(o + 2), f16_at(o + 4), f16_at(o + 6)]
            })
            .collect();
        Some(ProbeAtlasReadback { layout: atlas.layout, texels })
    }

    /// Blends folded into `cell` since the last level upload (saturates at `PROBE_RAMP_FULL`).
    #[doc(hidden)]
    pub fn probe_updates(&self, cell: u32) -> u8 {
        self.probes.schedule.updates(cell)
    }

    /// Snapshot of the probe atlas dimensions, capacity, and last batch state.
    #[doc(hidden)]
    pub fn probe_stats(&self) -> ProbeStats {
        let (capacity, width_cells, atlas_bytes) = if let Some(ref a) = self.probes.atlas {
            (a.layout.capacity, a.layout.width_cells, crate::memory::texture_bytes(&a.tex))
        } else {
            (0, 0, 0)
        };
        ProbeStats {
            cells: self.probes.schedule.cell_count(),
            capacity,
            width_cells,
            atlas_bytes,
            last_batch: self.probes.last_plan.cells.clone(),
            last_frame: self.probes.last_frame.unwrap_or(0),
            updated_cells: self.probes.schedule.updated_cells(),
            valid: self.probes.schedule.folded_since_reset(),
        }
    }

    /// Test and tuning hook: `false` stops the probe hook from tracing and blending (the atlas
    /// keeps its contents; after a level upload it is re-created empty, so lookups use the fill).
    /// Default `true`. No effect in stylised mode.
    #[doc(hidden)]
    pub fn set_probe_updates(&mut self, on: bool) {
        self.probes.updates_enabled = on;
    }

    /// Physical mode: render `frames` frames of `scene` into a scratch target, each submitted, so
    /// the probe cache (and lighting histories) converge before a capture. The first frame uses
    /// `scene.reset_history`, later ones `false`. Returns the frames rendered: `0` in stylised mode
    /// or when physical pipelines are not prepared (no work is done).
    pub fn warm_up_lighting(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &FrameScene<'_>,
        frames: u32,
    ) -> u32 {
        if self.config.shading != ShadingModel::Physical || self.physical.is_none() || frames == 0 {
            return 0;
        }
        let w = self.config.output_size.0.max(1);
        let h = self.config.output_size.1.max(1);
        let scratch = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-warmup-scratch"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = scratch.create_view(&wgpu::TextureViewDescriptor::default());
        for i in 0..frames {
            let frame_scene = FrameScene {
                world: scene.world,
                camera: scene.camera,
                flashlight: scene.flashlight,
                sprites: scene.sprites,
                meshes: scene.meshes,
                dynamic_lights: scene.dynamic_lights,
                sky: scene.sky,
                fog_color: scene.fog_color,
                fog_density: scene.fog_density,
                light_color: scene.light_color,
                time_secs: scene.time_secs,
                post: scene.post,
                hud: scene.hud,
                hud_overlay_rgba: scene.hud_overlay_rgba,
                hud_overlay_revision: scene.hud_overlay_revision,
                hud_overlay_dirty: scene.hud_overlay_dirty,
                reset_history: if i == 0 { scene.reset_history } else { false },
                view_player: scene.view_player,
            };
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("manifold-warmup") });
            self.render_frame(device, queue, &mut enc, &view, &frame_scene);
            queue.submit([enc.finish()]);
        }
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::readback::f16_to_f32;

    /// CPU twin of WGSL `round_f16_rne_scalar` in `probe.wgsl`.
    fn round_f16_rne_scalar(x: f32) -> f32 {
        if x.abs() < (1.0 / 16384.0) {
            return (x * 16_777_216.0).round_ties_even() * (1.0 / 16_777_216.0);
        }
        let b = x.to_bits();
        let sign = b & 0x8000_0000;
        let mag = b & 0x7FFF_FFFF;
        let bias = 0x0FFF + ((mag >> 13) & 1);
        let rmag = (mag + bias) & 0xFFFF_E000;
        f32::from_bits(sign | rmag)
    }

    #[test]
    fn round_f16_rne_is_exact_across_all_finite_binary16() {
        // Every finite binary16 value (positive & negative, subnormal & normal) is a fixed point.
        for bits in 0u16..0x7C00 {
            for sign in [0u16, 0x8000] {
                let v = f16_to_f32(bits | sign);
                assert_eq!(round_f16_rne_scalar(v), v, "fixed point failed for f16 0x{:04x} ({v})", bits | sign);
            }
        }

        // Every consecutive pair (a, b) with b <= F16_SAFE_MAX:
        // midpoint rounds to the even bit pattern; just below -> a; just above -> b.
        for bits in 0u16..0x7BFF {
            let a = f16_to_f32(bits);
            let b = f16_to_f32(bits + 1);
            if b > F16_SAFE_MAX {
                break;
            }
            let mid = 0.5 * (a + b);
            let even = if (bits & 1) == 0 { a } else { b };
            let below = f32::from_bits(mid.to_bits() - 1);
            let above = f32::from_bits(mid.to_bits() + 1);

            assert_eq!(round_f16_rne_scalar(mid), even, "tie failed at 0x{bits:04x} ({a}..{b})");
            assert_eq!(round_f16_rne_scalar(-mid), -even, "neg tie failed at 0x{bits:04x}");
            assert_eq!(round_f16_rne_scalar(below), a, "below mid failed at 0x{bits:04x}");
            assert_eq!(round_f16_rne_scalar(-below), -a, "neg below mid failed at 0x{bits:04x}");
            assert_eq!(round_f16_rne_scalar(above), b, "above mid failed at 0x{bits:04x}");
            assert_eq!(round_f16_rne_scalar(-above), -b, "neg above mid failed at 0x{bits:04x}");
        }

        // Boundary check at ±F16_SAFE_MAX stays finite and within binary16 max (65504).
        for v in [F16_SAFE_MAX, -F16_SAFE_MAX] {
            let r = round_f16_rne_scalar(v);
            assert!(r.is_finite() && r.abs() <= 65_504.0, "out of f16 range: {r}");
        }
    }
}
