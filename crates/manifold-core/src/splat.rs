//! Floor splats: up to two extra floor materials per cell, weighted at the cell's four corners
//! and mixed with an irregular, noise-broken border ([`FloorSplat`], `Cell::floor_splat`), and
//! the query for the floor material drawn at a point ([`Cell::floor_material_weights`]).
//!
//! Everything here is the CPU twin of the WGSL `cell_floor_layers` (`light_surface.wgsl` in
//! `manifold-render`), computed from the same packed words the shader reads.

use crate::gpu::{GpuCell, unpack_uv_origin};
use crate::world::Cell;
use serde::{Deserialize, Serialize};

/// Noise seeds of the two splat layers (WGSL `SPLAT_SEED_A` / `SPLAT_SEED_B`).
const SEEDS: [u32; 2] = [0x0053_504C, 0x0053_504D];

fn default_sharpness() -> f32 {
    FloorSplat::DEFAULT_SHARPNESS
}

fn default_noise() -> f32 {
    FloorSplat::DEFAULT_NOISE
}

/// Up to two extra floor materials of a cell, each with a weight at the cell's four corners
/// (`Cell::floor_splat`). Corner order is the engine's: `0 = SE (1, 0)`, `1 = NE (1, 1)`,
/// `2 = NW (0, 1)`, `3 = SW (0, 0)`; weight 255 = wholly that material at the corner, 0 = none.
///
/// A layer's weight at a floor point is the bilinear mix of its corner weights, moved by a noise
/// on the patch's continuous texture space (`Cell::uv_origin`) and sharpened: the material shows
/// where the result is above one half, so its border follows the corner field instead of the
/// cell grid, and is irregular. Layer 0 lies over the cell's `floor_mat` and layer 1 over both:
/// with layer weights `a` and `b` the floor is `(1 - a)(1 - b)` `floor_mat`, `a (1 - b)`
/// `mats[0]` and `b` `mats[1]`. Neighbouring cells that give a shared corner the same weight
/// meet without a jump. A layer whose four weights are 0 is unused.
///
/// A cell with a valid splat ignores its `floor_blend`. Only the look changes: physics and
/// footsteps use `floor_mat` (ask [`Cell::floor_material_at`] for the drawn material).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FloorSplat {
    pub mats: [u8; 2],
    pub weights: [[u8; 4]; 2],
    /// `0..=1`: 0 = a soft mix across the whole cell, 1 = a hard border (stored in 1/255 steps).
    #[serde(default = "default_sharpness")]
    pub sharpness: f32,
    /// `0..=1`: how far the noise moves the border, 0 = a smooth border (stored in 1/63 steps).
    #[serde(default = "default_noise")]
    pub noise: f32,
}

impl FloorSplat {
    pub const DEFAULT_SHARPNESS: f32 = 0.8;
    pub const DEFAULT_NOISE: f32 = 0.6;

    /// One layer of material `mat` with the given corner weights and the default border.
    pub fn new(mat: u8, weights: [u8; 4]) -> Self {
        Self {
            mats: [mat, 0],
            weights: [weights, [0; 4]],
            sharpness: Self::DEFAULT_SHARPNESS,
            noise: Self::DEFAULT_NOISE,
        }
    }

    /// The same splat with a second layer of `mat` on top.
    pub fn with_second(mut self, mat: u8, weights: [u8; 4]) -> Self {
        self.mats[1] = mat;
        self.weights[1] = weights;
        self
    }

    /// The same splat with another border: `sharpness` and `noise`, both `0..=1`.
    pub fn with_border(mut self, sharpness: f32, noise: f32) -> Self {
        self.sharpness = sharpness;
        self.noise = noise;
        self
    }

    /// `Err` for a `sharpness` or `noise` that is not finite or outside `0..=1`.
    pub fn check(&self) -> Result<(), String> {
        for (name, v) in [("sharpness", self.sharpness), ("noise", self.noise)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("floor splat: {name} {v} is outside 0..=1"));
            }
        }
        Ok(())
    }

    /// True when layer `k` has a non-zero corner weight.
    pub fn layer_used(&self, k: usize) -> bool {
        self.weights[k] != [0; 4]
    }

    /// `GpuCell::floor_blend[0..3]` of a valid splat (see [`GpuCell::floor_blend`]).
    pub(crate) fn pack(&self) -> [u32; 3] {
        let sharp = (self.sharpness.clamp(0.0, 1.0) * 255.0).round() as u32;
        let noise = (self.noise.clamp(0.0, 1.0) * 63.0).round() as u32;
        [
            self.mats[0] as u32 | 0x300 | (noise << 10) | (sharp << 16) | ((self.mats[1] as u32) << 24),
            u32::from_le_bytes(self.weights[0]),
            u32::from_le_bytes(self.weights[1]),
        ]
    }
}

/// `GpuCell::floor_blend[0..3]` of `cell`: its splat when that passes its check, else its floor
/// blend when that passes its check, else zeros.
pub(crate) fn floor_words(cell: &Cell) -> [u32; 3] {
    if let Some(s) = cell.floor_splat.filter(|s| s.check().is_ok()) {
        return s.pack();
    }
    if let Some(b) = cell.floor_blend.filter(|b| b.check().is_ok()) {
        let snorm = |v: f32| (v * 32767.0).round() as i16 as u16 as u32;
        let width = (b.width.clamp(0.0, 0.5) / 0.5 * 255.0).round() as u32;
        return [
            b.mat as u32 | 0x100 | (width << 16),
            snorm(b.angle.cos()) | (snorm(b.angle.sin()) << 16),
            b.offset.to_bits(),
        ];
    }
    [0; 3]
}

/// Exact port of the WGSL `hash_f32` of the shader prelude.
fn hash_f32(a: u32, b: u32) -> f32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA6B).rotate_left(13);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    ((h ^ (h >> 16)) >> 8) as f32 / 16_777_216.0
}

/// Port of the WGSL `world_vnoise`: periodic value noise in `0..1` on texture-space coordinates.
fn world_vnoise(w: [f32; 2], spacing: f32, seed: u32) -> f32 {
    let mask = (256.0 / spacing) as u32 - 1;
    let s = [w[0] / spacing, w[1] / spacing];
    let i = [s[0].floor(), s[1].floor()];
    let f = [s[0] - i[0], s[1] - i[1]];
    let a = [f[0] * f[0] * (3.0 - 2.0 * f[0]), f[1] * f[1] * (3.0 - 2.0 * f[1])];
    let x0 = (i[0] as i32 as u32) & mask;
    let x1 = (x0 + 1) & mask;
    let y0 = (i[1] as i32 as u32) & mask;
    let y1 = (y0 + 1) & mask;
    let v = |x: u32, y: u32| hash_f32(x.wrapping_add(y.wrapping_mul(1031)), seed);
    let mix = |p: f32, q: f32, t: f32| p + (q - p) * t;
    mix(mix(v(x0, y0), v(x1, y0), a[0]), mix(v(x0, y1), v(x1, y1), a[0]), a[1])
}

/// Weight `0..=1` of one splat layer at cell-local `p` (WGSL `splat_layer_t`).
fn layer_t(g: &GpuCell, word: u32, p: [f32; 2], seed: u32) -> f32 {
    if word == 0 {
        return 0.0;
    }
    let [se, ne, nw, sw] = word.to_le_bytes().map(|b| b as f32 / 255.0);
    let (qx, qy) = (p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0));
    let south = sw + (se - sw) * qx;
    let north = nw + (ne - nw) * qx;
    let a = south + (north - south) * qy;
    let x = g.floor_blend[0];
    let noise = ((x >> 10) & 0x3F) as f32 / 63.0;
    let h = (0.5 * (1.0 - ((x >> 16) & 0xFF) as f32 / 255.0)).max(0.002);
    let w = unpack_uv_origin(g).apply(p);
    let nz = 0.5 * world_vnoise(w, 0.5, seed) + 0.5 * world_vnoise(w, 0.125, seed ^ 0x9E37);
    let a2 = a + (nz - 0.5) * noise * 4.0 * a * (1.0 - a);
    let t = ((a2 - (0.5 - h)) / (2.0 * h)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The floor materials of a packed cell at cell-local floor point `p` with their weights (they
/// sum to 1): the cell's `floor_mat` first, then its splat layers or its floor blend's material.
/// A cell with neither gives `floor_mat` weight 1. Unused entries have weight 0. The CPU twin of
/// the WGSL `cell_floor_layers`, computed from the packed words.
pub fn unpack_floor_weights(g: &GpuCell, p: [f32; 2]) -> [(u8, f32); 3] {
    let base = (g.info[0] & 0xFF) as u8;
    let [x, y, z, _] = g.floor_blend;
    if x & 0x200 != 0 {
        let ta = layer_t(g, y, p, SEEDS[0]);
        let tb = layer_t(g, z, p, SEEDS[1]);
        return [
            (base, (1.0 - ta) * (1.0 - tb)),
            ((x & 0xFF) as u8, ta * (1.0 - tb)),
            ((x >> 24) as u8, tb),
        ];
    }
    if x & 0x100 != 0 {
        let t = crate::gpu::unpack_floor_blend_t(g, p);
        return [(base, 1.0 - t), ((x & 0xFF) as u8, t), (base, 0.0)];
    }
    [(base, 1.0), (base, 0.0), (base, 0.0)]
}

/// The heaviest entry of [`unpack_floor_weights`] (the earlier one on a tie): the material
/// reflections and bounce light see at `p`.
pub fn unpack_floor_mat_at(g: &GpuCell, p: [f32; 2]) -> u8 {
    heaviest(unpack_floor_weights(g, p))
}

fn heaviest(w: [(u8, f32); 3]) -> u8 {
    let mut best = w[0];
    for e in &w[1..] {
        if e.1 > best.1 {
            best = *e;
        }
    }
    best.0
}

impl Cell {
    /// The record the floor queries read: the floor words and UV origin of this cell.
    fn floor_record(&self) -> GpuCell {
        let mut g: GpuCell = bytemuck::Zeroable::zeroed();
        g.info[0] = self.floor_mat as u32;
        g.floor_blend[..3].copy_from_slice(&floor_words(self));
        g.floor_blend[3] = crate::gpu::pack_uv_origin(&self.uv_origin);
        g
    }

    /// The floor materials drawn at cell-local floor point `p` (`0..1` on both axes) with their
    /// weights, which sum to 1: `floor_mat` first, then the splat's two layers
    /// (`Cell::floor_splat`) or the floor blend's material (`Cell::floor_blend`). Exactly what
    /// primary rays draw (the same quantised values and the same noise as the shader). Use it for
    /// footstep sounds, tracks or any game logic that should follow the visible ground;
    /// the engine's own physics and footsteps use `floor_mat`.
    pub fn floor_material_weights(&self, p: [f32; 2]) -> [(u8, f32); 3] {
        unpack_floor_weights(&self.floor_record(), p)
    }

    /// The material with the largest weight at `p` ([`Self::floor_material_weights`]).
    pub fn floor_material_at(&self, p: [f32; 2]) -> u8 {
        heaviest(self.floor_material_weights(p))
    }
}
