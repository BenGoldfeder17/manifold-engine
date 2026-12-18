//! Floor splats: up to two extra floor materials per cell, weighted at the cell's four corners
//! and mixed with an irregular, noise-broken border ([`FloorSplat`], `Cell::floor_splat`), or a
//! corner layer plus a straight line layer (a road's edge, or a strip narrower than a cell:
//! [`FloorLine`], [`WorldBuilder::paint_floor_strip`]), and the query for the floor material
//! drawn at a point ([`Cell::floor_material_weights`]).
//!
//! Everything here is the CPU twin of the WGSL `cell_floor_layers` (`light_surface.wgsl` in
//! `manifold-render`), computed from the same packed words the shader reads.

use crate::builder::{Patch, WorldBuilder};
use crate::gpu::{GpuCell, unpack_uv_origin};
use crate::world::Cell;
use serde::{Deserialize, Serialize};

/// Seed of the border noise of splat layers (WGSL `SPLAT_SEED`): a layer of material `m` uses
/// `SEED + 2 m` (its second octave `^ 0x9E37`), so the noise belongs to the material and not to
/// the layer slot. A material that sits in layer 0 of one cell and layer 1 of its neighbour then
/// meets itself across their shared edge.
const SEED: u32 = 0x0053_5000;

/// Seed of the material heights (WGSL `SPLAT_HEIGHT_SEED`): material `m` uses `SEED + 2 m` and
/// `SEED + 2 m + 1` for its two octaves.
const HEIGHT_SEED: u32 = 0x0048_4700;

/// How far a full height difference moves a corner layer's weight before the border is drawn
/// (WGSL `splat_layer_t`): `a += dh * 8 a (1 - a)`, so up to `2 * dh` where the corner field is
/// one half and nothing where it is 0 or 1.
const HEIGHT_GAIN: f32 = 8.0;

fn default_sharpness() -> f32 {
    FloorSplat::DEFAULT_SHARPNESS
}

fn default_noise() -> f32 {
    FloorSplat::DEFAULT_NOISE
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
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
/// meet without a jump when they stack their materials in the same order, whichever slot a
/// material sits in (the border noise is seeded by the layer's material, not its slot):
/// `paint_floor_splat` always stacks two painted materials in the same order on both sides. Two
/// cells that hold the same two materials in opposite orders (only hand-built or loaded
/// `floor_splat` values can) do not meet, because layer 1 lies over layer 0. The other exception
/// is the three-material limit: a cell
/// holds two layers, and when a third material is painted each cell drops the lighter of its two
/// by its own corner weights, so neighbours can drop different materials and the dropped one,
/// where it still has weight on the shared edge, ends there in a seam on the cell grid. Keep to
/// two painted materials per cell (plus `floor_mat`) where borders must be seamless. A layer
/// whose four weights are 0 is unused.
///
/// Layer 1 may instead be a straight line layer ([`FloorLine`], `line`): a road's edge or a
/// strip narrower than a cell (a trail, a creek bed), always on top of layer 0. `sharpness`,
/// `noise` and `height_blend` apply to the corner layers only.
///
/// Height-based blending (`height_blend` above 0): every floor material has a procedural height
/// field ([`floor_material_height`]), and before a corner layer's border is drawn its weight is
/// moved toward the layer where its material stands higher than what lies under it (the cell's
/// `floor_mat` for layer 0, the mix of `floor_mat` and layer 0 for layer 1) and away from it
/// where it stands lower. In the mixed band the higher material then shows through in patches
/// instead of along one noisy line (the heights are procedural, so the patches do not follow
/// the pattern a material draws or an image override's texture). The shift
/// is zero where the corner field is 0 or 1, so painted and unpainted neighbours still meet
/// exactly. `height_blend` 0 (the default) draws exactly what a splat without it draws.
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
    /// Layer 1 as a straight line layer of material `mats[1]` instead of corner weights
    /// (`weights[1]` is then not used).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<FloorLine>,
    /// `0..=1`: strength of height-based blending of the corner layers, 0 = none (the default),
    /// 1 = a full height difference moves a layer's weight by up to 2 where its corner field is
    /// one half (stored in 1/255 steps). Line layers ignore it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub height_blend: f32,
}

/// A straight layer of a floor splat (`FloorSplat::line`): with `n = (cos angle, sin angle)` and
/// `d = dot(p - (0.5, 0.5), n) - offset` for a cell-local floor point `p`, the layer covers the
/// side `d > 0` of the line (`half_width` 0, as a [`crate::world::FloorBlend`] does: a road's
/// edge) or the strip `|d| < half_width` along it (a trail or a creek bed narrower than a cell,
/// with two soft edges), over a soft band `soft` cells wide centred on each edge (0 = sharp).
///
/// Stored in 32 bits: `angle` in steps of `PI / 512`, `offset` in steps of 1/512 cell within
/// `-2..2`, `half_width` in steps of 1/63 cell, `soft` in steps of 1/62 cell.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FloorLine {
    /// Direction of the line's normal, radians.
    pub angle: f32,
    /// Signed distance of the line from the cell centre along the normal, cells.
    pub offset: f32,
    /// `0..=1` cells: 0 = the half-plane `d > 0`, else the strip `|d| < half_width`.
    #[serde(default)]
    pub half_width: f32,
    /// `0..=0.5` cells: width of the soft band centred on each edge.
    #[serde(default)]
    pub soft: f32,
}

impl FloorLine {
    /// The half-plane `d > 0` with a soft band `soft` cells wide (the shape of a floor blend).
    pub fn edge(angle: f32, offset: f32, soft: f32) -> Self {
        Self { angle, offset, half_width: 0.0, soft }
    }

    /// The strip `|d| < half_width` along the line, with soft bands `soft` cells wide.
    pub fn strip(angle: f32, offset: f32, half_width: f32, soft: f32) -> Self {
        Self { angle, offset, half_width, soft }
    }

    /// `Err` for a non-finite `angle` or `offset`, a `half_width` outside `0..=1` or a `soft`
    /// outside `0..=0.5`.
    pub fn check(&self) -> Result<(), String> {
        for (name, v) in [("angle", self.angle), ("offset", self.offset)] {
            if !v.is_finite() {
                return Err(format!("floor splat: line {name} is {v}"));
            }
        }
        if !(0.0..=1.0).contains(&self.half_width) {
            return Err(format!("floor splat: line half_width {} is outside 0..=1", self.half_width));
        }
        if !(0.0..=0.5).contains(&self.soft) {
            return Err(format!("floor splat: line soft {} is outside 0..=0.5", self.soft));
        }
        Ok(())
    }

    /// The 32-bit word the shader reads: bits 0-9 angle, 10-20 offset, 21-26 half width,
    /// 27-31 soft (see [`unpack_line_t`]).
    pub(crate) fn pack(&self) -> u32 {
        use std::f32::consts::PI;
        let a = (self.angle + PI).rem_euclid(2.0 * PI) - PI;
        let angle = ((a / PI * 512.0).round() as i32 + 512) as u32 & 0x3FF;
        let offset = ((self.offset * 512.0).round().clamp(-1023.0, 1023.0) as i32 + 1024) as u32;
        let hw = (self.half_width.clamp(0.0, 1.0) * 63.0).round() as u32;
        let soft = (self.soft.clamp(0.0, 0.5) * 62.0).round() as u32;
        angle | (offset << 10) | (hw << 21) | (soft << 27)
    }
}

impl FloorSplat {
    pub const DEFAULT_SHARPNESS: f32 = 0.8;
    pub const DEFAULT_NOISE: f32 = 0.6;
    /// No height-based blending.
    pub const DEFAULT_HEIGHT_BLEND: f32 = 0.0;

    /// One layer of material `mat` with the given corner weights and the default border.
    pub fn new(mat: u8, weights: [u8; 4]) -> Self {
        Self {
            mats: [mat, 0],
            weights: [weights, [0; 4]],
            sharpness: Self::DEFAULT_SHARPNESS,
            noise: Self::DEFAULT_NOISE,
            line: None,
            height_blend: Self::DEFAULT_HEIGHT_BLEND,
        }
    }

    /// A splat with only a line layer of `mat` (layer 0 unused): a strip or an edge over the
    /// cell's `floor_mat`.
    pub fn from_line(mat: u8, line: FloorLine) -> Self {
        Self::new(0, [0; 4]).with_line(mat, line)
    }

    /// The same splat with a second layer of `mat` on top.
    pub fn with_second(mut self, mat: u8, weights: [u8; 4]) -> Self {
        self.mats[1] = mat;
        self.weights[1] = weights;
        self.line = None;
        self
    }

    /// The same splat with a line layer of `mat` on top, in place of a second corner layer.
    pub fn with_line(mut self, mat: u8, line: FloorLine) -> Self {
        self.mats[1] = mat;
        self.weights[1] = [0; 4];
        self.line = Some(line);
        self
    }

    /// The same splat with another border: `sharpness` and `noise`, both `0..=1`.
    pub fn with_border(mut self, sharpness: f32, noise: f32) -> Self {
        self.sharpness = sharpness;
        self.noise = noise;
        self
    }

    /// The same splat with height-based blending of strength `strength` (`0..=1`, 0 = none; see
    /// [`FloorSplat::height_blend`]).
    pub fn with_height_blend(mut self, strength: f32) -> Self {
        self.height_blend = strength;
        self
    }

    /// `Err` for a `sharpness`, `noise` or `height_blend` that is not finite or outside `0..=1`,
    /// or a line layer that fails [`FloorLine::check`].
    pub fn check(&self) -> Result<(), String> {
        for (name, v) in [
            ("sharpness", self.sharpness),
            ("noise", self.noise),
            ("height_blend", self.height_blend),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("floor splat: {name} {v} is outside 0..=1"));
            }
        }
        self.line.as_ref().map_or(Ok(()), FloorLine::check)
    }

    /// True when layer `k` has a non-zero corner weight, or (layer 1) is a line layer.
    pub fn layer_used(&self, k: usize) -> bool {
        (k == 1 && self.line.is_some()) || self.weights[k] != [0; 4]
    }

    /// `GpuCell::floor_blend[0..3]` of a valid splat (see [`GpuCell::floor_blend`]).
    pub(crate) fn pack(&self) -> [u32; 3] {
        let sharp = (self.sharpness.clamp(0.0, 1.0) * 255.0).round() as u32;
        let noise = (self.noise.clamp(0.0, 1.0) * 63.0).round() as u32;
        // Bit 8 set: layer 1 is corner weights; clear: layer 1 is a line layer.
        let (corner_bit, z) = match self.line {
            Some(l) => (0, l.pack()),
            None => (0x100, u32::from_le_bytes(self.weights[1])),
        };
        [
            self.mats[0] as u32 | 0x200 | corner_bit | (noise << 10) | (sharp << 16) | ((self.mats[1] as u32) << 24),
            u32::from_le_bytes(self.weights[0]),
            z,
        ]
    }
}

/// `GpuCell::floor_blend[3]` of `cell`: its UV origin ([`crate::gpu::pack_uv_origin`], bits
/// 0-18) and, in bits 24-31, the height-blend strength of its splat as
/// `round(height_blend * 255)` when the splat passes its check (0 otherwise).
pub(crate) fn floor_word_w(cell: &Cell) -> u32 {
    let strength = cell
        .floor_splat
        .filter(|s| s.check().is_ok())
        .map_or(0, |s| (s.height_blend.clamp(0.0, 1.0) * 255.0).round() as u32);
    crate::gpu::pack_uv_origin(&cell.uv_origin) | (strength << 24)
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

/// The procedural height (`0..1`) of floor material `mat` at texture-space point `w` (cells, the
/// patch's continuous texture space: [`crate::world::UvOrigin::apply`] of a cell-local point),
/// which height-based splat blending compares ([`FloorSplat::height_blend`]; WGSL
/// `floor_mat_height`). Two octaves of value noise, 0.5 m and 12.5 cm apart, seeded by the
/// material id: every material has its own field, continuous across cells and repeating every
/// 256 cells. It is not read from image overrides, so CPU queries match the screen to float rounding.
pub fn floor_material_height(mat: u8, w: [f32; 2]) -> f32 {
    let seed = HEIGHT_SEED + 2 * mat as u32;
    0.65 * world_vnoise(w, 0.25, seed) + 0.35 * world_vnoise(w, 0.0625, seed + 1)
}

/// Weight `0..=1` of one splat layer at cell-local `p` (WGSL `splat_layer_t`); `seed` is the
/// noise seed of the layer's material (`SEED + 2 m`). `dh` is the
/// height-blend strength times the height of the layer's material less the height under it.
fn layer_t(g: &GpuCell, word: u32, p: [f32; 2], seed: u32, dh: f32) -> f32 {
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
    let mut a2 = a + (nz - 0.5) * noise * 4.0 * a * (1.0 - a);
    if dh != 0.0 {
        a2 += dh * HEIGHT_GAIN * a * (1.0 - a);
    }
    let t = ((a2 - (0.5 - h)) / (2.0 * h)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Weight `0..=1` of a packed line layer (a [`FloorLine`] in its 32-bit shader word) at
/// cell-local `p` (WGSL `splat_line_t`).
pub fn unpack_line_t(word: u32, p: [f32; 2]) -> f32 {
    let angle = ((word & 0x3FF) as f32 - 512.0) / 512.0 * std::f32::consts::PI;
    let offset = (((word >> 10) & 0x7FF) as f32 - 1024.0) / 512.0;
    let hw = ((word >> 21) & 0x3F) as f32 / 63.0;
    let soft = (word >> 27) as f32 / 62.0;
    let d = (p[0] - 0.5) * angle.cos() + (p[1] - 0.5) * angle.sin() - offset;
    let s = if hw > 0.0 { hw - d.abs() } else { d };
    if soft > 0.0 {
        let t = ((s + 0.5 * soft) / soft).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    } else if s > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// The floor materials of a packed cell at cell-local floor point `p` with their weights (they
/// sum to 1): the cell's `floor_mat` first, then its splat layers or its floor blend's material.
/// A cell with neither gives `floor_mat` weight 1. Unused entries have weight 0. The CPU twin of
/// the WGSL `cell_floor_layers`, computed from the packed words.
pub fn unpack_floor_weights(g: &GpuCell, p: [f32; 2]) -> [(u8, f32); 3] {
    let base = (g.info[0] & 0xFF) as u8;
    let [x, y, z, w_word] = g.floor_blend;
    if x & 0x200 != 0 {
        let (ma, mb) = ((x & 0xFF) as u8, (x >> 24) as u8);
        // Height-based blending (`FloorSplat::height_blend`, bits 24-31 of w).
        let strength = (w_word >> 24) as f32 / 255.0;
        let (mut wuv, mut h_base, mut h_a, mut dha) = ([0.0; 2], 0.0, 0.0, 0.0);
        if strength > 0.0 {
            wuv = unpack_uv_origin(g).apply(p);
            h_base = floor_material_height(base, wuv);
            h_a = floor_material_height(ma, wuv);
            dha = strength * (h_a - h_base);
        }
        let ta = layer_t(g, y, p, SEED + 2 * ma as u32, dha);
        let tb = if x & 0x100 != 0 {
            let mut dhb = 0.0;
            if strength > 0.0 {
                // Layer 1 lies over floor_mat and layer 0 as mixed so far.
                dhb = strength * (floor_material_height(mb, wuv) - (h_base * (1.0 - ta) + h_a * ta));
            }
            layer_t(g, z, p, SEED + 2 * mb as u32, dhb)
        } else {
            unpack_line_t(z, p)
        };
        return [(base, (1.0 - ta) * (1.0 - tb)), (ma, ta * (1.0 - tb)), (mb, tb)];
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
        g.floor_blend[3] = floor_word_w(self);
        g
    }

    /// The floor materials drawn at cell-local floor point `p` (`0..1` on both axes) with their
    /// weights, which sum to 1: `floor_mat` first, then the splat's two layers
    /// (`Cell::floor_splat`) or the floor blend's material (`Cell::floor_blend`). What
    /// primary rays draw, to float rounding: the same quantised values and the same noise as the
    /// shader, but the GPU evaluates `cos`, `smoothstep` and the rest in its own arithmetic, so
    /// within a hair of a border the answer can differ from the pixel. Use it for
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

/// Give `c` the line layer `line` of material `mat`, on top of its splat (a new splat with layer
/// 0 unused when it has none). The cell's floor blend is dropped (a splat replaces it), and of two
/// corner layers the lighter one gives way to the line.
pub(crate) fn put_line_layer(c: &mut Cell, mat: u8, line: FloorLine) {
    let mut s = c.floor_splat.unwrap_or_else(|| FloorSplat::new(0, [0; 4]));
    if s.line.is_none() && s.weights[1] != [0; 4] {
        let sum = |w: [u8; 4]| w.iter().map(|&v| v as u32).sum::<u32>();
        if sum(s.weights[1]) > sum(s.weights[0]) {
            (s.mats[0], s.weights[0]) = (s.mats[1], s.weights[1]);
        }
    }
    c.floor_splat = Some(s.with_line(mat, line));
    c.floor_blend = None;
}

type V2 = [f32; 2];

fn sub(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: V2, b: V2) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn lerp(a: V2, b: V2, t: f32) -> V2 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// The parameter `0..=1` of the point of segment `a`-`b` closest to `p`.
fn seg_t(p: V2, a: V2, b: V2) -> f32 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    if l2 > 0.0 { (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0) } else { 0.0 }
}

/// How far along `a` -> `b` (`0..=1`) the segment stays inside the square `lo..lo + 1` (widened
/// by a hair), for `a` inside it.
fn stay_inside(a: V2, b: V2, lo: V2) -> f32 {
    const EPS: f32 = 1.0e-4;
    let mut t = 1.0f32;
    for k in 0..2 {
        let d = b[k] - a[k];
        if d > 0.0 {
            t = t.min((lo[k] + 1.0 + EPS - a[k]) / d);
        } else if d < 0.0 {
            t = t.min((lo[k] - EPS - a[k]) / d);
        }
    }
    t.clamp(0.0, 1.0)
}

/// The chord of polyline `pts` through the square `lo..lo + 1` around the point at parameter `t`
/// of segment `k` (a point inside the square): where the polyline enters the square and where
/// it leaves it, or its own ends where they lie inside.
fn chord(pts: &[V2], k: usize, t: f32, lo: V2) -> (V2, V2) {
    let q = lerp(pts[k], pts[k + 1], t);
    let (mut p, mut exit) = (q, pts[pts.len() - 1]);
    for &b in &pts[k + 1..] {
        let u = stay_inside(p, b, lo);
        if u < 1.0 {
            exit = lerp(p, b, u);
            break;
        }
        p = b;
    }
    let (mut p, mut entry) = (q, pts[0]);
    for &a in pts[..=k].iter().rev() {
        let u = stay_inside(p, a, lo);
        if u < 1.0 {
            entry = lerp(p, a, u);
            break;
        }
        p = a;
    }
    (entry, exit)
}

impl WorldBuilder {
    /// Set the height-based blending strength ([`FloorSplat::height_blend`], `0..=1`, 0 = none)
    /// of every floor splat in `patch`. Cells without a splat are left as they are, so call it
    /// after [`Self::paint_floor_splat`] (new splats start without height blending) and give
    /// neighbouring cells the same strength, or their borders can jump at the shared edge.
    ///
    /// Returns the number of cells changed. Error (changing nothing) for a `strength` that is not
    /// finite or outside `0..=1`, or a patch that reaches past the builder.
    pub fn set_floor_height_blend(&mut self, patch: &Patch, strength: f32) -> Result<usize, String> {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(format!("set_floor_height_blend: strength {strength} is outside 0..=1"));
        }
        let (w, h) = (patch.w as usize, patch.h as usize);
        if patch.base as usize + w * h > self.cells.len() {
            return Err(format!(
                "set_floor_height_blend: the {}x{} patch from cell {} reaches past the builder's {} cells",
                patch.w,
                patch.h,
                patch.base,
                self.cells.len()
            ));
        }
        let mut changed = 0;
        for y in 0..patch.h {
            for x in 0..patch.w {
                if let Some(s) = &mut self.cells[patch.at(x, y) as usize].floor_splat
                    && s.height_blend != strength
                {
                    s.height_blend = strength;
                    changed += 1;
                }
            }
        }
        Ok(changed)
    }

    /// Paint a strip `half_width` cells either side of the polyline `line` with floor material
    /// `mat` and soft edges `soft` cells wide: a trail, a creek bed or a path narrower than a
    /// cell, whose two edges may cross the same cell. `line` is in patch coordinates, as for
    /// [`Self::paint_floor_band`] (cell `(x, y)` of the patch spans `x..x + 1`, `y..y + 1`).
    /// Cells wholly inside get `floor_mat = mat` (and lose their floor blend and splat); every
    /// other cell the strip reaches gets it as the line layer of its floor splat
    /// ([`FloorLine::strip`]), on top of the splat's corner layer, which stays (of two corner
    /// layers the lighter is dropped). A cell holds one line layer: a later strip, or a road's
    /// edge from [`Self::paint_floor_band`] over a splat, replaces it, and a floor blend in a cell
    /// the strip reaches is dropped. A cell that is already wholly `mat` is left as it is.
    ///
    /// The strip is straight within each cell: it follows the chord of the line through the cell
    /// that holds the line's closest point to the cell's centre (from where the line enters that
    /// cell to where it leaves it), so cells the line crosses meet on the line, and the cells
    /// beside them continue their neighbour's chord. Around the line's ends the strip runs on to
    /// the edge of the cells it reaches (up to about a cell past an end): start and end lines off
    /// the patch or where they meet another feature. `half_width` is stored in 1/63-cell steps
    /// and `soft` in 1/62-cell steps; strips have no noise.
    ///
    /// Returns the number of cells changed. Error (changing nothing) for fewer than two distinct
    /// points, a non-finite point, a `half_width` outside `0 < half_width <= 1` (paint wider
    /// bands with [`Self::paint_floor_band`]), a `soft` outside `0..=0.5`, or a patch that
    /// reaches past the builder. Only the look changes: physics and footsteps use each cell's
    /// `floor_mat` ([`crate::world::World::floor_material_at`] answers what is drawn).
    pub fn paint_floor_strip(
        &mut self,
        patch: &Patch,
        line: &[[f32; 2]],
        half_width: f32,
        soft: f32,
        mat: u8,
    ) -> Result<usize, String> {
        let (w, h) = (patch.w as usize, patch.h as usize);
        if let Some(k) = line.iter().position(|p| !p[0].is_finite() || !p[1].is_finite()) {
            return Err(format!("paint_floor_strip: point {k} of the line is {:?}", line[k]));
        }
        // Zero-length segments are dropped, so every segment has a direction.
        let mut pts: Vec<V2> = Vec::with_capacity(line.len());
        for &p in line {
            if pts.last() != Some(&p) {
                pts.push(p);
            }
        }
        if pts.len() < 2 {
            return Err("paint_floor_strip: the line needs at least two distinct points".into());
        }
        if !(half_width > 0.0 && half_width <= 1.0) {
            return Err(format!(
                "paint_floor_strip: half_width {half_width} is outside 0 < half_width <= 1 (paint wider bands with paint_floor_band)"
            ));
        }
        if !(0.0..=0.5).contains(&soft) {
            return Err(format!("paint_floor_strip: soft {soft} is outside 0..=0.5"));
        }
        if patch.base as usize + w * h > self.cells.len() {
            return Err(format!(
                "paint_floor_strip: the {}x{} patch from cell {} reaches past the builder's {} cells",
                patch.w,
                patch.h,
                patch.base,
                self.cells.len()
            ));
        }
        let outer = half_width + 0.5 * soft;
        let reach = outer + std::f32::consts::FRAC_1_SQRT_2;
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in &pts {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let span = |k: usize, n: usize| {
            let a = (lo[k] - reach).floor().max(0.0) as usize;
            (a, (((hi[k] + reach).ceil().max(0.0)) as usize).min(n))
        };
        let ((x0, x1), (y0, y1)) = (span(0, w), span(1, h));
        let mut changed = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let centre = [x as f32 + 0.5, y as f32 + 0.5];
                let (mut best, mut bk, mut bt) = (f32::MAX, 0, 0.0);
                for k in 0..pts.len() - 1 {
                    let t = seg_t(centre, pts[k], pts[k + 1]);
                    let d = sub(centre, lerp(pts[k], pts[k + 1], t));
                    let d = dot(d, d).sqrt();
                    if d < best {
                        (best, bk, bt) = (d, k, t);
                    }
                }
                if best >= reach {
                    continue;
                }
                let q = lerp(pts[bk], pts[bk + 1], bt);
                let (e0, e1) = chord(&pts, bk, bt, [q[0].floor(), q[1].floor()]);
                let mut dir = sub(e1, e0);
                if dot(dir, dir) < 1.0e-6 {
                    dir = sub(pts[bk + 1], pts[bk]);
                }
                let l = dot(dir, dir).sqrt();
                let n = [-dir[1] / l, dir[0] / l];
                let offset = dot(sub(e0, centre), n);
                let (mut dmin, mut dmax) = (f32::MAX, f32::MIN);
                for corner in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
                    let d = dot(sub([x as f32 + corner[0], y as f32 + corner[1]], centre), n) - offset;
                    (dmin, dmax) = (dmin.min(d), dmax.max(d));
                }
                let c = &mut self.cells[patch.at(x as u32, y as u32) as usize];
                let before = (c.floor_mat, c.floor_blend, c.floor_splat);
                if dmax.max(-dmin) <= half_width - 0.5 * soft {
                    c.floor_mat = mat;
                    c.floor_blend = None;
                    c.floor_splat = None;
                } else if dmax > -outer
                    && dmin < outer
                    && !(c.floor_mat == mat && c.floor_blend.is_none() && c.floor_splat.is_none())
                {
                    put_line_layer(c, mat, FloorLine::strip(n[1].atan2(n[0]), offset, half_width, soft));
                }
                if (c.floor_mat, c.floor_blend, c.floor_splat) != before {
                    changed += 1;
                }
            }
        }
        Ok(changed)
    }
}
