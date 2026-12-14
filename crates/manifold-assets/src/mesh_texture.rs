//! Mesh texture layers: sizes, the large-layer flag, mip chains and area resampling.
//!
//! Every layer is square RGBA8 holding sRGB-encoded colour and linear alpha. Filtering (mip
//! levels, resampling) averages colour in linear light, weighted by alpha so the colour of fully
//! transparent texels does not bleed into the visible ones (a block that is entirely
//! transparent keeps its plain average colour); alpha itself is a plain average.

use crate::bvh::MESH_TEX_SIZE;
use crate::math::srgb_to_linear;
use std::sync::OnceLock;

/// Side of a large mesh texture layer (the second texture array; see
/// [`MESH_TEX_LARGE_BIT`]).
pub const LARGE_MESH_TEX_SIZE: u32 = 1024;
/// Size in bytes of one `1024x1024` RGBA8 large mesh texture layer.
pub const LARGE_MESH_TEX_BYTES: usize = (LARGE_MESH_TEX_SIZE * LARGE_MESH_TEX_SIZE * 4) as usize;
/// Flag in a triangle's texture layer (`StaticTri::tex_layer`, `GpuMeshTri::tex_layer`): the
/// remaining bits index the large (`1024x1024`) array instead of the `256x256` one.
/// [`crate::bvh::NO_MESH_TEX`] (all bits set) still means untextured.
pub const MESH_TEX_LARGE_BIT: u32 = 0x8000_0000;
/// Top two class bits of a `tex_layer` word (`00` = 256, `10` = 1024, `11` = 2048).
/// Test [`crate::bvh::NO_MESH_TEX`] (`0xFFFF_FFFF`, which also has class bits `11`) before reading the class.
pub const MESH_TEX_CLASS_MASK: u32 = 0xC000_0000;
/// Class bits selecting the huge (`2048x2048`) mesh texture array.
/// Test [`crate::bvh::NO_MESH_TEX`] (`0xFFFF_FFFF`) before checking class bits.
pub const MESH_TEX_HUGE_BITS: u32 = 0xC000_0000;
/// Layer index mask within a `tex_layer` word after clearing the class bits.
/// Test [`crate::bvh::NO_MESH_TEX`] (`0xFFFF_FFFF`) before masking.
pub const MESH_TEX_INDEX_MASK: u32 = 0x3FFF_FFFF;
/// Side of a huge mesh texture layer (the third texture array, class bits `11`; see
/// [`MESH_TEX_HUGE_BITS`]).
pub const HUGE_MESH_TEX_SIZE: u32 = 2048;
/// Size in bytes of one `2048x2048` RGBA8 huge mesh texture layer.
pub const HUGE_MESH_TEX_BYTES: usize = (HUGE_MESH_TEX_SIZE * HUGE_MESH_TEX_SIZE * 4) as usize;
/// Reference alpha-cutout threshold (0.5 in unorm8) for coverage-preserving mip generation.
pub const COVERAGE_REFERENCE_CUTOFF: u8 = 128;

/// `true` when `tex_layer` names a layer of the large (`1024x1024`) array (and is not `NO_MESH_TEX`
/// or a huge `2048x2048` layer).
pub const fn is_large_layer(tex_layer: u32) -> bool {
    matches!(mesh_tex_class(tex_layer), Some(MeshTexClass::Large))
}

/// Size class of a mesh texture layer word (top two bits: `00` = 256, `10` = 1024, `11` = 2048).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshTexClass {
    Standard,
    Large,
    Huge,
}

impl MeshTexClass {
    /// Side in texels (`256`, `1024`, or `2048`).
    pub const fn side(self) -> u32 {
        match self {
            Self::Standard => MESH_TEX_SIZE,
            Self::Large => LARGE_MESH_TEX_SIZE,
            Self::Huge => HUGE_MESH_TEX_SIZE,
        }
    }

    /// Class tag bits in a `tex_layer` word (`0`, [`MESH_TEX_LARGE_BIT`], or [`MESH_TEX_HUGE_BITS`]).
    pub const fn bits(self) -> u32 {
        match self {
            Self::Standard => 0,
            Self::Large => MESH_TEX_LARGE_BIT,
            Self::Huge => MESH_TEX_HUGE_BITS,
        }
    }

    /// Bytes of one RGBA8 layer with its full mip chain (sum over levels of `side^2 * 4`).
    pub const fn bytes_with_mips(self) -> u64 {
        let mut side = self.side() as u64;
        let mut total = 0u64;
        while side > 0 {
            total += side * side * 4;
            side >>= 1;
        }
        total
    }

    /// Pack a layer index into a `tex_layer` word of this class, clamping the index to
    /// `MESH_TEX_INDEX_MASK - 1` so class `11` never collides with [`crate::bvh::NO_MESH_TEX`].
    pub const fn word(self, index: u32) -> u32 {
        let max_idx = MESH_TEX_INDEX_MASK - 1;
        let idx = if index > max_idx { max_idx } else { index };
        self.bits() | idx
    }
}

/// Size class of a layer word; `None` for [`crate::bvh::NO_MESH_TEX`] and the reserved `01` class.
pub const fn mesh_tex_class(word: u32) -> Option<MeshTexClass> {
    if word == crate::bvh::NO_MESH_TEX {
        return None;
    }
    match word & MESH_TEX_CLASS_MASK {
        0 => Some(MeshTexClass::Standard),
        MESH_TEX_LARGE_BIT => Some(MeshTexClass::Large),
        MESH_TEX_HUGE_BITS => Some(MeshTexClass::Huge),
        _ => None,
    }
}

/// Layer index within its class array (`word & MESH_TEX_INDEX_MASK`).
pub const fn mesh_tex_index(word: u32) -> u32 {
    word & MESH_TEX_INDEX_MASK
}

/// `true` when `word` names a layer of the huge (`2048x2048`) array (and is not `NO_MESH_TEX`).
pub const fn is_huge_layer(word: u32) -> bool {
    matches!(mesh_tex_class(word), Some(MeshTexClass::Huge))
}

/// What a mesh texture layer holds, which decides how it is filtered into mips and reduced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshLayerKind {
    /// sRGB colour, alpha = coverage (base colour, emissive, every non-imported layer).
    #[default]
    Colour,
    /// Tangent-space normal: rgb = unit vector (unorm, +Y as stored), a = length of the mean.
    Normal,
    /// Linear data averaged as stored (ORM: r occlusion, g roughness, b metallic).
    Data,
}

/// Number of mip levels of a square layer of side `size` (down to 1x1).
pub fn mip_level_count(size: u32) -> u32 {
    32 - size.max(1).leading_zeros()
}

pub(crate) fn decode_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

/// Linear values halfway (in encoded space) between consecutive sRGB bytes.
fn encode_thresholds() -> &'static [f32; 255] {
    static T: OnceLock<[f32; 255]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| srgb_to_linear((i as f32 + 0.5) / 255.0)))
}

/// Linear `0..1` to the nearest sRGB-encoded byte (same as rounding `linear_to_srgb(v) * 255`).
pub(crate) fn encode_srgb(v: f32) -> u8 {
    encode_thresholds().partition_point(|&t| t <= v) as u8
}

/// Accumulates texels in linear light, colour weighted by alpha.
#[derive(Clone, Copy, Default)]
struct Acc {
    rgb_a: [f32; 3],
    rgb: [f32; 3],
    a: f32,
    w: f32,
}

impl Acc {
    fn add(&mut self, px: &[u8], w: f32) {
        let lut = decode_lut();
        let a = px[3] as f32 / 255.0;
        for c in 0..3 {
            let l = lut[px[c] as usize];
            self.rgb_a[c] += l * a * w;
            self.rgb[c] += l * w;
        }
        self.a += a * w;
        self.w += w;
    }

    fn write(&self, out: &mut [u8]) {
        let w = self.w.max(1.0e-12);
        for c in 0..3 {
            let l = if self.a > 1.0e-6 { self.rgb_a[c] / self.a } else { self.rgb[c] / w };
            out[c] = encode_srgb(l);
        }
        out[3] = ((self.a / w).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
}

/// The next mip level of a square layer of side `size`: half the side (at least 1), each texel
/// the filtered average of a 2x2 block.
pub fn downsample_half(rgba: &[u8], size: u32) -> Vec<u8> {
    let s = size.max(1) as usize;
    let d = (size / 2).max(1) as usize;
    let mut out = vec![0u8; d * d * 4];
    if rgba.len() < s * s * 4 {
        return out;
    }
    for y in 0..d {
        for x in 0..d {
            let mut acc = Acc::default();
            for (sx, sy) in [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)] {
                let (sx, sy) = (sx.min(s - 1), sy.min(s - 1));
                let i = (sy * s + sx) * 4;
                acc.add(&rgba[i..i + 4], 1.0);
            }
            let o = (y * d + x) * 4;
            acc.write(&mut out[o..o + 4]);
        }
    }
    out
}

/// Copy of a square layer of side `size` in which every fully transparent texel (alpha 0) takes
/// the colour of the visible texels nearest to it, or `None` when the layer has no fully
/// transparent texel or no visible one. Alpha and the colour of visible texels are unchanged.
///
/// For GPU upload: colour is filtered (bilinear, mips) while alpha cutouts read the nearest
/// level-0 texel, so a visible edge texel would otherwise blend in the hidden colour of its
/// transparent neighbours (often black). Two rings of transparent texels around visible ones
/// take the average of their visible / already filled 8-neighbours (wrapping, like the repeat
/// sampler); the rest is filled by pull-push (the alpha-weighted average of the smallest
/// enclosing power-of-two block holding visible texels). Averages are in linear light.
pub fn bleed_transparent_texels(rgba: &[u8], size: u32) -> Option<Vec<u8>> {
    let s = size.max(1) as usize;
    let n = s * s;
    if rgba.len() < n * 4 {
        return None;
    }
    let visible = rgba.as_chunks::<4>().0.iter().take(n).filter(|p| p[3] > 0).count();
    if visible == 0 || visible == n {
        return None;
    }
    let lut = decode_lut();
    // Linear colour and "known" flag per texel; known = visible or filled.
    let mut col: Vec<[f32; 3]> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .take(n)
        .map(|p| [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]])
        .collect();
    let mut known: Vec<bool> = rgba.as_chunks::<4>().0.iter().take(n).map(|p| p[3] > 0).collect();
    for _ in 0..2 {
        let mut filled = Vec::new();
        for y in 0..s {
            for x in 0..s {
                if known[y * s + x] {
                    continue;
                }
                let (mut sum, mut k) = ([0f32; 3], 0f32);
                for (dx, dy) in [
                    (1, 0),
                    (s - 1, 0),
                    (0, 1),
                    (0, s - 1),
                    (1, 1),
                    (s - 1, 1),
                    (1, s - 1),
                    (s - 1, s - 1),
                ] {
                    let j = ((y + dy) % s) * s + (x + dx) % s;
                    if known[j] {
                        for c in 0..3 {
                            sum[c] += col[j][c];
                        }
                        k += 1.0;
                    }
                }
                if k > 0.0 {
                    filled.push((y * s + x, [sum[0] / k, sum[1] / k, sum[2] / k]));
                }
            }
        }
        for (i, c) in filled {
            col[i] = c;
            known[i] = true;
        }
    }
    if known.iter().any(|k| !k) {
        // Pull: per level, the average of the known texels of each 2x2 block.
        let mut levels: Vec<(usize, Vec<[f32; 3]>, Vec<bool>)> = vec![(s, col.clone(), known.clone())];
        while levels.last().unwrap().0 > 1 {
            let (side, c, kn) = levels.last().unwrap();
            let d = (side / 2).max(1);
            let (mut nc, mut nk) = (vec![[0f32; 3]; d * d], vec![false; d * d]);
            for y in 0..d {
                for x in 0..d {
                    let (mut sum, mut k) = ([0f32; 3], 0f32);
                    for (sx, sy) in [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)] {
                        let j = sy.min(side - 1) * side + sx.min(side - 1);
                        if kn[j] {
                            for ch in 0..3 {
                                sum[ch] += c[j][ch];
                            }
                            k += 1.0;
                        }
                    }
                    if k > 0.0 {
                        nc[y * d + x] = [sum[0] / k, sum[1] / k, sum[2] / k];
                        nk[y * d + x] = true;
                    }
                }
            }
            levels.push((d, nc, nk));
        }
        // Push: an unknown texel takes its parent's colour, coarsest level first.
        for l in (0..levels.len() - 1).rev() {
            let (parent_side, parent) = (levels[l + 1].0, levels[l + 1].1.clone());
            let (side, c, kn) = &mut levels[l];
            for y in 0..*side {
                for x in 0..*side {
                    let i = y * *side + x;
                    if !kn[i] {
                        c[i] = parent[(y / 2).min(parent_side - 1) * parent_side + (x / 2).min(parent_side - 1)];
                        kn[i] = true;
                    }
                }
            }
        }
        col = levels.swap_remove(0).1;
    }
    let mut out = rgba[..n * 4].to_vec();
    for (i, p) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        if p[3] == 0 {
            for c in 0..3 {
                p[c] = encode_srgb(col[i][c]);
            }
        }
    }
    Some(out)
}

/// Every mip level of a square layer of side `size`, from level 1 (half size) down to `1x1`;
/// level 0 is the layer itself and is not repeated.
pub fn mip_chain(rgba: &[u8], size: u32) -> Vec<Vec<u8>> {
    let mut levels = Vec::new();
    let mut side = size.max(1);
    let mut cur: Option<Vec<u8>> = None;
    while side > 1 {
        let next = downsample_half(cur.as_deref().unwrap_or(rgba), side);
        side /= 2;
        levels.push(next.clone());
        cur = Some(next);
    }
    levels
}

/// Level 0 and every mip of one RGBA8 colour layer as the GPU stores it: level 0 is
/// `bleed_transparent_texels(data, size)` (or `data` when nothing bleeds), then [`mip_chain`] of
/// that level. `physical` selects the physical variant (push-pull fill and coverage-preserving
/// alpha mips at [`COVERAGE_REFERENCE_CUTOFF`] once enabled); at stage 0 both produce the same bytes.
/// The CPU twin of cut-out tests reads the same function.
pub fn layer_mip_chain(data: &[u8], size: u32, _physical: bool) -> Vec<Vec<u8>> {
    let level0 = bleed_transparent_texels(data, size).unwrap_or_else(|| data.to_vec());
    let mut levels = Vec::with_capacity(mip_level_count(size) as usize);
    let mips = mip_chain(&level0, size);
    levels.push(level0);
    levels.extend(mips);
    levels
}

/// Mip levels 1.. of a square RGBA8 layer of side `size`, each texel the plain average of its
/// 2x2 block (no alpha weighting, no bleeding). `srgb_colour = true`: rgb is averaged in linear
/// light and re-encoded as sRGB (colour maps); `false`: every channel is averaged as stored
/// (normal, ORM and other data maps). Alpha is always a plain average.
pub fn mip_chain_unweighted(data: &[u8], size: u32, srgb_colour: bool) -> Vec<Vec<u8>> {
    let mut levels: Vec<Vec<u8>> = Vec::new();
    let mut side = size.max(1);
    while side > 1 {
        let next = downsample_half_unweighted(levels.last().map_or(data, Vec::as_slice), side, srgb_colour);
        side /= 2;
        levels.push(next);
    }
    levels
}

/// One level of [`mip_chain_unweighted`]: half the side (at least 1), each texel the plain
/// average of a 2x2 block. A buffer too short for `size`² RGBA8 gives zeros (as
/// [`downsample_half`]).
fn downsample_half_unweighted(rgba: &[u8], size: u32, srgb_colour: bool) -> Vec<u8> {
    let s = size.max(1) as usize;
    let d = (size / 2).max(1) as usize;
    let mut out = vec![0u8; d * d * 4];
    if rgba.len() < s * s * 4 {
        return out;
    }
    let lut = decode_lut();
    for y in 0..d {
        for x in 0..d {
            let block =
                [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)].map(|(sx, sy)| {
                    let i = (sy.min(s - 1) * s + sx.min(s - 1)) * 4;
                    &rgba[i..i + 4]
                });
            let o = (y * d + x) * 4;
            for c in 0..4 {
                out[o + c] = if srgb_colour && c < 3 {
                    encode_srgb(block.iter().map(|p| lut[p[c] as usize]).sum::<f32>() * 0.25)
                } else {
                    ((block.iter().map(|p| p[c] as u32).sum::<u32>() + 2) / 4) as u8
                };
            }
        }
    }
    out
}

/// Source span `[k * src / dst, (k + 1) * src / dst)` of each destination texel `k`, as
/// `(first_src_index, per_texel_overlap_weights)`.
fn box_spans(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    (0..dst)
        .map(|k| {
            let a = k as f64 * src as f64 / dst as f64;
            let b = (k + 1) as f64 * src as f64 / dst as f64;
            let first = a.floor() as usize;
            let last = ((b.ceil() as usize).max(first + 1)).min(src);
            let ws = (first..last).map(|i| ((b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0)) as f32).collect();
            (first, ws)
        })
        .collect()
}

/// Resample an RGBA8 image (`w x h`) to a square `dst x dst` layer. An image no larger than the
/// layer on either side is copied (when it is exactly `dst x dst`) or enlarged nearest-neighbour;
/// otherwise each layer texel is the area-weighted (box) average of the source texels it covers,
/// filtered as described in the module docs. A buffer too short for `w x h` gives a white layer.
pub fn resample_rgba_box(w: u32, h: u32, rgba: &[u8], dst: u32) -> Vec<u8> {
    let d = dst.max(1) as usize;
    let (sw, sh) = (w.max(1) as usize, h.max(1) as usize);
    let mut out = vec![255u8; d * d * 4];
    if rgba.len() < sw * sh * 4 {
        return out;
    }
    if sw <= d && sh <= d {
        for y in 0..d {
            let sy = (y * sh / d).min(sh - 1);
            for x in 0..d {
                let sx = (x * sw / d).min(sw - 1);
                let (si, di) = ((sy * sw + sx) * 4, (y * d + x) * 4);
                out[di..di + 4].copy_from_slice(&rgba[si..si + 4]);
            }
        }
        return out;
    }
    let (xs, ys) = (box_spans(sw, d), box_spans(sh, d));
    for (y, (fy, wy)) in ys.iter().enumerate() {
        for (x, (fx, wx)) in xs.iter().enumerate() {
            let mut acc = Acc::default();
            for (j, &ky) in wy.iter().enumerate() {
                for (i, &kx) in wx.iter().enumerate() {
                    if ky * kx > 0.0 {
                        let si = ((fy + j) * sw + fx + i) * 4;
                        acc.add(&rgba[si..si + 4], ky * kx);
                    }
                }
            }
            let di = (y * d + x) * 4;
            acc.write(&mut out[di..di + 4]);
        }
    }
    out
}

/// Resample a linear data RGBA8 image (`w x h`, e.g. ORM) to a square `dst x dst` layer: plain
/// area-weighted byte average per channel (no sRGB transfer, no alpha weighting), with nearest-
/// neighbour enlargement when `w <= dst && h <= dst`. A buffer too short for `w x h` gives an
/// all-255 layer.
pub fn resample_data_box(w: u32, h: u32, data: &[u8], dst: u32) -> Vec<u8> {
    let d = dst.max(1) as usize;
    let (sw, sh) = (w.max(1) as usize, h.max(1) as usize);
    let mut out = vec![255u8; d * d * 4];
    if data.len() < sw * sh * 4 {
        return out;
    }
    if sw <= d && sh <= d {
        for y in 0..d {
            let sy = (y * sh / d).min(sh - 1);
            for x in 0..d {
                let sx = (x * sw / d).min(sw - 1);
                let (si, di) = ((sy * sw + sx) * 4, (y * d + x) * 4);
                out[di..di + 4].copy_from_slice(&data[si..si + 4]);
            }
        }
        return out;
    }
    let (xs, ys) = (box_spans(sw, d), box_spans(sh, d));
    for (y, (fy, wy)) in ys.iter().enumerate() {
        for (x, (fx, wx)) in xs.iter().enumerate() {
            let mut sum = [0.0f32; 4];
            let mut w_sum = 0.0f32;
            for (j, &ky) in wy.iter().enumerate() {
                for (i, &kx) in wx.iter().enumerate() {
                    let wt = ky * kx;
                    if wt > 0.0 {
                        let si = ((fy + j) * sw + fx + i) * 4;
                        for c in 0..4 {
                            sum[c] += data[si + c] as f32 * wt;
                        }
                        w_sum += wt;
                    }
                }
            }
            let inv = 1.0 / w_sum.max(1.0e-12);
            let di = (y * d + x) * 4;
            for c in 0..4 {
                out[di + c] = (sum[c] * inv).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[inline]
fn decode_unit_normal(px: &[u8]) -> [f32; 3] {
    let x = 2.0 * (px[0] as f32 / 255.0) - 1.0;
    let y = 2.0 * (px[1] as f32 / 255.0) - 1.0;
    let z = 2.0 * (px[2] as f32 / 255.0) - 1.0;
    let len = (x * x + y * y + z * z).sqrt();
    if len < 1.0e-6 { [0.0, 0.0, 1.0] } else { [x / len, y / len, z / len] }
}

#[inline]
fn encode_normal_mean(m: [f32; 3]) -> [u8; 4] {
    let len = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    let u = if len < 1.0e-6 { [0.0, 0.0, 1.0] } else { [m[0] / len, m[1] / len, m[2] / len] };
    let enc = |v: f32| ((v + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
    let a = (len.clamp(0.0, 1.0) * 255.0).round() as u8;
    [enc(u[0]), enc(u[1]), enc(u[2]), a]
}

/// Resample a tangent-space normal RGBA8 image (`w x h`) to a square `dst x dst` layer. Each source
/// texel is decoded as `normalize(2 * rgb / 255 - 1) * (a / 255)` (degenerate vectors become
/// `(0, 0, 1)`). Reduction computes the area-weighted mean `m`, storing `normalize(m)` in `rgb` and
/// `|m|` (Toksvig mean length) in `a`. Enlargement and equal size copy the normalised texel with
/// alpha `255`. A buffer too short for `w x h` gives an all-`(128, 128, 255, 255)` layer.
pub fn resample_normal_box(w: u32, h: u32, data: &[u8], dst: u32) -> Vec<u8> {
    let d = dst.max(1) as usize;
    let (sw, sh) = (w.max(1) as usize, h.max(1) as usize);
    let mut out = vec![0u8; d * d * 4];
    if data.len() < sw * sh * 4 {
        for px in out.as_chunks_mut::<4>().0 {
            *px = [128, 128, 255, 255];
        }
        return out;
    }
    if sw <= d && sh <= d {
        for y in 0..d {
            let sy = (y * sh / d).min(sh - 1);
            for x in 0..d {
                let sx = (x * sw / d).min(sw - 1);
                let (si, di) = ((sy * sw + sx) * 4, (y * d + x) * 4);
                let u = decode_unit_normal(&data[si..si + 4]);
                out[di..di + 4].copy_from_slice(&encode_normal_mean(u));
            }
        }
        return out;
    }
    let (xs, ys) = (box_spans(sw, d), box_spans(sh, d));
    for (y, (fy, wy)) in ys.iter().enumerate() {
        for (x, (fx, wx)) in xs.iter().enumerate() {
            let mut sum = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for (j, &ky) in wy.iter().enumerate() {
                for (i, &kx) in wx.iter().enumerate() {
                    let wt = ky * kx;
                    if wt > 0.0 {
                        let si = ((fy + j) * sw + fx + i) * 4;
                        let u = decode_unit_normal(&data[si..si + 4]);
                        let a = data[si + 3] as f32 / 255.0;
                        let wa = wt * a;
                        sum[0] += u[0] * wa;
                        sum[1] += u[1] * wa;
                        sum[2] += u[2] * wa;
                        w_sum += wt;
                    }
                }
            }
            let inv = 1.0 / w_sum.max(1.0e-12);
            let m = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            let di = (y * d + x) * 4;
            out[di..di + 4].copy_from_slice(&encode_normal_mean(m));
        }
    }
    out
}

fn downsample_half_normal(rgba: &[u8], size: u32) -> Vec<u8> {
    let s = size.max(1) as usize;
    let d = (size / 2).max(1) as usize;
    let mut out = vec![0u8; d * d * 4];
    if rgba.len() < s * s * 4 {
        for px in out.as_chunks_mut::<4>().0 {
            *px = [128, 128, 255, 255];
        }
        return out;
    }
    for y in 0..d {
        for x in 0..d {
            let mut sum = [0.0f32; 3];
            for (sx, sy) in [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)] {
                let i = (sy.min(s - 1) * s + sx.min(s - 1)) * 4;
                let u = decode_unit_normal(&rgba[i..i + 4]);
                let a = rgba[i + 3] as f32 / 255.0;
                sum[0] += u[0] * a;
                sum[1] += u[1] * a;
                sum[2] += u[2] * a;
            }
            let m = [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25];
            let o = (y * d + x) * 4;
            out[o..o + 4].copy_from_slice(&encode_normal_mean(m));
        }
    }
    out
}

/// Mip levels `1..` of a normal layer of side `size` (as [`mip_chain`]: level 1 first, down to
/// `1x1`): each level is the 2x2 mean of the vectors `normalize(2 * rgb / 255 - 1) * (a / 255)` of
/// the level above, storing `normalize(m)` in `rgb` and `|m|` (Toksvig mean length) in `a`.
pub fn normal_mip_chain(data: &[u8], size: u32) -> Vec<Vec<u8>> {
    let mut levels: Vec<Vec<u8>> = Vec::new();
    let mut side = size.max(1);
    while side > 1 {
        let next = downsample_half_normal(levels.last().map_or(data, Vec::as_slice), side);
        side /= 2;
        levels.push(next);
    }
    levels
}

/// Level 0 and every mip of a layer of `kind`, in the shape [`layer_mip_chain`] returns
/// (`levels[0]` = level 0, `levels[k]` = mip `k`):
/// - [`MeshLayerKind::Colour`] -> `layer_mip_chain(data, size, physical)`
/// - [`MeshLayerKind::Normal`] -> `data` then [`normal_mip_chain`]
/// - [`MeshLayerKind::Data`] -> `data` then [`mip_chain_unweighted`]`(data, size, false)`
///
/// Normal and Data ignore `physical` and never bleed transparent texels.
pub fn layer_levels(data: &[u8], size: u32, kind: MeshLayerKind, physical: bool) -> Vec<Vec<u8>> {
    match kind {
        MeshLayerKind::Colour => layer_mip_chain(data, size, physical),
        MeshLayerKind::Normal => {
            let mut levels = Vec::with_capacity(mip_level_count(size) as usize);
            levels.push(data.to_vec());
            levels.extend(normal_mip_chain(data, size));
            levels
        }
        MeshLayerKind::Data => {
            let mut levels = Vec::with_capacity(mip_level_count(size) as usize);
            levels.push(data.to_vec());
            levels.extend(mip_chain_unweighted(data, size, false));
            levels
        }
    }
}

/// Reduce a square RGBA8 layer of side `from` to side `to < from` according to `kind`:
/// - [`MeshLayerKind::Colour`] from `1024` keeps [`reduce_large_layer`]'s point-sampled alpha so
///   cut-out edges agree with the CPU twin on baseline devices; from `2048` (opaque layers only)
///   or other sizes uses the linear-light colour area filter [`resample_rgba_box`].
/// - [`MeshLayerKind::Normal`] -> [`resample_normal_box`]
/// - [`MeshLayerKind::Data`] -> [`resample_data_box`]
///
/// At `to >= from` or a wrong byte size, returns a plain copy.
pub fn reduce_layer_of_kind(data: &[u8], from: u32, to: u32, kind: MeshLayerKind) -> Vec<u8> {
    let expected = (from as usize).saturating_mul(from as usize).saturating_mul(4);
    if to >= from || from == 0 || data.len() != expected {
        return data.to_vec();
    }
    if kind == MeshLayerKind::Colour && from == LARGE_MESH_TEX_SIZE {
        return reduce_large_layer(data, to);
    }
    resample_layer_of_kind(from, from, data, to, kind)
}

/// A large (`1024x1024`) layer as a renderer stores it at side `size < 1024` (baseline devices).
/// Thin wrapper around [`reduce_layer_of_kind`].
pub fn reduce_large_layer_of_kind(data: &[u8], size: u32, kind: MeshLayerKind) -> Vec<u8> {
    reduce_layer_of_kind(data, LARGE_MESH_TEX_SIZE, size, kind)
}

/// Resample an RGBA8 image (`w x h`) to a square `dst x dst` layer according to `kind`:
/// - [`MeshLayerKind::Colour`] -> [`resample_rgba_box`]
/// - [`MeshLayerKind::Normal`] -> [`resample_normal_box`]
/// - [`MeshLayerKind::Data`] -> [`resample_data_box`]
pub fn resample_layer_of_kind(w: u32, h: u32, data: &[u8], dst: u32, kind: MeshLayerKind) -> Vec<u8> {
    match kind {
        MeshLayerKind::Colour => resample_rgba_box(w, h, data, dst),
        MeshLayerKind::Normal => resample_normal_box(w, h, data, dst),
        MeshLayerKind::Data => resample_data_box(w, h, data, dst),
    }
}

/// Level-0 texel (column or row of a `1024x1024` large layer) under the centre of texel `t` of
/// that layer stored at side `size` (see [`reduce_large_layer`]).
pub fn stored_texel_source(t: u32, size: u32) -> u32 {
    let s = size.clamp(1, LARGE_MESH_TEX_SIZE) as u64;
    (((2 * t as u64 + 1) * LARGE_MESH_TEX_SIZE as u64) / (2 * s)).min(LARGE_MESH_TEX_SIZE as u64 - 1) as u32
}

/// A `1024x1024` large layer as a renderer stores it at side `size` (`256` on a device with only
/// the baseline limits): colour reduced with the area filter ([`resample_rgba_box`]), alpha
/// point-sampled, each stored texel keeping the alpha of the level-0 texel under its centre
/// ([`stored_texel_source`]). Alpha cutouts then stay a yes / no of real texels that the CPU
/// twin repeats (`bvh::tri_alpha_layers_stored`), instead of thresholding an average.
/// At `size` 1024 or more, or for a buffer that is not `1024x1024` RGBA8, a plain copy.
pub fn reduce_large_layer(rgba: &[u8], size: u32) -> Vec<u8> {
    let large = LARGE_MESH_TEX_SIZE;
    if size >= large || rgba.len() != LARGE_MESH_TEX_BYTES {
        return rgba.to_vec();
    }
    let mut out = resample_rgba_box(large, large, rgba, size);
    let s = size.max(1);
    for y in 0..s {
        let sy = stored_texel_source(y, s) as usize;
        for x in 0..s {
            let sx = stored_texel_source(x, s) as usize;
            out[((y * s + x) * 4 + 3) as usize] = rgba[(sy * large as usize + sx) * 4 + 3];
        }
    }
    out
}

/// [`resample_rgba_box`] to a standard `256x256` layer.
pub fn resample_rgba_box_256(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    resample_rgba_box(w, h, rgba, MESH_TEX_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker(size: usize) -> Vec<u8> {
        (0..size * size)
            .flat_map(|i| {
                let v = if (i % size + i / size).is_multiple_of(2) { 0 } else { 255 };
                [v, v, v, 255]
            })
            .collect()
    }

    #[test]
    fn srgb_encoding_matches_rounding_the_exact_curve() {
        for i in 0..=1000 {
            let v = i as f32 / 1000.0;
            let want = (crate::math::linear_to_srgb(v) * 255.0).round() as u8;
            assert!(encode_srgb(v).abs_diff(want) <= 1, "{v}: {} vs {want}", encode_srgb(v));
        }
        for b in 0..=255u8 {
            assert_eq!(encode_srgb(decode_lut()[b as usize]), b, "byte {b} does not round-trip");
        }
    }

    #[test]
    fn mip_chain_of_a_checker_is_linear_mid_grey_down_to_one_texel() {
        let levels = mip_chain(&checker(256), 256);
        assert_eq!(levels.len(), 8);
        assert_eq!(mip_level_count(256), 9);
        assert_eq!(mip_level_count(1024), 11);
        for (i, level) in levels.iter().enumerate() {
            let side = 128 >> i;
            assert_eq!(level.len(), side * side * 4, "level {}", i + 1);
            // Black and white average to linear 0.5, which is sRGB 188 (not 128).
            assert!(level.chunks(4).all(|p| p == [188, 188, 188, 255]), "level {}: {:?}", i + 1, &level[..8]);
        }
    }

    #[test]
    fn transparent_texels_do_not_darken_the_colour_and_alpha_averages() {
        // Left column transparent black, right column opaque red: the mip is red at half alpha.
        let mut l = Vec::new();
        for _ in 0..2 {
            l.extend_from_slice(&[0, 0, 0, 0, 200, 30, 30, 255]);
        }
        let m = downsample_half(&l, 2);
        assert_eq!(m, vec![200, 30, 30, 128]);
        // All transparent: the plain average colour.
        let t = vec![255, 255, 255, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0];
        assert_eq!(downsample_half(&t, 2), vec![188, 188, 188, 0]);
    }

    #[test]
    fn transparent_texels_take_the_colour_of_the_nearest_visible_ones() {
        // 8x8: column 0 opaque red, column 5 opaque blue, the rest transparent black.
        let s = 8usize;
        let mut l = vec![0u8; s * s * 4];
        for y in 0..s {
            l[(y * s) * 4..(y * s) * 4 + 4].copy_from_slice(&[200, 20, 20, 255]);
            l[(y * s + 5) * 4..(y * s + 5) * 4 + 4].copy_from_slice(&[20, 20, 200, 255]);
        }
        let b = bleed_transparent_texels(&l, s as u32).expect("has transparent texels");
        let px = |x: usize, y: usize| &b[(y * s + x) * 4..(y * s + x) * 4 + 4];
        for y in 0..s {
            // Visible texels and every alpha are unchanged.
            assert_eq!(px(0, y), &[200, 20, 20, 255]);
            assert_eq!(px(5, y), &[20, 20, 200, 255]);
            assert!((0..s).all(|x| px(x, y)[3] == l[(y * s + x) * 4 + 3]));
            // Direct neighbours take the neighbour's colour (column 7 wraps to column 0).
            assert_eq!(&px(1, y)[..3], &[200, 20, 20]);
            assert_eq!(&px(7, y)[..3], &[200, 20, 20]);
            assert_eq!(&px(4, y)[..3], &[20, 20, 200]);
            assert_eq!(&px(6, y)[..3], &[20, 20, 200]);
            // Nothing stays black.
            assert!(
                (0..s).all(|x| px(x, y)[..3].iter().any(|&c| c >= 20)),
                "row {y}: {:?}",
                &b[y * s * 4..(y + 1) * s * 4]
            );
        }
        // Far from any visible texel (pull-push): a 64x64 layer with one opaque green texel.
        let mut g = vec![0u8; 64 * 64 * 4];
        g[(10 * 64 + 10) * 4..(10 * 64 + 10) * 4 + 4].copy_from_slice(&[30, 220, 60, 255]);
        let gb = bleed_transparent_texels(&g, 64).unwrap();
        assert!(gb.chunks(4).all(|p| p[..3] == [30, 220, 60]), "pull-push leaves texels unfilled");
        // Nothing to do: fully opaque or fully transparent layers.
        assert!(bleed_transparent_texels(&checker(4), 4).is_none());
        assert!(bleed_transparent_texels(&[0u8; 64], 4).is_none());
    }

    #[test]
    fn a_reduced_large_layer_point_samples_alpha_and_averages_colour() {
        assert_eq!((stored_texel_source(0, 256), stored_texel_source(255, 256)), (2, 1022));
        assert_eq!((stored_texel_source(0, 1024), stored_texel_source(1023, 1024)), (0, 1023));
        // Two-texel alpha stripes over one-texel black / white colour stripes.
        let l: Vec<u8> = (0..1024 * 1024)
            .flat_map(|i| {
                let x = i % 1024;
                let v = if x % 2 == 0 { 0 } else { 255 };
                [v, v, v, if (x / 2) % 2 == 1 { 255 } else { 0 }]
            })
            .collect();
        let r = reduce_large_layer(&l, 256);
        assert_eq!(r.len(), 256 * 256 * 4);
        for p in r.chunks(4) {
            // Alpha of texel 4t + 2 (opaque); colour the average of the visible texels 2 and 3.
            assert_eq!(p, [188, 188, 188, 255]);
        }
        assert_eq!(reduce_large_layer(&l, 1024), l);
    }

    #[test]
    fn box_resampling_averages_instead_of_picking_one_texel() {
        // 1024 one-texel stripes to 256: every 4-texel span is half black, half white.
        let stripes: Vec<u8> =
            (0..1024 * 1024).flat_map(|i| if i % 2 == 0 { [0, 0, 0, 255] } else { [255, 255, 255, 255] }).collect();
        let box256 = resample_rgba_box(1024, 1024, &stripes, 256);
        assert!(box256.chunks(4).all(|p| p == [188, 188, 188, 255]));
        let nearest = crate::gltf_import::resample_rgba_256(1024, 1024, &stripes);
        assert!(nearest.chunks(4).all(|p| p[0] == 0), "nearest picks the black texel of every span");
        // A non-integer ratio (300 -> 256) keeps a flat colour flat and stays in range.
        let flat: Vec<u8> = (0..300 * 200).flat_map(|_| [10, 120, 250, 255]).collect();
        assert!(resample_rgba_box(300, 200, &flat, 256).chunks(4).all(|p| p == [10, 120, 250, 255]));
        // Exactly the layer size is an exact copy; smaller images are enlarged nearest-neighbour.
        let c = checker(256);
        assert_eq!(resample_rgba_box(256, 256, &c, 256), c);
        let small = checker(2);
        let big = resample_rgba_box(2, 2, &small, 256);
        assert_eq!(&big[..4], &[0, 0, 0, 255]);
        assert_eq!(&big[128 * 4..128 * 4 + 4], &[255, 255, 255, 255]);
    }

    #[test]
    fn data_resampling_averages_bytes_without_srgb_or_alpha() {
        let src = [0u8, 0, 0, 0, 255, 255, 255, 255];
        let data_avg = resample_data_box(2, 1, &src, 1);
        assert_eq!(data_avg, vec![128, 128, 128, 128]);
        let col_avg = resample_rgba_box(2, 1, &src, 1);
        assert_ne!(col_avg, data_avg);
        // Short buffer gives all-255.
        assert_eq!(resample_data_box(4, 4, &[0u8; 4], 2), vec![255u8; 16]);
    }

    #[test]
    fn normals_are_renormalised_after_reduction() {
        // 2x2 image: left column +x (255, 128, 128, 255), right column +y (128, 255, 128, 255).
        let mut src = Vec::with_capacity(16);
        for _ in 0..2 {
            src.extend_from_slice(&[255, 128, 128, 255, 128, 255, 128, 255]);
        }
        let out = resample_normal_box(2, 2, &src, 1);
        assert_eq!(out.len(), 4);
        let nx = 2.0 * (out[0] as f32 / 255.0) - 1.0;
        let ny = 2.0 * (out[1] as f32 / 255.0) - 1.0;
        let nz = 2.0 * (out[2] as f32 / 255.0) - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() < 0.02, "expected unit normal, got ({nx}, {ny}, {nz}) len={len}");
        let ang_deg = ny.atan2(nx).to_degrees();
        assert!((ang_deg - 45.0).abs() < 1.0, "expected 45 deg, got {ang_deg:.3} deg");
        assert!(out[3].abs_diff(180) <= 1, "expected alpha ~180 (255 * 0.7071), got {}", out[3]);
        // Short buffer gives flat +z (128, 128, 255, 255).
        assert_eq!(resample_normal_box(4, 4, &[0u8; 4], 1), vec![128, 128, 255, 255]);
    }

    #[test]
    fn normal_mips_renormalise_and_store_the_mean_length() {
        // 4x4 alternating (+0.6, 0, 0.8) and (-0.6, 0, 0.8) columns.
        let pos_x = encode_normal_mean([0.6, 0.0, 0.8]);
        let neg_x = encode_normal_mean([-0.6, 0.0, 0.8]);
        let mut src = Vec::with_capacity(4 * 4 * 4);
        for _y in 0..4 {
            for x in 0..4 {
                src.extend_from_slice(if x % 2 == 0 { &pos_x } else { &neg_x });
            }
        }
        let mips = normal_mip_chain(&src, 4);
        let ref_mips = mip_chain(&src, 4);
        assert_eq!(mips.len(), ref_mips.len());
        for (a, b) in mips.iter().zip(&ref_mips) {
            assert_eq!(a.len(), b.len());
        }
        let expected_a = (255.0 * 0.8f32).round() as u8;
        for &p in mips[0].as_chunks::<4>().0 {
            let nx = 2.0 * (p[0] as f32 / 255.0) - 1.0;
            let ny = 2.0 * (p[1] as f32 / 255.0) - 1.0;
            let nz = 2.0 * (p[2] as f32 / 255.0) - 1.0;
            assert!(nx.abs() <= 1.0 / 127.0 && ny.abs() <= 1.0 / 127.0 && (nz - 1.0).abs() <= 1.0 / 127.0, "{p:?}");
            assert!(p[3].abs_diff(expected_a) <= 1, "expected alpha ~{expected_a}, got {}", p[3]);
        }
        // Flat (0, 0, 1) keeps alpha 255 at every level.
        let flat_px = encode_normal_mean([0.0, 0.0, 1.0]);
        let flat: Vec<u8> = (0..16).flat_map(|_| flat_px).collect();
        for level in normal_mip_chain(&flat, 4) {
            assert!(level.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        }
    }

    #[test]
    fn data_mips_average_bytes() {
        let src = [255, 0, 255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 255, 255, 255];
        let data_levels = layer_levels(&src, 2, MeshLayerKind::Data, false);
        assert_eq!(data_levels[1], vec![255, 128, 255, 255]);
        let col_levels = layer_levels(&src, 2, MeshLayerKind::Colour, false);
        assert_eq!(col_levels[1][1], 188);
    }

    #[test]
    fn layer_levels_routes_by_kind() {
        let src = checker(4);
        assert_eq!(layer_levels(&src, 4, MeshLayerKind::Colour, false), layer_mip_chain(&src, 4, false));
        assert_eq!(layer_levels(&src, 4, MeshLayerKind::Colour, true), layer_mip_chain(&src, 4, true));
        let n_levels = layer_levels(&src, 4, MeshLayerKind::Normal, false);
        assert_eq!(n_levels[0], src);
        assert_eq!(&n_levels[1..], normal_mip_chain(&src, 4).as_slice());
        let d_levels = layer_levels(&src, 4, MeshLayerKind::Data, false);
        assert_eq!(d_levels[0], src);
        assert_eq!(&d_levels[1..], mip_chain_unweighted(&src, 4, false).as_slice());
    }

    #[test]
    fn baseline_reduction_follows_the_kind() {
        let stripes: Vec<u8> = (0..1024 * 1024)
            .flat_map(|i| {
                let v = if i % 2 == 0 { 0 } else { 255 };
                [v, v, v, 255]
            })
            .collect();
        let data_256 = reduce_large_layer_of_kind(&stripes, 256, MeshLayerKind::Data);
        assert!(data_256.as_chunks::<4>().0.iter().all(|&p| p == [128, 128, 128, 255]));
        let col_256 = reduce_large_layer_of_kind(&stripes, 256, MeshLayerKind::Colour);
        assert_eq!(col_256, reduce_large_layer(&stripes, 256));
    }
}
