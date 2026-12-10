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

/// `true` when `tex_layer` names a layer of the large array (and is not `NO_MESH_TEX`).
pub fn is_large_layer(tex_layer: u32) -> bool {
    tex_layer != crate::bvh::NO_MESH_TEX && tex_layer & MESH_TEX_LARGE_BIT != 0
}

/// Number of mip levels of a square layer of side `size` (down to 1x1).
pub fn mip_level_count(size: u32) -> u32 {
    32 - size.max(1).leading_zeros()
}

fn decode_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

/// Linear values halfway (in encoded space) between consecutive sRGB bytes.
fn encode_thresholds() -> &'static [f32; 255] {
    static T: OnceLock<[f32; 255]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| srgb_to_linear((i as f32 + 0.5) / 255.0)))
}

/// Linear `0..1` to the nearest sRGB-encoded byte (same as rounding `linear_to_srgb(v) * 255`).
fn encode_srgb(v: f32) -> u8 {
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
    // Source span [k * n / d, (k + 1) * n / d) of destination texel k, as (first, last, weights).
    let spans = |n: usize| -> Vec<(usize, Vec<f32>)> {
        (0..d)
            .map(|k| {
                let a = k as f64 * n as f64 / d as f64;
                let b = (k + 1) as f64 * n as f64 / d as f64;
                let first = a.floor() as usize;
                let last = ((b.ceil() as usize).max(first + 1)).min(n);
                let ws = (first..last)
                    .map(|i| ((b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0)) as f32)
                    .collect();
                (first, ws)
            })
            .collect()
    };
    let (xs, ys) = (spans(sw), spans(sh));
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
                let v = if (i % size + i / size) % 2 == 0 { 0 } else { 255 };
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
}
