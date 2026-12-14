//! Level-0 texture layer lookup, linear-space bilinear filtering, and tangent-space green-axis
//! convention shared by mesh materials and cell material overrides.

use super::scene::RefTextures;
use manifold_assets::math::srgb_to_linear;
use manifold_assets::{MESH_TEX_CLASS_MASK, MESH_TEX_HUGE_BITS, MESH_TEX_INDEX_MASK, MESH_TEX_LARGE_BIT, NO_MESH_TEX};
use std::sync::OnceLock;

/// Colour transfer encoding of a texture's RGB channels (alpha is always linear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    /// Exact IEC 61966-2-1 sRGB EOTF applied to each texel before bilinear blending.
    Srgb,
    /// Linear `u8 / 255.0` channels.
    Linear,
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

/// Resolve a packed `tex_layer` handle to `(rgba8_bytes, side)` at level 0.
///
/// Checks `NO_MESH_TEX` first, then decodes the class bits (`0` = 256, `MESH_TEX_LARGE_BIT` = 1024,
/// `MESH_TEX_HUGE_BITS` = 2048; reserved class `0x4000_0000` returns `None`). Returns `None` for
/// out-of-range indices or non-square buffers.
pub(crate) fn layer<'a>(t: &RefTextures<'a>, word: u32) -> Option<(&'a [u8], u32)> {
    if word == NO_MESH_TEX {
        return None;
    }
    let class = word & MESH_TEX_CLASS_MASK;
    let index = (word & MESH_TEX_INDEX_MASK) as usize;
    let bytes = if class == 0 {
        t.small.get(index).copied()?
    } else if class == MESH_TEX_LARGE_BIT {
        t.large.get(index).copied()?
    } else if class == MESH_TEX_HUGE_BITS {
        t.huge.get(index).copied()?
    } else {
        return None;
    };
    if bytes.len() < 4 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let pixels = bytes.len() / 4;
    let side = (pixels as f64).sqrt().round() as usize;
    if side == 0 || side.checked_mul(side) != Some(pixels) {
        return None;
    }
    Some((bytes, side as u32))
}

#[inline]
fn decode_texel(bytes: &[u8], idx: usize, enc: Encoding) -> [f32; 4] {
    let o = idx * 4;
    let r = bytes[o];
    let g = bytes[o + 1];
    let b = bytes[o + 2];
    let a = bytes[o + 3] as f32 / 255.0;
    match enc {
        Encoding::Srgb => {
            let lut = srgb_lut();
            [lut[r as usize], lut[g as usize], lut[b as usize], a]
        }
        Encoding::Linear => [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a],
    }
}

/// Bilinear level-0 sample of a square RGBA8 `layer` (`side x side`, row `j = 0` first) at
/// unwrapped `uv` (repeat-wrapped). Texel `(i, j)` is centred at `((i + 0.5) / side, (j + 0.5) / side)`.
///
/// For [`Encoding::Srgb`], each of the four texels is decoded via exact sRGB EOTF before blending;
/// alpha is always linear.
pub(crate) fn sample_bilinear(layer: &[u8], side: u32, uv: [f32; 2], enc: Encoding) -> [f32; 4] {
    if side == 0 || layer.len() < (side as usize * side as usize * 4) {
        return [1.0; 4];
    }
    let s = side as i32;
    let sf = side as f32;
    let u = uv[0] - uv[0].floor();
    let v = uv[1] - uv[1].floor();
    let fx = u * sf - 0.5;
    let fy = v * sf - 0.5;
    let i0 = fx.floor() as i32;
    let j0 = fy.floor() as i32;
    let tx = fx - i0 as f32;
    let ty = fy - j0 as f32;
    let x0 = i0.rem_euclid(s) as usize;
    let x1 = (i0 + 1).rem_euclid(s) as usize;
    let y0 = j0.rem_euclid(s) as usize;
    let y1 = (j0 + 1).rem_euclid(s) as usize;
    let stride = side as usize;

    let c00 = decode_texel(layer, y0 * stride + x0, enc);
    let c10 = decode_texel(layer, y0 * stride + x1, enc);
    let c01 = decode_texel(layer, y1 * stride + x0, enc);
    let c11 = decode_texel(layer, y1 * stride + x1, enc);

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
    ]
}

/// Tangent-space green-channel world axis derived from bitangent `b` (`+v`, pointing image-down).
///
/// glTF / OpenGL normal maps (`y_down == false`) encode `+Y = image-up` (`-b`), while DirectX
/// normal maps (`y_down == true`) encode `+Y = image-down` (`+b`). Shared by meshes and cell
/// material overrides so both follow one convention.
#[inline]
pub(crate) fn green_axis(b: [f32; 3], y_down: bool) -> [f32; 3] {
    if y_down { b } else { [-b[0], -b[1], -b[2]] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_sampling_matches_hand_values() {
        // 4x4 layer with known values: row 0 = [0, 255, 128, 64] in R, distinct G/B/A.
        let side = 4u32;
        let mut data = vec![0u8; (side * side * 4) as usize];
        let set = |buf: &mut [u8], x: usize, y: usize, rgba: [u8; 4]| {
            let o = (y * side as usize + x) * 4;
            buf[o..o + 4].copy_from_slice(&rgba);
        };
        set(&mut data, 0, 0, [0, 0, 0, 255]);
        set(&mut data, 1, 0, [255, 255, 255, 128]);
        set(&mut data, 2, 0, [128, 64, 32, 64]);
        set(&mut data, 3, 0, [255, 0, 0, 255]);
        set(&mut data, 0, 1, [0, 255, 0, 255]);
        set(&mut data, 1, 1, [0, 0, 255, 255]);

        // Exact texel centres: (i + 0.5) / 4.
        let c00 = sample_bilinear(&data, side, [0.125, 0.125], Encoding::Linear);
        assert!((c00[0] - 0.0).abs() < 1.0e-6 && (c00[3] - 1.0).abs() < 1.0e-6);
        let c20 = sample_bilinear(&data, side, [0.625, 0.125], Encoding::Linear);
        assert!((c20[0] - 128.0 / 255.0).abs() < 1.0e-6);
        assert!((c20[1] - 64.0 / 255.0).abs() < 1.0e-6);
        assert!((c20[2] - 32.0 / 255.0).abs() < 1.0e-6);
        assert!((c20[3] - 64.0 / 255.0).abs() < 1.0e-6);

        // Midpoint between (0, 0) black and (1, 0) white: u = 0.25, v = 0.125.
        // Linear encoding: 0.5; sRGB decoding before blending ALSO gives 0.5 (NOT srgb_to_linear(0.5) = 0.214).
        let mid_lin = sample_bilinear(&data, side, [0.25, 0.125], Encoding::Linear);
        assert!((mid_lin[0] - 0.5).abs() < 1.0e-6);
        assert!((mid_lin[3] - (1.0 + 128.0 / 255.0) * 0.5).abs() < 1.0e-6);

        let mid_srgb = sample_bilinear(&data, side, [0.25, 0.125], Encoding::Srgb);
        assert!((mid_srgb[0] - 0.5).abs() < 1.0e-6, "got {}, expected 0.5 (linear blend)", mid_srgb[0]);
        assert!((mid_srgb[1] - 0.5).abs() < 1.0e-6);
        assert!((mid_srgb[2] - 0.5).abs() < 1.0e-6);

        // Wrap at u = 1.0: midpoint between x=3 ([255,0,0]) and x=0 ([0,0,0]) -> R = 0.5.
        let wrap1 = sample_bilinear(&data, side, [1.0, 0.125], Encoding::Srgb);
        assert!((wrap1[0] - 0.5).abs() < 1.0e-6);

        // Negative wrap at u = -0.125 -> u = 0.875 -> exact centre of x=3 ([255,0,0]).
        let wrap_neg = sample_bilinear(&data, side, [-0.125, 0.125], Encoding::Linear);
        assert!((wrap_neg[0] - 1.0).abs() < 1.0e-6 && wrap_neg[1].abs() < 1.0e-6);
    }

    #[test]
    fn class_bits_select_the_layer() {
        let small = vec![10u8; 4 * 4 * 4];
        let large = vec![20u8; 8 * 8 * 4];
        let huge = vec![30u8; 16 * 16 * 4];
        let textures = RefTextures { small: vec![&small], large: vec![&large], huge: vec![&huge] };

        let (b, s) = layer(&textures, 0).expect("small layer 0");
        assert_eq!((b[0], s), (10, 4));

        let (b, s) = layer(&textures, MESH_TEX_LARGE_BIT).expect("large layer 0");
        assert_eq!((b[0], s), (20, 8));

        let (b, s) = layer(&textures, MESH_TEX_HUGE_BITS).expect("huge layer 0");
        assert_eq!((b[0], s), (30, 16));

        assert!(layer(&textures, NO_MESH_TEX).is_none());
        // Reserved 01 class (0x4000_0000).
        assert!(layer(&textures, 0x4000_0000).is_none());
        // Out-of-range index.
        assert!(layer(&textures, 5).is_none());
        assert!(layer(&textures, MESH_TEX_LARGE_BIT | 3).is_none());
    }
}
