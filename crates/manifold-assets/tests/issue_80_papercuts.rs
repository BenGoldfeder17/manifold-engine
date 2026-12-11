//! GitHub issue 80: `DECAL_TILE` is re-exported at the crate root, and the built-in
//! `decal::JUMP_CHEVRON` draws three pale chevrons (a tint gives the tint's colour) instead of a
//! teal ring with a tiny `^^^` inside.

use manifold_assets::{AtlasImage, decal_atlas};
use manifold_core::consts::decal;

/// Pixels with at least this alpha count as the decal's art.
const OPAQUE: u8 = 128;

#[test]
fn decal_tile_is_reexported() {
    assert_eq!(manifold_assets::DECAL_TILE, 128);
    assert_eq!(manifold_assets::DECAL_TILE, manifold_assets::atlas::DECAL_TILE);
}

/// The JUMP_CHEVRON tile of the built-in decal atlas: the atlas and the tile's pixel rect
/// `(x0, y0, size)`.
fn chevron_tile() -> (AtlasImage, u32, u32, u32) {
    let (img, rects) = decal_atlas();
    let uv = rects[decal::JUMP_CHEVRON as usize].uv;
    let x0 = (uv[0] * img.width as f32).round() as u32;
    let y0 = (uv[1] * img.height as f32).round() as u32;
    let x1 = (uv[2] * img.width as f32).round() as u32;
    let size = x1 - x0;
    assert_eq!(size, manifold_assets::DECAL_TILE);
    (img, x0, y0, size)
}

fn px(img: &AtlasImage, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [img.rgba[i], img.rgba[i + 1], img.rgba[i + 2], img.rgba[i + 3]]
}

/// RGB in `0..1` of every opaque pixel of the tile.
fn opaque_pixels() -> Vec<[f32; 3]> {
    let (img, x0, y0, size) = chevron_tile();
    let mut out = Vec::new();
    for y in y0..y0 + size {
        for x in x0..x0 + size {
            let c = px(&img, x, y);
            if c[3] >= OPAQUE {
                out.push([c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]);
            }
        }
    }
    out
}

#[test]
fn jump_chevron_is_pale_and_has_three_chevrons() {
    let px_list = opaque_pixels();
    assert!(px_list.len() > 500, "the tile has art ({} opaque pixels)", px_list.len());
    let mean_sat = px_list
        .iter()
        .map(|c| {
            let mx = c[0].max(c[1]).max(c[2]);
            let mn = c[0].min(c[1]).min(c[2]);
            if mx > 0.0 { (mx - mn) / mx } else { 0.0 }
        })
        .sum::<f32>()
        / px_list.len() as f32;
    assert!(mean_sat < 0.15, "mean saturation {mean_sat:.3} is not pale (< 0.15)");

    // A vertical scan down the tile's centre column crosses one solid run per chevron.
    let (img, x0, y0, size) = chevron_tile();
    let cx = x0 + size / 2;
    let mut runs = 0;
    let mut inside = false;
    for y in y0..y0 + size {
        let opaque = px(&img, cx, y)[3] >= OPAQUE;
        if opaque && !inside {
            runs += 1;
        }
        inside = opaque;
    }
    assert_eq!(runs, 3, "a vertical scan through the tile centre crosses {runs} opaque runs");

    // The chevrons point up (toward smaller y): at the top of each run the art is only at the
    // centre column; the arms spread sideways further down.
    let first_y = (y0..y0 + size).find(|&y| px(&img, cx, y)[3] >= OPAQUE).unwrap();
    let side = size / 5;
    assert!(px(&img, cx - side, first_y)[3] < OPAQUE && px(&img, cx + side, first_y)[3] < OPAQUE);
    let arms_y = (first_y..y0 + size)
        .find(|&y| px(&img, cx - side, y)[3] >= OPAQUE && px(&img, cx + side, y)[3] >= OPAQUE);
    assert!(arms_y.is_some_and(|y| y > first_y), "the arms run down from the tip");
}

#[test]
fn jump_chevron_takes_an_orange_tint() {
    // `PlacedDecal::tint` multiplies the atlas colour.
    let tint = [1.0f32, 0.55, 0.1];
    let px_list = opaque_pixels();
    let n = px_list.len() as f32;
    let mut mean = [0.0f32; 3];
    for c in &px_list {
        for k in 0..3 {
            mean[k] += c[k] * tint[k] / n;
        }
    }
    let [r, g, b] = mean;
    assert!(r > g + 0.2 && g > b + 0.2, "tinted mean {mean:?} is not orange (R > G > B)");
    assert!((g / r - 0.55).abs() < 0.08, "tinted G/R = {:.3}, expected about 0.55", g / r);
}
