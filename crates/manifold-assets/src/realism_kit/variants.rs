//! Material variants group (`variants`): 32 hue-, roughness-, and normal-strength-shifted variants
//! of the four base tileable surface sets (8 per base set, streamed to disk one variant at a time).

use super::manifest::KitSurfaceEntry;
use super::maps::{encode_png_rgba8, height_to_normal_map, luminance_rec709};
use super::surfaces::{SurfaceKind, build_surface, surface_size};
use super::{KitGroup, KitOptions, KitSink, group_rng};
use crate::math::{linear_to_srgb, srgb_to_linear};
use std::collections::BTreeMap;

const HUE_SHIFTS_DEG: [f32; 8] = [-12.0, -6.0, 6.0, 12.0, -10.0, -4.0, 4.0, 10.0];
const ROUGH_DELTAS: [f32; 8] = [-0.11, -0.09, -0.07, -0.05, 0.05, 0.07, 0.09, 0.11];
const NORMAL_STRENGTHS: [f32; 8] = [0.80, 0.90, 1.00, 1.10, 0.95, 1.05, 1.15, 0.85];

/// Rotate linear RGB's chromaticity in YIQ space by `hue_deg` with optional zero-luminance warmth
/// offset `i_bias`, preserving luminance `Y`.
#[inline]
fn rotate_hue_yiq_linear(rgb: [f32; 3], cos_h: f32, sin_h: f32, i_bias: f32) -> [f32; 3] {
    let [r, g, b] = rgb;
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let i = 0.596 * r - 0.274 * g - 0.322 * b;
    let q = 0.211 * r - 0.523 * g + 0.312 * b;
    let i2 = i * cos_h - q * sin_h + i_bias;
    let q2 = i * sin_h + q * cos_h;
    let mut out = [
        (y + 0.9563 * i2 + 0.6210 * q2).clamp(0.0, 1.0),
        (y - 0.2721 * i2 - 0.6474 * q2).clamp(0.0, 1.0),
        (y - 1.1070 * i2 + 1.7046 * q2).clamp(0.0, 1.0),
    ];
    let y709_in = luminance_rec709(rgb);
    let y709_out = luminance_rec709(out);
    if y709_out > 1.0e-6 {
        let s = y709_in / y709_out;
        out = [
            (out[0] * s).clamp(0.0, 1.0),
            (out[1] * s).clamp(0.0, 1.0),
            (out[2] * s).clamp(0.0, 1.0),
        ];
    }
    out
}

/// Generate the `variants` group (32 material sets: 8 variants per base [`SurfaceKind`]).
pub(crate) fn generate_variants(opts: &KitOptions, sink: &mut dyn KitSink) -> Result<Vec<KitSurfaceEntry>, String> {
    let size = surface_size(opts.profile);
    let mut surf_rng = group_rng(opts.seed, KitGroup::Surfaces);
    let mut entries = Vec::with_capacity(SurfaceKind::ALL.len() * 8);

    let texel_count = (size as usize) * (size as usize);

    for kind in SurfaceKind::ALL {
        let base_seed = surf_rng.next_u32();
        let base = build_surface(kind, size, base_seed)?;
        let base_name = kind.name();
        let tile_m = kind.tile_m();
        let height_range_m = kind.height_range_m();
        let texel_m = tile_m / size as f32;

        // Pre-decode base linear RGB once per base set so 8 variants reuse it cleanly.
        let mut base_lin = Vec::with_capacity(texel_count);
        for px in base.albedo.as_chunks::<4>().0 {
            base_lin.push([
                srgb_to_linear(px[0] as f32 / 255.0),
                srgb_to_linear(px[1] as f32 / 255.0),
                srgb_to_linear(px[2] as f32 / 255.0),
            ]);
        }

        for k in 0..8usize {
            let hue_deg = HUE_SHIFTS_DEG[k];
            let rough_delta = ROUGH_DELTAS[k];
            let normal_strength = NORMAL_STRENGTHS[k];
            let (sin_h, cos_h) = hue_deg.to_radians().sin_cos();
            let i_bias = (k as f32 - 3.5) * 0.0025;

            let mut var_albedo = vec![255u8; texel_count * 4];
            for (idx, &lin) in base_lin.iter().enumerate() {
                let rot = rotate_hue_yiq_linear(lin, cos_h, sin_h, i_bias);
                let o = idx * 4;
                var_albedo[o] = (linear_to_srgb(rot[0]) * 255.0).round() as u8;
                var_albedo[o + 1] = (linear_to_srgb(rot[1]) * 255.0).round() as u8;
                var_albedo[o + 2] = (linear_to_srgb(rot[2]) * 255.0).round() as u8;
                var_albedo[o + 3] = 255;
            }

            let scaled_h: Vec<f32> = base.height.iter().map(|&h| h * height_range_m * normal_strength).collect();
            let var_normal = height_to_normal_map(&scaled_h, size, size, texel_m, true);

            let mut var_orm = base.orm.clone();
            for px in var_orm.as_chunks_mut::<4>().0 {
                let g = (px[1] as f32 / 255.0 + rough_delta).clamp(0.04, 1.0);
                px[1] = (g * 255.0).round() as u8;
            }

            let var_name = format!("{base_name}_v{k}");
            let albedo_path = format!("surfaces/{var_name}/albedo.png");
            let normal_path = format!("surfaces/{var_name}/normal.png");
            let orm_path = format!("surfaces/{var_name}/orm.png");

            sink.put(&albedo_path, &encode_png_rgba8(size, size, &var_albedo)?)?;
            sink.put(&normal_path, &encode_png_rgba8(size, size, &var_normal)?)?;
            sink.put(&orm_path, &encode_png_rgba8(size, size, &var_orm)?)?;

            let mut facts = BTreeMap::new();
            facts.insert("hue_deg".to_string(), f64::from(hue_deg));
            facts.insert("normal_strength".to_string(), f64::from(normal_strength));
            facts.insert("roughness_delta".to_string(), f64::from(rough_delta));
            facts.insert("texel_mm".to_string(), f64::from(tile_m) / f64::from(size) * 1000.0);
            facts.insert("world_uv_scale_cells".to_string(), f64::from(tile_m) / 2.0);

            entries.push(KitSurfaceEntry {
                name: var_name,
                group: KitGroup::Variants.name().to_string(),
                base_material: kind.base_slug().to_string(),
                size_px: size,
                tile_m: f64::from(tile_m),
                height_range_m: f64::from(height_range_m),
                albedo: albedo_path,
                normal: normal_path,
                orm: orm_path,
                height: None,
                normal_convention: "opengl".to_string(),
                upright: true,
                variant_of: Some(base_name.to_string()),
                tags: vec!["surface".to_string(), "variant".to_string()],
                facts,
                notes: format!(
                    "variant {k} of {base_name} (hue {hue_deg:+.0} deg, roughness {rough_delta:+.2}, normal x{normal_strength:.1})"
                ),
            });
        }
    }

    Ok(entries)
}
