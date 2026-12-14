//! Image comparison metrics between a GPU render and the CPU path-traced reference:
//! 3x3 box-filtered MARE, noise-corrected Laplacian high-frequency energy ratio,
//! tone-mapped SSIM, region means, and contact-shadow ratio error.

use super::camera::RefCrop;
use super::render::{AOV_MISS, AOV_NONFINITE, AOV_SUN, AOV_UNSUPPORTED, AOV_VIEW_MODEL, RefImage};
use super::scene::REF_LUMA;
use crate::GBufferReadback;
use serde::Serialize;

/// Borrowed image pair and validity mask for metric functions.
#[derive(Clone, Copy, Debug)]
pub struct CompareInput<'a> {
    pub width: u32,
    pub height: u32,
    /// Candidate (GPU) linear RGB radiance (`width * height`).
    pub test: &'a [[f32; 3]],
    /// Reference (CPU) linear RGB radiance (`width * height`).
    pub reference: &'a [[f32; 3]],
    /// Optional per-pixel variance of the mean of reference luminance (`RefImage::variance`).
    pub ref_variance: Option<&'a [f32]>,
    /// Per-pixel validity mask (`true` = valid pixel).
    pub valid: &'a [bool],
}

/// Mean luminance summary for one named sub-region of a crop.
#[derive(Clone, Debug, Serialize)]
pub struct RegionReport {
    pub name: String,
    pub test_mean: f64,
    pub reference_mean: f64,
    pub ratio: f64,
}

/// Complete comparison report produced by [`compare`].
#[derive(Clone, Debug, Serialize)]
pub struct CompareReport {
    pub valid_pixels: usize,
    pub masked_pixels: usize,
    pub misaligned_pixels: usize,
    pub mare: f64,
    pub mare_rgb: [f64; 3],
    pub hf_energy_test: f64,
    pub hf_energy_reference: f64,
    pub hf_ratio: f64,
    pub ssim: f64,
    pub regions: Vec<RegionReport>,
    pub contact_error: Option<f64>,
}

#[inline]
fn luma64(c: [f32; 3]) -> f64 {
    f64::from(REF_LUMA[0]) * f64::from(c[0])
        + f64::from(REF_LUMA[1]) * f64::from(c[1])
        + f64::from(REF_LUMA[2]) * f64::from(c[2])
}

/// True when pixel `(x, y)` and its entire 3x3 neighbourhood lie inside `w x h` and are all valid.
fn window3_valid(valid: &[bool], w: u32, h: u32, x: u32, y: u32) -> bool {
    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
        return false;
    }
    let wi = w as usize;
    for dy in 0..3usize {
        let row = (y as usize - 1 + dy) * wi;
        for dx in 0..3usize {
            if !valid[row + (x as usize - 1 + dx)] {
                return false;
            }
        }
    }
    true
}

/// Build the per-pixel valid mask for a reference crop against a full-image GPU render, returning
/// `(valid_mask, misaligned_pixels)`.
///
/// A pixel is valid when:
/// - Reference AOV has none of `AOV_MISS | AOV_VIEW_MODEL | AOV_UNSUPPORTED | AOV_NONFINITE | AOV_SUN`,
/// - GPU radiance channels are all finite and not saturated,
/// - GPU G-buffer `surf` and `cell` match the reference AOV's (otherwise counted in `misaligned_pixels`).
pub fn build_valid_mask(
    reference: &RefImage,
    gpu_radiance: &[[f32; 3]],
    gpu_saturated: &[bool],
    gbuffer: &GBufferReadback,
) -> (Vec<bool>, usize) {
    let crop = reference.crop;
    let gw = gbuffer.width as usize;
    let total = (crop.w as usize) * (crop.h as usize);
    let mut valid = vec![false; total];
    let mut misaligned = 0usize;
    let bad_flags = AOV_MISS | AOV_VIEW_MODEL | AOV_UNSUPPORTED | AOV_NONFINITE | AOV_SUN;

    for row in 0..crop.h {
        for col in 0..crop.w {
            let r_idx = (row * crop.w + col) as usize;
            let gx = (crop.x + col) as usize;
            let gy = (crop.y + row) as usize;
            let g_idx = gy * gw + gx;
            let aov = &reference.aov[r_idx];
            if aov.flags & bad_flags != 0 {
                continue;
            }
            let c = gpu_radiance[g_idx];
            if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() || gpu_saturated[g_idx] {
                continue;
            }
            let gb = &gbuffer.samples[g_idx];
            if gb.surf != aov.surf || gb.cell != aov.cell {
                misaligned += 1;
                continue;
            }
            valid[r_idx] = true;
        }
    }
    (valid, misaligned)
}

/// 3x3 box filter averaging all in-image neighbours of each pixel.
pub fn box3(img: &[[f32; 3]], w: u32, h: u32) -> Vec<[f32; 3]> {
    let wi = w as usize;
    let hi = h as usize;
    let mut out = vec![[0.0f32; 3]; wi * hi];
    if wi == 0 || hi == 0 || img.len() < wi * hi {
        return out;
    }
    for y in 0..hi {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(hi - 1);
        for x in 0..wi {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(wi - 1);
            let mut sum = [0.0f64; 3];
            let mut count = 0u32;
            for ny in y0..=y1 {
                let row = ny * wi;
                for nx in x0..=x1 {
                    let c = img[row + nx];
                    sum[0] += f64::from(c[0]);
                    sum[1] += f64::from(c[1]);
                    sum[2] += f64::from(c[2]);
                    count += 1;
                }
            }
            let inv = 1.0 / f64::from(count.max(1));
            out[y * wi + x] = [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32];
        }
    }
    out
}

/// Mean absolute relative error of Rec. 709 luminance on 3x3 box-filtered images over counted pixels.
pub fn mare_box3(i: &CompareInput<'_>) -> f64 {
    let bt = box3(i.test, i.width, i.height);
    let br = box3(i.reference, i.width, i.height);
    let wi = i.width as usize;

    let mut sum_yr = 0.0f64;
    let mut count = 0usize;
    for y in 1..i.height.saturating_sub(1) {
        for x in 1..i.width.saturating_sub(1) {
            if window3_valid(i.valid, i.width, i.height, x, y) {
                sum_yr += luma64(br[y as usize * wi + x as usize]);
                count += 1;
            }
        }
    }
    if count == 0 {
        return f64::NAN;
    }
    let eps = 0.01 * (sum_yr / count as f64);

    let mut err_sum = 0.0f64;
    for y in 1..i.height.saturating_sub(1) {
        for x in 1..i.width.saturating_sub(1) {
            if window3_valid(i.valid, i.width, i.height, x, y) {
                let idx = y as usize * wi + x as usize;
                let yt = luma64(bt[idx]);
                let yr = luma64(br[idx]);
                let diff = (yt - yr).abs();
                let denom = yr.max(eps);
                if denom > 0.0 {
                    err_sum += diff / denom;
                } else if diff > 0.0 {
                    err_sum += diff / 1.0e-12;
                }
            }
        }
    }
    err_sum / count as f64
}

/// Per-channel mean absolute relative error on 3x3 box-filtered images over counted pixels.
pub fn mare_rgb_box3(i: &CompareInput<'_>) -> [f64; 3] {
    let bt = box3(i.test, i.width, i.height);
    let br = box3(i.reference, i.width, i.height);
    let wi = i.width as usize;

    let mut sum_r = [0.0f64; 3];
    let mut count = 0usize;
    for y in 1..i.height.saturating_sub(1) {
        for x in 1..i.width.saturating_sub(1) {
            if window3_valid(i.valid, i.width, i.height, x, y) {
                let c = br[y as usize * wi + x as usize];
                sum_r[0] += f64::from(c[0]);
                sum_r[1] += f64::from(c[1]);
                sum_r[2] += f64::from(c[2]);
                count += 1;
            }
        }
    }
    if count == 0 {
        return [f64::NAN; 3];
    }
    let eps = [
        0.01 * (sum_r[0] / count as f64),
        0.01 * (sum_r[1] / count as f64),
        0.01 * (sum_r[2] / count as f64),
    ];

    let mut err_sum = [0.0f64; 3];
    for y in 1..i.height.saturating_sub(1) {
        for x in 1..i.width.saturating_sub(1) {
            if window3_valid(i.valid, i.width, i.height, x, y) {
                let idx = y as usize * wi + x as usize;
                for ch in 0..3 {
                    let ct = f64::from(bt[idx][ch]);
                    let cr = f64::from(br[idx][ch]);
                    let diff = (ct - cr).abs();
                    let denom = cr.max(eps[ch]);
                    if denom > 0.0 {
                        err_sum[ch] += diff / denom;
                    } else if diff > 0.0 {
                        err_sum[ch] += diff / 1.0e-12;
                    }
                }
            }
        }
    }
    [err_sum[0] / count as f64, err_sum[1] / count as f64, err_sum[2] / count as f64]
}

/// Unfiltered luminance Laplacian band energy `(E_test, E_ref_corrected, ratio)`.
pub fn hf_energy(i: &CompareInput<'_>) -> (f64, f64, f64) {
    let wi = i.width as usize;
    let mut e_t = 0.0f64;
    let mut e_r_raw = 0.0f64;
    let mut var_sum = 0.0f64;
    let mut count = 0usize;

    for y in 1..i.height.saturating_sub(1) {
        for x in 1..i.width.saturating_sub(1) {
            if !window3_valid(i.valid, i.width, i.height, x, y) {
                continue;
            }
            let xi = x as usize;
            let yi = y as usize;
            let idx = yi * wi + xi;
            let lap = |img: &[[f32; 3]]| {
                luma64(img[idx - 1]) + luma64(img[idx + 1]) + luma64(img[idx - wi]) + luma64(img[idx + wi])
                    - 4.0 * luma64(img[idx])
            };
            let lt = lap(i.test);
            let lr = lap(i.reference);
            e_t += lt * lt;
            e_r_raw += lr * lr;
            if let Some(var) = i.ref_variance {
                var_sum += f64::from(var[idx]).max(0.0);
            }
            count += 1;
        }
    }
    if count == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let e_r = if i.ref_variance.is_some() { (e_r_raw - 20.0 * var_sum).max(1.0e-3 * e_r_raw) } else { e_r_raw };
    let ratio = if e_r > 0.0 {
        e_t / e_r
    } else if e_t == 0.0 {
        1.0
    } else {
        f64::INFINITY
    };
    (e_t, e_r, ratio)
}

/// Mean luminance over valid pixels inside `r` (relative to `img` of stride `w`).
pub fn region_mean_luminance(img: &[[f32; 3]], w: u32, valid: &[bool], r: RefCrop) -> Option<f64> {
    let wi = w as usize;
    if wi == 0 {
        return None;
    }
    let h = (img.len() / wi) as u32;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for dy in 0..r.h {
        let y = r.y + dy;
        if y >= h {
            continue;
        }
        for dx in 0..r.w {
            let x = r.x + dx;
            if x >= w {
                continue;
            }
            let idx = y as usize * wi + x as usize;
            if idx < valid.len() && valid[idx] {
                sum += luma64(img[idx]);
                count += 1;
            }
        }
    }
    (count > 0).then_some(sum / count as f64)
}

/// Wang et al. (2004) SSIM of tone-mapped luminance `tm(Y) = Y * k / (1 + Y * k)` over an 11x11
/// Gaussian window (`sigma = 1.5`, `C1 = 0.01^2`, `C2 = 0.03^2`).
pub fn ssim_tonemapped(i: &CompareInput<'_>, k: f32) -> f64 {
    let wi = i.width as usize;
    let hi = i.height as usize;
    if wi < 11 || hi < 11 {
        return f64::NAN;
    }
    let kf = f64::from(k.max(0.0));
    let tm = |c: [f32; 3]| -> f64 {
        let y = luma64(c).max(0.0);
        let yk = y * kf;
        yk / (1.0 + yk)
    };

    let t_tm: Vec<f64> = i.test.iter().map(|&c| tm(c)).collect();
    let r_tm: Vec<f64> = i.reference.iter().map(|&c| tm(c)).collect();

    // 11x11 Gaussian kernel, sigma = 1.5.
    let mut g = [[0.0f64; 11]; 11];
    let mut g_sum = 0.0f64;
    let inv_2s2 = 1.0 / (2.0 * 1.5 * 1.5);
    for (wy, row) in g.iter_mut().enumerate() {
        let dy = wy as f64 - 5.0;
        for (wx, slot) in row.iter_mut().enumerate() {
            let dx = wx as f64 - 5.0;
            let v = (-(dx * dx + dy * dy) * inv_2s2).exp();
            *slot = v;
            g_sum += v;
        }
    }
    for row in &mut g {
        for slot in row.iter_mut() {
            *slot /= g_sum;
        }
    }

    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;

    let mut ssim_sum = 0.0f64;
    let mut windows = 0usize;

    for cy in 5..(hi - 5) {
        for cx in 5..(wi - 5) {
            let mut all_valid = true;
            'check: for dy in 0..11 {
                let row = (cy - 5 + dy) * wi;
                for dx in 0..11 {
                    if !i.valid[row + (cx - 5 + dx)] {
                        all_valid = false;
                        break 'check;
                    }
                }
            }
            if !all_valid {
                continue;
            }

            let mut mu_t = 0.0f64;
            let mut mu_r = 0.0f64;
            let mut s_tt = 0.0f64;
            let mut s_rr = 0.0f64;
            let mut s_tr = 0.0f64;
            for (dy, grow) in g.iter().enumerate() {
                let row = (cy - 5 + dy) * wi;
                for (dx, &w) in grow.iter().enumerate() {
                    let idx = row + (cx - 5 + dx);
                    let a = t_tm[idx];
                    let b = r_tm[idx];
                    mu_t += w * a;
                    mu_r += w * b;
                    s_tt += w * a * a;
                    s_rr += w * b * b;
                    s_tr += w * a * b;
                }
            }
            let var_t = (s_tt - mu_t * mu_t).max(0.0);
            let var_r = (s_rr - mu_r * mu_r).max(0.0);
            let cov = s_tr - mu_t * mu_r;
            let num = (2.0 * mu_t * mu_r + C1) * (2.0 * cov + C2);
            let den = (mu_t * mu_t + mu_r * mu_r + C1) * (var_t + var_r + C2);
            ssim_sum += num / den;
            windows += 1;
        }
    }

    if windows == 0 { f64::NAN } else { ssim_sum / windows as f64 }
}

/// Compute the full [`CompareReport`] for `i` using tone-map exposure `k`, optional named sub-regions,
/// and optional `(under_region_idx, open_region_idx)` contact-shadow ratio pair.
pub fn compare(
    i: &CompareInput<'_>,
    k: f32,
    regions: &[(String, RefCrop)],
    contact: Option<(usize, usize)>,
) -> CompareReport {
    let total = (i.width as usize) * (i.height as usize);
    let mut counted = 0usize;
    for y in 1..i.height.saturating_sub(1) {
        for x in 1..i.width.saturating_sub(1) {
            if window3_valid(i.valid, i.width, i.height, x, y) {
                counted += 1;
            }
        }
    }
    let masked_pixels = i.valid.iter().take(total).filter(|&&v| !v).count();

    let (mare, mare_rgb, hf_energy_test, hf_energy_reference, hf_ratio, ssim) = if counted == 0 {
        (f64::NAN, [f64::NAN; 3], f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    } else {
        let m = mare_box3(i);
        let m_rgb = mare_rgb_box3(i);
        let (et, er, hr) = hf_energy(i);
        let s = ssim_tonemapped(i, k);
        (m, m_rgb, et, er, hr, s)
    };

    let region_reports: Vec<RegionReport> = regions
        .iter()
        .map(|(name, crop)| {
            let tm = region_mean_luminance(i.test, i.width, i.valid, *crop).unwrap_or(f64::NAN);
            let rm = region_mean_luminance(i.reference, i.width, i.valid, *crop).unwrap_or(f64::NAN);
            let ratio = if tm.is_finite() && rm.is_finite() && rm > 0.0 { tm / rm } else { f64::NAN };
            RegionReport { name: name.clone(), test_mean: tm, reference_mean: rm, ratio }
        })
        .collect();

    let contact_error = contact.map(|(under_i, open_i)| {
        let Some(u) = region_reports.get(under_i) else {
            return f64::NAN;
        };
        let Some(o) = region_reports.get(open_i) else {
            return f64::NAN;
        };
        if !u.test_mean.is_finite()
            || !o.test_mean.is_finite()
            || !u.reference_mean.is_finite()
            || !o.reference_mean.is_finite()
            || o.test_mean <= 0.0
            || o.reference_mean <= 0.0
            || u.reference_mean <= 0.0
        {
            return f64::NAN;
        }
        let r_test = u.test_mean / o.test_mean;
        let r_ref = u.reference_mean / o.reference_mean;
        (r_test / r_ref - 1.0).abs()
    });

    CompareReport {
        valid_pixels: counted,
        masked_pixels,
        misaligned_pixels: 0,
        mare,
        mare_rgb,
        hf_energy_test,
        hf_energy_reference,
        hf_ratio,
        ssim,
        regions: region_reports,
        contact_error,
    }
}
