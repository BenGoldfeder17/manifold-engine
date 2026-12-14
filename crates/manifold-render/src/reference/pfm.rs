//! Linear float PFM I/O (RGB `"PF"` and greyscale `"Pf"`, bottom-to-top row order) and tone-mapped
//! PNG preview writers for the CPU reference harness.

use super::scene::luminance;
use manifold_assets::math::linear_to_srgb;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

fn ensure_parent(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
    }
    Ok(())
}

/// Write a linear RGB float PFM (`"PF"`, little-endian `-1.0`, bottom-to-top rows).
pub fn write_pfm(path: &Path, w: u32, h: u32, rgb: &[[f32; 3]]) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err(format!("write_pfm: dimensions must be > 0, got {w}x{h}"));
    }
    let expected = (w as usize).checked_mul(h as usize).ok_or("write_pfm: dimensions overflow")?;
    if rgb.len() != expected {
        return Err(format!("write_pfm: pixel count {} does not match {w}x{h}", rgb.len()));
    }
    ensure_parent(path)?;
    let file = File::create(path).map_err(|e| format!("create '{}': {e}", path.display()))?;
    let mut out = BufWriter::new(file);
    write!(out, "PF\n{w} {h}\n-1.0\n").map_err(|e| format!("write header '{}': {e}", path.display()))?;
    let stride = w as usize;
    for y in (0..h as usize).rev() {
        let row = &rgb[y * stride..(y + 1) * stride];
        for px in row {
            for &ch in px {
                out.write_all(&ch.to_le_bytes()).map_err(|e| format!("write '{}': {e}", path.display()))?;
            }
        }
    }
    out.flush().map_err(|e| format!("flush '{}': {e}", path.display()))
}

/// Write a linear greyscale float PFM (`"Pf"`, little-endian `-1.0`, bottom-to-top rows).
pub fn write_pfm_grey(path: &Path, w: u32, h: u32, v: &[f32]) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err(format!("write_pfm_grey: dimensions must be > 0, got {w}x{h}"));
    }
    let expected = (w as usize).checked_mul(h as usize).ok_or("write_pfm_grey: dimensions overflow")?;
    if v.len() != expected {
        return Err(format!("write_pfm_grey: pixel count {} does not match {w}x{h}", v.len()));
    }
    ensure_parent(path)?;
    let file = File::create(path).map_err(|e| format!("create '{}': {e}", path.display()))?;
    let mut out = BufWriter::new(file);
    write!(out, "Pf\n{w} {h}\n-1.0\n").map_err(|e| format!("write header '{}': {e}", path.display()))?;
    let stride = w as usize;
    for y in (0..h as usize).rev() {
        let row = &v[y * stride..(y + 1) * stride];
        for &val in row {
            out.write_all(&val.to_le_bytes()).map_err(|e| format!("write '{}': {e}", path.display()))?;
        }
    }
    out.flush().map_err(|e| format!("flush '{}': {e}", path.display()))
}

fn next_line(data: &[u8], pos: &mut usize) -> Result<String, String> {
    let start = *pos;
    if start >= data.len() {
        return Err("unexpected EOF in PFM header".to_string());
    }
    let rel_nl = data[start..].iter().position(|&b| b == b'\n').ok_or("missing newline in PFM header")?;
    *pos = start + rel_nl + 1;
    let slice = &data[start..start + rel_nl];
    let s = std::str::from_utf8(slice).map_err(|e| format!("non-UTF-8 PFM header: {e}"))?;
    Ok(s.trim_end_matches('\r').to_string())
}

/// Read an RGB (`"PF"`) or greyscale (`"Pf"`) PFM file, returning `(width, height, top_to_bottom_rgb)`.
///
/// Greyscale files expand each scalar to `[v, v, v]`. Supports both negative (little-endian) and
/// positive (big-endian) scale lines.
pub fn read_pfm(path: &Path) -> Result<(u32, u32, Vec<[f32; 3]>), String> {
    let data = fs::read(path).map_err(|e| format!("read '{}': {e}", path.display()))?;
    let mut pos = 0usize;
    let magic = next_line(&data, &mut pos)?;
    let channels = match magic.as_str() {
        "PF" => 3usize,
        "Pf" => 1usize,
        other => return Err(format!("'{}': bad PFM magic '{other}' (expected PF or Pf)", path.display())),
    };
    let dims = next_line(&data, &mut pos)?;
    let mut parts = dims.split_whitespace();
    let w: u32 = parts
        .next()
        .ok_or_else(|| format!("'{}': missing PFM width", path.display()))?
        .parse()
        .map_err(|e| format!("'{}': invalid PFM width: {e}", path.display()))?;
    let h: u32 = parts
        .next()
        .ok_or_else(|| format!("'{}': missing PFM height", path.display()))?
        .parse()
        .map_err(|e| format!("'{}': invalid PFM height: {e}", path.display()))?;
    if w == 0 || h == 0 {
        return Err(format!("'{}': PFM dimensions must be > 0, got {w}x{h}", path.display()));
    }
    let scale_str = next_line(&data, &mut pos)?;
    let scale: f32 =
        scale_str.parse().map_err(|e| format!("'{}': invalid PFM scale '{scale_str}': {e}", path.display()))?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(format!("'{}': PFM scale must be finite and non-zero, got {scale}", path.display()));
    }
    let big_endian = scale > 0.0;

    let px_count = (w as usize).checked_mul(h as usize).ok_or("PFM dimensions overflow")?;
    let need_bytes = px_count.checked_mul(channels).and_then(|n| n.checked_mul(4)).ok_or("PFM byte size overflow")?;
    let payload = &data[pos..];
    if payload.len() < need_bytes {
        return Err(format!(
            "'{}': PFM data truncated ({} bytes available, {need_bytes} required for {w}x{h})",
            path.display(),
            payload.len()
        ));
    }

    let read_f32 = |o: usize| -> f32 {
        let bytes: [u8; 4] = payload[o..o + 4].try_into().unwrap();
        if big_endian { f32::from_be_bytes(bytes) } else { f32::from_le_bytes(bytes) }
    };

    let stride = w as usize;
    let mut out = vec![[0.0f32; 3]; px_count];
    for file_row in 0..h as usize {
        let dst_y = (h as usize - 1) - file_row;
        let dst_off = dst_y * stride;
        let src_row_off = file_row * stride * channels * 4;
        if channels == 3 {
            for x in 0..stride {
                let o = src_row_off + x * 12;
                out[dst_off + x] = [read_f32(o), read_f32(o + 4), read_f32(o + 8)];
            }
        } else {
            for x in 0..stride {
                let o = src_row_off + x * 4;
                let v = read_f32(o);
                out[dst_off + x] = [v, v, v];
            }
        }
    }
    Ok((w, h, out))
}

/// Write an 8-bit sRGB PNG preview of linear RGB radiance `rgb` tone-mapped by
/// `c * k / (1 + Y * k)` (Reinhard on luminance) with optional masked pixels rendered magenta.
pub fn write_png_preview(
    path: &Path,
    w: u32,
    h: u32,
    rgb: &[[f32; 3]],
    k: f32,
    mask: Option<&[bool]>,
) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err(format!("write_png_preview: dimensions must be > 0, got {w}x{h}"));
    }
    let expected = (w as usize) * (h as usize);
    if rgb.len() != expected {
        return Err(format!("write_png_preview: pixel count {} != {expected}", rgb.len()));
    }
    if let Some(m) = mask
        && m.len() != expected
    {
        return Err(format!("write_png_preview: mask length {} != {expected}", m.len()));
    }
    ensure_parent(path)?;

    let kf = k.max(0.0);
    let mut bytes = Vec::with_capacity(expected * 3);
    for (idx, &c) in rgb.iter().enumerate() {
        if mask.is_some_and(|m| !m[idx]) {
            bytes.extend_from_slice(&[255, 0, 255]);
            continue;
        }
        let y = if c[0].is_finite() && c[1].is_finite() && c[2].is_finite() { luminance(c).max(0.0) } else { 0.0 };
        let denom = 1.0 + y * kf;
        for &ch in &c {
            let lin = if ch.is_finite() { (ch.max(0.0) * kf / denom).clamp(0.0, 1.0) } else { 0.0 };
            let s = linear_to_srgb(lin);
            bytes.push((s * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    }

    let file = File::create(path).map_err(|e| format!("create '{}': {e}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| format!("png header '{}': {e}", path.display()))?;
    writer.write_image_data(&bytes).map_err(|e| format!("png write '{}': {e}", path.display()))
}

/// Write a relative-luminance difference heatmap PNG (`0.0` black to `0.5` white, masked pixels magenta).
pub fn write_diff_png(
    path: &Path,
    w: u32,
    h: u32,
    test: &[[f32; 3]],
    reference: &[[f32; 3]],
    valid: &[bool],
) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err(format!("write_diff_png: dimensions must be > 0, got {w}x{h}"));
    }
    let expected = (w as usize) * (h as usize);
    if test.len() != expected || reference.len() != expected || valid.len() != expected {
        return Err("write_diff_png: buffer length mismatch".to_string());
    }
    ensure_parent(path)?;

    let mut sum_yr = 0.0f64;
    let mut count = 0usize;
    for (idx, &v) in valid.iter().enumerate() {
        if v {
            sum_yr += f64::from(luminance(reference[idx]).max(0.0));
            count += 1;
        }
    }
    let eps = if count > 0 { (0.01 * (sum_yr / count as f64)) as f32 } else { 1.0e-6 };

    let mut bytes = Vec::with_capacity(expected * 3);
    for idx in 0..expected {
        if !valid[idx] {
            bytes.extend_from_slice(&[255, 0, 255]);
            continue;
        }
        let yt = luminance(test[idx]).max(0.0);
        let yr = luminance(reference[idx]).max(0.0);
        let rel = (yt - yr).abs() / yr.max(eps).max(1.0e-12);
        let v = (rel / 0.5).clamp(0.0, 1.0);
        let g = (linear_to_srgb(v) * 255.0).round().clamp(0.0, 255.0) as u8;
        bytes.extend_from_slice(&[g, g, g]);
    }

    let file = File::create(path).map_err(|e| format!("create '{}': {e}", path.display()))?;
    let mut enc = png::Encoder::new(BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| format!("png header '{}': {e}", path.display()))?;
    writer.write_image_data(&bytes).map_err(|e| format!("png write '{}': {e}", path.display()))
}
