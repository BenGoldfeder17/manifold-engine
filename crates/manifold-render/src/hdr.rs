//! Radiance `.hdr` (RGBE) image decoder and encoder.
//!
//! Supports standard `-Y <H> +X <W>` orientation with both new-style adaptive RLE and flat
//! uncompressed 4-byte RGBE scanlines. No untrusted input can panic.

/// Largest accepted image width (8192 x 4096 max).
pub const HDR_MAX_WIDTH: u32 = 8192;
/// Largest accepted image height (8192 x 4096 max).
pub const HDR_MAX_HEIGHT: u32 = 4096;

/// Maximum header length in bytes before the resolution line (64 KiB).
const HDR_MAX_HEADER_BYTES: usize = 64 * 1024;

/// Convert a single 4-byte RGBE pixel into linear RGB floats.
///
/// Exact zero channels remain exact zero (no `+0.5` bias). Uses `f64` bit construction for the
/// power-of-two exponent so all 255 non-zero exponents (including `f32` subnormals) decode
/// accurately.
#[inline]
fn rgbe_to_rgb(r: u8, g: u8, b: u8, e: u8) -> [f32; 3] {
    if e == 0 {
        return [0.0, 0.0, 0.0];
    }
    let exp_bits = ((i32::from(e) - 136 + 1023) as u64) << 52;
    let scale = f64::from_bits(exp_bits);
    [
        (f64::from(r) * scale) as f32,
        (f64::from(g) * scale) as f32,
        (f64::from(b) * scale) as f32,
    ]
}

/// Convert linear RGB floats into a 4-byte RGBE pixel.
///
/// Non-finite and negative channels clamp to 0; values below `1e-32` encode as `[0, 0, 0, 0]`;
/// values at or above `2^127` clamp to the largest representable RGBE code.
#[inline]
fn rgb_to_rgbe(rgb: [f32; 3]) -> [u8; 4] {
    let clean = |c: f32| if c.is_finite() && c > 0.0 { f64::from(c) } else { 0.0 };
    let r = clean(rgb[0]);
    let g = clean(rgb[1]);
    let b = clean(rgb[2]);
    let v = r.max(g).max(b);
    if v < 1.0e-32 {
        return [0, 0, 0, 0];
    }

    let bits = v.to_bits();
    let biased_exp = ((bits >> 52) & 0x7FF) as i32;
    let e = biased_exp - 1022;
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1022u64 << 52));

    let (scale, e_byte) = if e > 127 {
        // Largest representable exponent byte is 255 -> factor 2^(255 - 136) = 2^119.
        (f64::from_bits(((1023 - 119) as u64) << 52), 255u8)
    } else {
        (m * 256.0 / v, (e + 128) as u8)
    };

    let quant = |c: f64| -> u8 { (c * scale).floor().clamp(0.0, 255.0) as u8 };
    [quant(r), quant(g), quant(b), e_byte]
}

/// Read one `\n`-terminated line starting at `*pos`, trimming a trailing `\r`.
/// Fails if EOF is reached before `\n` or if the header limit is exceeded.
fn read_header_line<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a str, String> {
    let start = *pos;
    if start >= bytes.len() {
        return Err(format!("unexpected end of .hdr header at byte {start}"));
    }
    let limit = bytes.len().min(HDR_MAX_HEADER_BYTES + 1);
    let mut i = start;
    while i < limit {
        if bytes[i] == b'\n' {
            let line_end = if i > start && bytes[i - 1] == b'\r' { i - 1 } else { i };
            *pos = i + 1;
            return std::str::from_utf8(&bytes[start..line_end])
                .map_err(|_| format!("non-UTF-8 byte in .hdr header at byte {start}"));
        }
        i += 1;
    }
    if i > HDR_MAX_HEADER_BYTES {
        return Err(format!(".hdr header exceeds {HDR_MAX_HEADER_BYTES} bytes at byte {i}"));
    }
    Err(format!("unexpected end of .hdr header at byte {i}"))
}

/// Decode a Radiance RGBE file. Returns width, height and linear RGB texels, rows top to bottom.
pub fn decode_hdr(bytes: &[u8]) -> Result<(u32, u32, Vec<[f32; 3]>), String> {
    let mut pos = 0usize;

    // 1. Magic line: `#?RADIANCE` or `#?RGBE`.
    let magic = read_header_line(bytes, &mut pos).map_err(|_| "not a Radiance .hdr file".to_string())?;
    if magic != "#?RADIANCE" && magic != "#?RGBE" {
        return Err("not a Radiance .hdr file".to_string());
    }

    // 2. Header key/value lines and comments until an empty line.
    loop {
        if pos > HDR_MAX_HEADER_BYTES {
            return Err(format!(".hdr header exceeds {HDR_MAX_HEADER_BYTES} bytes at byte {pos}"));
        }
        let line = read_header_line(bytes, &mut pos)?;
        if line.is_empty() {
            break;
        }
        if let Some(fmt_val) = line.strip_prefix("FORMAT=") {
            let fmt_val = fmt_val.trim();
            if fmt_val != "32-bit_rle_rgbe" {
                return Err(format!("unsupported .hdr format: {fmt_val}"));
            }
        }
    }

    // 3. Resolution line: only `-Y <H> +X <W>`.
    let res_line = read_header_line(bytes, &mut pos)?;
    let parts: Vec<&str> = res_line.split_ascii_whitespace().collect();
    if parts.len() != 4 || parts[0] != "-Y" || parts[2] != "+X" {
        return Err(format!("unsupported orientation {res_line}"));
    }
    let height: u32 = parts[1].parse().map_err(|_| format!("invalid .hdr height in resolution line: {res_line}"))?;
    let width: u32 = parts[3].parse().map_err(|_| format!("invalid .hdr width in resolution line: {res_line}"))?;
    if width == 0 || height == 0 {
        return Err(format!("invalid .hdr dimensions {width}x{height} (must be >= 1)"));
    }
    if width > HDR_MAX_WIDTH || height > HDR_MAX_HEIGHT {
        return Err(format!(".hdr dimensions {width}x{height} exceed maximum {HDR_MAX_WIDTH}x{HDR_MAX_HEIGHT}"));
    }

    let w = width as usize;
    let h = height as usize;
    let total = w.checked_mul(h).ok_or_else(|| format!(".hdr dimensions {width}x{height} overflow"))?;
    let mut texels = Vec::with_capacity(total);
    let mut scanline = vec![[0u8; 4]; w];

    // 4. Scanlines (top to bottom).
    for y in 0..h {
        let header = bytes.get(pos..pos + 4).ok_or_else(|| format!("truncated .hdr scanline {y} at byte {pos}"))?;
        let rle_width = (u32::from(header[2]) << 8) | u32::from(header[3]);
        let is_new_rle = (8..=32767).contains(&width) && header[0] == 2 && header[1] == 2 && rle_width == width;

        if is_new_rle {
            pos += 4;
            for plane in 0..4 {
                let mut col = 0usize;
                while col < w {
                    let count_pos = pos;
                    let &count = bytes
                        .get(pos)
                        .ok_or_else(|| format!("truncated RLE count at byte {count_pos} (scanline {y})"))?;
                    pos += 1;
                    if count > 128 {
                        let run = usize::from(count - 128);
                        if col.checked_add(run).is_none_or(|end| end > w) {
                            return Err(format!("RLE repeat run of {run} overflows scanline {y} at byte {count_pos}"));
                        }
                        let &val = bytes
                            .get(pos)
                            .ok_or_else(|| format!("truncated RLE repeat byte at byte {pos} (scanline {y})"))?;
                        pos += 1;
                        for px in &mut scanline[col..col + run] {
                            px[plane] = val;
                        }
                        col += run;
                    } else if count >= 1 {
                        let run = usize::from(count);
                        if col.checked_add(run).is_none_or(|end| end > w) {
                            return Err(format!("RLE literal run of {run} overflows scanline {y} at byte {count_pos}"));
                        }
                        let end = pos.checked_add(run).ok_or_else(|| format!("RLE offset overflow at byte {pos}"))?;
                        let lit = bytes
                            .get(pos..end)
                            .ok_or_else(|| format!("truncated RLE literal data at byte {pos} (scanline {y})"))?;
                        for (px, &b) in scanline[col..col + run].iter_mut().zip(lit.iter()) {
                            px[plane] = b;
                        }
                        pos = end;
                        col += run;
                    } else {
                        return Err(format!("invalid RLE count 0 at byte {count_pos} (scanline {y})"));
                    }
                }
            }
            for px in &scanline {
                texels.push(rgbe_to_rgb(px[0], px[1], px[2], px[3]));
            }
        } else {
            let byte_len = w.checked_mul(4).ok_or_else(|| format!("flat scanline size overflow at scanline {y}"))?;
            let end =
                pos.checked_add(byte_len).ok_or_else(|| format!("flat scanline offset overflow at byte {pos}"))?;
            let row = bytes.get(pos..end).ok_or_else(|| format!("truncated flat scanline {y} at byte {pos}"))?;
            for px in row.as_chunks::<4>().0 {
                texels.push(rgbe_to_rgb(px[0], px[1], px[2], px[3]));
            }
            pos = end;
        }
    }

    Ok((width, height, texels))
}

/// Encode linear RGB texels (rows top to bottom) as a Radiance file: header, flat RGBE scanlines.
pub fn encode_hdr(width: u32, height: u32, texels: &[[f32; 3]]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid .hdr dimensions {width}x{height} (must be >= 1)"));
    }
    if width > HDR_MAX_WIDTH || height > HDR_MAX_HEIGHT {
        return Err(format!(".hdr dimensions {width}x{height} exceed maximum {HDR_MAX_WIDTH}x{HDR_MAX_HEIGHT}"));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!(".hdr dimensions {width}x{height} overflow"))?;
    if texels.len() != expected {
        return Err(format!("expected {expected} texels for {width}x{height}, got {}", texels.len()));
    }

    let header = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n");
    let data_bytes = expected.checked_mul(4).ok_or_else(|| "encoded .hdr byte size overflow".to_string())?;
    let mut out = Vec::with_capacity(header.len() + data_bytes);
    out.extend_from_slice(header.as_bytes());
    for &rgb in texels {
        out.extend_from_slice(&rgb_to_rgbe(rgb));
    }
    Ok(out)
}
