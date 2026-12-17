//! PNG encoding, height-to-normal conversion, reference normal-map decoding, and luminance.

use crate::math::{add3, cross3, dot3, normalize3, sub3};

/// Encode an 8-bit RGBA PNG using deterministic `png::Compression::Fast`.
pub fn encode_png_rgba8(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let expected = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(4));
    if width == 0 || height == 0 || expected != Some(rgba.len()) {
        return Err(format!("encode_png_rgba8: invalid dimensions {width}x{height} for {} bytes", rgba.len()));
    }
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header().map_err(|e| format!("png header error: {e}"))?;
        writer.write_image_data(rgba).map_err(|e| format!("png data error: {e}"))?;
    }
    Ok(buf)
}

/// Encode a 16-bit greyscale PNG (big-endian samples) using deterministic `png::Compression::Fast`.
pub fn encode_png_gray16(width: u32, height: u32, values: &[u16]) -> Result<Vec<u8>, String> {
    let expected = (width as usize).checked_mul(height as usize);
    if width == 0 || height == 0 || expected != Some(values.len()) {
        return Err(format!("encode_png_gray16: invalid dimensions {width}x{height} for {} samples", values.len()));
    }
    let mut raw = Vec::with_capacity(values.len() * 2);
    for &v in values {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, width, height);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Sixteen);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header().map_err(|e| format!("png16 header error: {e}"))?;
        writer.write_image_data(&raw).map_err(|e| format!("png16 data error: {e}"))?;
    }
    Ok(buf)
}

/// Tangent-space normal map (RGBA8, `a = 255`, OpenGL "green up") of a height field in metres on a
/// `width x height` grid of `texel_m`-metre texels using central differences (`wrap = true` wraps
/// borders for seamless tiling; `wrap = false` clamps borders). Texels are square; see
/// [`height_to_normal_map_xy`] for a map that covers a non-square area.
pub fn height_to_normal_map(h: &[f32], width: u32, height: u32, texel_m: f32, wrap: bool) -> Vec<u8> {
    height_to_normal_map_xy(h, width, height, texel_m, texel_m, wrap)
}

/// [`height_to_normal_map`] for texels that are `texel_u_m` metres wide and `texel_v_m` metres
/// tall, e.g. a `1024 x 1024` map laid over a `2 m x 0.5 m` plank (`texel_u_m = 2.0 / 1024.0`,
/// `texel_v_m = 0.5 / 1024.0`). Equal sizes give the same bytes as `height_to_normal_map`.
pub fn height_to_normal_map_xy(
    h: &[f32],
    width: u32,
    height: u32,
    texel_u_m: f32,
    texel_v_m: f32,
    wrap: bool,
) -> Vec<u8> {
    let w = width as usize;
    let ht = height as usize;
    assert_eq!(h.len(), w * ht, "height field length mismatch");
    let inv_2du = 1.0 / (2.0 * texel_u_m.max(1.0e-9));
    let inv_2dv = 1.0 / (2.0 * texel_v_m.max(1.0e-9));
    let sample = |r: isize, c: isize| -> f32 {
        let rr = if wrap { r.rem_euclid(ht as isize) as usize } else { r.clamp(0, ht as isize - 1) as usize };
        let cc = if wrap { c.rem_euclid(w as isize) as usize } else { c.clamp(0, w as isize - 1) as usize };
        h[rr * w + cc]
    };
    let mut out = vec![0u8; w * ht * 4];
    for r in 0..ht {
        let ri = r as isize;
        for c in 0..w {
            let ci = c as isize;
            let dh_dright = (sample(ri, ci + 1) - sample(ri, ci - 1)) * inv_2du;
            let dh_dup = (sample(ri - 1, ci) - sample(ri + 1, ci)) * inv_2dv;
            let n = normalize3([-dh_dright, -dh_dup, 1.0]);
            let o = (r * w + c) * 4;
            out[o] = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 1] = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 2] = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            out[o + 3] = 255;
        }
    }
    out
}

/// Reference tangent-space normal decoder matching the kit's glTF convention:
/// `N = normalize(n)`, `T = normalize(t.xyz - N * dot(N, t.xyz))`, `B = cross(N, T) * t.w`,
/// `ts = texel / 255 * 2 - 1` with `ts.xy *= scale`, result `normalize(T * ts.x + B * ts.y + N * ts.z)`.
pub fn perturb_normal(n: [f32; 3], t: [f32; 4], texel: [u8; 3], scale: f32) -> [f32; 3] {
    let nn = normalize3(n);
    let t_xyz = [t[0], t[1], t[2]];
    let proj = sub3(t_xyz, [nn[0] * dot3(nn, t_xyz), nn[1] * dot3(nn, t_xyz), nn[2] * dot3(nn, t_xyz)]);
    let tt = normalize3(proj);
    let c = cross3(nn, tt);
    let bb = [c[0] * t[3], c[1] * t[3], c[2] * t[3]];
    let ts_x = (texel[0] as f32 / 255.0 * 2.0 - 1.0) * scale;
    let ts_y = (texel[1] as f32 / 255.0 * 2.0 - 1.0) * scale;
    let ts_z = texel[2] as f32 / 255.0 * 2.0 - 1.0;
    let sum = add3(
        add3([tt[0] * ts_x, tt[1] * ts_x, tt[2] * ts_x], [bb[0] * ts_y, bb[1] * ts_y, bb[2] * ts_y]),
        [nn[0] * ts_z, nn[1] * ts_z, nn[2] * ts_z],
    );
    normalize3(sum)
}

/// Linear Rec. 709 luminance (`0.2126 r + 0.7152 g + 0.0722 b`).
pub fn luminance_rec709(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}
