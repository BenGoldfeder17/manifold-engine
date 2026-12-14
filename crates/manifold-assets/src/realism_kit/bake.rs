//! UV-space texture baker and gutter dilation for realism-kit assets.

use super::gltf_writer::KitPrimitive;
use crate::math::{cross3, dot3, normalize3, sub3};

/// Interpolated surface point and tangent frame at one baked texel.
#[derive(Clone, Copy, Debug)]
pub struct BakeSample {
    pub texel: (u32, u32),
    pub tri: u32,
    pub bary: [f32; 3],
    pub pos: [f32; 3],
    pub n: [f32; 3],
    pub t: [f32; 3],
    pub b: [f32; 3],
}

/// Result of [`bake_texels`]: `maps` of RGBA8 pixels plus per-texel triangle coverage.
#[derive(Clone, Debug)]
pub struct BakedMaps {
    pub width: u32,
    pub height: u32,
    /// RGBA8 per map, row 0 = top (`v = 0`).
    pub maps: Vec<Vec<u8>>,
    /// Per texel: covering triangle index + 1 (`0` = uncovered).
    pub coverage: Vec<u32>,
}

/// Rasterise `prim`'s triangles in UV space, interpolate position and tangent frame per covered
/// texel centre, and invoke `shade` to populate `map_count` RGBA8 maps.
pub fn bake_texels(
    prim: &KitPrimitive,
    width: u32,
    height: u32,
    map_count: usize,
    mut shade: impl FnMut(&BakeSample, &mut [[u8; 4]]),
) -> Result<BakedMaps, String> {
    let tangents = prim.tangents.as_ref().ok_or("bake_texels requires tangents on the primitive")?;
    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        return Err(format!("bake_texels invalid dimensions {width}x{height} (expected 1..=8192)"));
    }
    if map_count == 0 {
        return Err("bake_texels requires map_count > 0".to_string());
    }
    let texel_count = (width as usize) * (height as usize);
    let mut maps = vec![vec![0u8; texel_count * 4]; map_count];
    let mut coverage = vec![0u32; texel_count];
    let mut out_px = vec![[0u8; 4]; map_count];

    let wf = width as f32;
    let hf = height as f32;

    for (tri_idx, tri) in prim.indices.as_chunks::<3>().0.iter().enumerate() {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let uv0 = prim.uvs[i0];
        let uv1 = prim.uvs[i1];
        let uv2 = prim.uvs[i2];

        let e01_u = uv1[0] - uv0[0];
        let e01_v = uv1[1] - uv0[1];
        let e02_u = uv2[0] - uv0[0];
        let e02_v = uv2[1] - uv0[1];
        let area = e01_u * e02_v - e01_v * e02_u;
        if area.abs() < 1.0e-12 {
            continue;
        }
        let inv_area = 1.0 / area;

        let min_u = uv0[0].min(uv1[0]).min(uv2[0]);
        let max_u = uv0[0].max(uv1[0]).max(uv2[0]);
        let min_v = uv0[1].min(uv1[1]).min(uv2[1]);
        let max_v = uv0[1].max(uv1[1]).max(uv2[1]);

        let x0 = ((min_u * wf - 0.5).floor() as i32).clamp(0, width as i32 - 1) as u32;
        let x1 = ((max_u * wf - 0.5).ceil() as i32).clamp(0, width as i32 - 1) as u32;
        let y0 = ((min_v * hf - 0.5).floor() as i32).clamp(0, height as i32 - 1) as u32;
        let y1 = ((max_v * hf - 0.5).ceil() as i32).clamp(0, height as i32 - 1) as u32;

        let p0 = prim.positions[i0];
        let p1 = prim.positions[i1];
        let p2 = prim.positions[i2];
        let n0 = prim.normals[i0];
        let n1 = prim.normals[i1];
        let n2 = prim.normals[i2];
        let t0 = tangents[i0];
        let t1 = tangents[i1];
        let t2 = tangents[i2];
        let uniform_w = (t0[3] == t1[3] && t1[3] == t2[3]).then_some(t0[3]);

        for y in y0..=y1 {
            let v = (y as f32 + 0.5) / hf;
            let pv = v - uv0[1];
            let row = (y as usize) * (width as usize);
            for x in x0..=x1 {
                let idx = row + x as usize;
                if coverage[idx] != 0 {
                    continue;
                }
                let u = (x as f32 + 0.5) / wf;
                let pu = u - uv0[0];
                let b1 = (pu * e02_v - pv * e02_u) * inv_area;
                let b2 = (e01_u * pv - e01_v * pu) * inv_area;
                let b0 = 1.0 - b1 - b2;
                if b0 < -1.0e-6 || b1 < -1.0e-6 || b2 < -1.0e-6 {
                    continue;
                }

                coverage[idx] = tri_idx as u32 + 1;

                let pos = [
                    b0 * p0[0] + b1 * p1[0] + b2 * p2[0],
                    b0 * p0[1] + b1 * p1[1] + b2 * p2[1],
                    b0 * p0[2] + b1 * p1[2] + b2 * p2[2],
                ];
                let n = normalize3([
                    b0 * n0[0] + b1 * n1[0] + b2 * n2[0],
                    b0 * n0[1] + b1 * n1[1] + b2 * n2[1],
                    b0 * n0[2] + b1 * n1[2] + b2 * n2[2],
                ]);
                let t_raw = [
                    b0 * t0[0] + b1 * t1[0] + b2 * t2[0],
                    b0 * t0[1] + b1 * t1[1] + b2 * t2[1],
                    b0 * t0[2] + b1 * t1[2] + b2 * t2[2],
                ];
                let nt = dot3(n, t_raw);
                let t = normalize3(sub3(t_raw, [n[0] * nt, n[1] * nt, n[2] * nt]));
                let w =
                    uniform_w.unwrap_or_else(|| if b0 * t0[3] + b1 * t1[3] + b2 * t2[3] >= 0.0 { 1.0 } else { -1.0 });
                let c = cross3(n, t);
                let b = [c[0] * w, c[1] * w, c[2] * w];

                let sample = BakeSample { texel: (x, y), tri: tri_idx as u32, bary: [b0, b1, b2], pos, n, t, b };
                shade(&sample, &mut out_px);
                let o = idx * 4;
                for (m, px) in out_px.iter().enumerate() {
                    maps[m][o..o + 4].copy_from_slice(px);
                }
            }
        }
    }

    Ok(BakedMaps { width, height, maps, coverage })
}

/// Grow baked charts outward by `passes` rounds of 8-neighbour averaging (no wrap), then fill any
/// remaining uncovered texels with `fill[m]`.
pub fn dilate(maps: &mut BakedMaps, passes: u32, fill: &[[u8; 4]]) {
    assert_eq!(fill.len(), maps.maps.len(), "dilate fill count must match maps count");
    let w = maps.width as usize;
    let h = maps.height as usize;
    let n = w * h;
    let map_count = maps.maps.len();

    let mut filled: Vec<bool> = maps.coverage.iter().map(|&c| c != 0).collect();
    let mut next_filled = filled.clone();
    let mut next_maps = maps.maps.clone();

    for _ in 0..passes {
        let mut any_added = false;
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if filled[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);

                let mut count = 0u32;
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        if filled[nrow + nx] {
                            count += 1;
                        }
                    }
                }
                if count == 0 {
                    continue;
                }

                any_added = true;
                next_filled[idx] = true;
                let o = idx * 4;
                for m in 0..map_count {
                    let src = &maps.maps[m];
                    let mut sum = [0u32; 4];
                    for ny in y0..=y1 {
                        let nrow = ny * w;
                        for nx in x0..=x1 {
                            let nidx = nrow + nx;
                            if filled[nidx] {
                                let no = nidx * 4;
                                sum[0] += u32::from(src[no]);
                                sum[1] += u32::from(src[no + 1]);
                                sum[2] += u32::from(src[no + 2]);
                                sum[3] += u32::from(src[no + 3]);
                            }
                        }
                    }
                    let dst = &mut next_maps[m][o..o + 4];
                    for ch in 0..4 {
                        dst[ch] = ((sum[ch] + count / 2) / count) as u8;
                    }
                }
            }
        }
        if !any_added {
            break;
        }
        filled.copy_from_slice(&next_filled);
        for m in 0..map_count {
            maps.maps[m].copy_from_slice(&next_maps[m]);
        }
    }

    for (idx, &is_filled) in filled.iter().enumerate().take(n) {
        if !is_filled {
            let o = idx * 4;
            for (m, &f) in fill.iter().enumerate() {
                maps.maps[m][o..o + 4].copy_from_slice(&f);
            }
        }
    }
}
