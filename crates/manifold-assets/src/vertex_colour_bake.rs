//! Baking varying per-vertex colours into a base-colour RGBA8 texture layer over the primitive's
//! UVs, with clamped gutter dilation and pull-push fill.

use crate::mesh_texture::{decode_lut, encode_srgb};

/// Why a primitive's varying vertex colours could not be baked into a texture layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BakeRefusal {
    NoUvs,
    Tiling,
    Overlap,
    NoCoverage,
}

impl BakeRefusal {
    pub(crate) fn reason(&self) -> &'static str {
        match self {
            BakeRefusal::NoUvs => "no texture coordinates for the material's UV set",
            BakeRefusal::Tiling => "UVs outside 0..1 (tiling: one texel would serve several triangles)",
            BakeRefusal::Overlap => {
                "two triangles cover the same texel with different colours (overlapping UV islands)"
            }
            BakeRefusal::NoCoverage => "every triangle is smaller than a texel (nothing to rasterise)",
        }
    }
}

/// The base-colour layer of side `side` (`None` = white, opaque) multiplied texel by texel by the
/// linear RGBA vertex colours interpolated over `uvs`.
pub(crate) fn bake_vertex_colours(
    tris: &[[u32; 3]],
    uvs: &[[f32; 2]],
    colours: &[[f32; 4]],
    base: Option<&[u8]>,
    side: u32,
) -> Result<Vec<u8>, BakeRefusal> {
    const UV_MIN: f32 = -1.0e-4;
    const UV_MAX: f32 = 1.0 + 1.0e-4;
    const BARY_EPS: f32 = -1.0e-6;
    const OVERLAP_TOL: f32 = 1.0 / 255.0;

    // 1. Every UV of a used vertex must lie in [-1e-4, 1 + 1e-4].
    for &[i0, i1, i2] in tris {
        for idx in [i0 as usize, i1 as usize, i2 as usize] {
            if let Some(&[u, v]) = uvs.get(idx)
                && !((UV_MIN..=UV_MAX).contains(&u) && (UV_MIN..=UV_MAX).contains(&v))
            {
                return Err(BakeRefusal::Tiling);
            }
        }
    }

    let s = side.max(1) as usize;
    let n = s * s;
    let side_f = s as f32;
    let max_coord = (s - 1) as f32;

    // 2. Rasterise linear vertex-colour factors over texel centres (x, y) in 0..side.
    let mut factor = vec![[0.0f32; 4]; n];
    let mut covered = vec![false; n];
    let mut covered_count = 0usize;

    for &[i0, i1, i2] in tris {
        let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
        let (Some(&uv0), Some(&uv1), Some(&uv2)) = (uvs.get(i0), uvs.get(i1), uvs.get(i2)) else {
            continue;
        };
        let (Some(&c0), Some(&c1), Some(&c2)) = (colours.get(i0), colours.get(i1), colours.get(i2)) else {
            continue;
        };
        let uv_area2 = (uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv1[1] - uv0[1]) * (uv2[0] - uv0[0]);
        if 0.5 * uv_area2.abs() < 1.0e-12 {
            continue;
        }

        let p0 = [uv0[0] * side_f - 0.5, uv0[1] * side_f - 0.5];
        let p1 = [uv1[0] * side_f - 0.5, uv1[1] * side_f - 0.5];
        let p2 = [uv2[0] * side_f - 0.5, uv2[1] * side_f - 0.5];

        let e1x = p1[0] - p0[0];
        let e1y = p1[1] - p0[1];
        let e2x = p2[0] - p0[0];
        let e2y = p2[1] - p0[1];
        let det = e1x * e2y - e1y * e2x;
        if det == 0.0 || !det.is_finite() {
            continue;
        }
        let inv_det = 1.0 / det;

        let min_x = (p0[0].min(p1[0]).min(p2[0]) - 1.0e-3).floor().clamp(0.0, max_coord) as usize;
        let max_x = (p0[0].max(p1[0]).max(p2[0]) + 1.0e-3).ceil().clamp(0.0, max_coord) as usize;
        let min_y = (p0[1].min(p1[1]).min(p2[1]) - 1.0e-3).floor().clamp(0.0, max_coord) as usize;
        let max_y = (p0[1].max(p1[1]).max(p2[1]) + 1.0e-3).ceil().clamp(0.0, max_coord) as usize;

        let dc1 = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]];
        let dc2 = [c2[0] - c0[0], c2[1] - c0[1], c2[2] - c0[2], c2[3] - c0[3]];

        for y in min_y..=max_y {
            let dy = y as f32 - p0[1];
            let dy_e2x = dy * e2x;
            let e1x_dy = e1x * dy;
            let row = y * s;
            for x in min_x..=max_x {
                let dx = x as f32 - p0[0];
                let w1 = (dx * e2y - dy_e2x) * inv_det;
                if w1 < BARY_EPS {
                    continue;
                }
                let w2 = (e1x_dy - e1y * dx) * inv_det;
                if w2 < BARY_EPS {
                    continue;
                }
                let w0 = 1.0 - w1 - w2;
                if w0 < BARY_EPS {
                    continue;
                }
                let c = [
                    c0[0] + w1 * dc1[0] + w2 * dc2[0],
                    c0[1] + w1 * dc1[1] + w2 * dc2[1],
                    c0[2] + w1 * dc1[2] + w2 * dc2[2],
                    c0[3] + w1 * dc1[3] + w2 * dc2[3],
                ];
                let idx = row + x;
                if covered[idx] {
                    let prev = factor[idx];
                    if (0..4).any(|ch| (c[ch] - prev[ch]).abs() > OVERLAP_TOL) {
                        return Err(BakeRefusal::Overlap);
                    }
                } else {
                    covered[idx] = true;
                    covered_count += 1;
                }
                factor[idx] = c;
            }
        }
    }

    // 3. Reject if no texel centre was covered.
    if covered_count == 0 {
        return Err(BakeRefusal::NoCoverage);
    }

    // 4. Dilate into uncovered texels (clamped border, no wrap): two 8-neighbour rings, then
    //    pull-push for the remainder.
    if covered_count < n {
        for _ in 0..2 {
            let mut filled: Vec<(usize, [f32; 4])> = Vec::new();
            for y in 0..s {
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(s - 1);
                for x in 0..s {
                    let idx = y * s + x;
                    if covered[idx] {
                        continue;
                    }
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(s - 1);
                    let (mut sum, mut k) = ([0.0f32; 4], 0.0f32);
                    for ny in y0..=y1 {
                        let nrow = ny * s;
                        for nx in x0..=x1 {
                            let j = nrow + nx;
                            if covered[j] {
                                let fj = factor[j];
                                for ch in 0..4 {
                                    sum[ch] += fj[ch];
                                }
                                k += 1.0;
                            }
                        }
                    }
                    if k > 0.0 {
                        let inv = 1.0 / k;
                        filled.push((idx, [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]));
                    }
                }
            }
            if filled.is_empty() {
                break;
            }
            for (idx, c) in filled {
                factor[idx] = c;
                covered[idx] = true;
                covered_count += 1;
            }
            if covered_count == n {
                break;
            }
        }
    }

    if covered_count < n {
        let mut levels: Vec<(usize, Vec<[f32; 4]>, Vec<bool>)> = vec![(s, factor, covered)];
        while levels.last().unwrap().0 > 1 {
            let (cur_side, cur_f, cur_c) = levels.last().unwrap();
            let d = (cur_side / 2).max(1);
            let mut next_f = vec![[0.0f32; 4]; d * d];
            let mut next_c = vec![false; d * d];
            for y in 0..d {
                for x in 0..d {
                    let (mut sum, mut k) = ([0.0f32; 4], 0.0f32);
                    for (sx, sy) in [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)] {
                        let j = sy.min(cur_side - 1) * cur_side + sx.min(cur_side - 1);
                        if cur_c[j] {
                            let fj = cur_f[j];
                            for ch in 0..4 {
                                sum[ch] += fj[ch];
                            }
                            k += 1.0;
                        }
                    }
                    if k > 0.0 {
                        let inv = 1.0 / k;
                        next_f[y * d + x] = [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv];
                        next_c[y * d + x] = true;
                    }
                }
            }
            levels.push((d, next_f, next_c));
        }
        for l in (0..levels.len() - 1).rev() {
            let (parent_side, parent) = (levels[l + 1].0, levels[l + 1].1.clone());
            let (cur_side, cur_f, cur_c) = &mut levels[l];
            for y in 0..*cur_side {
                let py = (y / 2).min(parent_side - 1) * parent_side;
                let row = y * *cur_side;
                for x in 0..*cur_side {
                    let i = row + x;
                    if !cur_c[i] {
                        cur_f[i] = parent[py + (x / 2).min(parent_side - 1)];
                        cur_c[i] = true;
                    }
                }
            }
        }
        factor = levels.swap_remove(0).1;
    }

    // 5. Multiply base colour (sRGB -> linear) by linear factor F and encode back to RGBA8.
    let mut out = vec![0u8; n * 4];
    match base.filter(|b| b.len() >= n * 4) {
        Some(base_rgba) => {
            let lut = decode_lut();
            for ((dst, src), &f) in out.as_chunks_mut::<4>().0.iter_mut().zip(base_rgba.as_chunks::<4>().0).zip(&factor)
            {
                for ch in 0..3 {
                    dst[ch] = encode_srgb(lut[src[ch] as usize] * f[ch]);
                }
                let a = (src[3] as f32 / 255.0) * f[3];
                dst[3] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        None => {
            for (dst, &f) in out.as_chunks_mut::<4>().0.iter_mut().zip(&factor) {
                for ch in 0..3 {
                    dst[ch] = encode_srgb(f[ch]);
                }
                dst[3] = (f[3].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Ok(out)
}
