//! Separable box blur for rectangular buffers with a choice of edge handling.

/// What a blur reads beyond the edge of the buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlurEdge {
    /// The buffer repeats: for tileable maps.
    #[default]
    Wrap,
    /// The edge texel repeats: for maps that do not tile (atlases, charts, decals).
    Clamp,
}

impl BlurEdge {
    #[inline]
    fn index(self, i: isize, n: isize) -> usize {
        match self {
            Self::Wrap => i.rem_euclid(n) as usize,
            Self::Clamp => i.clamp(0, n - 1) as usize,
        }
    }
}

/// Separable box blur of radius `r` (window `2 * r + 1`), applied `passes` times to a
/// `width x height` row-major buffer. Two or three passes approximate a Gaussian. The cost does
/// not depend on `r`. With [`BlurEdge::Wrap`] on a square buffer the result is identical to
/// [`box_blur_wrap`](super::box_blur_wrap).
///
/// # Panics
/// If `values.len() != width * height`.
pub fn box_blur(values: &mut [f32], width: u32, height: u32, r: u32, passes: u32, edge: BlurEdge) {
    let w = width as usize;
    let h = height as usize;
    assert_eq!(values.len(), w * h, "box_blur length mismatch");
    if w == 0 || h == 0 || r == 0 || passes == 0 {
        return;
    }
    let (w_i, h_i) = (w as isize, h as isize);
    let ri = r as isize;
    let inv_w = 1.0 / (2 * r as usize + 1) as f64;
    let mut tmp = vec![0.0f32; w * h];
    let mut col_sums = vec![0.0f64; w];

    for _ in 0..passes {
        // Horizontal sliding window: values -> tmp.
        for y in 0..h {
            let row = y * w;
            let mut sum = 0.0f64;
            for d in -ri..=ri {
                sum += f64::from(values[row + edge.index(d, w_i)]);
            }
            tmp[row] = (sum * inv_w) as f32;
            for x in 1..w {
                let old_x = edge.index(x as isize - 1 - ri, w_i);
                let new_x = edge.index(x as isize + ri, w_i);
                sum += f64::from(values[row + new_x]) - f64::from(values[row + old_x]);
                tmp[row + x] = (sum * inv_w) as f32;
            }
        }

        // Vertical sliding window, row-major for cache locality: tmp -> values.
        col_sums.fill(0.0);
        for d in -ri..=ri {
            let row = edge.index(d, h_i) * w;
            for x in 0..w {
                col_sums[x] += f64::from(tmp[row + x]);
            }
        }
        for x in 0..w {
            values[x] = (col_sums[x] * inv_w) as f32;
        }
        for y in 1..h {
            let old_row = edge.index(y as isize - 1 - ri, h_i) * w;
            let new_row = edge.index(y as isize + ri, h_i) * w;
            let dst_row = y * w;
            for x in 0..w {
                col_sums[x] += f64::from(tmp[new_row + x]) - f64::from(tmp[old_row + x]);
                values[dst_row + x] = (col_sums[x] * inv_w) as f32;
            }
        }
    }
}
