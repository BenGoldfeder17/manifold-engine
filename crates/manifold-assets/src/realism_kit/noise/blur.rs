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
    fn index(self, i: i64, n: i64) -> usize {
        match self {
            Self::Wrap => i.rem_euclid(n) as usize,
            Self::Clamp => i.clamp(0, n - 1) as usize,
        }
    }

    /// How often the window `-r..=r` around index 0 reads each of the `n` indices. Lets a window
    /// wider than the buffer be summed in `n` steps instead of `2 * r + 1`.
    fn window_weights(self, n: usize, r: u32) -> Vec<f64> {
        let len = 2 * u64::from(r) + 1;
        let n64 = n as u64;
        match self {
            Self::Wrap => {
                let (laps, rest) = (len / n64, len % n64);
                let start = (n64 - u64::from(r) % n64) % n64;
                (0..n64).map(|i| laps as f64 + if (i + n64 - start) % n64 < rest { 1.0 } else { 0.0 }).collect()
            }
            Self::Clamp => {
                let mut weights = vec![0.0f64; n];
                for d in 0..n64.min(u64::from(r) + 1) {
                    weights[d as usize] = 1.0;
                }
                weights[0] += f64::from(r);
                weights[n - 1] += (u64::from(r) + 1).saturating_sub(n64) as f64;
                weights
            }
        }
    }
}

/// Separable box blur of radius `r` (window `2 * r + 1`), applied `passes` times to a
/// `width x height` row-major buffer. Two or three passes approximate a Gaussian. The cost is
/// `width * height` per pass whatever `r` is: a window wider than the buffer (any `r` up to
/// `u32::MAX`) is summed from per-texel read counts, not texel by texel. With [`BlurEdge::Wrap`] on
/// a square buffer the result is identical to [`box_blur_wrap`](super::box_blur_wrap) while
/// `r < size`, and equal to within rounding beyond that. Blur finite data only: a running sum
/// cannot subtract a NaN or infinity back out, so one non-finite texel turns the rest of its row
/// and the columns below it non-finite, not just its own window.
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
    let (w_i, h_i) = (w as i64, h as i64);
    let ri = i64::from(r);
    let inv_w = 1.0 / (2.0 * f64::from(r) + 1.0);
    // Windows that lap the buffer: read counts per column / row (see `window_weights`).
    let wide_x = (r as u64 >= w as u64).then(|| edge.window_weights(w, r));
    let wide_y = (r as u64 >= h as u64).then(|| edge.window_weights(h, r));
    let mut tmp = vec![0.0f32; w * h];
    let mut col_sums = vec![0.0f64; w];

    for _ in 0..passes {
        // Horizontal sliding window: values -> tmp.
        for y in 0..h {
            let row = y * w;
            let mut sum = 0.0f64;
            if let Some(weights) = &wide_x {
                for (x, &weight) in weights.iter().enumerate() {
                    sum += weight * f64::from(values[row + x]);
                }
            } else {
                for d in -ri..=ri {
                    sum += f64::from(values[row + edge.index(d, w_i)]);
                }
            }
            tmp[row] = (sum * inv_w) as f32;
            for x in 1..w {
                let old_x = edge.index(x as i64 - 1 - ri, w_i);
                let new_x = edge.index(x as i64 + ri, w_i);
                sum += f64::from(values[row + new_x]) - f64::from(values[row + old_x]);
                tmp[row + x] = (sum * inv_w) as f32;
            }
        }

        // Vertical sliding window, row-major for cache locality: tmp -> values.
        col_sums.fill(0.0);
        if let Some(weights) = &wide_y {
            for (y, &weight) in weights.iter().enumerate() {
                let row = y * w;
                for x in 0..w {
                    col_sums[x] += weight * f64::from(tmp[row + x]);
                }
            }
        } else {
            for d in -ri..=ri {
                let row = edge.index(d, h_i) * w;
                for x in 0..w {
                    col_sums[x] += f64::from(tmp[row + x]);
                }
            }
        }
        for x in 0..w {
            values[x] = (col_sums[x] * inv_w) as f32;
        }
        for y in 1..h {
            let old_row = edge.index(y as i64 - 1 - ri, h_i) * w;
            let new_row = edge.index(y as i64 + ri, h_i) * w;
            let dst_row = y * w;
            for x in 0..w {
                col_sums[x] += f64::from(tmp[new_row + x]) - f64::from(tmp[old_row + x]);
                values[dst_row + x] = (col_sums[x] * inv_w) as f32;
            }
        }
    }
}
