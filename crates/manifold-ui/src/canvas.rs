//! High-craft pure-Rust alpha-blended 2D vector & typography canvas for Manifold UI.
//!
//! Provides SDF anti-aliased rounded rectangles, vertical glassmorphic gradients, drop shadows,
//! anti-aliased circles/rings/lines, a crisp mixed-case 5x8 bitmap font with drop shadow,
//! and stylized procedural NPC avatar portrait rendering — zero external GUI dependencies.

/// Alpha-composited RGBA8 overlay canvas (`width * height * 4` bytes).
pub struct UiCanvas {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Per-source-alpha blend tables for solid spans (see [`BlendLut`]), a few kept at once
    /// because text and its shadow alternate between two alphas.
    luts: Vec<BlendLut>,
    next_lut: usize,
    /// Pixels that may be drawn, `[x0, y0, x1, y1)`: the canvas, or its part inside
    /// [`UiCanvas::set_clip`]'s rectangle.
    area: [i32; 4],
    /// A recording canvas (see [`UiCanvas::recorder`]) has no pixels: each primitive adds the
    /// bounds of what it would draw to `recorded` instead.
    recording: bool,
    recorded: Option<[i32; 4]>,
}

/// The per-destination-alpha terms of [`UiCanvas::blend_px`] for one source alpha, computed
/// with exactly the same float operations, so a span blended through the table is bit-identical
/// to blending each pixel with `blend_px`, without a division per pixel.
struct BlendLut {
    sa_u8: u8,
    sa: f32,
    da_rem: [f32; 256],
    inv_out: [f32; 256],
    out_alpha: [u8; 256],
    /// `out_a <= 1e-5`: `blend_px` leaves the pixel untouched.
    skip: [bool; 256],
}

impl BlendLut {
    fn new(sa_u8: u8) -> Self {
        let sa = sa_u8 as f32 / 255.0;
        let mut lut =
            Self { sa_u8, sa, da_rem: [0.0; 256], inv_out: [0.0; 256], out_alpha: [0; 256], skip: [false; 256] };
        for d in 0..256usize {
            let da = d as f32 / 255.0;
            let out_a = sa + da * (1.0 - sa);
            lut.skip[d] = out_a <= 1e-5;
            lut.inv_out[d] = 1.0 / out_a;
            lut.da_rem[d] = da * (1.0 - sa);
            lut.out_alpha[d] = (out_a * 255.0).clamp(0.0, 255.0) as u8;
        }
        lut
    }
}

const LUT_SLOTS: usize = 4;

/// Signed distance from a pixel to a rounded rectangle's edge, given the pixel's offsets
/// `dx`, `dy` past the inner (radius-shrunk) box: the same value as
/// `dx.max(0).hypot(dy.max(0)) + dx.max(dy).min(0) - r`, with the square root taken only in
/// the corners (`hypot(v, 0) == |v|` and adding `0.0` is exact, so the results are identical).
#[inline]
fn rounded_rect_dist(dx: f32, dy: f32, r: f32) -> f32 {
    if dx <= 0.0 && dy <= 0.0 {
        dx.max(dy) - r
    } else if dy <= 0.0 {
        dx - r
    } else if dx <= 0.0 {
        dy - r
    } else {
        dx.hypot(dy) - r
    }
}

impl UiCanvas {
    pub fn new(width: u32, height: u32) -> Self {
        Self::from_rgba(width, height, Vec::new())
    }

    /// A canvas over an existing buffer (to draw over a previous overlay without allocating).
    /// The buffer is resized to `width * height * 4` bytes if it has another length.
    pub fn from_rgba(width: u32, height: u32, mut rgba: Vec<u8>) -> Self {
        rgba.resize((width as usize) * (height as usize) * 4, 0);
        Self {
            width,
            height,
            rgba,
            luts: Vec::with_capacity(LUT_SLOTS),
            next_lut: 0,
            area: Self::full_area(width, height),
            recording: false,
            recorded: None,
        }
    }

    /// A canvas that draws nothing and remembers the bounds of what it was asked to draw
    /// ([`UiCanvas::recorded`]), clamped to `width x height`.
    pub(crate) fn recorder(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: Vec::new(),
            luts: Vec::new(),
            next_lut: 0,
            area: Self::full_area(width, height),
            recording: true,
            recorded: None,
        }
    }

    /// `[x0, y0, x1, y1)` of everything a [`UiCanvas::recorder`] was asked to draw.
    pub(crate) fn recorded(&self) -> Option<[i32; 4]> {
        self.recorded
    }

    fn full_area(width: u32, height: u32) -> [i32; 4] {
        [0, 0, width.min(i32::MAX as u32) as i32, height.min(i32::MAX as u32) as i32]
    }

    /// Draw only inside `clip = [x, y, w, h]` (`None`: the whole canvas). Every primitive
    /// leaves the pixels outside it untouched and draws the pixels inside it exactly as it
    /// would without a clip, so a rectangle cleared and redrawn with the full drawing sequence
    /// under a clip ends up as a full redraw would leave it.
    pub fn set_clip(&mut self, clip: Option<[i32; 4]>) {
        let full = Self::full_area(self.width, self.height);
        self.area = match clip {
            None => full,
            Some([x, y, w, h]) => [
                x.max(full[0]),
                y.max(full[1]),
                x.saturating_add(w.max(0)).min(full[2]),
                y.saturating_add(h.max(0)).min(full[3]),
            ],
        };
    }

    /// The part of `[x0, x1) x [y0, y1)` that may be drawn, or `None` when there is none. A
    /// recording canvas adds that part to its bounds and returns `None`.
    fn drawable(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) -> Option<[i32; 4]> {
        let a = [
            x0.max(self.area[0]),
            y0.max(self.area[1]),
            x1.min(self.area[2]),
            y1.min(self.area[3]),
        ];
        if a[0] >= a[2] || a[1] >= a[3] {
            return None;
        }
        if self.recording {
            self.recorded = Some(match self.recorded {
                None => a,
                Some(b) => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
            });
            return None;
        }
        Some(a)
    }

    fn lut_index(&mut self, sa: u8) -> usize {
        if let Some(i) = self.luts.iter().position(|l| l.sa_u8 == sa) {
            return i;
        }
        if self.luts.len() < LUT_SLOTS {
            self.luts.push(BlendLut::new(sa));
            return self.luts.len() - 1;
        }
        let i = self.next_lut;
        self.next_lut = (self.next_lut + 1) % LUT_SLOTS;
        self.luts[i] = BlendLut::new(sa);
        i
    }

    /// Blend a solid colour over pixels `x0..x1` of row `y` (clipped to the canvas and the
    /// clip). Same result as calling [`UiCanvas::blend_px`] on each pixel.
    pub fn blend_span(&mut self, y: i32, x0: i32, x1: i32, col: [u8; 4]) {
        if col[3] == 0 {
            return;
        }
        let Some([x0, _, x1, _]) = self.drawable(x0, y, x1, y.saturating_add(1)) else {
            return;
        };
        let row = (y as usize) * (self.width as usize);
        let start = (row + x0 as usize) * 4;
        let end = (row + x1 as usize) * 4;
        if col[3] == 255 {
            for px in self.rgba[start..end].as_chunks_mut::<4>().0 {
                px.copy_from_slice(&col);
            }
            return;
        }
        let li = self.lut_index(col[3]);
        let lut = &self.luts[li];
        let sa = lut.sa;
        let src = [col[0] as f32 * sa, col[1] as f32 * sa, col[2] as f32 * sa];
        // Runs of identical destination pixels (flat panel interiors) give identical results,
        // so the last result is reused.
        let mut last_in: Option<[u8; 4]> = None;
        let mut last_out = [0u8; 4];
        for px in self.rgba[start..end].as_chunks_mut::<4>().0 {
            let d = px[3] as usize;
            if d == 0 {
                px.copy_from_slice(&col);
                continue;
            }
            if lut.skip[d] {
                continue;
            }
            let cur = [px[0], px[1], px[2], px[3]];
            if last_in == Some(cur) {
                px.copy_from_slice(&last_out);
                continue;
            }
            let da_rem = lut.da_rem[d];
            let inv = lut.inv_out[d];
            for c in 0..3 {
                let v = (src[c] + px[c] as f32 * da_rem) * inv;
                px[c] = v.clamp(0.0, 255.0) as u8;
            }
            px[3] = lut.out_alpha[d];
            last_in = Some(cur);
            last_out = [px[0], px[1], px[2], px[3]];
        }
    }

    #[inline]
    pub fn blend_px(&mut self, x: i32, y: i32, col: [u8; 4]) {
        if x < self.area[0] || y < self.area[1] || x >= self.area[2] || y >= self.area[3] || col[3] == 0 {
            return;
        }
        if self.recording {
            self.drawable(x, y, x + 1, y + 1);
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        // Fast paths: an opaque source or an empty destination is a plain copy.
        if col[3] == 255 || self.rgba[idx + 3] == 0 {
            self.rgba[idx..idx + 4].copy_from_slice(&col);
            return;
        }
        let sa = col[3] as f32 / 255.0;
        let da = self.rgba[idx + 3] as f32 / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-5 {
            return;
        }
        let inv_out = 1.0 / out_a;
        let da_rem = da * (1.0 - sa);
        for c in 0..3 {
            let sr = col[c] as f32;
            let dr = self.rgba[idx + c] as f32;
            let v = (sr * sa + dr * da_rem) * inv_out;
            self.rgba[idx + c] = v.clamp(0.0, 255.0) as u8;
        }
        self.rgba[idx + 3] = (out_a * 255.0).clamp(0.0, 255.0) as u8;
    }

    #[inline]
    pub fn blend_px_cov(&mut self, x: i32, y: i32, col: [u8; 4], cov: f32) {
        if cov <= 0.002 {
            return;
        }
        let a = ((col[3] as f32) * cov.clamp(0.0, 1.0)).round() as u8;
        if a > 0 {
            self.blend_px(x, y, [col[0], col[1], col[2], a]);
        }
    }

    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, col: [u8; 4]) {
        if w <= 0 || h <= 0 || col[3] == 0 {
            return;
        }
        let Some([x0, y0, x1, y1]) = self.drawable(x, y, x.saturating_add(w), y.saturating_add(h)) else {
            return;
        };
        for py in y0..y1 {
            self.blend_span(py, x0, x1, col);
        }
    }

    pub fn fill_vgrad_rect(&mut self, x: i32, y: i32, w: i32, h: i32, top: [u8; 4], bot: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let Some([x0, y0, x1, y1]) = self.drawable(x, y, x.saturating_add(w), y.saturating_add(h)) else {
            return;
        };
        let denom = (h - 1).max(1) as f32;
        for py in y0..y1 {
            let t = ((py - y) as f32 / denom).clamp(0.0, 1.0);
            let col = lerp_rgba(top, bot, t);
            self.blend_span(py, x0, x1, col);
        }
    }

    #[allow(clippy::too_many_arguments, reason = "public positional drawing API, like the other UiCanvas methods")]
    pub fn fill_hgrad_rounded_rect(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        radius: f32,
        left: [u8; 4],
        right: [u8; 4],
    ) {
        if w <= 0 || h <= 0 {
            return;
        }
        let r = radius.min(w as f32 * 0.5).min(h as f32 * 0.5).max(0.0);
        let cx = x as f32 + w as f32 * 0.5;
        let cy = y as f32 + h as f32 * 0.5;
        let hx = w as f32 * 0.5 - r;
        let hy = h as f32 * 0.5 - r;
        let Some([x0, y0, x1, y1]) = self.drawable(
            x.saturating_sub(1),
            y.saturating_sub(1),
            x.saturating_add(w).saturating_add(1),
            y.saturating_add(h).saturating_add(1),
        ) else {
            return;
        };
        let w_denom = (w - 1).max(1) as f32;

        for py in y0..y1 {
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            for px in x0..x1 {
                let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                let dist = rounded_rect_dist(dx, dy, r);
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.002 {
                    let t = ((px - x) as f32 / w_denom).clamp(0.0, 1.0);
                    self.blend_px_cov(px, py, lerp_rgba(left, right, t), cov);
                }
            }
        }
    }

    pub fn fill_rounded_rect(&mut self, x: i32, y: i32, w: i32, h: i32, radius: f32, col: [u8; 4]) {
        self.fill_vgrad_rounded_rect(x, y, w, h, radius, col, col);
    }

    #[allow(clippy::too_many_arguments, reason = "public positional drawing API, like the other UiCanvas methods")]
    pub fn fill_vgrad_rounded_rect(&mut self, x: i32, y: i32, w: i32, h: i32, radius: f32, top: [u8; 4], bot: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let r = radius.min(w as f32 * 0.5).min(h as f32 * 0.5).max(0.0);
        let cx = x as f32 + w as f32 * 0.5;
        let cy = y as f32 + h as f32 * 0.5;
        let hx = w as f32 * 0.5 - r;
        let hy = h as f32 * 0.5 - r;
        let Some([x0, y0, x1, y1]) = self.drawable(
            x.saturating_sub(1),
            y.saturating_sub(1),
            x.saturating_add(w).saturating_add(1),
            y.saturating_add(h).saturating_add(1),
        ) else {
            return;
        };
        let h_denom = (h - 1).max(1) as f32;

        for py in y0..y1 {
            let t = ((py - y) as f32 / h_denom).clamp(0.0, 1.0);
            let col = lerp_rgba(top, bot, t);
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            // Fully covered pixels are collected into runs and blended as spans.
            let mut run_start: Option<i32> = None;
            for px in x0..x1 {
                let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                let dist = rounded_rect_dist(dx, dy, r);
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                if cov >= 1.0 {
                    run_start.get_or_insert(px);
                    continue;
                }
                if let Some(s) = run_start.take() {
                    self.blend_span(py, s, px, col);
                }
                if cov > 0.002 {
                    self.blend_px_cov(px, py, col, cov);
                }
            }
            if let Some(s) = run_start {
                self.blend_span(py, s, x1, col);
            }
        }
    }

    #[allow(clippy::too_many_arguments, reason = "public positional drawing API, like the other UiCanvas methods")]
    pub fn stroke_rounded_rect(&mut self, x: i32, y: i32, w: i32, h: i32, radius: f32, thickness: f32, col: [u8; 4]) {
        if w <= 0 || h <= 0 || col[3] == 0 {
            return;
        }
        let r = radius.min(w as f32 * 0.5).min(h as f32 * 0.5).max(0.0);
        let cx = x as f32 + w as f32 * 0.5;
        let cy = y as f32 + h as f32 * 0.5;
        let hx = w as f32 * 0.5 - r;
        let hy = h as f32 * 0.5 - r;
        let pad = (thickness.ceil() as i32).saturating_add(1);
        let Some([x0, y0, x1, y1]) = self.drawable(
            x.saturating_sub(pad),
            y.saturating_sub(pad),
            x.saturating_add(w).saturating_add(pad),
            y.saturating_add(h).saturating_add(pad),
        ) else {
            return;
        };

        // Pixels deeper inside than this (in both axes) are never touched by the stroke.
        let skip = r + thickness + 1.0;
        for py in y0..y1 {
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            let mut px = x0;
            while px < x1 {
                let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                if dy < -skip && dx < -skip {
                    // Jump across the untouched interior of this row to the right-hand band.
                    let right_band = (cx + hx - skip - 0.5).floor() as i32;
                    px = (right_band).max(px + 1);
                    continue;
                }
                let dist = rounded_rect_dist(dx, dy, r);
                if dist > 1.0 || dist < -(thickness + 1.0) {
                    px += 1;
                    continue;
                }
                let outer = (0.5 - dist).clamp(0.0, 1.0);
                let inner = (0.5 + dist + thickness).clamp(0.0, 1.0);
                let cov = outer.min(inner);
                if cov > 0.002 {
                    self.blend_px_cov(px, py, col, cov);
                }
                px += 1;
            }
        }
    }

    /// Signature Manifold glassmorphic card: soft drop shadow, vertical dark slate gradient,
    /// top specular glass sheen, accent border, and subtle top highlight strip.
    #[allow(clippy::too_many_arguments, reason = "public positional drawing API, like the other UiCanvas methods")]
    pub fn draw_glass_panel(&mut self, x: i32, y: i32, w: i32, h: i32, radius: f32, accent: [u8; 3], bg_alpha: u8) {
        if w <= 4 || h <= 4 {
            return;
        }
        // Soft layered shadow
        self.fill_rounded_rect(x - 2, y + 4, w + 4, h + 3, radius + 2.0, [2, 4, 8, 52]);
        self.fill_rounded_rect(x, y + 2, w, h + 1, radius + 1.0, [3, 6, 12, 74]);

        // Translucent dark obsidian-slate gradient body
        let top = [
            ((14u16 * 5 + accent[0] as u16) / 6) as u8,
            ((20u16 * 5 + accent[1] as u16) / 6) as u8,
            ((30u16 * 5 + accent[2] as u16) / 6) as u8,
            bg_alpha,
        ];
        let bot = [8, 12, 20, bg_alpha.saturating_add(14)];
        self.fill_vgrad_rounded_rect(x, y, w, h, radius, top, bot);

        // Subtle glass sheen across upper quarter
        let sheen_h = (h / 4).clamp(6, 36);
        self.fill_vgrad_rounded_rect(
            x + 1,
            y + 1,
            w - 2,
            sheen_h,
            (radius - 1.0).max(0.0),
            [255, 255, 255, 22],
            [255, 255, 255, 0],
        );

        // Crisp accent-tinted glass border
        self.stroke_rounded_rect(
            x,
            y,
            w,
            h,
            radius,
            1.25,
            [
                ((accent[0] as u16 * 2 + 120) / 3) as u8,
                ((accent[1] as u16 * 2 + 135) / 3) as u8,
                ((accent[2] as u16 * 2 + 155) / 3) as u8,
                165,
            ],
        );

        // Top specular rim accent line
        let inset = (radius.ceil() as i32).max(2);
        if w > inset * 2 + 4 {
            self.fill_rect(x + inset, y + 1, w - inset * 2, 1, [accent[0], accent[1], accent[2], 145]);
        }
    }

    pub fn fill_circle_aa(&mut self, cx: f32, cy: f32, r: f32, col: [u8; 4]) {
        if r <= 0.1 || col[3] == 0 {
            return;
        }
        let Some([x0, y0, x1, y1]) = self.drawable(
            (cx - r - 1.5).floor() as i32,
            (cy - r - 1.5).floor() as i32,
            (cx + r + 1.5).ceil() as i32,
            (cy + r + 1.5).ceil() as i32,
        ) else {
            return;
        };
        // Pixels this far inside are certainly fully covered (`hypot - r <= -0.5`); the small
        // margin keeps rounding from ever changing the result.
        let safe = (r - 0.51).max(0.0);
        let safe2 = safe * safe;
        for py in y0..y1 {
            let dy = py as f32 + 0.5 - cy;
            let mut run_start: Option<i32> = None;
            for px in x0..x1 {
                let dx = px as f32 + 0.5 - cx;
                if safe > 0.0 && dx * dx + dy * dy < safe2 {
                    run_start.get_or_insert(px);
                    continue;
                }
                if let Some(s) = run_start.take() {
                    self.blend_span(py, s, px, col);
                }
                let dist = dx.hypot(dy) - r;
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.002 {
                    self.blend_px_cov(px, py, col, cov);
                }
            }
            if let Some(s) = run_start {
                self.blend_span(py, s, x1, col);
            }
        }
    }

    pub fn stroke_circle_aa(&mut self, cx: f32, cy: f32, r: f32, thickness: f32, col: [u8; 4]) {
        if r <= 0.1 || col[3] == 0 {
            return;
        }
        let half_t = (thickness * 0.5).max(0.5);
        let Some([x0, y0, x1, y1]) = self.drawable(
            (cx - r - half_t - 1.5).floor() as i32,
            (cy - r - half_t - 1.5).floor() as i32,
            (cx + r + half_t + 1.5).ceil() as i32,
            (cy + r + half_t + 1.5).ceil() as i32,
        ) else {
            return;
        };
        // Pixels well inside the ring are never touched (their coverage is below zero).
        let hole = (r - half_t - 1.5).max(0.0);
        let hole2 = hole * hole;
        for py in y0..y1 {
            let dy = py as f32 + 0.5 - cy;
            for px in x0..x1 {
                let dx = px as f32 + 0.5 - cx;
                if dx * dx + dy * dy < hole2 {
                    continue;
                }
                let dist = (dx.hypot(dy) - r).abs() - half_t;
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.002 {
                    self.blend_px_cov(px, py, col, cov);
                }
            }
        }
    }

    pub fn draw_line_aa(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32, col: [u8; 4]) {
        if col[3] == 0 {
            return;
        }
        let half_t = (thickness * 0.5).max(0.5);
        let Some([min_x, min_y, max_x, max_y]) = self.drawable(
            (x0.min(x1) - half_t - 1.5).floor() as i32,
            (y0.min(y1) - half_t - 1.5).floor() as i32,
            (x0.max(x1) + half_t + 1.5).ceil() as i32,
            (y0.max(y1) + half_t + 1.5).ceil() as i32,
        ) else {
            return;
        };
        let vx = x1 - x0;
        let vy = y1 - y0;
        let len2 = (vx * vx + vy * vy).max(1e-6);

        for py in min_y..max_y {
            let px_y = py as f32 + 0.5 - y0;
            for px in min_x..max_x {
                let px_x = px as f32 + 0.5 - x0;
                let t = ((px_x * vx + px_y * vy) / len2).clamp(0.0, 1.0);
                let dx = px_x - vx * t;
                let dy = px_y - vy * t;
                let dist = dx.hypot(dy) - half_t;
                let cov = (0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.002 {
                    self.blend_px_cov(px, py, col, cov);
                }
            }
        }
    }

    /// Measure pixel width of a string rendered with [`Self::draw_text_crisp`] at integer `scale`.
    pub fn measure_text(text: &str, scale: i32) -> i32 {
        let s = scale.max(1);
        let chars = text.chars().count() as i32;
        if chars == 0 { 0 } else { chars * 6 * s - s }
    }

    /// Line height in pixels for [`Self::draw_text_crisp`] at integer `scale`.
    pub fn line_height(scale: i32) -> i32 {
        8 * scale.max(1)
    }

    /// Draw crisp mixed-case 5x8 bitmap typography with an optional soft drop shadow.
    pub fn draw_text_crisp(&mut self, x: i32, y: i32, text: &str, scale: i32, col: [u8; 4], shadow: bool) {
        let s = scale.max(1);
        // Glyphs are 5 x 8 cells of `s` pixels, 6 cells apart; the shadow sits up to `s` to the
        // right and 2 below.
        let chars = i32::try_from(text.chars().count()).unwrap_or(i32::MAX);
        if self
            .drawable(
                x,
                y,
                x.saturating_add(chars.saturating_mul(s.saturating_mul(6))),
                y.saturating_add(s.saturating_mul(8)).saturating_add(2),
            )
            .is_none()
        {
            return;
        }
        let shadow_col = [2, 4, 8, ((col[3] as u16 * 190) / 255) as u8];
        let mut cx = x;
        for ch in text.chars() {
            let glyph = glyph_5x8(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                for c in 0..5 {
                    if (bits & (1 << (4 - c))) != 0 {
                        let gx = cx + c * s;
                        let gy = y + (row as i32) * s;
                        if shadow {
                            self.fill_rect(gx + (s / 2).max(1), gy + s.min(2), s, s, shadow_col);
                        }
                        self.fill_rect(gx, gy, s, s, col);
                    }
                }
            }
            cx += 6 * s;
        }
    }

    /// Draw a centered text string around `cx`.
    pub fn draw_text_centered(&mut self, cx: i32, y: i32, text: &str, scale: i32, col: [u8; 4], shadow: bool) {
        let tw = Self::measure_text(text, scale);
        self.draw_text_crisp(cx - tw / 2, y, text, scale, col, shadow);
    }

    /// Draw a rounded pill badge with text inside and return its total width in pixels.
    #[allow(clippy::too_many_arguments, reason = "public positional drawing API, like the other UiCanvas methods")]
    pub fn draw_pill(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        scale: i32,
        bg: [u8; 4],
        border: [u8; 4],
        fg: [u8; 4],
    ) -> i32 {
        let s = scale.max(1);
        let pad_x = 6 * s;
        let pad_y = 3 * s;
        let tw = Self::measure_text(text, s);
        let pw = tw + pad_x * 2;
        let ph = Self::line_height(s) + pad_y * 2;
        let r = (ph as f32) * 0.48;
        self.fill_rounded_rect(x, y, pw, ph, r, bg);
        self.stroke_rounded_rect(x, y, pw, ph, r, 1.0, border);
        self.draw_text_crisp(x + pad_x, y + pad_y, text, s, fg, true);
        pw
    }

    /// Stylized procedural NPC portrait avatar badge (frame + glow + role silhouette + disposition ring).
    pub fn draw_npc_portrait(
        &mut self,
        x: i32,
        y: i32,
        size: i32,
        accent: [u8; 3],
        disposition: [u8; 3],
        role_label: &str,
    ) {
        let r = (size as f32) * 0.16;
        // Portrait frame backdrop
        self.fill_vgrad_rounded_rect(
            x,
            y,
            size,
            size,
            r,
            [
                (accent[0] as u16 / 4 + 10) as u8,
                (accent[1] as u16 / 4 + 14) as u8,
                (accent[2] as u16 / 4 + 22) as u8,
                240,
            ],
            [8, 12, 20, 248],
        );

        // Soft radial accent halo behind figure
        let cx = x as f32 + size as f32 * 0.5;
        let cy = y as f32 + size as f32 * 0.44;
        self.fill_circle_aa(cx, cy, size as f32 * 0.36, [accent[0], accent[1], accent[2], 55]);
        self.fill_circle_aa(cx, cy, size as f32 * 0.24, [accent[0], accent[1], accent[2], 78]);

        let role_low = role_label.to_ascii_lowercase();
        let body_dark = [22, 30, 44, 245];
        let body_trim = [
            ((accent[0] as u16 * 3 + 255) / 4) as u8,
            ((accent[1] as u16 * 3 + 255) / 4) as u8,
            ((accent[2] as u16 * 3 + 255) / 4) as u8,
            235,
        ];

        if role_low.contains("companion") || role_low.contains("drone") {
            // Articulated spherical companion drone silhouette + glowing optical eye
            self.fill_circle_aa(cx, cy, size as f32 * 0.25, [34, 44, 62, 250]);
            self.stroke_circle_aa(cx, cy, size as f32 * 0.25, 2.0, body_trim);
            self.fill_circle_aa(cx, cy, size as f32 * 0.11, [accent[0], accent[1], accent[2], 250]);
            self.fill_circle_aa(
                cx - size as f32 * 0.03,
                cy - size as f32 * 0.03,
                size as f32 * 0.04,
                [255, 255, 255, 230],
            );
            // Side fins
            let fw = (size as f32 * 0.09) as i32;
            let fh = (size as f32 * 0.28) as i32;
            self.fill_rounded_rect(
                (cx - size as f32 * 0.36) as i32,
                (cy - fh as f32 * 0.5) as i32,
                fw,
                fh,
                3.0,
                body_trim,
            );
            self.fill_rounded_rect(
                (cx + size as f32 * 0.27) as i32,
                (cy - fh as f32 * 0.5) as i32,
                fw,
                fh,
                3.0,
                body_trim,
            );
        } else {
            // Humanoid torso/shoulders
            let sh_w = (size as f32 * 0.68) as i32;
            let sh_h = (size as f32 * 0.36) as i32;
            let sh_x = x + (size - sh_w) / 2;
            let sh_y = y + size - sh_h - 3;
            self.fill_rounded_rect(sh_x, sh_y, sh_w, sh_h, (sh_h as f32) * 0.45, body_dark);
            self.stroke_rounded_rect(
                sh_x,
                sh_y,
                sh_w,
                sh_h,
                (sh_h as f32) * 0.45,
                1.5,
                [accent[0], accent[1], accent[2], 180],
            );

            // Neck & collar trim
            let col_w = (size as f32 * 0.26) as i32;
            self.fill_rounded_rect(
                x + (size - col_w) / 2,
                sh_y + 2,
                col_w,
                (size as f32 * 0.14) as i32,
                3.0,
                body_trim,
            );

            // Head / helmet
            let head_r = size as f32 * 0.19;
            let head_y = y as f32 + size as f32 * 0.36;
            if role_low.contains("scholar") || role_low.contains("merchant") {
                // Hood halo behind head
                self.fill_circle_aa(cx, head_y, head_r * 1.24, [28, 36, 52, 245]);
                self.stroke_circle_aa(cx, head_y, head_r * 1.24, 1.5, body_trim);
            }
            self.fill_circle_aa(cx, head_y, head_r, [38, 48, 66, 252]);
            self.stroke_circle_aa(cx, head_y, head_r, 1.5, [accent[0], accent[1], accent[2], 200]);

            // Glowing visor / eyes bar
            let vw = (head_r * 1.35) as i32;
            let vh = (head_r * 0.36).max(3.0) as i32;
            self.fill_rounded_rect(
                (cx - vw as f32 * 0.5) as i32,
                (head_y - vh as f32 * 0.4) as i32,
                vw,
                vh,
                2.0,
                body_trim,
            );
        }

        // Outer crisp frame & live disposition indicator dot
        self.stroke_rounded_rect(x, y, size, size, r, 1.6, [accent[0], accent[1], accent[2], 220]);
        let dot_r = (size as f32 * 0.085).max(4.0);
        let dx = x as f32 + size as f32 - dot_r - 4.0;
        let dy = y as f32 + dot_r + 4.0;
        self.fill_circle_aa(dx, dy, dot_r + 1.5, [8, 12, 18, 240]);
        self.fill_circle_aa(dx, dy, dot_r, [disposition[0], disposition[1], disposition[2], 255]);
    }
}

#[inline]
pub fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
        (a[3] as f32 + (b[3] as f32 - a[3] as f32) * t).round() as u8,
    ]
}

/// Word-wrap `text` to fit within `max_px` at integer `scale`.
pub fn wrap_text_px(text: &str, max_px: i32, scale: i32) -> Vec<String> {
    let s = scale.max(1);
    let max_chars = ((max_px + s) / (6 * s)).max(12) as usize;
    let mut lines = Vec::new();
    for raw_line in text.split('\n') {
        let mut cur = String::new();
        for word in raw_line.split_whitespace() {
            if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > max_chars {
                lines.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(word);
        }
        if !cur.is_empty() || raw_line.is_empty() {
            lines.push(cur);
        }
    }
    lines
}

/// Truncate `text` with `...` if it exceeds `max_px` at integer `scale`.
pub fn truncate_text_px(text: &str, max_px: i32, scale: i32) -> String {
    let s = scale.max(1);
    let max_chars = ((max_px + s) / (6 * s)).max(4) as usize;
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

/// Crisp 5x8 mixed-case ASCII bitmap font (each byte stores 5 pixels in bits 4..0).
fn glyph_5x8(ch: char) -> [u8; 8] {
    match ch {
        // Digits
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110, 0],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110, 0],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111, 0],
        '3' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110, 0],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010, 0],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110, 0],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110, 0],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110, 0],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100, 0],
        // Uppercase A-Z
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001, 0],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110, 0],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110, 0],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100, 0],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111, 0],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000, 0],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110, 0],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001, 0],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110, 0],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100, 0],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001, 0],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111, 0],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001, 0],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001, 0],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110, 0],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000, 0],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101, 0],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001, 0],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110, 0],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110, 0],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100, 0],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001, 0],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001, 0],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100, 0],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111, 0],
        // Lowercase a-z (crisp x-height with true descenders in row 7!)
        'a' => [0, 0, 0b01110, 0b00001, 0b01111, 0b10001, 0b01111, 0],
        'b' => [0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b11110, 0],
        'c' => [0, 0, 0b01110, 0b10001, 0b10000, 0b10001, 0b01110, 0],
        'd' => [0b00001, 0b00001, 0b01111, 0b10001, 0b10001, 0b10001, 0b01111, 0],
        'e' => [0, 0, 0b01110, 0b10001, 0b11111, 0b10000, 0b01110, 0],
        'f' => [0b00110, 0b01001, 0b01000, 0b11100, 0b01000, 0b01000, 0b01000, 0],
        'g' => [0, 0, 0b01111, 0b10001, 0b10001, 0b01111, 0b00001, 0b01110],
        'h' => [0b10000, 0b10000, 0b10110, 0b11001, 0b10001, 0b10001, 0b10001, 0],
        'i' => [0b00100, 0, 0b01100, 0b00100, 0b00100, 0b00100, 0b01110, 0],
        'j' => [0b00010, 0, 0b00110, 0b00010, 0b00010, 0b10010, 0b01100, 0],
        'k' => [0b10000, 0b10000, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0],
        'l' => [0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110, 0],
        'm' => [0, 0, 0b11010, 0b10101, 0b10101, 0b10001, 0b10001, 0],
        'n' => [0, 0, 0b10110, 0b11001, 0b10001, 0b10001, 0b10001, 0],
        'o' => [0, 0, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110, 0],
        'p' => [0, 0, 0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000],
        'q' => [0, 0, 0b01111, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001],
        'r' => [0, 0, 0b10110, 0b11001, 0b10000, 0b10000, 0b10000, 0],
        's' => [0, 0, 0b01111, 0b10000, 0b01110, 0b00001, 0b11110, 0],
        't' => [0b01000, 0b01000, 0b11110, 0b01000, 0b01000, 0b01001, 0b00110, 0],
        'u' => [0, 0, 0b10001, 0b10001, 0b10001, 0b10011, 0b01101, 0],
        'v' => [0, 0, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100, 0],
        'w' => [0, 0, 0b10001, 0b10001, 0b10101, 0b10101, 0b01010, 0],
        'x' => [0, 0, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0],
        'y' => [0, 0, 0b10001, 0b10001, 0b10001, 0b01111, 0b00001, 0b01110],
        'z' => [0, 0, 0b11111, 0b00010, 0b00100, 0b01000, 0b11111, 0],
        // Punctuation & symbols
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100, 0],
        ',' => [0, 0, 0, 0, 0, 0b00100, 0b00100, 0b01000],
        ':' => [0, 0, 0b00100, 0, 0, 0b00100, 0, 0],
        ';' => [0, 0, 0b00100, 0, 0, 0b00100, 0b00100, 0b01000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100, 0],
        '?' => [0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0, 0b00100, 0],
        '-' | '—' | '–' => [0, 0, 0, 0b11111, 0, 0, 0, 0],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0, 0],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0, 0],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000, 0],
        '\\' => [0b10000, 0b01000, 0b01000, 0b00100, 0b00010, 0b00010, 0b00001, 0],
        '*' => [0, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0, 0],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011, 0],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010, 0],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000, 0],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110, 0],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110, 0],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010, 0],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111, 0],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0],
        '#' => [0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0, 0],
        '@' => [0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110, 0],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101, 0],
        '\'' | '’' => [0b00100, 0b00100, 0b01000, 0, 0, 0, 0, 0],
        '"' | '“' | '”' => [0b01010, 0b01010, 0, 0, 0, 0, 0, 0],
        '·' | '•' => [0, 0, 0, 0b00100, 0b00100, 0, 0, 0],
        'Ö' | 'ö' => [0b01010, 0, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110, 0],
        _ => [0; 8],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The drawing code as it was before the span fast paths: every pixel through
    /// `blend_px` / `blend_px_cov` with the full distance formula.
    mod reference {
        use super::UiCanvas;

        pub fn fill_rect(c: &mut UiCanvas, x: i32, y: i32, w: i32, h: i32, col: [u8; 4]) {
            if w <= 0 || h <= 0 || col[3] == 0 {
                return;
            }
            for py in y.max(0)..(y + h).min(c.height as i32) {
                for px in x.max(0)..(x + w).min(c.width as i32) {
                    c.blend_px(px, py, col);
                }
            }
        }

        #[allow(
            clippy::too_many_arguments,
            reason = "same positional signature as the UiCanvas method it is the reference for"
        )]
        pub fn fill_vgrad_rounded_rect(
            c: &mut UiCanvas,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            radius: f32,
            top: [u8; 4],
            bot: [u8; 4],
        ) {
            let r = radius.min(w as f32 * 0.5).min(h as f32 * 0.5).max(0.0);
            let cx = x as f32 + w as f32 * 0.5;
            let cy = y as f32 + h as f32 * 0.5;
            let hx = w as f32 * 0.5 - r;
            let hy = h as f32 * 0.5 - r;
            let h_denom = (h - 1).max(1) as f32;
            for py in (y - 1).max(0)..(y + h + 1).min(c.height as i32) {
                let t = ((py - y) as f32 / h_denom).clamp(0.0, 1.0);
                let col = super::lerp_rgba(top, bot, t);
                let dy = ((py as f32 + 0.5) - cy).abs() - hy;
                for px in (x - 1).max(0)..(x + w + 1).min(c.width as i32) {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let dist = (dx.max(0.0).hypot(dy.max(0.0))) + dx.max(dy).min(0.0) - r;
                    let cov = (0.5 - dist).clamp(0.0, 1.0);
                    if cov > 0.002 {
                        c.blend_px_cov(px, py, col, cov);
                    }
                }
            }
        }

        pub fn fill_circle_aa(c: &mut UiCanvas, cx: f32, cy: f32, r: f32, col: [u8; 4]) {
            for py in ((cy - r - 1.5).floor() as i32).max(0)..((cy + r + 1.5).ceil() as i32).min(c.height as i32) {
                let dy = py as f32 + 0.5 - cy;
                for px in ((cx - r - 1.5).floor() as i32).max(0)..((cx + r + 1.5).ceil() as i32).min(c.width as i32) {
                    let dx = px as f32 + 0.5 - cx;
                    let cov = (0.5 - (dx.hypot(dy) - r)).clamp(0.0, 1.0);
                    if cov > 0.002 {
                        c.blend_px_cov(px, py, col, cov);
                    }
                }
            }
        }

        pub fn stroke_circle_aa(c: &mut UiCanvas, cx: f32, cy: f32, r: f32, t: f32, col: [u8; 4]) {
            let half_t = (t * 0.5).max(0.5);
            for py in ((cy - r - half_t - 1.5).floor() as i32).max(0)
                ..((cy + r + half_t + 1.5).ceil() as i32).min(c.height as i32)
            {
                let dy = py as f32 + 0.5 - cy;
                for px in ((cx - r - half_t - 1.5).floor() as i32).max(0)
                    ..((cx + r + half_t + 1.5).ceil() as i32).min(c.width as i32)
                {
                    let dx = px as f32 + 0.5 - cx;
                    let cov = (0.5 - ((dx.hypot(dy) - r).abs() - half_t)).clamp(0.0, 1.0);
                    if cov > 0.002 {
                        c.blend_px_cov(px, py, col, cov);
                    }
                }
            }
        }

        #[allow(
            clippy::too_many_arguments,
            reason = "same positional signature as the UiCanvas method it is the reference for"
        )]
        pub fn stroke_rounded_rect(
            c: &mut UiCanvas,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            radius: f32,
            t: f32,
            col: [u8; 4],
        ) {
            let r = radius.min(w as f32 * 0.5).min(h as f32 * 0.5).max(0.0);
            let cx = x as f32 + w as f32 * 0.5;
            let cy = y as f32 + h as f32 * 0.5;
            let hx = w as f32 * 0.5 - r;
            let hy = h as f32 * 0.5 - r;
            let pad = t.ceil() as i32 + 1;
            for py in (y - pad).max(0)..(y + h + pad).min(c.height as i32) {
                let dy = ((py as f32 + 0.5) - cy).abs() - hy;
                for px in (x - pad).max(0)..(x + w + pad).min(c.width as i32) {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let dist = (dx.max(0.0).hypot(dy.max(0.0))) + dx.max(dy).min(0.0) - r;
                    if dist > 1.0 || dist < -(t + 1.0) {
                        continue;
                    }
                    let cov = (0.5 - dist).clamp(0.0, 1.0).min((0.5 + dist + t).clamp(0.0, 1.0));
                    if cov > 0.002 {
                        c.blend_px_cov(px, py, col, cov);
                    }
                }
            }
        }
    }

    /// Deterministic pseudo-random sequence for shape parameters.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo) as u32) as i32
        }
        fn col(&mut self) -> [u8; 4] {
            let a = [0u8, 3, 52, 128, 178, 200, 234, 250, 255][(self.next() % 9) as usize];
            [self.next() as u8, self.next() as u8, self.next() as u8, a]
        }
    }

    #[test]
    fn fast_paths_draw_exactly_what_per_pixel_blending_draws() {
        let (w, h) = (257u32, 181u32);
        let mut fast = UiCanvas::new(w, h);
        let mut slow = UiCanvas::new(w, h);
        let mut rng = Lcg(7);
        for i in 0..400 {
            let (x, y) = (rng.range(-40, w as i32), rng.range(-40, h as i32));
            let (bw, bh) = (rng.range(1, 160), rng.range(1, 120));
            let radius = rng.range(0, 30) as f32 * 0.5;
            let (c1, c2) = (rng.col(), rng.col());
            match i % 5 {
                0 => {
                    fast.fill_rect(x, y, bw, bh, c1);
                    reference::fill_rect(&mut slow, x, y, bw, bh, c1);
                }
                1 => {
                    fast.fill_vgrad_rounded_rect(x, y, bw, bh, radius, c1, c2);
                    reference::fill_vgrad_rounded_rect(&mut slow, x, y, bw, bh, radius, c1, c2);
                }
                2 => {
                    let r = rng.range(1, 60) as f32 * 0.7;
                    fast.fill_circle_aa(x as f32 + 0.3, y as f32 + 0.6, r, c1);
                    reference::fill_circle_aa(&mut slow, x as f32 + 0.3, y as f32 + 0.6, r, c1);
                }
                3 => {
                    let r = rng.range(1, 60) as f32 * 0.7;
                    let t = rng.range(1, 6) as f32 * 0.6;
                    fast.stroke_circle_aa(x as f32 + 0.5, y as f32 + 0.25, r, t, c1);
                    reference::stroke_circle_aa(&mut slow, x as f32 + 0.5, y as f32 + 0.25, r, t, c1);
                }
                _ => {
                    let t = rng.range(1, 5) as f32 * 0.5;
                    fast.stroke_rounded_rect(x, y, bw, bh, radius, t, c1);
                    reference::stroke_rounded_rect(&mut slow, x, y, bw, bh, radius, t, c1);
                }
            }
            assert!(fast.rgba == slow.rgba, "canvases differ after shape {i}");
        }
    }
}
