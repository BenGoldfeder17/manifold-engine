//! Equirectangular HDR environment maps, L2 spherical harmonics, sun extraction, and physical
//! gradient sky source generation.
//!
//! # Coordinate Conventions (root frame, z up)
//!
//! - **Equirectangular mapping** (`u` across, `v` down, texel centres at `(i + 0.5) / W`,
//!   `(j + 0.5) / H`):
//!   - `phi = atan2(d.y, d.x)` (azimuth, counter-clockwise from `+x`)
//!   - `theta = acos(clamp(d.z, -1, 1))` (polar angle from the zenith `+z`)
//!   - `u = fract(0.5 - phi / TAU)`, `v = theta / PI`
//!   - Row 0 is the zenith; image centre (`u = 0.5`) faces `+x`; `+y` is at `u = 0.25`. Looking
//!     out from inside, an image appears unmirrored (turning right increases `u`).
//!   - Inverse: `phi = (0.5 - u) * TAU`, `theta = v * PI`,
//!     `d = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))`.
//! - **Yaw** (`SkySettings::map_yaw`, radians): counter-clockwise rotation about `+z`, so a map
//!   feature at azimuth `phi` appears at root azimuth `phi + yaw`, and
//!   `u_map = fract(u_root + yaw / TAU)`, `dir_root = rot_z(yaw) * dir_map`.
//! - **Texel solid angle** (row `j` of `W x H`):
//!   `(TAU / W) * (cos(PI * j / H) - cos(PI * (j + 1) / H))`.
//! - **SH**: real L2 spherical harmonics in the engine's canonical order matching `env.wgsl` and
//!   `env::project_sh`.

use manifold_core::world::{Backdrop, SkySettings};
use std::f64::consts::{PI as PI64, TAU as TAU64};
use std::path::Path;

/// cd/m2 of physical gradient radiance per unit of `env::gradient_sky_radiance` per lux of sun.
pub const GRADIENT_SKY_NITS_PER_LUX: f32 = 0.25;

/// Maximum width of the prepared base environment map uploaded to the GPU.
pub const ENV_SOURCE_MAX_WIDTH: u32 = 2048;
/// Maximum height of the prepared base environment map uploaded to the GPU.
pub const ENV_SOURCE_MAX_HEIGHT: u32 = 1024;
/// Width of the downsampled environment map used for L2 SH projection.
pub const ENV_SH_WIDTH: u32 = 128;
/// Height of the downsampled environment map used for L2 SH projection.
pub const ENV_SH_HEIGHT: u32 = 64;

/// Default width for [`gradient_sky_source`].
pub const GRADIENT_SOURCE_WIDTH: u32 = 512;
/// Default height for [`gradient_sky_source`].
pub const GRADIENT_SOURCE_HEIGHT: u32 = 256;

const SUN_RING_INNER_RAD: f64 = 3.0 * PI64 / 180.0;
const SUN_RING_OUTER_RAD: f64 = 6.0 * PI64 / 180.0;
const SUN_MIN_CONTRAST: f32 = 50.0;
const SUN_REGION_FACTOR: f32 = 4.0;
const GROUND_HAZE_FALLOFF: f32 = 8.0;

// Real L2 SH normalisation constants (matching `env.rs::project_sh` and `env.wgsl`).
const SH_Y0: f64 = 0.282_094_791_773_878_14;
const SH_Y1: f64 = 0.488_602_511_902_919_9;
const SH_Y2_XY: f64 = 1.092_548_430_592_079_2;
const SH_Y2_Z: f64 = 0.315_391_565_252_520_05;
const SH_Y2_XX: f64 = 0.546_274_215_296_039_6;

#[inline]
fn srgb_u8_to_lin(b: u8) -> f32 {
    let x = f32::from(b) / 255.0;
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

#[inline]
fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn luminance_f64(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
fn normalize3(d: [f32; 3]) -> Option<[f32; 3]> {
    if !d[0].is_finite() || !d[1].is_finite() || !d[2].is_finite() {
        return None;
    }
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len <= 1.0e-12 || !len.is_finite() { None } else { Some([d[0] / len, d[1] / len, d[2] / len]) }
}

/// Map a root-frame direction to equirectangular UV coordinates (`u` in `[0, 1)`, `v` in `[0, 1]`).
pub fn dir_to_uv(dir: [f32; 3]) -> [f32; 2] {
    let d = normalize3(dir).unwrap_or([1.0, 0.0, 0.0]);
    let phi = d[1].atan2(d[0]);
    let theta = d[2].clamp(-1.0, 1.0).acos();
    let raw_u = 0.5 - phi / std::f32::consts::TAU;
    let mut u = raw_u - raw_u.floor();
    if u >= 1.0 || u < 0.0 {
        u = 0.0;
    }
    let v = (theta / std::f32::consts::PI).clamp(0.0, 1.0);
    [u, v]
}

/// Map equirectangular UV coordinates to a unit root-frame direction.
pub fn uv_to_dir(uv: [f32; 2]) -> [f32; 3] {
    let phi = (0.5 - uv[0]) * std::f32::consts::TAU;
    let theta = uv[1].clamp(0.0, 1.0) * std::f32::consts::PI;
    let sin_t = theta.sin();
    [sin_t * phi.cos(), sin_t * phi.sin(), theta.cos()]
}

/// Exact solid angle (steradians) of one equirectangular texel in `row` of a `width x height` map.
///
/// The sum over all `width * height` texels equals `4 * PI`.
pub fn texel_solid_angle(row: u32, width: u32, height: u32) -> f64 {
    if width == 0 || height == 0 || row >= height {
        return 0.0;
    }
    let w = f64::from(width);
    let h = f64::from(height);
    let j = f64::from(row);
    let t0 = PI64 * j / h;
    let t1 = PI64 * (j + 1.0) / h;
    (TAU64 / w) * (t0.cos() - t1.cos())
}

/// Real L2 spherical harmonics basis functions evaluated at `dir` (canonical engine order).
pub fn sh9_basis(dir: [f32; 3]) -> [f32; 9] {
    let Some([x, y, z]) = normalize3(dir) else {
        return [0.0; 9];
    };
    [
        SH_Y0 as f32,
        (SH_Y1 as f32) * y,
        (SH_Y1 as f32) * z,
        (SH_Y1 as f32) * x,
        (SH_Y2_XY as f32) * x * y,
        (SH_Y2_XY as f32) * y * z,
        (SH_Y2_Z as f32) * (3.0 * z * z - 1.0),
        (SH_Y2_XY as f32) * x * z,
        (SH_Y2_XX as f32) * (x * x - y * y),
    ]
}

/// Cosine-lobe irradiance `E(n)` from L2 radiance SH coefficients `sh`, clamped at 0 per channel.
pub fn sh9_irradiance(sh: &[[f32; 3]; 9], n: [f32; 3]) -> [f32; 3] {
    let Some(n_unit) = normalize3(n) else {
        return [0.0; 3];
    };
    let b = sh9_basis(n_unit);
    let a0 = std::f32::consts::PI;
    let a1 = 2.0 * std::f32::consts::PI / 3.0;
    let a2 = std::f32::consts::PI * 0.25;
    let weights = [a0, a1, a1, a1, a2, a2, a2, a2, a2];
    let mut irr = [0.0f32; 3];
    for i in 0..9 {
        let w = weights[i] * b[i];
        irr[0] += sh[i][0] * w;
        irr[1] += sh[i][1] * w;
        irr[2] += sh[i][2] * w;
    }
    [irr[0].max(0.0), irr[1].max(0.0), irr[2].max(0.0)]
}

/// Analytic sun extracted from a loaded HDR environment map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtractedSun {
    /// Unit direction towards the sun in the map's frame (before `map_yaw`).
    pub dir: [f32; 3],
    /// Illuminance at normal incidence per channel, in file units x sr (x `map_intensity` = lux).
    pub illuminance: [f32; 3],
    /// Texels removed from the environment map.
    pub texels: u32,
}

/// Base-resolution source and derived products of one loaded environment map.
#[derive(Clone, Debug)]
pub struct PreparedEnvironment {
    /// Sun removed, area-resampled to fit [`ENV_SOURCE_MAX_WIDTH`] x [`ENV_SOURCE_MAX_HEIGHT`].
    pub base: EnvironmentMap,
    /// `base` resampled to [`ENV_SH_WIDTH`] x [`ENV_SH_HEIGHT`] for L2 SH projection.
    pub small: EnvironmentMap,
    /// Extracted sun (if the map contained an unclipped sun peak).
    pub sun: Option<ExtractedSun>,
    /// Original map dimensions before resampling.
    pub source_size: (u32, u32),
    /// Count of non-finite or negative channel values replaced with 0 on load.
    pub sanitized: u64,
}

/// Equirectangular linear-RGB radiance map in the root frame (see module-level conventions).
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentMap {
    width: u32,
    height: u32,
    texels: Vec<[f32; 3]>,
    sanitized: u64,
}

impl EnvironmentMap {
    /// Construct a validated map from linear RGB texels (rows top to bottom).
    ///
    /// Errors when either side is 0 or `texels.len() != width * height`. Non-finite or negative
    /// channel values are replaced by `0.0` and counted in [`Self::sanitized`].
    pub fn new(width: u32, height: u32, mut texels: Vec<[f32; 3]>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("environment map dimensions {width}x{height} must be non-zero"));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| format!("environment map dimensions {width}x{height} overflow"))?;
        if texels.len() != expected {
            return Err(format!(
                "environment map expected {expected} texels for {width}x{height}, got {}",
                texels.len()
            ));
        }
        let mut sanitized = 0u64;
        for px in &mut texels {
            for ch in px.iter_mut() {
                if !ch.is_finite() || *ch < 0.0 {
                    *ch = 0.0;
                    sanitized += 1;
                }
            }
        }
        Ok(Self { width, height, texels, sanitized })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn texels(&self) -> &[[f32; 3]] {
        &self.texels
    }

    /// The texels, for layers added in place by this crate (values must stay finite and `>= 0`).
    pub(crate) fn texels_mut(&mut self) -> &mut [[f32; 3]] {
        &mut self.texels
    }

    /// Number of non-finite or negative channel values replaced by 0 in [`Self::new`].
    pub fn sanitized(&self) -> u64 {
        self.sanitized
    }

    /// Fetch a texel with horizontal wrapping and vertical clamping.
    pub fn texel(&self, x: u32, y: u32) -> [f32; 3] {
        let cx = (x % self.width) as usize;
        let cy = y.min(self.height - 1) as usize;
        self.texels[cy * (self.width as usize) + cx]
    }

    /// Bilinear sample at a root-frame direction with `u` wrapping and `v` clamped, texel centres
    /// at half-texel offsets (CPU twin of a level-0 GPU sample).
    pub fn sample_bilinear(&self, dir: [f32; 3]) -> [f32; 3] {
        let uv = dir_to_uv(dir);
        let w = self.width as i64;
        let h = self.height as i64;
        let fx = uv[0] * (self.width as f32) - 0.5;
        let fy = uv[1] * (self.height as f32) - 0.5;
        let x0 = fx.floor() as i64;
        let y0 = fy.floor() as i64;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let ix0 = x0.rem_euclid(w) as u32;
        let ix1 = (x0 + 1).rem_euclid(w) as u32;
        let iy0 = y0.clamp(0, h - 1) as u32;
        let iy1 = (y0 + 1).clamp(0, h - 1) as u32;

        let c00 = self.texel(ix0, iy0);
        let c10 = self.texel(ix1, iy0);
        let c01 = self.texel(ix0, iy1);
        let c11 = self.texel(ix1, iy1);

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = c00[c] + (c10[c] - c00[c]) * tx;
            let bot = c01[c] + (c11[c] - c01[c]) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }

    /// Area-weighted box resample to `w x h` (exact fractional coverage, separable, `f64` sums).
    ///
    /// Horizontal overlaps use uniform azimuth width; vertical overlaps weight by the exact
    /// spherical band solid angle `cos(theta_lo) - cos(theta_hi)` so solid-angle mean radiance is
    /// conserved across both downsampling and upsampling.
    pub fn box_resample(&self, w: u32, h: u32) -> EnvironmentMap {
        let dst_w = w.max(1) as usize;
        let dst_h = h.max(1) as usize;
        let src_w = self.width as usize;
        let src_h = self.height as usize;

        if dst_w == src_w && dst_h == src_h {
            return self.clone();
        }

        // Pass 1: horizontal resample (src_w x src_h -> dst_w x src_h) in f64.
        let mut horiz = vec![[0.0f64; 3]; dst_w * src_h];
        let x_scale = (src_w as f64) / (dst_w as f64);
        let mut x_ranges = Vec::with_capacity(dst_w);
        for dx in 0..dst_w {
            let x0 = (dx as f64) * x_scale;
            let x1 = ((dx + 1) as f64) * x_scale;
            let sx0 = (x0.floor() as usize).min(src_w - 1);
            let sx1 = (x1.ceil() as usize).clamp(sx0 + 1, src_w);
            x_ranges.push((x0, x1, sx0, sx1));
        }

        for sy in 0..src_h {
            let src_row = &self.texels[sy * src_w..(sy + 1) * src_w];
            let dst_row = &mut horiz[sy * dst_w..(sy + 1) * dst_w];
            for (dx, &(x0, x1, sx0, sx1)) in x_ranges.iter().enumerate() {
                let mut acc = [0.0f64; 3];
                let mut w_sum = 0.0f64;
                for (sx, px) in src_row[sx0..sx1].iter().enumerate() {
                    let sxf = (sx0 + sx) as f64;
                    let lo = x0.max(sxf);
                    let hi = x1.min(sxf + 1.0);
                    let wt = hi - lo;
                    if wt > 0.0 {
                        acc[0] += f64::from(px[0]) * wt;
                        acc[1] += f64::from(px[1]) * wt;
                        acc[2] += f64::from(px[2]) * wt;
                        w_sum += wt;
                    }
                }
                if w_sum > 0.0 {
                    let inv = 1.0 / w_sum;
                    dst_row[dx] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                }
            }
        }

        // Pass 2: vertical resample (dst_w x src_h -> dst_w x dst_h) weighted by band solid angle.
        let mut out = vec![[0.0f32; 3]; dst_w * dst_h];
        let src_hf = src_h as f64;
        let dst_hf = dst_h as f64;
        for dy in 0..dst_h {
            let v0 = (dy as f64) / dst_hf;
            let v1 = ((dy + 1) as f64) / dst_hf;
            let sy0 = ((v0 * src_hf).floor() as usize).min(src_h - 1);
            let sy1 = ((v1 * src_hf).ceil() as usize).clamp(sy0 + 1, src_h);

            let mut row_weights = Vec::with_capacity(sy1 - sy0);
            let mut w_sum = 0.0f64;
            for sy in sy0..sy1 {
                let lo = v0.max((sy as f64) / src_hf);
                let hi = v1.min(((sy + 1) as f64) / src_hf);
                if hi > lo {
                    let wt = (PI64 * lo).cos() - (PI64 * hi).cos();
                    if wt > 0.0 {
                        row_weights.push((sy, wt));
                        w_sum += wt;
                    }
                }
            }
            if w_sum <= 0.0 {
                continue;
            }
            let inv = 1.0 / w_sum;
            let dst_row = &mut out[dy * dst_w..(dy + 1) * dst_w];
            for dx in 0..dst_w {
                let mut acc = [0.0f64; 3];
                for &(sy, wt) in &row_weights {
                    let px = horiz[sy * dst_w + dx];
                    acc[0] += px[0] * wt;
                    acc[1] += px[1] * wt;
                    acc[2] += px[2] * wt;
                }
                dst_row[dx] = [(acc[0] * inv) as f32, (acc[1] * inv) as f32, (acc[2] * inv) as f32];
            }
        }

        EnvironmentMap { width: dst_w as u32, height: dst_h as u32, texels: out, sanitized: 0 }
    }

    /// Solid-angle-weighted mean radiance over the whole sphere (`f64` accumulation).
    pub fn mean_radiance(&self) -> [f64; 3] {
        let w = self.width as usize;
        let mut total = [0.0f64; 3];
        for y in 0..self.height {
            let d_omega = texel_solid_angle(y, self.width, self.height);
            let row = &self.texels[(y as usize) * w..(y as usize + 1) * w];
            let mut row_sum = [0.0f64; 3];
            for px in row {
                row_sum[0] += f64::from(px[0]);
                row_sum[1] += f64::from(px[1]);
                row_sum[2] += f64::from(px[2]);
            }
            total[0] += row_sum[0] * d_omega;
            total[1] += row_sum[1] * d_omega;
            total[2] += row_sum[2] * d_omega;
        }
        let inv_4pi = 1.0 / (4.0 * PI64);
        [total[0] * inv_4pi, total[1] * inv_4pi, total[2] * inv_4pi]
    }

    /// Largest channel value across all texels.
    pub fn max_value(&self) -> f32 {
        let mut best = 0.0f32;
        for px in &self.texels {
            best = best.max(px[0]).max(px[1]).max(px[2]);
        }
        best
    }

    /// L2 spherical harmonics of the map's radiance after turning it counter-clockwise by `yaw`
    /// radians about `+z` (radiance coefficients, canonical SH order).
    pub fn sh9(&self, yaw: f32) -> [[f32; 3]; 9] {
        let w = self.width as usize;
        let h = self.height as usize;
        let wf = w as f64;
        let hf = h as f64;
        let yaw64 = if yaw.is_finite() { f64::from(yaw) } else { 0.0 };

        let mut cos_phi = Vec::with_capacity(w);
        let mut sin_phi = Vec::with_capacity(w);
        for x in 0..w {
            let u = (x as f64 + 0.5) / wf;
            let phi = (0.5 - u) * TAU64 + yaw64;
            cos_phi.push(phi.cos());
            sin_phi.push(phi.sin());
        }

        let mut acc = [[0.0f64; 3]; 9];
        for y in 0..h {
            let v = (y as f64 + 0.5) / hf;
            let theta = v * PI64;
            let sin_t = theta.sin();
            let dz = theta.cos();
            let d_omega = texel_solid_angle(y as u32, self.width, self.height);
            let row = &self.texels[y * w..(y + 1) * w];
            let y2_z_val = SH_Y2_Z * (3.0 * dz * dz - 1.0);
            let y1_z_val = SH_Y1 * dz;

            for (x, px) in row.iter().enumerate() {
                let dx = sin_t * cos_phi[x];
                let dy = sin_t * sin_phi[x];
                let b = [
                    SH_Y0,
                    SH_Y1 * dy,
                    y1_z_val,
                    SH_Y1 * dx,
                    SH_Y2_XY * dx * dy,
                    SH_Y2_XY * dy * dz,
                    y2_z_val,
                    SH_Y2_XY * dx * dz,
                    SH_Y2_XX * (dx * dx - dy * dy),
                ];
                let r = f64::from(px[0]);
                let g = f64::from(px[1]);
                let bl = f64::from(px[2]);
                for k in 0..9 {
                    let bw = b[k] * d_omega;
                    acc[k][0] += r * bw;
                    acc[k][1] += g * bw;
                    acc[k][2] += bl * bw;
                }
            }
        }

        let mut out = [[0.0f32; 3]; 9];
        for k in 0..9 {
            out[k] = [acc[k][0] as f32, acc[k][1] as f32, acc[k][2] as f32];
        }
        out
    }

    /// Detect an unclipped sun peak, remove it from the map (replacing removed texels with the
    /// surrounding ring's background radiance), and return its analytic parameters.
    ///
    /// Returns `None` without modifying the map when the map is smaller than `64 x 32` or the
    /// brightest texel does not exceed `50x` the surrounding ring median luminance.
    pub fn extract_sun(&mut self) -> Option<ExtractedSun> {
        if self.width < 64 || self.height < 32 {
            return None;
        }
        let w = self.width as usize;
        let h = self.height as usize;

        // 1. Brightest texel p* by luminance (ties broken by lowest index).
        let mut best_idx = 0usize;
        let mut best_y = -1.0f32;
        for (idx, &px) in self.texels.iter().enumerate() {
            let y = luminance(px);
            if y > best_y {
                best_y = y;
                best_idx = idx;
            }
        }
        if best_y <= 0.0 {
            return None;
        }

        let peak_x = best_idx % w;
        let peak_y = best_idx / w;
        let wf = w as f64;
        let hf = h as f64;

        let u_star = (peak_x as f64 + 0.5) / wf;
        let v_star = (peak_y as f64 + 0.5) / hf;
        let phi_star = (0.5 - u_star) * TAU64;
        let theta_star = v_star * PI64;
        let d_star = [
            theta_star.sin() * phi_star.cos(),
            theta_star.sin() * phi_star.sin(),
            theta_star.cos(),
        ];

        // Precompute azimuth sin/cos once for row scans.
        let mut cos_phi = Vec::with_capacity(w);
        let mut sin_phi = Vec::with_capacity(w);
        for x in 0..w {
            let phi = (0.5 - (x as f64 + 0.5) / wf) * TAU64;
            cos_phi.push(phi.cos());
            sin_phi.push(phi.sin());
        }

        // 2. Ring [3 deg, 6 deg] around d* (rows within 6 deg of d*'s row).
        let row_min = (((theta_star - SUN_RING_OUTER_RAD) / PI64) * hf - 0.5).floor().max(0.0) as usize;
        let row_max = (((theta_star + SUN_RING_OUTER_RAD) / PI64) * hf - 0.5).ceil().min((h - 1) as f64) as usize;
        let cos_inner = SUN_RING_INNER_RAD.cos();
        let cos_outer = SUN_RING_OUTER_RAD.cos();

        let mut ring_y = Vec::new();
        let mut ring_samples = Vec::new();
        for y in row_min..=row_max {
            let theta = ((y as f64 + 0.5) / hf) * PI64;
            let sin_t = theta.sin();
            let dz = theta.cos();
            let row = &self.texels[y * w..(y + 1) * w];
            for (x, &px) in row.iter().enumerate() {
                let dx = sin_t * cos_phi[x];
                let dy = sin_t * sin_phi[x];
                let dot = dx * d_star[0] + dy * d_star[1] + dz * d_star[2];
                if dot >= cos_outer && dot <= cos_inner {
                    let lum = luminance(px);
                    ring_y.push(lum);
                    ring_samples.push((lum, px));
                }
            }
        }
        if ring_y.is_empty() {
            return None;
        }
        ring_y.sort_unstable_by(f32::total_cmp);
        let y_bg = ring_y[(ring_y.len() - 1) / 2];

        // 3. Contrast gate.
        if best_y < SUN_MIN_CONTRAST * y_bg.max(1.0e-6) {
            return None;
        }

        // Mean RGB of ring texels with Y <= 2 * Y_bg.
        let bg_limit = 2.0 * y_bg;
        let mut bg_sum = [0.0f64; 3];
        let mut bg_count = 0u64;
        for &(lum, px) in &ring_samples {
            if lum <= bg_limit {
                bg_sum[0] += f64::from(px[0]);
                bg_sum[1] += f64::from(px[1]);
                bg_sum[2] += f64::from(px[2]);
                bg_count += 1;
            }
        }
        let l_bg = if bg_count > 0 {
            let inv = 1.0 / (bg_count as f64);
            [bg_sum[0] * inv, bg_sum[1] * inv, bg_sum[2] * inv]
        } else {
            [0.0; 3]
        };

        // 4 & 5. Region within 3 deg of d* with Y > 4 * Y_bg.
        let region_row_min = (((theta_star - SUN_RING_INNER_RAD) / PI64) * hf - 0.5).floor().max(0.0) as usize;
        let region_row_max =
            (((theta_star + SUN_RING_INNER_RAD) / PI64) * hf - 0.5).ceil().min((h - 1) as f64) as usize;
        let region_thresh = SUN_REGION_FACTOR * y_bg;

        let mut illuminance = [0.0f64; 3];
        let mut dir_sum = [0.0f64; 3];
        let mut removed = Vec::new();

        for y in region_row_min..=region_row_max {
            let theta = ((y as f64 + 0.5) / hf) * PI64;
            let sin_t = theta.sin();
            let dz = theta.cos();
            let d_omega = texel_solid_angle(y as u32, self.width, self.height);
            let row_start = y * w;
            for x in 0..w {
                let dx = sin_t * cos_phi[x];
                let dy = sin_t * sin_phi[x];
                let dot = dx * d_star[0] + dy * d_star[1] + dz * d_star[2];
                if dot >= cos_inner {
                    let px = self.texels[row_start + x];
                    if luminance(px) > region_thresh {
                        let excess = [
                            (f64::from(px[0]) - l_bg[0]).max(0.0),
                            (f64::from(px[1]) - l_bg[1]).max(0.0),
                            (f64::from(px[2]) - l_bg[2]).max(0.0),
                        ];
                        let weight = luminance_f64(excess) * d_omega;
                        illuminance[0] += excess[0] * d_omega;
                        illuminance[1] += excess[1] * d_omega;
                        illuminance[2] += excess[2] * d_omega;
                        dir_sum[0] += dx * weight;
                        dir_sum[1] += dy * weight;
                        dir_sum[2] += dz * weight;
                        removed.push(row_start + x);
                    }
                }
            }
        }

        if removed.is_empty() {
            return None;
        }

        // 6. Replace region texels with background radiance.
        let l_bg_f32 = [l_bg[0] as f32, l_bg[1] as f32, l_bg[2] as f32];
        for idx in &removed {
            self.texels[*idx] = l_bg_f32;
        }

        let dir_len = (dir_sum[0] * dir_sum[0] + dir_sum[1] * dir_sum[1] + dir_sum[2] * dir_sum[2]).sqrt();
        let dir = if dir_len > 1.0e-15 && dir_len.is_finite() {
            [
                (dir_sum[0] / dir_len) as f32,
                (dir_sum[1] / dir_len) as f32,
                (dir_sum[2] / dir_len) as f32,
            ]
        } else {
            [d_star[0] as f32, d_star[1] as f32, d_star[2] as f32]
        };

        Some(ExtractedSun {
            dir,
            illuminance: [illuminance[0] as f32, illuminance[1] as f32, illuminance[2] as f32],
            texels: removed.len() as u32,
        })
    }

    /// Compute everything the GPU path needs once per loaded map: extract the sun at full
    /// resolution, resample down to at most `2048 x 1024`, and produce a `128 x 64` map for SH.
    pub fn prepare(mut self) -> PreparedEnvironment {
        let source_size = (self.width, self.height);
        let sanitized = self.sanitized;
        let sun = self.extract_sun();

        let kw = self.width.div_ceil(ENV_SOURCE_MAX_WIDTH);
        let kh = self.height.div_ceil(ENV_SOURCE_MAX_HEIGHT);
        let k = kw.max(kh).max(1);
        let base = if k == 1 { self } else { self.box_resample(self.width.div_ceil(k), self.height.div_ceil(k)) };
        let small = base.box_resample(ENV_SH_WIDTH, ENV_SH_HEIGHT);

        PreparedEnvironment { base, small, sun, source_size, sanitized }
    }

    /// Bilinear sample at equirectangular UV `(u, v)` (`u` wraps in `[0, 1)`, `v` clamps to
    /// `[0, 1]`), matching `fs_env_resample` in `env_prefilter.wgsl`.
    fn sample_uv_bilinear(&self, u: f32, v: f32) -> [f32; 3] {
        let w = self.width as i64;
        let h = self.height as i64;
        let u_wrap = u - u.floor();
        let fx = u_wrap * (self.width as f32) - 0.5;
        let fy = (v.clamp(0.0, 1.0) * (self.height as f32) - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as i64;
        let y0 = fy.floor() as i64;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();

        let ix0 = x0.rem_euclid(w) as u32;
        let ix1 = (x0 + 1).rem_euclid(w) as u32;
        let iy0 = y0.clamp(0, h - 1) as u32;
        let iy1 = (y0 + 1).clamp(0, h - 1) as u32;

        let c00 = self.texel(ix0, iy0);
        let c10 = self.texel(ix1, iy0);
        let c01 = self.texel(ix0, iy1);
        let c11 = self.texel(ix1, iy1);

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = c00[c] + (c10[c] - c00[c]) * tx;
            let bot = c01[c] + (c11[c] - c01[c]) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }

    /// Deterministically alpha-composite a cylindrical [`Backdrop`] over this equirectangular map
    /// (in root frame, cd/m2), upscaling the equirectangular grid up to `ENV_SOURCE_MAX_WIDTH` x
    /// `ENV_SOURCE_MAX_HEIGHT` when needed to preserve the backdrop's angular resolution.
    pub fn composite_backdrop(&self, backdrop: &Backdrop) -> EnvironmentMap {
        self.composite_backdrop_with_transform(backdrop, 0.0, 1.0)
    }

    /// Like [`Self::composite_backdrop`], first rotating `self` counter-clockwise by `map_yaw`
    /// radians and multiplying its values by `map_scale` so `SkyModel::Map` maps in file units
    /// composite cleanly against a root-frame cd/m2 backdrop.
    pub(crate) fn composite_backdrop_with_transform(
        &self,
        backdrop: &Backdrop,
        map_yaw: f32,
        map_scale: f32,
    ) -> EnvironmentMap {
        let m_yaw = if map_yaw.is_finite() { map_yaw } else { 0.0 };
        let m_scale = if map_scale.is_finite() { map_scale.max(0.0) } else { 1.0 };

        let bw = backdrop.width;
        let bh = backdrop.height;
        let expected_len = (bw as usize).checked_mul(bh as usize).and_then(|n| n.checked_mul(4));
        let min_el = if backdrop.min_elevation.is_finite() {
            backdrop.min_elevation.clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2)
        } else {
            0.0
        };
        let max_el = if backdrop.max_elevation.is_finite() {
            backdrop.max_elevation.clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2)
        } else {
            0.0
        };
        let valid_backdrop = bw > 0 && bh > 0 && expected_len == Some(backdrop.rgba.len()) && max_el > min_el + 1.0e-6;

        let (out_w, out_h) = if valid_backdrop {
            let needed_h = ((std::f32::consts::PI * (bh as f32)) / (max_el - min_el))
                .ceil()
                .min(ENV_SOURCE_MAX_HEIGHT as f32) as u32;
            (
                self.width.max(bw).clamp(self.width, ENV_SOURCE_MAX_WIDTH),
                self.height.max(needed_h).clamp(self.height, ENV_SOURCE_MAX_HEIGHT),
            )
        } else {
            (self.width, self.height)
        };

        let owu = out_w as usize;
        let ohu = out_h as usize;
        let owf = out_w as f32;
        let ohf = out_h as f32;
        let map_u_off = m_yaw / std::f32::consts::TAU;

        let mut texels = if out_w == self.width && out_h == self.height && m_yaw == 0.0 {
            if (m_scale - 1.0).abs() == 0.0 {
                self.texels.clone()
            } else {
                self.texels.iter().map(|c| [c[0] * m_scale, c[1] * m_scale, c[2] * m_scale]).collect()
            }
        } else {
            let mut out = Vec::with_capacity(owu * ohu);
            for y in 0..out_h {
                let v = (y as f32 + 0.5) / ohf;
                for x in 0..out_w {
                    let u = (x as f32 + 0.5) / owf;
                    let s = self.sample_uv_bilinear(u + map_u_off, v);
                    out.push([s[0] * m_scale, s[1] * m_scale, s[2] * m_scale]);
                }
            }
            out
        };

        if !valid_backdrop {
            return EnvironmentMap { width: out_w, height: out_h, texels, sanitized: 0 };
        }

        let bd_yaw = if backdrop.yaw.is_finite() { backdrop.yaw } else { 0.0 };
        let bd_intensity = if backdrop.intensity.is_finite() { backdrop.intensity.max(0.0) } else { 0.0 };
        let bd_u_off = bd_yaw / std::f32::consts::TAU;
        let bwu = bw as usize;
        let bwi = bw as i64;
        let bhi = bh as i64;
        let bwf = bw as f32;
        let bhf = bh as f32;
        let el_span = max_el - min_el;

        let fetch_premul = |ix: usize, iy: usize| -> [f32; 4] {
            let off = (iy * bwu + ix) * 4;
            let a = f32::from(backdrop.rgba[off + 3]) / 255.0;
            let r = srgb_u8_to_lin(backdrop.rgba[off]) * a;
            let g = srgb_u8_to_lin(backdrop.rgba[off + 1]) * a;
            let b = srgb_u8_to_lin(backdrop.rgba[off + 2]) * a;
            [r, g, b, a]
        };

        for y in 0..out_h {
            let v = (y as f32 + 0.5) / ohf;
            let elev = (0.5 - v) * std::f32::consts::PI;
            if elev < min_el || elev > max_el {
                continue;
            }
            let v_bd = ((max_el - elev) / el_span).clamp(0.0, 1.0);
            let fy = (v_bd * bhf - 0.5).clamp(0.0, (bh - 1) as f32);
            let y0 = fy.floor() as i64;
            let ty = fy - fy.floor();
            let iy0 = y0.clamp(0, bhi - 1) as usize;
            let iy1 = (y0 + 1).clamp(0, bhi - 1) as usize;

            let row = &mut texels[(y as usize) * owu..(y as usize + 1) * owu];
            for (x, dst) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / owf;
                let u_raw = u + bd_u_off;
                let u_bd = u_raw - u_raw.floor();
                let fx = u_bd * bwf - 0.5;
                let x0 = fx.floor() as i64;
                let tx = fx - fx.floor();
                let ix0 = x0.rem_euclid(bwi) as usize;
                let ix1 = (x0 + 1).rem_euclid(bwi) as usize;

                let c00 = fetch_premul(ix0, iy0);
                let c10 = fetch_premul(ix1, iy0);
                let c01 = fetch_premul(ix0, iy1);
                let c11 = fetch_premul(ix1, iy1);

                let mut s = [0.0f32; 4];
                for ch in 0..4 {
                    let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
                    let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
                    s[ch] = top + (bot - top) * ty;
                }
                let inv_a = (1.0 - s[3]).clamp(0.0, 1.0);
                for ch in 0..3 {
                    dst[ch] = (dst[ch] * inv_a + s[ch] * bd_intensity).max(0.0);
                }
            }
        }

        EnvironmentMap { width: out_w, height: out_h, texels, sanitized: 0 }
    }
}

/// Load a Radiance `.hdr` file into an [`EnvironmentMap`] (errors include the file path).
pub fn load_environment_hdr(path: impl AsRef<Path>) -> Result<EnvironmentMap, String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let (w, h, texels) = crate::hdr::decode_hdr(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    EnvironmentMap::new(w, h, texels).map_err(|e| format!("{}: {e}", path.display()))
}

/// Write an [`EnvironmentMap`] to disk as a Radiance `.hdr` file.
pub fn write_environment_hdr(path: impl AsRef<Path>, map: &EnvironmentMap) -> Result<(), String> {
    let path = path.as_ref();
    let bytes = crate::hdr::encode_hdr(map.width(), map.height(), map.texels())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::write(path, bytes).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

/// How much of its daylight brightness the physical-mode gradient sky keeps for a sun whose unit
/// direction has height `sun_z`: `1` while the sun is up, then a smooth fall to `1e-4` by 18
/// degrees below the horizon (the end of astronomical twilight) and that floor further down.
///
/// The direct sun is already off below the horizon, so without this a level whose sun has set
/// kept a full daylight dome (issue #104).
pub fn gradient_twilight_factor(sun_z: f32) -> f32 {
    if !sun_z.is_finite() || sun_z >= 0.0 {
        return 1.0;
    }
    let below = sun_z.clamp(-1.0, 0.0).asin().abs() / 18.0_f32.to_radians();
    let t = below.min(1.0);
    let s = t * t * (3.0 - 2.0 * t);
    10.0_f32.powf(-4.0 * s)
}

/// Build the physical-mode gradient sky as a `w x h` equirectangular map in cd/m2.
///
/// Upper hemisphere texels equal `env::gradient_sky_radiance(sky, d) * GRADIENT_SKY_NITS_PER_LUX
/// * lux * gradient_twilight_factor(sun_dir.z)` (without clouds and without the sun disc). Lower hemisphere texels blend smoothly from
/// the horizon radiance at the same azimuth into a Lambertian ground of `sky.ground_albedo` lit by
/// the upper hemisphere and direct sun. Returns all zeros when `!sky.enabled`.
pub fn gradient_sky_source(sky: &SkySettings, w: u32, h: u32) -> EnvironmentMap {
    let w = w.max(1);
    let h = h.max(1);
    let wu = w as usize;
    let hu = h as usize;
    let mut texels = vec![[0.0f32; 3]; wu * hu];
    if !sky.enabled {
        return EnvironmentMap { width: w, height: h, texels, sanitized: 0 };
    }

    let def = SkySettings::default();
    let lux = if sky.sun_illuminance_lux.is_finite() && sky.sun_illuminance_lux >= 0.0 {
        sky.sun_illuminance_lux
    } else {
        def.sun_illuminance_lux
    };
    let sun = normalize3(sky.sun_dir).unwrap_or([0.0, 0.0, 1.0]);
    let scale = GRADIENT_SKY_NITS_PER_LUX * lux * gradient_twilight_factor(sun[2]);
    let ground_albedo = [
        if sky.ground_albedo[0].is_finite() { sky.ground_albedo[0].clamp(0.0, 1.0) } else { 0.3 },
        if sky.ground_albedo[1].is_finite() { sky.ground_albedo[1].clamp(0.0, 1.0) } else { 0.3 },
        if sky.ground_albedo[2].is_finite() { sky.ground_albedo[2].clamp(0.0, 1.0) } else { 0.3 },
    ];

    // Pass 1: upper hemisphere and upward-facing sky irradiance E_sky_up.
    let mut e_sky_up = [0.0f64; 3];
    let wf = w as f32;
    let hf = h as f32;
    for y in 0..h {
        let v = (y as f32 + 0.5) / hf;
        let d_omega = texel_solid_angle(y, w, h);
        let row_start = (y as usize) * wu;
        for x in 0..w {
            let u = (x as f32 + 0.5) / wf;
            let d = uv_to_dir([u, v]);
            if d[2] >= 0.0 {
                let g = crate::env::gradient_sky_radiance(sky, d);
                let l = [g[0] * scale, g[1] * scale, g[2] * scale];
                texels[row_start + (x as usize)] = l;
                let cos_t = f64::from(d[2]);
                e_sky_up[0] += f64::from(l[0]) * cos_t * d_omega;
                e_sky_up[1] += f64::from(l[1]) * cos_t * d_omega;
                e_sky_up[2] += f64::from(l[2]) * cos_t * d_omega;
            }
        }
    }

    let direct_up = f64::from(lux) * f64::from(sun[2].max(0.0));
    let l_ground = [
        (f64::from(ground_albedo[0]) / PI64 * (e_sky_up[0] + direct_up)) as f32,
        (f64::from(ground_albedo[1]) / PI64 * (e_sky_up[1] + direct_up)) as f32,
        (f64::from(ground_albedo[2]) / PI64 * (e_sky_up[2] + direct_up)) as f32,
    ];

    // Precompute horizon radiance per azimuth column for lower-hemisphere rows.
    let mut g_horiz = Vec::with_capacity(wu);
    for x in 0..w {
        let u = (x as f32 + 0.5) / wf;
        let phi = (0.5 - u) * std::f32::consts::TAU;
        let g = crate::env::gradient_sky_radiance(sky, [phi.cos(), phi.sin(), 0.0]);
        g_horiz.push([g[0] * scale, g[1] * scale, g[2] * scale]);
    }
    let g_fallback = {
        let g = crate::env::gradient_sky_radiance(sky, [1.0, 0.0, 0.0]);
        [g[0] * scale, g[1] * scale, g[2] * scale]
    };

    // Pass 2: lower hemisphere with horizon haze blend into Lambertian ground.
    for y in 0..h {
        let v = (y as f32 + 0.5) / hf;
        let row_start = (y as usize) * wu;
        for x in 0..w {
            let u = (x as f32 + 0.5) / wf;
            let d = uv_to_dir([u, v]);
            if d[2] < 0.0 {
                let xy_len = (d[0] * d[0] + d[1] * d[1]).sqrt();
                let gh = if xy_len > 1.0e-6 { g_horiz[x as usize] } else { g_fallback };
                let haze = (-GROUND_HAZE_FALLOFF * (-d[2])).exp();
                texels[row_start + (x as usize)] = [
                    l_ground[0] + (gh[0] - l_ground[0]) * haze,
                    l_ground[1] + (gh[1] - l_ground[1]) * haze,
                    l_ground[2] + (gh[2] - l_ground[2]) * haze,
                ];
            }
        }
    }

    EnvironmentMap { width: w, height: h, texels, sanitized: 0 }
}
