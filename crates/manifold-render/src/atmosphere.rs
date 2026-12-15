//! Deterministic CPU physical atmosphere (Hillaire 2020 style): transmittance, multiple-scattering,
//! and sky-view LUTs with equirectangular expansion and sun transmittance in physical units.
//!
//! Distances inside the model are in kilometres, coefficients in `1/km`, directions in the root
//! frame (`+z` up), and radiances in `cd/m2`.

use crate::env::sun_disc_radiance;
use crate::env_map::{EnvironmentMap, uv_to_dir};
use manifold_core::world::SkySettings;
use std::f64::consts::{FRAC_PI_2, PI as PI64, TAU as TAU64};

/// Earth ground radius (km).
pub const PLANET_RADIUS_KM: f32 = 6360.0;
/// Top of atmosphere radius (km; 100 km above the ground).
pub const ATMOSPHERE_TOP_KM: f32 = 6460.0;
/// Viewer altitude above ground (km) so near-horizon rays blend smoothly into distant ground haze.
pub const VIEW_ALTITUDE_KM: f32 = 0.05;
/// Sea-level Rayleigh scattering / extinction coefficients (`1/km`, RGB).
pub const RAYLEIGH_SCATTERING: [f32; 3] = [5.802e-3, 13.558e-3, 33.1e-3];
/// Rayleigh exponential density scale height (km).
pub const RAYLEIGH_SCALE_HEIGHT_KM: f32 = 8.0;
/// Mie aerosol exponential density scale height (km).
pub const MIE_SCALE_HEIGHT_KM: f32 = 1.2;
/// Mie aerosol single-scattering albedo (`sigma_s / sigma_t`).
pub const MIE_SINGLE_SCATTER_ALBEDO: f32 = 0.9;
/// Cornette-Shanks forward-scattering asymmetry parameter `g`.
pub const MIE_G: f32 = 0.8;
/// Vertical aerosol optical depth per unit turbidity above 1 (`13.558e-3 * 8.0`).
pub const MIE_AOD_PER_TURBIDITY: f32 = 0.108_464;
/// Peak ozone absorption coefficients (`1/km`, RGB).
pub const OZONE_ABSORPTION: [f32; 3] = [0.650e-3, 1.881e-3, 0.085e-3];
/// Ozone tent profile centre altitude (km).
pub const OZONE_CENTER_KM: f32 = 25.0;
/// Ozone tent profile half-width (km).
pub const OZONE_HALF_WIDTH_KM: f32 = 15.0;
/// Transmittance LUT dimensions `(width, height)`.
pub const TRANSMITTANCE_LUT_SIZE: (u32, u32) = (256, 64);
/// Multiple-scattering LUT dimensions `(width, height)`.
pub const MULTI_SCATTERING_LUT_SIZE: (u32, u32) = (32, 32);
/// Sky-view LUT dimensions `(width, height)`.
pub const SKY_VIEW_LUT_SIZE: (u32, u32) = (256, 128);
/// Default equirectangular expansion size for the GPU upload source.
pub const PHYSICAL_SOURCE_SIZE: (u32, u32) = (1024, 512);
/// Default Preetham turbidity (`1` = no aerosol, `2` = clear, `6` = hazy).
pub const DEFAULT_TURBIDITY: f32 = 2.0;

const R_GROUND: f64 = PLANET_RADIUS_KM as f64;
const R_TOP: f64 = ATMOSPHERE_TOP_KM as f64;
const ATM_HEIGHT: f64 = R_TOP - R_GROUND;
const RAYLEIGH_64: [f64; 3] = [5.802e-3, 13.558e-3, 33.1e-3];
const OZONE_64: [f64; 3] = [0.650e-3, 1.881e-3, 0.085e-3];
const H_RAYLEIGH: f64 = RAYLEIGH_SCALE_HEIGHT_KM as f64;
const H_MIE: f64 = MIE_SCALE_HEIGHT_KM as f64;
const MIE_ALBEDO_64: f64 = MIE_SINGLE_SCATTER_ALBEDO as f64;
const MIE_G_64: f64 = MIE_G as f64;
const MIE_AOD_PER_T_64: f64 = MIE_AOD_PER_TURBIDITY as f64;
const OZONE_C_64: f64 = OZONE_CENTER_KM as f64;
const OZONE_W_64: f64 = OZONE_HALF_WIDTH_KM as f64;

const TRANSMITTANCE_STEPS: usize = 40;
const MS_STEPS: usize = 20;
const SKY_VIEW_STEPS: usize = 32;

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)
}

fn parallel_rows<F>(width: usize, height: usize, threads: usize, out: &mut [[f32; 3]], f: F)
where
    F: Fn(usize, &mut [[f32; 3]]) + Sync,
{
    let n_threads = threads.clamp(1, height.max(1));
    if n_threads <= 1 {
        for y in 0..height {
            f(y, &mut out[y * width..(y + 1) * width]);
        }
        return;
    }
    let rows_per_chunk = height.div_ceil(n_threads);
    let chunk_len = rows_per_chunk * width;
    std::thread::scope(|s| {
        for (chunk_idx, chunk) in out.chunks_mut(chunk_len).enumerate() {
            let y_start = chunk_idx * rows_per_chunk;
            let f_ref = &f;
            s.spawn(move || {
                let n_rows = chunk.len() / width;
                for local_y in 0..n_rows {
                    let row = &mut chunk[local_y * width..(local_y + 1) * width];
                    f_ref(y_start + local_y, row);
                }
            });
        }
    });
}

#[inline]
fn dist_to_top(r: f64, mu: f64) -> f64 {
    let disc = (r * r * (mu * mu - 1.0) + R_TOP * R_TOP).max(0.0);
    (-r * mu + disc.sqrt()).max(0.0)
}

#[inline]
fn ray_hits_ground(r: f64, mu: f64) -> Option<f64> {
    if mu >= 0.0 {
        return None;
    }
    let disc = r * r * (mu * mu - 1.0) + R_GROUND * R_GROUND;
    if disc >= 0.0 { Some((-r * mu - disc.sqrt()).max(0.0)) } else { None }
}

#[inline]
fn rayleigh_phase(nu: f64) -> f64 {
    (3.0 / (16.0 * PI64)) * (1.0 + nu * nu)
}

#[inline]
fn mie_phase(nu: f64) -> f64 {
    let g = MIE_G_64;
    let g2 = g * g;
    let den = (1.0 + g2 - 2.0 * g * nu).max(1.0e-12);
    (3.0 / (8.0 * PI64)) * (1.0 - g2) * (1.0 + nu * nu) / ((2.0 + g2) * den * den.sqrt())
}

#[inline]
fn bilinear_lut(data: &[[f32; 3]], w: usize, h: usize, u: f64, v: f64) -> [f64; 3] {
    let fx = u.clamp(0.0, 1.0) * ((w - 1) as f64);
    let fy = v.clamp(0.0, 1.0) * ((h - 1) as f64);
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - (x0 as f64);
    let ty = fy - (y0 as f64);

    let c00 = data[y0 * w + x0];
    let c10 = data[y0 * w + x1];
    let c01 = data[y1 * w + x0];
    let c11 = data[y1 * w + x1];

    let mut out = [0.0f64; 3];
    for c in 0..3 {
        let top = f64::from(c00[c]) + (f64::from(c10[c]) - f64::from(c00[c])) * tx;
        let bot = f64::from(c01[c]) + (f64::from(c11[c]) - f64::from(c01[c])) * tx;
        out[c] = top + (bot - top) * ty;
    }
    out
}

#[inline]
fn normalize3_f64(d: [f32; 3]) -> Option<[f64; 3]> {
    if !d[0].is_finite() || !d[1].is_finite() || !d[2].is_finite() {
        return None;
    }
    let (x, y, z) = (f64::from(d[0]), f64::from(d[1]), f64::from(d[2]));
    let len = (x * x + y * y + z * z).sqrt();
    if len <= 1.0e-12 || !len.is_finite() { None } else { Some([x / len, y / len, z / len]) }
}

/// Sanitized, sun-independent atmosphere parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereParams {
    pub turbidity: f32,
    pub ground_albedo: [f32; 3],
}

impl Default for AtmosphereParams {
    fn default() -> Self {
        Self { turbidity: DEFAULT_TURBIDITY, ground_albedo: [0.3, 0.3, 0.3] }
    }
}

impl AtmosphereParams {
    /// Clamps turbidity to `[1, 10]` and ground albedo channels to `[0, 1]`; non-finite inputs
    /// fall back to defaults.
    pub fn from_sky(sky: &SkySettings) -> Self {
        let turbidity = if sky.turbidity.is_finite() { sky.turbidity.clamp(1.0, 10.0) } else { DEFAULT_TURBIDITY };
        let ground_albedo = [
            if sky.ground_albedo[0].is_finite() { sky.ground_albedo[0].clamp(0.0, 1.0) } else { 0.3 },
            if sky.ground_albedo[1].is_finite() { sky.ground_albedo[1].clamp(0.0, 1.0) } else { 0.3 },
            if sky.ground_albedo[2].is_finite() { sky.ground_albedo[2].clamp(0.0, 1.0) } else { 0.3 },
        ];
        Self { turbidity, ground_albedo }
    }

    fn sanitized(self) -> Self {
        let turbidity = if self.turbidity.is_finite() { self.turbidity.clamp(1.0, 10.0) } else { DEFAULT_TURBIDITY };
        let ground_albedo = [
            if self.ground_albedo[0].is_finite() { self.ground_albedo[0].clamp(0.0, 1.0) } else { 0.3 },
            if self.ground_albedo[1].is_finite() { self.ground_albedo[1].clamp(0.0, 1.0) } else { 0.3 },
            if self.ground_albedo[2].is_finite() { self.ground_albedo[2].clamp(0.0, 1.0) } else { 0.3 },
        ];
        Self { turbidity, ground_albedo }
    }

    #[inline]
    fn mie_coefficients(&self) -> (f64, f64) {
        let aod = (f64::from(self.turbidity) - 1.0) * MIE_AOD_PER_T_64;
        let ext = aod / H_MIE;
        let scat = MIE_ALBEDO_64 * ext;
        (scat, ext)
    }

    #[inline]
    fn media_at(&self, h_km: f64) -> (f64, f64, [f64; 3], [f64; 3]) {
        let h = h_km.max(0.0);
        let rho_r = (-h / H_RAYLEIGH).exp();
        let rho_m = (-h / H_MIE).exp();
        let rho_o = (1.0 - (h - OZONE_C_64).abs() / OZONE_W_64).max(0.0);
        let (beta_ms, beta_me) = self.mie_coefficients();
        let sigma_s = [
            RAYLEIGH_64[0] * rho_r + beta_ms * rho_m,
            RAYLEIGH_64[1] * rho_r + beta_ms * rho_m,
            RAYLEIGH_64[2] * rho_r + beta_ms * rho_m,
        ];
        let sigma_t = [
            RAYLEIGH_64[0] * rho_r + beta_me * rho_m + OZONE_64[0] * rho_o,
            RAYLEIGH_64[1] * rho_r + beta_me * rho_m + OZONE_64[1] * rho_o,
            RAYLEIGH_64[2] * rho_r + beta_me * rho_m + OZONE_64[2] * rho_o,
        ];
        (rho_r, rho_m, sigma_s, sigma_t)
    }
}

/// Transmitted sun parameters seen from the viewer altitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalSun {
    /// Unit direction towards the sun in root frame.
    pub dir: [f32; 3],
    /// Direct normal illuminance per channel at the viewer (lux).
    pub illuminance_rgb: [f32; 3],
    /// Rec. 709 luminance of `illuminance_rgb` (lux).
    pub illuminance_lux: f32,
    /// Sun disc radiance per channel (`cd/m2`, matching `env::sun_disc_radiance`).
    pub radiance: [f32; 3],
}

/// Sun-independent atmospheric LUTs (transmittance and multiple scattering).
#[derive(Clone, Debug)]
pub struct Atmosphere {
    params: AtmosphereParams,
    transmittance_lut: Vec<[f32; 3]>,
    multi_scatter_lut: Vec<[f32; 3]>,
    horizon_dist: f64,
}

impl Atmosphere {
    /// Precompute the transmittance and multiple-scattering LUTs using up to 8 worker threads.
    pub fn new(params: AtmosphereParams) -> Self {
        Self::with_threads(params, default_threads())
    }

    /// Precompute the LUTs using exactly `threads` worker threads (bit-identical for any count).
    pub fn with_threads(params: AtmosphereParams, threads: usize) -> Self {
        let params = params.sanitized();
        let horizon_dist = (R_TOP * R_TOP - R_GROUND * R_GROUND).sqrt();

        // 1. Transmittance LUT (Bruneton mapping, 256 x 64, 40 quadratic-spaced midpoint steps).
        let (tw, th) = (TRANSMITTANCE_LUT_SIZE.0 as usize, TRANSMITTANCE_LUT_SIZE.1 as usize);
        let mut transmittance_lut = vec![[0.0f32; 3]; tw * th];
        parallel_rows(tw, th, threads, &mut transmittance_lut, |j, row| {
            let x_r = (j as f64) / ((th - 1) as f64);
            let rho = horizon_dist * x_r;
            let r = (rho * rho + R_GROUND * R_GROUND).sqrt();
            let d_min = R_TOP - r;
            let d_max = rho + horizon_dist;

            for (i, out_px) in row.iter_mut().enumerate() {
                let x_mu = (i as f64) / ((tw - 1) as f64);
                let d = d_min + x_mu * (d_max - d_min);
                let mu = if d <= 1.0e-12 {
                    1.0
                } else {
                    ((horizon_dist * horizon_dist - rho * rho - d * d) / (2.0 * r * d)).clamp(-1.0, 1.0)
                };

                let mut tau = [0.0f64; 3];
                let inv_n = 1.0 / (TRANSMITTANCE_STEPS as f64);
                const GL_HALF_OFFSET: f64 = 0.288_675_134_594_812_9; // 1 / (2 * sqrt(3))
                for k in 0..TRANSMITTANCE_STEPS {
                    let f0 = (k as f64) * inv_n;
                    let f1 = ((k + 1) as f64) * inv_n;
                    let t0 = d * f0 * f0;
                    let t1 = d * f1 * f1;
                    let dt = t1 - t0;
                    let tm = 0.5 * (t0 + t1);
                    let half_w = 0.5 * dt;
                    for sign in [-1.0f64, 1.0] {
                        let ts = tm + sign * GL_HALF_OFFSET * dt;
                        let rk = (r * r + ts * ts + 2.0 * r * mu * ts).max(R_GROUND * R_GROUND).sqrt();
                        let hk = (rk - R_GROUND).max(0.0);
                        let (_, _, _, sigma_t) = params.media_at(hk);
                        tau[0] += sigma_t[0] * half_w;
                        tau[1] += sigma_t[1] * half_w;
                        tau[2] += sigma_t[2] * half_w;
                    }
                }
                *out_px = [(-tau[0]).exp() as f32, (-tau[1]).exp() as f32, (-tau[2]).exp() as f32];
            }
        });

        let mut atm = Self {
            params,
            transmittance_lut,
            multi_scatter_lut: vec![[0.0f32; 3]; (MULTI_SCATTERING_LUT_SIZE.0 * MULTI_SCATTERING_LUT_SIZE.1) as usize],
            horizon_dist,
        };

        // 2. Multiple-scattering LUT (Hillaire 2020 §5.5, 32 x 32, 64 directions x 20 steps).
        let (mw, mh) = (MULTI_SCATTERING_LUT_SIZE.0 as usize, MULTI_SCATTERING_LUT_SIZE.1 as usize);
        let mut ms_lut = vec![[0.0f32; 3]; mw * mh];
        let mut dirs = [[0.0f64; 3]; 64];
        for a in 0..8 {
            let cos_t = 1.0 - 2.0 * (a as f64 + 0.5) / 8.0;
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            for b in 0..8 {
                let phi = TAU64 * (b as f64 + 0.5) / 8.0;
                dirs[a * 8 + b] = [sin_t * phi.cos(), sin_t * phi.sin(), cos_t];
            }
        }
        let albedo = [
            f64::from(params.ground_albedo[0]),
            f64::from(params.ground_albedo[1]),
            f64::from(params.ground_albedo[2]),
        ];

        {
            let atm_ref = &atm;
            parallel_rows(mw, mh, threads, &mut ms_lut, |j, row| {
                let v = (j as f64) / ((mh - 1) as f64);
                let r = R_GROUND + v * ATM_HEIGHT;
                for (i, out_px) in row.iter_mut().enumerate() {
                    let u = (i as f64) / ((mw - 1) as f64);
                    let mu_s = 2.0 * u - 1.0;
                    let sun = [(1.0 - mu_s * mu_s).max(0.0).sqrt(), 0.0, mu_s];

                    let mut l2_sum = [0.0f64; 3];
                    let mut fms_sum = [0.0f64; 3];

                    for &dir in &dirs {
                        let (t_max, hit_ground) = match ray_hits_ground(r, dir[2]) {
                            Some(tg) => (tg, true),
                            None => (dist_to_top(r, dir[2]), false),
                        };
                        let dt = t_max / (MS_STEPS as f64);
                        let mut t_path = [1.0f64; 3];
                        let mut l_prime = [0.0f64; 3];
                        let mut l_f = [0.0f64; 3];

                        for k in 0..MS_STEPS {
                            let t = (k as f64 + 0.5) * dt;
                            let x = [dir[0] * t, dir[1] * t, r + dir[2] * t];
                            let rx = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                            let hx = (rx - R_GROUND).max(0.0);
                            let mu_sx = (x[0] * sun[0] + x[1] * sun[1] + x[2] * sun[2]) / rx;
                            let t_sun = atm_ref.transmittance_r_mu(rx, mu_sx);
                            let (_, _, sigma_s, sigma_t) = params.media_at(hx);

                            for c in 0..3 {
                                let t_seg = (-sigma_t[c] * dt).exp();
                                let s_l = sigma_s[c] * t_sun[c] / (4.0 * PI64);
                                let s_f = sigma_s[c];
                                let factor = if sigma_t[c] > 1.0e-12 { (1.0 - t_seg) / sigma_t[c] } else { dt };
                                l_prime[c] += t_path[c] * s_l * factor;
                                l_f[c] += t_path[c] * s_f * factor;
                                t_path[c] *= t_seg;
                            }
                        }

                        if hit_ground {
                            let xg = [dir[0] * t_max, dir[1] * t_max, r + dir[2] * t_max];
                            let rg = (xg[0] * xg[0] + xg[1] * xg[1] + xg[2] * xg[2]).sqrt();
                            let mu_sg = (xg[0] * sun[0] + xg[1] * sun[1] + xg[2] * sun[2]) / rg;
                            if mu_sg > 0.0 {
                                let t_sun_g = atm_ref.transmittance_r_mu(rg, mu_sg);
                                for c in 0..3 {
                                    l_prime[c] += t_path[c] * (albedo[c] / PI64) * t_sun_g[c] * mu_sg;
                                }
                            }
                        }

                        for c in 0..3 {
                            l2_sum[c] += l_prime[c];
                            fms_sum[c] += l_f[c];
                        }
                    }

                    let mut psi = [0.0f32; 3];
                    for c in 0..3 {
                        let l2 = l2_sum[c] / 64.0;
                        let fms = (fms_sum[c] / 64.0).clamp(0.0, 0.999);
                        psi[c] = (l2 / (1.0 - fms)).max(0.0) as f32;
                    }
                    *out_px = psi;
                }
            });
        }

        atm.multi_scatter_lut = ms_lut;
        atm
    }

    pub fn params(&self) -> AtmosphereParams {
        self.params
    }

    #[inline]
    fn transmittance_r_mu(&self, r: f64, mu: f64) -> [f64; 3] {
        let r = r.clamp(R_GROUND, R_TOP);
        let mu = mu.clamp(-1.0, 1.0);
        if ray_hits_ground(r, mu).is_some() {
            return [0.0; 3];
        }
        let rho = (r * r - R_GROUND * R_GROUND).max(0.0).sqrt();
        let x_r = (rho / self.horizon_dist).clamp(0.0, 1.0);
        let d = dist_to_top(r, mu);
        let d_min = R_TOP - r;
        let d_max = rho + self.horizon_dist;
        let x_mu = if d_max > d_min { ((d - d_min) / (d_max - d_min)).clamp(0.0, 1.0) } else { 0.0 };
        bilinear_lut(
            &self.transmittance_lut,
            TRANSMITTANCE_LUT_SIZE.0 as usize,
            TRANSMITTANCE_LUT_SIZE.1 as usize,
            x_mu,
            x_r,
        )
    }

    #[inline]
    fn multi_scattering_r_mu(&self, r: f64, mu_s: f64) -> [f64; 3] {
        let u = (0.5 * (mu_s.clamp(-1.0, 1.0) + 1.0)).clamp(0.0, 1.0);
        let v = ((r - R_GROUND) / ATM_HEIGHT).clamp(0.0, 1.0);
        bilinear_lut(
            &self.multi_scatter_lut,
            MULTI_SCATTERING_LUT_SIZE.0 as usize,
            MULTI_SCATTERING_LUT_SIZE.1 as usize,
            u,
            v,
        )
    }

    /// Transmittance from `altitude_km` along a ray with zenith cosine `mu` to space (`0` if it
    /// intersects the ground).
    pub fn transmittance(&self, altitude_km: f32, mu: f32) -> [f32; 3] {
        if !altitude_km.is_finite() || !mu.is_finite() {
            return [0.0; 3];
        }
        let t = self.transmittance_r_mu(R_GROUND + f64::from(altitude_km.max(0.0)), f64::from(mu));
        [t[0] as f32, t[1] as f32, t[2] as f32]
    }

    /// Top-of-atmosphere equal-RGB illuminance (lux) whose zenith transmittance at the viewer has
    /// luminance equal to `sun_illuminance_lux`.
    pub fn toa_illuminance(&self, sun_illuminance_lux: f32) -> f32 {
        let lux = if sun_illuminance_lux.is_finite() && sun_illuminance_lux >= 0.0 {
            sun_illuminance_lux
        } else {
            SkySettings::default().sun_illuminance_lux
        };
        if lux == 0.0 {
            return 0.0;
        }
        let t_zenith = self.transmittance_r_mu(R_GROUND + f64::from(VIEW_ALTITUDE_KM), 1.0);
        let y_zenith = 0.2126 * t_zenith[0] + 0.7152 * t_zenith[1] + 0.0722 * t_zenith[2];
        (f64::from(lux) / y_zenith.max(1.0e-6)) as f32
    }

    /// Transmitted sun seen from the viewer (normalised direction; zero radiance below horizon).
    pub fn sun(&self, sun_dir: [f32; 3], sun_illuminance_lux: f32, angular_radius: f32) -> PhysicalSun {
        let dir64 = normalize3_f64(sun_dir)
            .or_else(|| normalize3_f64(SkySettings::default().sun_dir))
            .unwrap_or([0.0, 0.0, 1.0]);
        let dir = [dir64[0] as f32, dir64[1] as f32, dir64[2] as f32];
        let r = if angular_radius.is_finite() { angular_radius.clamp(1.0e-4, 0.2) } else { 0.00465 };

        if dir64[2] <= 0.0 {
            return PhysicalSun { dir, illuminance_rgb: [0.0; 3], illuminance_lux: 0.0, radiance: [0.0; 3] };
        }

        let e_toa = f64::from(self.toa_illuminance(sun_illuminance_lux));
        let t = self.transmittance_r_mu(R_GROUND + f64::from(VIEW_ALTITUDE_KM), dir64[2]);
        let e_rgb = [(e_toa * t[0]) as f32, (e_toa * t[1]) as f32, (e_toa * t[2]) as f32];
        let lux = 0.2126 * e_rgb[0] + 0.7152 * e_rgb[1] + 0.0722 * e_rgb[2];
        let disc_scale = sun_disc_radiance(1.0, r);
        let radiance = [e_rgb[0] * disc_scale, e_rgb[1] * disc_scale, e_rgb[2] * disc_scale];
        PhysicalSun { dir, illuminance_rgb: e_rgb, illuminance_lux: lux, radiance }
    }

    /// Compute the 256 x 128 sky-view LUT for `sun_dir` and TOA illuminance `e_toa` using up to 8
    /// worker threads.
    pub fn sky_view(&self, sun_dir: [f32; 3], e_toa: f32) -> SkyViewLut {
        self.sky_view_with_threads(sun_dir, e_toa, default_threads())
    }

    /// Compute the sky-view LUT using exactly `threads` worker threads (bit-identical for any count).
    pub fn sky_view_with_threads(&self, sun_dir: [f32; 3], e_toa: f32, threads: usize) -> SkyViewLut {
        let sun_unit = normalize3_f64(sun_dir)
            .or_else(|| normalize3_f64(SkySettings::default().sun_dir))
            .unwrap_or([0.0, 0.0, 1.0]);
        let e_toa64 = if e_toa.is_finite() && e_toa >= 0.0 { f64::from(e_toa) } else { 0.0 };

        let horiz_len = (sun_unit[0] * sun_unit[0] + sun_unit[1] * sun_unit[1]).sqrt();
        let sun_horiz =
            if horiz_len > 1.0e-6 { [sun_unit[0] / horiz_len, sun_unit[1] / horiz_len] } else { [1.0, 0.0] };
        let el_s = sun_unit[2].clamp(-1.0, 1.0).asin();
        let sun_lut = [el_s.cos(), 0.0, el_s.sin()];

        let (sw, sh) = (SKY_VIEW_LUT_SIZE.0 as usize, SKY_VIEW_LUT_SIZE.1 as usize);
        let mut texels = vec![[0.0f32; 3]; sw * sh];

        let r0 = R_GROUND + f64::from(VIEW_ALTITUDE_KM);
        let (beta_ms, _) = self.params.mie_coefficients();
        let albedo = [
            f64::from(self.params.ground_albedo[0]),
            f64::from(self.params.ground_albedo[1]),
            f64::from(self.params.ground_albedo[2]),
        ];

        parallel_rows(sw, sh, threads, &mut texels, |j, row| {
            let v = (j as f64) / ((sh - 1) as f64);
            let el = if v < 0.5 {
                let s = 1.0 - 2.0 * v;
                FRAC_PI_2 * s * s
            } else {
                let s = 2.0 * v - 1.0;
                -FRAC_PI_2 * s * s
            };
            let cos_el = el.cos();
            let sin_el = el.sin();

            for (i, out_px) in row.iter_mut().enumerate() {
                let u = (i as f64) / ((sw - 1) as f64);
                let dphi = u * PI64;
                let view = [cos_el * dphi.cos(), cos_el * dphi.sin(), sin_el];
                let nu = view[0] * sun_lut[0] + view[1] * sun_lut[1] + view[2] * sun_lut[2];
                let p_r = rayleigh_phase(nu);
                let p_m = mie_phase(nu);

                let (t_max, hit_ground) = match ray_hits_ground(r0, sin_el) {
                    Some(tg) => (tg, true),
                    None => (dist_to_top(r0, sin_el), false),
                };

                let mut l = [0.0f64; 3];
                let mut t_view = [1.0f64; 3];
                let inv_steps = 1.0 / (SKY_VIEW_STEPS as f64);

                for k in 0..SKY_VIEW_STEPS {
                    let f0 = (k as f64) * inv_steps;
                    let f1 = ((k + 1) as f64) * inv_steps;
                    let t0 = t_max * f0 * f0;
                    let t1 = t_max * f1 * f1;
                    let dt = t1 - t0;
                    let tm = 0.5 * (t0 + t1);

                    let x = [view[0] * tm, view[1] * tm, r0 + view[2] * tm];
                    let rx = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
                    let hx = (rx - R_GROUND).max(0.0);
                    let mu_s = (x[0] * sun_lut[0] + x[1] * sun_lut[1] + x[2] * sun_lut[2]) / rx;

                    let t_sun = self.transmittance_r_mu(rx, mu_s);
                    let psi = self.multi_scattering_r_mu(rx, mu_s);
                    let (rho_r, rho_m, sigma_s, sigma_t) = self.params.media_at(hx);

                    for c in 0..3 {
                        let single = t_sun[c] * (RAYLEIGH_64[c] * rho_r * p_r + beta_ms * rho_m * p_m);
                        let scat = e_toa64 * (single + sigma_s[c] * psi[c]);
                        let t_seg = (-sigma_t[c] * dt).exp();
                        let factor = if sigma_t[c] > 1.0e-12 { (1.0 - t_seg) / sigma_t[c] } else { dt };
                        l[c] += t_view[c] * scat * factor;
                        t_view[c] *= t_seg;
                    }
                }

                if hit_ground {
                    let xg = [view[0] * t_max, view[1] * t_max, r0 + view[2] * t_max];
                    let rg = (xg[0] * xg[0] + xg[1] * xg[1] + xg[2] * xg[2]).sqrt();
                    let mu_sg = (xg[0] * sun_lut[0] + xg[1] * sun_lut[1] + xg[2] * sun_lut[2]) / rg;
                    if mu_sg > 0.0 {
                        let t_sun_g = self.transmittance_r_mu(rg, mu_sg);
                        for c in 0..3 {
                            l[c] += t_view[c] * (albedo[c] / PI64) * e_toa64 * t_sun_g[c] * mu_sg;
                        }
                    }
                }

                *out_px = [l[0].max(0.0) as f32, l[1].max(0.0) as f32, l[2].max(0.0) as f32];
            }
        });

        SkyViewLut { texels, sun_horiz }
    }
}

/// 256 x 128 sky-view LUT for one sun direction and TOA illuminance (cd/m2, sun disc excluded).
#[derive(Clone, Debug, PartialEq)]
pub struct SkyViewLut {
    texels: Vec<[f32; 3]>,
    sun_horiz: [f64; 2],
}

impl SkyViewLut {
    /// Sample sky radiance (`cd/m2`, sun disc excluded) towards root-frame `dir_root`.
    pub fn radiance(&self, dir_root: [f32; 3]) -> [f32; 3] {
        let Some(d) = normalize3_f64(dir_root) else {
            return [0.0; 3];
        };
        let el = d[2].clamp(-1.0, 1.0).asin();
        let v = if el >= 0.0 { 0.5 - 0.5 * (el / FRAC_PI_2).sqrt() } else { 0.5 + 0.5 * (-el / FRAC_PI_2).sqrt() };
        let h_len = (d[0] * d[0] + d[1] * d[1]).sqrt();
        let u = if h_len > 1.0e-12 {
            let cos_dphi = ((d[0] * self.sun_horiz[0] + d[1] * self.sun_horiz[1]) / h_len).clamp(-1.0, 1.0);
            (cos_dphi.acos() / PI64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let r = bilinear_lut(&self.texels, SKY_VIEW_LUT_SIZE.0 as usize, SKY_VIEW_LUT_SIZE.1 as usize, u, v);
        [r[0].max(0.0) as f32, r[1].max(0.0) as f32, r[2].max(0.0) as f32]
    }

    /// Expand this sky-view LUT into a `w x h` equirectangular [`EnvironmentMap`] in `cd/m2`
    /// (sun disc not included).
    pub fn to_equirect(&self, w: u32, h: u32) -> EnvironmentMap {
        let w = w.max(1);
        let h = h.max(1);
        let wu = w as usize;
        let hu = h as usize;
        let mut texels = vec![[0.0f32; 3]; wu * hu];
        let wf = w as f32;
        let hf = h as f32;
        parallel_rows(wu, hu, default_threads(), &mut texels, |y, row| {
            let v = (y as f32 + 0.5) / hf;
            for (x, out_px) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / wf;
                *out_px = self.radiance(uv_to_dir([u, v]));
            }
        });
        EnvironmentMap::new(w, h, texels).expect("non-zero dimensions match texel count")
    }

    /// Raw `256 x 128` LUT texels in row-major order.
    pub fn texels(&self) -> &[[f32; 3]] {
        &self.texels
    }
}

/// Render the physical atmosphere for `sky` (its sun direction, illuminance, turbidity, and ground
/// albedo) as an equirectangular [`EnvironmentMap`] of `width x (width / 2)` texels in `cd/m2`.
///
/// When `with_sun_disc` is true and the sun is above the horizon, paints the sun disc of
/// `sky.sun_angular_radius` with 8 x 8 supersampled coverage using [`Atmosphere::sun`]'s disc
/// radiance. Suitable for writing via [`crate::write_environment_hdr`] and reloading in
/// `SkyModel::Map` with `map_intensity = 1.0`.
pub fn physical_sky_map(sky: &SkySettings, width: u32, with_sun_disc: bool) -> EnvironmentMap {
    let w = width.clamp(64, 8192) & !1;
    let h = w / 2;
    let params = AtmosphereParams::from_sky(sky);
    let atm = Atmosphere::new(params);
    let e_toa = atm.toa_illuminance(sky.sun_illuminance_lux);
    let lut = atm.sky_view(sky.sun_dir, e_toa);
    let base_map = lut.to_equirect(w, h);

    if !with_sun_disc {
        return base_map;
    }

    let sun = atm.sun(sky.sun_dir, sky.sun_illuminance_lux, sky.sun_angular_radius);
    if sun.illuminance_lux <= 0.0 {
        return base_map;
    }

    let radius =
        f64::from(if sky.sun_angular_radius.is_finite() { sky.sun_angular_radius.clamp(1.0e-4, 0.2) } else { 0.00465 });
    let cos_sun = radius.cos();
    let sun_dir = [f64::from(sun.dir[0]), f64::from(sun.dir[1]), f64::from(sun.dir[2])];
    let texel_angle = PI64 / f64::from(h);
    let margin_angle = radius + 1.5 * texel_angle;
    let cos_margin = margin_angle.cos();
    let sun_theta = sun_dir[2].clamp(-1.0, 1.0).acos();

    let wu = w as usize;
    let wf = f64::from(w);
    let hf = f64::from(h);
    let mut texels = base_map.texels().to_vec();

    let row_min = (((sun_theta - margin_angle) / PI64) * hf - 0.5).floor().max(0.0) as u32;
    let row_max = (((sun_theta + margin_angle) / PI64) * hf - 0.5).ceil().min(f64::from(h - 1)) as u32;

    for y in row_min..=row_max {
        let th_c = ((f64::from(y) + 0.5) / hf) * PI64;
        let sin_tc = th_c.sin();
        let cos_tc = th_c.cos();
        let row_start = (y as usize) * wu;
        for x in 0..w {
            let ph_c = (0.5 - (f64::from(x) + 0.5) / wf) * TAU64;
            let dot_c = sin_tc * ph_c.cos() * sun_dir[0] + sin_tc * ph_c.sin() * sun_dir[1] + cos_tc * sun_dir[2];
            if dot_c < cos_margin {
                continue;
            }
            let mut hits = 0u32;
            for sy in 0..8 {
                let th = ((f64::from(y) + (f64::from(sy) + 0.5) / 8.0) / hf) * PI64;
                let sin_t = th.sin();
                let cos_t = th.cos();
                for sx in 0..8 {
                    let ph = (0.5 - (f64::from(x) + (f64::from(sx) + 0.5) / 8.0) / wf) * TAU64;
                    let dot = sin_t * ph.cos() * sun_dir[0] + sin_t * ph.sin() * sun_dir[1] + cos_t * sun_dir[2];
                    if dot >= cos_sun {
                        hits += 1;
                    }
                }
            }
            if hits > 0 {
                let cov = (f64::from(hits) / 64.0) as f32;
                let px = &mut texels[row_start + (x as usize)];
                px[0] += cov * sun.radiance[0];
                px[1] += cov * sun.radiance[1];
                px[2] += cov * sun.radiance[2];
            }
        }
    }

    EnvironmentMap::new(w, h, texels).expect("dimensions match texel count")
}
