//! Per-frame physical environment uniform buffer (`EnvUniforms`), exposure math, and L2 sky SH
//! projection.

use crate::{FrameScene, RenderConfig};
use bytemuck::{Pod, Zeroable};
use manifold_core::view::ExposureMode;
use manifold_core::world::{HeightFog, SkySettings};

/// EV100 used in physical mode when [`ExposureMode::Fixed`] is configured.
pub const DEFAULT_PHYSICAL_EV100: f32 = 9.0;

/// EV100 whose exposure is 1.0 (`-log2(1.2)`): stage-0 physical values display alike to stylised
/// at this EV.
pub const EV100_UNITY: f32 = -0.263_034_4;

/// Scene cd/m2 per stylised intensity unit (and per unit of glTF emission):
/// `1.2 * 2^DEFAULT_PHYSICAL_EV100`, matching `STYL_TO_NITS` in `shade_common.wgsl`.
pub const STYL_TO_NITS: f32 = 614.4;

/// Default primary view range in physical shading mode (cells), written to `EnvUniforms.ranges.x`.
pub const PHYSICAL_PRIMARY_RANGE: f32 = 160.0;

/// Default primary view range in stylised shading mode (cells), written to `EnvUniforms.ranges.x`.
/// The stylised depth encoding (`far_z = 64` in `resolve.wgsl`) and the walk's 192 portal steps
/// are sized for it, so [`crate::RenderConfig::view_range`] cannot raise it.
pub const STYLISED_PRIMARY_RANGE: f32 = 60.0;

/// Shortest primary view range [`crate::RenderConfig::view_range`] can ask for (cells).
pub const MIN_PRIMARY_RANGE: f32 = 8.0;

/// Default and largest reach of a physical sun shadow ray (cells along the ray), written to
/// `EnvUniforms.ranges.z`; the sun jobs' iteration caps (`CAP_SUN`, `CAP_SLOT_SUN`,
/// `PROBE_CAP_SUN`) are sized for it. See [`crate::RenderConfig::sun_shadow_reach`].
pub const SUN_SHADOW_REACH: f32 = 96.0;

/// Shortest reach [`crate::RenderConfig::sun_shadow_reach`] can ask for (cells).
pub const MIN_SUN_SHADOW_REACH: f32 = 4.0;

/// Maximum portal crossings for a primary ray in physical shading mode (`GBUFFER_PHYS_MAX_RAY_STEPS`).
pub const PHYSICAL_MAX_RAY_STEPS: u32 = 512;

/// Maximum finite radiance storable in `Rgba16Float` targets (matching `F16_SAFE_MAX` in
/// `shade_common.wgsl`).
#[doc(hidden)]
pub const F16_SAFE_MAX: f32 = 65_000.0;

/// Exposure of one frame: `1 / (1.2 * 2^ev100)`.
pub fn ev100_to_exposure(ev100: f32) -> f32 {
    1.0 / (1.2 * ev100.exp2())
}

/// Sun disc radiance (cd/m2) of `lux` over a disc of angular radius `r` radians:
/// `lux / (pi * sin^2 r)`.
pub fn sun_disc_radiance(lux: f32, r: f32) -> f32 {
    let s = r.sin();
    lux / (std::f32::consts::PI * s * s)
}

/// CPU twin of `f16_safe` in `shade_common.wgsl`: NaN -> 0, +Inf and > `F16_SAFE_MAX` ->
/// `F16_SAFE_MAX`, negative / -Inf -> 0.
#[doc(hidden)]
pub fn f16_safe(v: [f32; 3]) -> [f32; 3] {
    let clean = |mut x: f32| -> f32 {
        let b = x.to_bits();
        if (b & 0x7F80_0000) == 0x7F80_0000 {
            x = if (b & 0x007F_FFFF) == 0 && (b & 0x8000_0000) == 0 { F16_SAFE_MAX } else { 0.0 };
        }
        x.clamp(0.0, F16_SAFE_MAX)
    };
    [clean(v[0]), clean(v[1]), clean(v[2])]
}

fn srgb_to_lin(c: [f32; 3]) -> [f32; 3] {
    [c[0].max(0.0).powf(2.2), c[1].max(0.0).powf(2.2), c[2].max(0.0).powf(2.2)]
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn sanitize_rgb(c: [f32; 3], fallback: [f32; 3], notes: &mut EnvNotes) -> [f32; 3] {
    if c.iter().all(|v| v.is_finite()) {
        c
    } else {
        notes.bad_input = true;
        fallback
    }
}

fn sanitize_sun_dir(dir: [f32; 3], notes: &mut EnvNotes) -> [f32; 3] {
    let d = if dir.iter().all(|v| v.is_finite()) {
        dir
    } else {
        notes.bad_input = true;
        SkySettings::default().sun_dir
    };
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len <= 1.0e-12 || !len.is_finite() { [0.0, 0.0, 1.0] } else { [d[0] / len, d[1] / len, d[2] / len] }
}

/// CPU twin of the gradient sky integrated by [`gradient_sky_sh`] (`eval_sky_radiance` without
/// the sun disc and without clouds, root frame, z up). Returns `[0.0; 3]` when `!sky.enabled`.
#[doc(hidden)]
pub fn gradient_sky_radiance(sky: &SkySettings, dir: [f32; 3]) -> [f32; 3] {
    if !sky.enabled {
        return [0.0; 3];
    }
    let def = SkySettings::default();
    let mut ignored = EnvNotes::default();
    let zen = srgb_to_lin(sanitize_rgb(sky.zenith_color, def.zenith_color, &mut ignored));
    let hor = srgb_to_lin(sanitize_rgb(sky.horizon_color, def.horizon_color, &mut ignored));
    let sun_col = srgb_to_lin(sanitize_rgb(sky.sun_color, def.sun_color, &mut ignored));
    let sun_d = sanitize_sun_dir(sky.sun_dir, &mut ignored);
    let sun_int = if sky.sun_intensity.is_finite() { sky.sun_intensity } else { def.sun_intensity };

    let elev = dir[2].max(0.0);
    let up_t = elev.powf(0.58);
    let horiz_glow = (-elev * 7.5).exp();
    let mu = (dir[0] * sun_d[0] + dir[1] * sun_d[1] + dir[2] * sun_d[2]).max(0.0);
    let mie = mu.powf(6.0) * 0.16 + mu.powf(48.0) * 0.45;

    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let base = hor[ch] + (zen[ch] - hor[ch]) * up_t;
        let glow = hor[ch] * horiz_glow * 0.28;
        let halo = sun_col[ch] * sun_int * mie;
        out[ch] = (base + glow + halo).max(0.0);
    }
    out
}

/// Compute `N` Gauss-Legendre nodes and weights on `[-1, 1]` in `f64` deterministically.
fn gauss_legendre_64() -> ([f64; 64], [f64; 64]) {
    const N: usize = 64;
    let mut nodes = [0.0f64; N];
    let mut weights = [0.0f64; N];
    let nf = N as f64;
    let half = N / 2;
    for i in 0..half {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (nf + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..8 {
            let mut p0 = 1.0;
            let mut p1 = x;
            for k in 2..=N {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            dp = nf * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1.0e-15 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[i] = -x;
        nodes[N - 1 - i] = x;
        weights[i] = w;
        weights[N - 1 - i] = w;
    }
    (nodes, weights)
}

/// Deterministic L2 real SH quadrature over the unit sphere (root frame, z up): 64 Gauss-Legendre
/// nodes in `cos(theta)` x 128 uniform azimuths (`phi`), weights `w_i * 2*pi/128`.
///
/// Real SH basis order (matching `env.wgsl` and `light_phys_sky.wgsl::sky_irradiance_sh`):
/// - 0: `0.282095` (`0.5 * sqrt(1/pi)`)
/// - 1: `0.488603 * y`
/// - 2: `0.488603 * z`
/// - 3: `0.488603 * x`
/// - 4: `1.092548 * x * y`
/// - 5: `1.092548 * y * z`
/// - 6: `0.315392 * (3 * z^2 - 1)`
/// - 7: `1.092548 * x * z`
/// - 8: `0.546274 * (x^2 - y^2)`
#[doc(hidden)]
pub fn project_sh(f: impl Fn([f32; 3]) -> [f32; 3]) -> [[f32; 4]; 9] {
    const N_PHI: usize = 128;
    const Y0: f64 = 0.282_094_791_773_878_14;
    const Y1: f64 = 0.488_602_511_902_919_9;
    const Y2_XY: f64 = 1.092_548_430_592_079_2;
    const Y2_Z: f64 = 0.315_391_565_252_520_05;
    const Y2_XX: f64 = 0.546_274_215_296_039_6;

    let (nodes, weights) = gauss_legendre_64();
    let dphi = 2.0 * std::f64::consts::PI / N_PHI as f64;
    let mut cos_phi = [0.0f64; N_PHI];
    let mut sin_phi = [0.0f64; N_PHI];
    for j in 0..N_PHI {
        let phi = (j as f64 + 0.5) * dphi;
        sin_phi[j] = phi.sin();
        cos_phi[j] = phi.cos();
    }

    let mut acc = [[0.0f64; 3]; 9];
    for i in 0..64 {
        let z = nodes[i];
        let sin_t = (1.0 - z * z).max(0.0).sqrt();
        let w = weights[i] * dphi;
        for j in 0..N_PHI {
            let x = sin_t * cos_phi[j];
            let y = sin_t * sin_phi[j];
            let rad = f([x as f32, y as f32, z as f32]);
            let b = [
                Y0,
                Y1 * y,
                Y1 * z,
                Y1 * x,
                Y2_XY * x * y,
                Y2_XY * y * z,
                Y2_Z * (3.0 * z * z - 1.0),
                Y2_XY * x * z,
                Y2_XX * (x * x - y * y),
            ];
            let r = f64::from(rad[0]);
            let g = f64::from(rad[1]);
            let bl = f64::from(rad[2]);
            for k in 0..9 {
                let bw = b[k] * w;
                acc[k][0] += r * bw;
                acc[k][1] += g * bw;
                acc[k][2] += bl * bw;
            }
        }
    }

    let mut out = [[0.0f32; 4]; 9];
    for k in 0..9 {
        out[k] = [acc[k][0] as f32, acc[k][1] as f32, acc[k][2] as f32, 0.0];
    }
    out
}

/// L2 real spherical harmonics (`9 x rgb`, `w = 0`, cd/m2, root frame, z up) of the gradient sky
/// of `sky` (zenith-horizon gradient, horizon glow, and Mie halos; no sun disc and no clouds).
/// Zero when `!sky.enabled`.
pub fn gradient_sky_sh(sky: &SkySettings) -> [[f32; 4]; 9] {
    if !sky.enabled {
        return [[0.0; 4]; 9];
    }
    project_sh(|d| gradient_sky_radiance(sky, d))
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct EnvUniforms {
    /// `x` = pre-exposure P of this frame (stylised: 1.0); `y` = EV100; `z` = previous frame's P;
    /// `w` = `x / z` (history scale; 1 after a scene reset).
    pub exposure: [f32; 4],
    /// `xyz` = unit direction to the sun (root frame); `w` = angular radius (radians).
    pub sun_dir_radius: [f32; 4],
    /// `rgb` = sun-disc radiance (cd/m2, not pre-exposed); `w` = illuminance at normal incidence (lux).
    pub sun_radiance: [f32; 4],
    /// L2 spherical harmonics of sky radiance (`rgb`, `w = 0`), cd/m2, root frame, sun disc excluded.
    pub sky_sh: [[f32; 4]; 9],
    /// `rgb` = fog colour / in-scatter albedo (linear); `w` = density per cell.
    pub fog: [f32; 4],
    /// `x` = height falloff per cell; `y` = base height (cells, root z); `z` = HG g; `w` = max opacity.
    pub fog_height: [f32; 4],
    /// `x` = primary range (`60` stylised, `160` physical); `y` = secondary range (`32`);
    /// `z` = sun reach (`96`); `w` = near-field reach.
    pub ranges: [f32; 4],
    /// `x` = `PROBE_SCALE`; `y` = hysteresis; `z` = visibility softness; `w` = highest probe above floor (6).
    pub probe: [f32; 4],
    /// `x` = atlas width in cells; `y` = cells with probes; `z` = first slice cell; `w` = bit 0 folded.
    pub probe_grid: [u32; 4],
    /// `x` = sky model (0 gradient, 1 physical, 2 map); `y` = bit 0 physical, bit 1 raw, bit 2 sky on;
    /// `z` = bit 0 physical far-field active; `w` = physical ray features: bit 0 reflection rays,
    /// bit 1 near-field GI rays, bit 2 sky reflection without a ray (`RenderConfig::physical`).
    pub flags: [u32; 4],
    /// `rgb` = ground albedo below the horizon; `w` = env map decode factor (cd/m2 per stored texel unit).
    pub ground: [f32; 4],
    /// Reserved for stage B.
    pub reserved: [[f32; 4]; 13],
}

const _: () = assert!(std::mem::size_of::<EnvUniforms>() == 512);

/// Diagnostics produced by [`build_env_uniforms_with`], warned once per [`EnvState`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnvNotes {
    pub fixed_in_physical: bool,
    pub bad_input: bool,
}

fn exposure_block(
    scene: &FrameScene<'_>,
    physical: bool,
    prev_exposure: Option<f32>,
    notes: &mut EnvNotes,
) -> [f32; 4] {
    if !physical {
        return [1.0, 0.0, 1.0, 1.0];
    }
    let mut ev100 = match scene.post.exposure_mode {
        ExposureMode::Fixed => {
            notes.fixed_in_physical = true;
            DEFAULT_PHYSICAL_EV100
        }
        ExposureMode::Manual { ev100 } => {
            if ev100.is_finite() {
                ev100
            } else {
                notes.bad_input = true;
                DEFAULT_PHYSICAL_EV100
            }
        }
        ExposureMode::Auto(_) => DEFAULT_PHYSICAL_EV100,
        _ => {
            notes.fixed_in_physical = true;
            DEFAULT_PHYSICAL_EV100
        }
    };
    let x = ev100_to_exposure(ev100);
    let x = if x.is_finite() && x > 0.0 {
        x
    } else {
        notes.bad_input = true;
        ev100 = DEFAULT_PHYSICAL_EV100;
        ev100_to_exposure(DEFAULT_PHYSICAL_EV100)
    };
    let z = match prev_exposure {
        Some(p) if p.is_finite() && p > 0.0 => p,
        _ => x,
    };
    let w_raw = x / z;
    let w = if w_raw.is_finite() && w_raw > 0.0 { w_raw } else { 1.0 };
    [x, ev100, z, w]
}

/// Largest angular radius (radians) of the stylised / gradient sun block; larger values are clamped.
pub(crate) const GRADIENT_SUN_RADIUS_MAX: f32 = 0.5;

fn sun_block(sky: &SkySettings, notes: &mut EnvNotes) -> ([f32; 4], [f32; 4]) {
    let def = SkySettings::default();
    let dir = sanitize_sun_dir(sky.sun_dir, notes);
    let r = if sky.sun_angular_radius.is_finite() && sky.sun_angular_radius > 0.0 {
        sky.sun_angular_radius.clamp(1.0e-4, GRADIENT_SUN_RADIUS_MAX)
    } else {
        notes.bad_input = true;
        def.sun_angular_radius
    };
    let lux = if sky.sun_illuminance_lux.is_finite() && sky.sun_illuminance_lux >= 0.0 {
        sky.sun_illuminance_lux
    } else {
        notes.bad_input = true;
        def.sun_illuminance_lux
    };
    let sun_dir_radius = [dir[0], dir[1], dir[2], r];
    if !sky.enabled {
        return (sun_dir_radius, [0.0; 4]);
    }
    let sun_col_srgb = sanitize_rgb(sky.sun_color, def.sun_color, notes);
    let sun_lin = srgb_to_lin(sun_col_srgb);
    let luma = luminance(sun_lin).max(1.0e-6);
    let rad = sun_disc_radiance(lux, r);
    let sun_radiance = [
        (sun_lin[0] / luma) * rad,
        (sun_lin[1] / luma) * rad,
        (sun_lin[2] / luma) * rad,
        lux,
    ];
    (sun_dir_radius, sun_radiance)
}

fn sky_block(sky: &SkySettings, cached: Option<&[[f32; 4]; 9]>, notes: &mut EnvNotes) -> [[f32; 4]; 9] {
    if !sky.enabled {
        return [[0.0; 4]; 9];
    }
    if let Some(sh) = cached {
        return *sh;
    }
    let def = SkySettings::default();
    let clean = SkySettings {
        enabled: sky.enabled,
        zenith_color: sanitize_rgb(sky.zenith_color, def.zenith_color, notes),
        horizon_color: sanitize_rgb(sky.horizon_color, def.horizon_color, notes),
        sun_dir: sanitize_sun_dir(sky.sun_dir, notes),
        sun_color: sanitize_rgb(sky.sun_color, def.sun_color, notes),
        sun_intensity: if sky.sun_intensity.is_finite() {
            sky.sun_intensity
        } else {
            notes.bad_input = true;
            def.sun_intensity
        },
        ..def
    };
    gradient_sky_sh(&clean)
}

fn fog_block(scene: &FrameScene<'_>, physical: bool, notes: &mut EnvNotes) -> ([f32; 4], [f32; 4]) {
    let def = FrameScene::default();
    let density_raw = if scene.fog_density.is_finite() {
        scene.fog_density
    } else {
        notes.bad_input = true;
        def.fog_density
    };
    if !physical {
        let fog_srgb = sanitize_rgb(scene.fog_color, def.fog_color, notes);
        let fog_lin = srgb_to_lin(fog_srgb);
        return ([fog_lin[0], fog_lin[1], fog_lin[2], density_raw], [0.0; 4]);
    }
    let hf = scene.sky.height_fog;
    let hf_def = HeightFog::default();
    // Physical mode's own density, when the game set one (stylised keeps `fog_density` above).
    let density_raw = match hf.density {
        Some(d) if d.is_finite() => d,
        Some(_) => {
            notes.bad_input = true;
            density_raw
        }
        None => density_raw,
    };
    let mut albedo = [0.0f32; 3];
    for ch in 0..3 {
        if hf.albedo[ch].is_finite() {
            albedo[ch] = hf.albedo[ch].clamp(0.0, 1.0);
        } else {
            notes.bad_input = true;
            albedo[ch] = hf_def.albedo[ch];
        }
    }
    let falloff = if hf.falloff.is_finite() {
        hf.falloff.max(0.0)
    } else {
        notes.bad_input = true;
        hf_def.falloff
    };
    let base_height = if hf.base_height.is_finite() {
        hf.base_height
    } else {
        notes.bad_input = true;
        hf_def.base_height
    };
    let phase_g = if hf.phase_g.is_finite() {
        hf.phase_g.clamp(-0.95, 0.95)
    } else {
        notes.bad_input = true;
        hf_def.phase_g
    };
    let max_opacity = if hf.max_opacity.is_finite() {
        hf.max_opacity.clamp(0.0, 1.0)
    } else {
        notes.bad_input = true;
        hf_def.max_opacity
    };
    ([albedo[0], albedo[1], albedo[2], density_raw.max(0.0)], [falloff, base_height, phase_g, max_opacity])
}

fn range_block(physical: bool, config: &RenderConfig) -> [f32; 4] {
    let shading = if physical { crate::ShadingModel::Physical } else { crate::ShadingModel::Stylised };
    [config.primary_range(shading), 32.0, config.effective_sun_shadow_reach(), 0.0]
}

fn probe_block(physical: bool) -> ([f32; 4], [u32; 4]) {
    if physical {
        (
            [
                crate::probes::PROBE_SCALE,
                crate::probes::PROBE_HYSTERESIS,
                crate::probes::PROBE_VIS_SOFTNESS,
                crate::probes::PROBE_TOP_CELLS,
            ],
            [0; 4],
        )
    } else {
        ([0.0; 4], [0; 4])
    }
}

fn mode_block(scene: &FrameScene<'_>, physical: bool, config: &RenderConfig) -> [u32; 4] {
    if !physical {
        return [0, 0, 0, 0];
    }
    let mut y = 1u32;
    if config.denoise == crate::Denoise::Raw {
        y |= 2;
    }
    if scene.sky.enabled {
        y |= 4;
    }
    [0, y, 1, config.physical_feature_bits()]
}

fn ground_block() -> [f32; 4] {
    [0.0; 4]
}

/// Build every block of [`EnvUniforms`] for one frame, computing the sky SH itself.
/// For `ExposureMode::Auto`, returns a placeholder exposure block at [`DEFAULT_PHYSICAL_EV100`];
/// the GPU supplies the real block.
pub fn build_env_uniforms(
    scene: &FrameScene<'_>,
    config: &RenderConfig,
    physical: bool,
    prev_exposure: Option<f32>,
) -> EnvUniforms {
    build_env_uniforms_with(scene, config, physical, prev_exposure, None, &mut EnvNotes::default())
}

/// Build [`EnvUniforms`] using an optional precomputed `sky_sh`, recording any warnings in `notes`.
#[doc(hidden)]
pub fn build_env_uniforms_with(
    scene: &FrameScene<'_>,
    config: &RenderConfig,
    physical: bool,
    prev_exposure: Option<f32>,
    sky_sh: Option<&[[f32; 4]; 9]>,
    notes: &mut EnvNotes,
) -> EnvUniforms {
    let exposure = exposure_block(scene, physical, prev_exposure, notes);
    let (sun_dir_radius, sun_radiance) = sun_block(&scene.sky, notes);
    let sky_sh = sky_block(&scene.sky, sky_sh, notes);
    let (fog, fog_height) = fog_block(scene, physical, notes);
    let ranges = range_block(physical, config);
    let (probe, probe_grid) = probe_block(physical);
    let flags = mode_block(scene, physical, config);
    let ground = ground_block();
    EnvUniforms {
        exposure,
        sun_dir_radius,
        sun_radiance,
        sky_sh,
        fog,
        fog_height,
        ranges,
        probe,
        probe_grid,
        flags,
        ground,
        reserved: [[0.0; 4]; 13],
    }
}

fn sky_all_finite(s: &SkySettings) -> bool {
    s.zenith_color.iter().all(|v| v.is_finite())
        && s.horizon_color.iter().all(|v| v.is_finite())
        && s.sun_dir.iter().all(|v| v.is_finite())
        && s.sun_color.iter().all(|v| v.is_finite())
        && s.sun_intensity.is_finite()
        && s.sun_illuminance_lux.is_finite()
        && s.sun_angular_radius.is_finite()
        && s.moon.dir.iter().chain(&s.moon.color).all(|v| v.is_finite())
        && s.moon.illuminance_lux.is_finite()
        && s.moon.angular_radius.is_finite()
        && s.night.airglow_lux.is_finite()
        && s.night.stars.is_finite()
        && s.night.star_yaw.is_finite()
        && s.clouds.drift.iter().all(|v| v.is_finite())
        && s.clouds.coverage.is_finite()
        && s.clouds.opacity.is_finite()
        && s.clouds.scale.is_finite()
        && s.clouds.softness.is_finite()
}

/// The part of `sky` that `manifold_core::physical_sky_notes` reads (every other field at its
/// default, and the values it only compares with zero or with their default reduced to that), so
/// the notes check is not run again while a game animates the rest.
pub(crate) fn sky_notes_inputs(sky: &SkySettings) -> SkySettings {
    use manifold_core::world::{CloudLayer, HeightFog, MoonSettings, NightSky};
    let def = SkySettings::default();
    let flag = |on: bool| if on { 1.0 } else { 0.0 };
    SkySettings {
        enabled: sky.enabled,
        zenith_color: sky.zenith_color,
        horizon_color: sky.horizon_color,
        sun_color: sky.sun_color,
        sun_intensity: sky.sun_intensity,
        sun_illuminance_lux: flag(sky.sun_illuminance_lux == def.sun_illuminance_lux),
        model: sky.model,
        height_fog: HeightFog { albedo: sky.height_fog.albedo, ..HeightFog::default() },
        moon: MoonSettings { enabled: sky.moon.enabled, ..MoonSettings::default() },
        night: NightSky {
            airglow_lux: flag(sky.night.airglow_lux > 0.0),
            stars: flag(sky.night.stars > 0.0),
            ..NightSky::default()
        },
        clouds: CloudLayer { coverage: flag(sky.clouds.coverage > 0.0), ..CloudLayer::default() },
        ..def
    }
}

pub(crate) struct EnvState {
    buf: wgpu::Buffer,
    prev_exposure: Option<f32>,
    sky_cache: Option<(SkySettings, [[f32; 4]; 9])>,
    // Physical sky state (R21b).
    pub(crate) sky: crate::environment::SkyCache,
    warned_fixed_physical: bool,
    warned_bad_input: bool,
    /// Stylised-only sky and fog values physical shading ignored (issue #104): the first note of
    /// each kind, printed once.
    sky_notes: Vec<String>,
    /// The kind of each entry of `sky_notes`.
    sky_note_kinds: Vec<manifold_core::SkyNoteKind>,
    /// The settings `sky_notes` was last checked for.
    sky_notes_key: Option<(SkySettings, [u32; 4])>,
    pub(crate) post_tracker: crate::exposure::PostTracker,
}

impl EnvState {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let size = std::mem::size_of::<EnvUniforms>() as u64;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manifold-env-uniforms"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let zero = EnvUniforms::zeroed();
        queue.write_buffer(&buf, 0, bytemuck::bytes_of(&zero));
        Self {
            buf,
            prev_exposure: None,
            sky_cache: None,
            sky: crate::environment::SkyCache::default(),
            warned_fixed_physical: false,
            warned_bad_input: false,
            sky_notes: Vec::new(),
            sky_note_kinds: Vec::new(),
            sky_notes_key: None,
            post_tracker: crate::exposure::PostTracker::default(),
        }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// The pre-exposure `P` (`exposure.x`) written by the most recent [`Self::write_frame`] call.
    pub(crate) fn last_exposure(&self) -> f32 {
        self.prev_exposure.unwrap_or(1.0)
    }

    /// Every note about stylised-only settings ignored by physical shading printed so far.
    pub(crate) fn sky_notes(&self) -> &[String] {
        &self.sky_notes
    }

    /// Print and remember the stylised-only sky and fog values this physical frame ignores, one
    /// note per [`manifold_core::SkyNoteKind`] (the first value met), so a game that animates
    /// `sun_intensity` or `fog_color` gets one note, not one per value. The check runs only when the
    /// settings it reads change, not when a game animates the sun, the moon, the clouds' drift,
    /// the stars or the lux.
    fn note_ignored_stylised(&mut self, scene: &FrameScene<'_>) {
        let read = sky_notes_inputs(&scene.sky);
        let fog = [
            scene.fog_color[0].to_bits(),
            scene.fog_color[1].to_bits(),
            scene.fog_color[2].to_bits(),
            u32::from(scene.fog_density > 0.0),
        ];
        if self.sky_notes_key.as_ref().is_some_and(|(s, f)| *s == read && *f == fog) {
            return;
        }
        self.sky_notes_key = Some((read, fog));
        for (kind, note) in manifold_core::physical_sky_notes_by_kind(&scene.sky, scene.fog_color, scene.fog_density) {
            if !self.sky_note_kinds.contains(&kind) {
                eprintln!("manifold-render: note: {note} (noted once)");
                self.sky_note_kinds.push(kind);
                self.sky_notes.push(note);
            }
        }
    }

    pub(crate) fn write_frame(
        &mut self,
        queue: &wgpu::Queue,
        scene: &FrameScene<'_>,
        config: &RenderConfig,
        physical: bool,
        reset: bool,
    ) {
        let auto = self.post_tracker.begin_frame(&scene.post, physical, scene.reset_history);
        let mut notes = EnvNotes::default();
        let cached_sh = if !scene.sky.enabled {
            Some([[0.0f32; 4]; 9])
        } else if let Some((ref cached_sky, sh)) = self.sky_cache
            && *cached_sky == scene.sky
        {
            Some(sh)
        } else {
            None
        };
        let prev = if reset { None } else { self.prev_exposure };
        let mut env = build_env_uniforms_with(scene, config, physical, prev, cached_sh.as_ref(), &mut notes);
        if cached_sh.is_none() && scene.sky.enabled && sky_all_finite(&scene.sky) {
            self.sky_cache = Some((scene.sky, env.sky_sh));
        }
        self.sky.apply(&mut env, &scene.sky, physical);
        if physical {
            self.note_ignored_stylised(scene);
        }

        if notes.fixed_in_physical && !self.warned_fixed_physical {
            self.warned_fixed_physical = true;
            eprintln!(
                "manifold-render: physical shading with ExposureMode::Fixed exposes at EV100 9, a lit \
                 interior (daylight is about EV100 15): pass PostEffectsState::for_physical() for \
                 automatic exposure, or set exposure_mode to Manual {{ ev100 }} (warned once)"
            );
        }
        if notes.bad_input && !self.warned_bad_input {
            self.warned_bad_input = true;
            eprintln!(
                "manifold-render: warning: non-finite sky, fog, or exposure input replaced with default in EnvUniforms (warned once)"
            );
        }

        // Auto exposure owns bytes 0..16 on the GPU after its first frame.
        match auto {
            Some(f) => {
                let p0 = ev100_to_exposure(f.seed_ev100);
                env.exposure = [p0, f.seed_ev100, p0, 1.0];
            }
            None if physical => self.post_tracker.note_cpu_ev100(env.exposure[1]),
            None => {}
        }

        let bytes = bytemuck::bytes_of(&env);
        if auto.is_none_or(|f| f.entered) {
            queue.write_buffer(&self.buf, 0, &bytes[..16]);
        }
        queue.write_buffer(&self.buf, 16, &bytes[16..]);
        self.prev_exposure = Some(env.exposure[0]);
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-env-uniforms", self.buf.size())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::view::PostEffectsState;
    use manifold_core::world::SkyModel;

    #[test]
    fn manual_exposure_overflow_resets_both_exposure_and_ev100() {
        let cfg = RenderConfig::default();
        for extreme in [200.0_f32, -200.0_f32] {
            let scene = FrameScene {
                post: PostEffectsState {
                    exposure_mode: ExposureMode::Manual { ev100: extreme },
                    ..PostEffectsState::default()
                },
                ..FrameScene::default()
            };
            let mut notes = EnvNotes::default();
            let env = build_env_uniforms_with(&scene, &cfg, true, None, None, &mut notes);
            assert!(notes.bad_input, "expected bad_input for ev100={extreme}");
            assert_eq!(env.exposure[0], ev100_to_exposure(DEFAULT_PHYSICAL_EV100));
            assert_eq!(env.exposure[1], DEFAULT_PHYSICAL_EV100);
            assert!(env.exposure.iter().all(|v| v.is_finite()) && env.exposure[0] > 0.0);
        }
    }

    #[test]
    fn gradient_sky_clamps_tiny_sun_angular_radius() {
        let cfg = RenderConfig::default();
        let scene = FrameScene {
            sky: SkySettings {
                enabled: true,
                model: SkyModel::Gradient,
                sun_angular_radius: 1.0e-18,
                ..SkySettings::default()
            },
            ..FrameScene::default()
        };
        let mut notes = EnvNotes::default();
        let env = build_env_uniforms_with(&scene, &cfg, true, None, None, &mut notes);
        assert_eq!(env.sun_dir_radius[3], 1.0e-4);
        assert!(env.sun_radiance.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(env.sun_radiance[0] > 0.0 && env.sun_radiance[1] > 0.0 && env.sun_radiance[2] > 0.0);
    }
}
