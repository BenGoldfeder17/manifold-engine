//! Night layers of the physical sky source (`SkyModel::Physical`): the sky lit by the moon, an
//! even airglow and a deterministic star field, added on the CPU to the sun's sky before the
//! backdrop composite. Primary sky pixels, reflections, fog in-scatter, probes and the SH all read
//! that one source, so they agree without any shader or uniform change.
//!
//! The moon as a *direct* light is chosen per frame in `SkyCache::apply` ([`moon_direct`]); the
//! renderer has one direct light, so the moon takes that slot only while the sun gives none.

use crate::atmosphere::{Atmosphere, PhysicalSun, VIEW_ALTITUDE_KM};
use crate::env_map::{EnvironmentMap, texel_solid_angle};
use manifold_core::Rng;
use manifold_core::world::{MoonSettings, NightSky, SkySettings};
use std::f32::consts::{PI, TAU};

/// Stars drawn over the whole sphere (about the number the eye sees to magnitude 6.5).
pub const STAR_COUNT: usize = 9000;
/// Illuminance of a magnitude 0 star, lux.
pub const STAR_MAG0_LUX: f32 = 2.5e-6;

/// The moon as the sky source sees it (sanitised).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MoonKey {
    pub dir: [f32; 3],
    pub lux: f32,
    pub color: [f32; 3],
}

/// Everything of the night layers that decides the content of the sky source (sanitised).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub(crate) struct NightKey {
    pub moon: Option<MoonKey>,
    pub airglow_lux: f32,
    pub stars: f32,
    pub star_yaw: f32,
    pub seed: u32,
}

fn unit(d: [f32; 3]) -> Option<[f32; 3]> {
    if !d.iter().all(|v| v.is_finite()) {
        return None;
    }
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len > 1.0e-12 && len.is_finite() { Some([d[0] / len, d[1] / len, d[2] / len]) } else { None }
}

fn non_negative(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

fn clean_color(c: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if c.iter().all(|v| v.is_finite()) { c.map(|v| v.clamp(0.0, 8.0)) } else { fallback }
}

/// The moon of `moon`, or `None` when it is off, dark or has no usable direction.
pub(crate) fn moon_key(moon: &MoonSettings) -> Option<MoonKey> {
    if !moon.enabled {
        return None;
    }
    let dir = unit(moon.dir)?;
    let lux = non_negative(moon.illuminance_lux);
    if lux <= 0.0 {
        return None;
    }
    Some(MoonKey { dir, lux, color: clean_color(moon.color, MoonSettings::default().color) })
}

impl NightKey {
    pub(crate) fn from_sky(sky: &SkySettings) -> Self {
        let NightSky { airglow_lux, stars, star_yaw, seed } = sky.night;
        let stars = non_negative(stars);
        Self {
            moon: moon_key(&sky.moon),
            airglow_lux: non_negative(airglow_lux),
            stars,
            // The yaw and seed only matter with stars: keep them out of the key otherwise.
            star_yaw: if stars > 0.0 && star_yaw.is_finite() { star_yaw } else { 0.0 },
            seed: if stars > 0.0 { seed } else { 0 },
        }
    }

    /// Whether any layer adds light (the source is then no longer a multiple of the sun's sky).
    pub(crate) fn active(&self) -> bool {
        self.moon.is_some() || self.airglow_lux > 0.0 || self.stars > 0.0
    }

    /// Whether a source built for `self` has to be rebuilt to show `live` (`cos_thresh` as for
    /// the sun: a moon that turned less than that keeps the built sky).
    pub(crate) fn needs_rebuild(&self, live: &NightKey, cos_thresh: f32) -> bool {
        let moon_changed = match (&self.moon, &live.moon) {
            (None, None) => false,
            (Some(a), Some(b)) => {
                a.lux.to_bits() != b.lux.to_bits()
                    || a.color.map(f32::to_bits) != b.color.map(f32::to_bits)
                    || a.dir[0] * b.dir[0] + a.dir[1] * b.dir[1] + a.dir[2] * b.dir[2] < cos_thresh
            }
            _ => true,
        };
        moon_changed
            || self.airglow_lux.to_bits() != live.airglow_lux.to_bits()
            || self.stars.to_bits() != live.stars.to_bits()
            || self.star_yaw.to_bits() != live.star_yaw.to_bits()
            || self.seed != live.seed
    }
}

/// The moon as the frame's direct light: its transmitted illuminance and disc radiance (like
/// [`Atmosphere::sun`], tinted by the moon's colour), or `None` when it is off or below the
/// horizon.
pub(crate) fn moon_direct(atm: &Atmosphere, moon: &MoonSettings) -> Option<(PhysicalSun, f32)> {
    let key = moon_key(moon)?;
    let radius = if moon.angular_radius.is_finite() {
        moon.angular_radius.clamp(1.0e-4, crate::environment::PHYSICAL_SUN_RADIUS_MAX)
    } else {
        0.0045
    };
    let mut s = atm.sun(key.dir, key.lux, radius);
    if s.illuminance_lux <= 0.0 {
        return None;
    }
    for c in 0..3 {
        s.illuminance_rgb[c] *= key.color[c];
        s.radiance[c] *= key.color[c];
    }
    s.illuminance_lux = 0.2126 * s.illuminance_rgb[0] + 0.7152 * s.illuminance_rgb[1] + 0.0722 * s.illuminance_rgb[2];
    (s.illuminance_lux > 0.0).then_some((s, radius))
}

/// One star: unit direction (before `star_yaw`), illuminance in lux and linear colour of unit
/// luminance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Star {
    pub dir: [f32; 3],
    pub lux: f32,
    pub color: [f32; 3],
}

/// The star field of `seed`: [`STAR_COUNT`] stars spread evenly over the sphere, with the real
/// sky's steep brightness distribution (three times as many stars per magnitude, from -1.5 to
/// 6.5) and colours from warm to blue-white. The same seed always gives the same stars.
pub fn star_field(seed: u32) -> Vec<Star> {
    let mut rng = Rng::new(0x5741_5253_0000_0000 ^ u64::from(seed));
    (0..STAR_COUNT)
        .map(|_| {
            let z = rng.range_f32(-1.0, 1.0);
            let phi = rng.range_f32(0.0, TAU);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let u = rng.f32().max(1.0e-6);
            let magnitude = (6.5 + u.log10() / 0.48).max(-1.5);
            let warm = rng.f32();
            let c = [0.78 + 0.34 * warm, 0.88 + 0.02 * warm, 1.08 - 0.42 * warm];
            let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            Star {
                dir: [r * phi.cos(), r * phi.sin(), z],
                lux: STAR_MAG0_LUX * 10.0f32.powf(-0.4 * magnitude),
                color: [c[0] / y, c[1] / y, c[2] / y],
            }
        })
        .collect()
}

/// Add the layers of `key` to the sun's sky `map` (cd/m2, upper half sky, lower half ground).
pub(crate) fn add_night_layers(map: &mut EnvironmentMap, atm: &Atmosphere, key: &NightKey) {
    if !key.active() {
        return;
    }
    let (w, h) = (map.width(), map.height());
    let (wu, hu) = (w as usize, h as usize);

    // The sky the moon lights: the same atmosphere, the moon's direction and illuminance.
    if let Some(moon) = key.moon {
        let lit = atm.sky_view(moon.dir, atm.toa_illuminance(moon.lux)).to_equirect(w, h);
        for (px, add) in map.texels_mut().iter_mut().zip(lit.texels()) {
            for c in 0..3 {
                px[c] += add[c] * moon.color[c];
            }
        }
    }

    // Airglow: an even dome of `airglow_lux / pi`, and the ground it lights below the horizon.
    if key.airglow_lux > 0.0 {
        let sky_l = key.airglow_lux / PI;
        let albedo = atm.params().ground_albedo;
        let texels = map.texels_mut();
        for y in 0..hu {
            let upper = (y as f32 + 0.5) / (h as f32) < 0.5;
            for px in &mut texels[y * wu..(y + 1) * wu] {
                for c in 0..3 {
                    px[c] += if upper { sky_l } else { sky_l * albedo[c] };
                }
            }
        }
    }

    // Stars: each is splatted over the four texels around it and dimmed by the atmosphere.
    if key.stars > 0.0 {
        let (sin_y, cos_y) = key.star_yaw.sin_cos();
        let texels = map.texels_mut();
        for star in star_field(key.seed) {
            let d = [
                star.dir[0] * cos_y - star.dir[1] * sin_y,
                star.dir[0] * sin_y + star.dir[1] * cos_y,
                star.dir[2],
            ];
            if d[2] <= 0.0 {
                continue;
            }
            let t = atm.transmittance(VIEW_ALTITUDE_KM, d[2]);
            let phi = d[1].atan2(d[0]);
            let raw_u = 0.5 - phi / TAU;
            let fx = (raw_u - raw_u.floor()) * (w as f32) - 0.5;
            let fy = (d[2].clamp(-1.0, 1.0).acos() / PI) * (h as f32) - 0.5;
            let (x0, y0) = (fx.floor(), fy.floor());
            let (tx, ty) = (fx - x0, fy - y0);
            for (dx, dy, weight) in [
                (0, 0, (1.0 - tx) * (1.0 - ty)),
                (1, 0, tx * (1.0 - ty)),
                (0, 1, (1.0 - tx) * ty),
                (1, 1, tx * ty),
            ] {
                let yi = (y0 as i64) + dy;
                if yi < 0 || yi >= (h as i64) / 2 {
                    continue;
                }
                let xi = ((x0 as i64) + dx).rem_euclid(w as i64) as usize;
                let omega = texel_solid_angle(yi as u32, w, h) as f32;
                if omega <= 0.0 {
                    continue;
                }
                let l = key.stars * star.lux * weight / omega;
                let px = &mut texels[(yi as usize) * wu + xi];
                for c in 0..3 {
                    px[c] += l * star.color[c] * t[c];
                }
            }
        }
    }
}
