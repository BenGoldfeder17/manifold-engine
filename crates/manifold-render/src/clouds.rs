//! Procedural cloud layer of the physical sky (`SkySettings::clouds`), baked on the CPU into the
//! sky source for the `Gradient` and `Physical` sky models.
//!
//! Because the clouds are part of the source map, primary sky pixels, reflections, fog
//! in-scatter, probes and the SH all see the same clouds, with no shader or uniform change. The
//! direct light is dimmed per frame by the cloud in front of it ([`light_shade`]).
//!
//! The layer is a flat sheet seen from below, projected like the stylised cloud layer
//! (`uv = d.xy / (d.z + 0.18) * 1.45`), with four octaves of value noise.

use crate::env_map::{EnvironmentMap, texel_solid_angle, uv_to_dir};
use manifold_core::world::CloudLayer;
use std::f32::consts::PI;

/// Reflectance of the cloud sheet.
pub const CLOUD_ALBEDO: f32 = 0.8;
/// Cloud-uv step the drift is rounded to for the baked layer: a slowly drifting layer rebuilds
/// the sky a few times a second, not every frame.
pub const CLOUD_DRIFT_QUANTUM: f32 = 1.0 / 512.0;

/// The layer as the sky source sees it (sanitised, drift rounded to [`CLOUD_DRIFT_QUANTUM`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CloudKey {
    pub coverage: f32,
    pub opacity: f32,
    pub scale: f32,
    pub softness: f32,
    pub drift_steps: [i32; 2],
    pub seed: u32,
}

fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

impl CloudKey {
    /// `None` when the layer draws nothing (no coverage or no opacity).
    pub(crate) fn from_layer(layer: &CloudLayer) -> Option<Self> {
        let def = CloudLayer::default();
        let coverage = finite_or(layer.coverage, 0.0).clamp(0.0, 1.0);
        let opacity = finite_or(layer.opacity, def.opacity).clamp(0.0, 1.0);
        if coverage <= 0.0 || opacity <= 0.0 {
            return None;
        }
        let step = |d: f32| (finite_or(d, 0.0).clamp(-1.0e6, 1.0e6) / CLOUD_DRIFT_QUANTUM).round() as i32;
        Some(Self {
            coverage,
            opacity,
            scale: finite_or(layer.scale, def.scale).clamp(0.05, 20.0),
            softness: finite_or(layer.softness, def.softness).clamp(0.005, 1.0),
            drift_steps: [step(layer.drift[0]), step(layer.drift[1])],
            seed: layer.seed,
        })
    }

    /// The drift the layer is baked at: the layer's drift rounded to whole `CLOUD_DRIFT_QUANTUM`
    /// steps. (The per-frame shade of the direct light, [`light_shade`], uses the unrounded drift.)
    fn drift(&self) -> [f32; 2] {
        [
            self.drift_steps[0] as f32 * CLOUD_DRIFT_QUANTUM,
            self.drift_steps[1] as f32 * CLOUD_DRIFT_QUANTUM,
        ]
    }
}

fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h =
        (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77) ^ seed.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

fn value_noise(p: [f32; 2], seed: u32) -> f32 {
    let (ix, iy) = (p[0].floor(), p[1].floor());
    let (fx, fy) = (p[0] - ix, p[1] - iy);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (x, y) = (ix as i32, iy as i32);
    let a = hash2(x, y, seed);
    let b = hash2(x.wrapping_add(1), y, seed);
    let c = hash2(x, y.wrapping_add(1), seed);
    let d = hash2(x.wrapping_add(1), y.wrapping_add(1), seed);
    let top = a + (b - a) * ux;
    let bot = c + (d - c) * ux;
    top + (bot - top) * uy
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn density_at(key: &CloudKey, drift: [f32; 2], d: [f32; 3]) -> f32 {
    if d[2] <= 0.04 {
        return 0.0;
    }
    let k = 1.45 * key.scale / (d[2] + 0.18);
    let uv = [d[0] * k + drift[0], d[1] * k + drift[1]];
    let n = value_noise(uv, key.seed) * 0.52
        + value_noise([uv[0] * 2.3 + 4.1, uv[1] * 2.3 + 1.7], key.seed ^ 0x1234_5678) * 0.26
        + value_noise([uv[0] * 5.1 + 9.2, uv[1] * 5.1 + 3.3], key.seed ^ 0x9ABC_DEF0) * 0.14
        + value_noise([uv[0] * 11.3 + 2.6, uv[1] * 11.3 + 7.9], key.seed ^ 0x0F1E_2D3C) * 0.08;
    // The noise sits in about 0.15..0.85: coverage 0 clears the sky, 1 closes it.
    let threshold = 0.90 - 0.85 * key.coverage;
    let half = 0.5 * key.softness;
    smoothstep(threshold - half, threshold + half, n) * smoothstep(0.04, 0.28, d[2])
}

/// How much cloud lies in unit direction `dir` (`0` clear to `1` solid; `0` at and below the
/// horizon and for a layer with no coverage). Deterministic for a layer's seed and drift.
pub fn cloud_density(layer: &CloudLayer, dir: [f32; 3]) -> f32 {
    if !dir.iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    let Some(key) = CloudKey::from_layer(layer) else {
        return 0.0;
    };
    let drift = [finite_or(layer.drift[0], 0.0), finite_or(layer.drift[1], 0.0)];
    density_at(&key, drift, dir)
}

/// Fraction of a direct light towards `dir` the layer lets through, `1 - opacity * density`
/// averaged over a disc about 2 degrees across (16 samples), evaluated at the layer's exact
/// drift so the scene darkens smoothly as a cloud passes. `1` when the layer does not shade
/// (`shade_sun` off, no coverage) or the light is below the horizon.
pub fn light_shade(layer: &CloudLayer, dir: [f32; 3]) -> f32 {
    if !layer.shade_sun || !dir.iter().all(|v| v.is_finite()) || dir[2] <= 0.0 {
        return 1.0;
    }
    let Some(key) = CloudKey::from_layer(layer) else {
        return 1.0;
    };
    let drift = [finite_or(layer.drift[0], 0.0), finite_or(layer.drift[1], 0.0)];
    // Two axes across the light direction.
    let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let t = normalize(cross(up, dir));
    let b = cross(dir, t);
    const RADIUS: f32 = 0.0175;
    let mut sum = 0.0;
    for i in 0..16 {
        // A fixed spiral over the disc.
        let r = RADIUS * ((i as f32 + 0.5) / 16.0).sqrt();
        let a = (i as f32) * 2.399_963;
        let (s, c) = a.sin_cos();
        let d = normalize([
            dir[0] + r * (c * t[0] + s * b[0]),
            dir[1] + r * (c * t[1] + s * b[1]),
            dir[2] + r * (c * t[2] + s * b[2]),
        ]);
        sum += density_at(&key, drift, d);
    }
    (1.0 - key.opacity * sum / 16.0).clamp(0.0, 1.0)
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1.0e-12 { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 1.0] }
}

/// The light that lights the cloud sheet: unit direction towards it and its illuminance per
/// channel (lux) at the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CloudLight {
    pub dir: [f32; 3],
    pub illuminance: [f32; 3],
}

/// Blend the layer `key` over the upper hemisphere of `map` (cd/m2). The cloud is lit by the
/// sky itself (the mean of the cloudless dome) and by `light`, brighter towards the light and
/// darker where it is thick; the lower hemisphere (the ground) is untouched.
pub(crate) fn apply_clouds(map: &mut EnvironmentMap, key: &CloudKey, light: Option<CloudLight>) {
    let (w, h) = (map.width(), map.height());
    let (wu, hu) = (w as usize, h as usize);

    // Light of the cloudless sky on the sheet: E / pi, the radiance of a white diffuse surface.
    let mut e_sky = [0.0f64; 3];
    for y in 0..hu / 2 {
        let cos_t = f64::from(uv_to_dir([0.5, (y as f32 + 0.5) / (h as f32)])[2].max(0.0));
        let weight = texel_solid_angle(y as u32, w, h) * cos_t;
        for px in &map.texels()[y * wu..(y + 1) * wu] {
            for c in 0..3 {
                e_sky[c] += f64::from(px[c]) * weight;
            }
        }
    }
    let ambient = e_sky.map(|e| (e / f64::from(PI)) as f32);
    let light = light.filter(|l| l.dir[2] > 0.0 && l.illuminance.iter().all(|v| v.is_finite()));
    let drift = key.drift();

    let texels = map.texels_mut();
    for y in 0..hu / 2 {
        let v = (y as f32 + 0.5) / (h as f32);
        for x in 0..wu {
            let d = uv_to_dir([(x as f32 + 0.5) / (w as f32), v]);
            let density = density_at(key, drift, d);
            if density <= 0.0 {
                continue;
            }
            // Thick cloud is darker underneath: it hides half the sky's light and passes 30 % of
            // the direct light.
            let mut cloud = ambient.map(|v| v * (1.0 - 0.5 * density));
            if let Some(l) = light {
                let cos = d[0] * l.dir[0] + d[1] * l.dir[1] + d[2] * l.dir[2];
                // The sheet is lit like a horizontal surface, with a floor for the side light a
                // low sun gives real clouds. Henyey-Greenstein (g = 0.6) relative to isotropic,
                // capped, puts a bright rim round the light and dims the far side.
                let on_sheet = 0.25 + 0.75 * l.dir[2];
                let g = 0.6f32;
                let hg = (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos).max(1.0e-4).powf(1.5);
                let through = on_sheet * (1.0 - 0.7 * density) * (0.6 + 0.4 * hg.min(3.0));
                for c in 0..3 {
                    cloud[c] += l.illuminance[c] / PI * through;
                }
            }
            let a = density * key.opacity;
            let px = &mut texels[y * wu + x];
            for c in 0..3 {
                let lit = (CLOUD_ALBEDO * cloud[c]).max(0.0);
                px[c] += (lit - px[c]) * a;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(coverage: f32) -> CloudLayer {
        CloudLayer { coverage, ..CloudLayer::default() }
    }

    fn dir(el_deg: f32, az_deg: f32) -> [f32; 3] {
        let (el, az) = (el_deg.to_radians(), az_deg.to_radians());
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    }

    fn mean_density(l: &CloudLayer) -> f32 {
        let mut sum = 0.0;
        let mut n = 0;
        for el in (20..90).step_by(2) {
            for az in (0..360).step_by(3) {
                let d = cloud_density(l, dir(el as f32, az as f32));
                assert!((0.0..=1.0).contains(&d));
                sum += d;
                n += 1;
            }
        }
        sum / (n as f32)
    }

    #[test]
    fn no_coverage_is_no_cloud() {
        assert_eq!(CloudLayer::default().coverage, 0.0, "clouds are off by default");
        assert!(CloudKey::from_layer(&CloudLayer::default()).is_none());
        assert!(CloudKey::from_layer(&CloudLayer { coverage: 0.7, opacity: 0.0, ..CloudLayer::default() }).is_none());
        assert_eq!(mean_density(&layer(0.0)), 0.0);
        assert_eq!(light_shade(&layer(0.0), dir(40.0, 10.0)), 1.0);
    }

    #[test]
    fn coverage_fills_the_sky_monotonically() {
        let means: Vec<f32> = [0.1f32, 0.3, 0.5, 0.7, 0.9, 1.0].iter().map(|c| mean_density(&layer(*c))).collect();
        for pair in means.windows(2) {
            assert!(pair[1] > pair[0], "more coverage, more cloud: {means:?}");
        }
        assert!(means[0] < 0.05, "0.1 is a few clouds: {means:?}");
        assert!(means[2] > 0.25 && means[2] < 0.75, "0.5 is about half the sky: {means:?}");
        assert!(means[5] > 0.97, "1.0 is overcast: {means:?}");
    }

    #[test]
    fn density_is_deterministic_and_seeded() {
        let a = CloudLayer { coverage: 0.5, seed: 3, ..CloudLayer::default() };
        let b = CloudLayer { coverage: 0.5, seed: 4, ..CloudLayer::default() };
        let mut differ = 0;
        for az in (0..360).step_by(5) {
            let d = dir(50.0, az as f32);
            assert_eq!(cloud_density(&a, d), cloud_density(&a, d));
            if (cloud_density(&a, d) - cloud_density(&b, d)).abs() > 0.05 {
                differ += 1;
            }
        }
        assert!(differ > 10, "another seed is another sky ({differ} of 72 samples differ)");
    }

    #[test]
    fn horizon_and_bad_input_are_clear() {
        let l = layer(1.0);
        assert_eq!(cloud_density(&l, dir(0.0, 0.0)), 0.0);
        assert_eq!(cloud_density(&l, dir(-30.0, 0.0)), 0.0);
        assert_eq!(cloud_density(&l, [f32::NAN, 0.0, 1.0]), 0.0);
        let bad =
            CloudLayer { coverage: f32::NAN, scale: f32::INFINITY, drift: [f32::NAN; 2], ..CloudLayer::default() };
        assert_eq!(cloud_density(&bad, dir(60.0, 0.0)), 0.0);
        let odd =
            CloudLayer { coverage: 0.6, scale: f32::NAN, softness: -1.0, drift: [f32::INFINITY, 0.0], ..layer(0.6) };
        for az in 0..36 {
            let d = cloud_density(&odd, dir(45.0, 10.0 * az as f32));
            assert!(d.is_finite() && (0.0..=1.0).contains(&d));
        }
        assert_eq!(light_shade(&l, dir(-5.0, 0.0)), 1.0, "a light below the horizon is not shaded");
        assert_eq!(light_shade(&CloudLayer { shade_sun: false, ..l }, dir(60.0, 0.0)), 1.0);
    }

    #[test]
    fn clouds_change_only_the_upper_hemisphere_and_stay_finite() {
        let base = EnvironmentMap::new(64, 32, vec![[100.0, 150.0, 300.0]; 64 * 32]).unwrap();
        let key = CloudKey::from_layer(&layer(0.6)).unwrap();
        let mut clouded = base.clone();
        apply_clouds(
            &mut clouded,
            &key,
            Some(CloudLight { dir: dir(40.0, 20.0), illuminance: [90_000.0, 85_000.0, 70_000.0] }),
        );
        let half = 64 * 16;
        assert_eq!(&clouded.texels()[half..], &base.texels()[half..], "the ground half is untouched");
        assert_ne!(&clouded.texels()[..half], &base.texels()[..half]);
        assert!(clouded.texels().iter().all(|t| t.iter().all(|v| v.is_finite() && *v >= 0.0)));
        // Sunlit cloud is brighter than the blue sky it covers.
        assert!(clouded.max_value() > 2_000.0, "{}", clouded.max_value());

        // Without a light the cloud is lit by the sky alone: darker than the sky it hides.
        let mut unlit = base.clone();
        apply_clouds(&mut unlit, &key, None);
        assert!(unlit.max_value() <= 300.0);
        assert!(unlit.texels()[..half].iter().any(|t| t[2] < 290.0));
    }

    #[test]
    fn light_shade_follows_the_cloud_in_front_of_the_light() {
        let l = layer(0.5);
        let mut lo = 1.0f32;
        let mut hi = 0.0f32;
        for az in 0..360 {
            let d = dir(55.0, az as f32);
            let s = light_shade(&l, d);
            assert!((0.0..=1.0).contains(&s));
            // The shade is the cloud in front of the light.
            let dens = cloud_density(&l, d);
            if dens > 0.95 {
                assert!(s < 0.35, "solid cloud (density {dens}) shades the light: {s}");
            }
            if dens == 0.0 && s == 1.0 {
                hi = 1.0;
            }
            lo = lo.min(s);
        }
        assert!(lo < 1.0 - 0.8 * l.opacity, "somewhere a cloud covers the light: {lo}");
        assert_eq!(hi, 1.0, "somewhere the light is clear");
        // Overcast: every direction is shaded by the opacity.
        let over = layer(1.0);
        let s = light_shade(&over, dir(60.0, 30.0));
        assert!((s - (1.0 - over.opacity)).abs() < 0.02, "{s}");
    }
}
