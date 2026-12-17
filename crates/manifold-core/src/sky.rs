//! Physical-sky helpers that sit beside [`SkySettings`]: which settings each shading model reads,
//! the mapping from the stylised sun to lux, and the notes a renderer prints when a level's
//! stylised values would be silently ignored by physical shading.

use crate::world::{HeightFog, LevelMeta, SkyModel, SkySettings};
use serde::{Deserialize, Serialize};

/// A moon for `SkyModel::Physical` (physical shading only): a second light in the sky that
/// lights the atmosphere whenever it is up and takes over as the level's direct light (shadows,
/// disc, fog glow) when the sun has set.
///
/// The sun keeps its own `sun_dir` below the horizon, so twilight and moonlight coexist: do not
/// point `sun_dir` at the moon. The renderer has one direct light: while the sun is above the
/// horizon it is the sun, however bright the moon is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MoonSettings {
    /// Off by default: a level without a moon renders exactly as before.
    pub enabled: bool,
    /// Direction *towards* the moon in the root frame (normalised by the renderer).
    pub dir: [f32; 3],
    /// Illuminance at normal incidence with the moon overhead, in lux (default `0.25`, a full
    /// moon; a half moon is about `0.03`). The atmosphere dims and reddens it near the horizon.
    pub illuminance_lux: f32,
    /// Linear colour of the moonlight, applied to the light and to the sky it lights (default
    /// `[0.80, 0.86, 1.0]`, the cool cast moonlit scenes are usually given; `[1, 1, 1]` is the
    /// sun's own white).
    pub color: [f32; 3],
    /// Angular radius of the disc in radians (default `0.0045`, the real moon).
    pub angular_radius: f32,
}

impl Default for MoonSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            dir: [-0.4472136, -0.35777086, 0.8198916],
            illuminance_lux: SkySettings::FULL_MOON_LUX,
            color: [0.80, 0.86, 1.0],
            angular_radius: 0.0045,
        }
    }
}

/// What the `SkyModel::Physical` sky adds at night (physical shading only). Both parts are off by
/// default; the atmosphere alone is black once the sun is about 16 degrees down.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NightSky {
    /// Light of the night sky itself (airglow and unresolved starlight) on the ground, in lux:
    /// an even glow over the whole dome. `0` = off (default); a real moonless night is about
    /// `0.002`.
    pub airglow_lux: f32,
    /// Brightness of the stars: `0` = none (default), `1` = real stars (the brightest about
    /// `0.05 cd/m2` in the sky map), more for a showier sky. Stars are soft dots about a third
    /// of a degree across (the resolution of the sky map) and dim towards the horizon.
    pub stars: f32,
    /// Turn of the star field about `+z`, radians (a game may advance it slowly through the
    /// night; every change rebuilds the sky).
    pub star_yaw: f32,
    /// Seed of the star field.
    pub seed: u32,
}

/// A procedural cloud layer for the physical sky (physical shading, `Gradient` and `Physical` sky
/// models; stylised shading draws its own clouds and ignores this).
///
/// The clouds are baked into the sky map, so the sky, reflections, fog and indirect light all
/// show them, and the direct sun or moon dims as a cloud passes in front of it (`shade_sun`).
/// They are a flat sheet with no parallax, no finer than the sky map (about a fifth of a degree),
/// and they do not cast moving shadow patterns on the ground.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudLayer {
    /// How much of the sky is cloud: `0` = none (default; the sky is exactly the cloudless one),
    /// `0.5` = about half, `1` = overcast.
    pub coverage: f32,
    /// How solid the clouds are, `0..=1` (default `0.85`).
    pub opacity: f32,
    /// Size of the pattern: `1` (default) matches the stylised cloud layer, larger = smaller,
    /// more numerous clouds.
    pub scale: f32,
    /// Width of a cloud's edge, in the pattern's `0..1` noise range (default `0.15`; smaller =
    /// harder edges).
    pub softness: f32,
    /// Offset of the pattern in its own units; add a little each frame to drift the clouds
    /// (`0.005` per second is a slow day). The baked sky is rebuilt each time the offset has
    /// moved `1 / 512`, so a slow drift rebuilds a few times a second: with `SkyModel::Physical`
    /// in the background in a window, with `SkyModel::Gradient` (a smaller build) inside the
    /// frame.
    pub drift: [f32; 2],
    /// Seed of the pattern.
    pub seed: u32,
    /// Dim the direct sun or moon by the cloud in front of it (default `true`).
    pub shade_sun: bool,
}

impl Default for CloudLayer {
    fn default() -> Self {
        Self { coverage: 0.0, opacity: 0.85, scale: 1.0, softness: 0.15, drift: [0.0, 0.0], seed: 0, shade_sun: true }
    }
}

pub(crate) fn is_default_clouds(v: &CloudLayer) -> bool {
    *v == CloudLayer::default()
}

pub(crate) fn is_default_moon(v: &MoonSettings) -> bool {
    *v == MoonSettings::default()
}

pub(crate) fn is_default_night(v: &NightSky) -> bool {
    *v == NightSky::default()
}

impl SkySettings {
    /// Illuminance of the default sun, a clear noon (lux).
    pub const SUN_NOON_LUX: f32 = 100_000.0;
    /// Illuminance of an overcast day (lux).
    pub const OVERCAST_LUX: f32 = 10_000.0;
    /// Illuminance at the end of civil twilight, sun 6 degrees down (lux).
    pub const CIVIL_TWILIGHT_LUX: f32 = 3.4;
    /// Illuminance of a full moon high in a clear sky (lux).
    pub const FULL_MOON_LUX: f32 = 0.25;
    /// The stylised `sun_intensity` of a clear noon, which [`Self::lux_from_stylised`] maps onto
    /// [`Self::SUN_NOON_LUX`]: the default before it was softened to 2.0, and the value many
    /// shipped levels use.
    pub const NOON_SUN_INTENSITY: f32 = 2.6;
    /// The stylised `sun_intensity` of [`SkySettings::soft_daylight`]. Like
    /// [`Self::NOON_SUN_INTENSITY`] it is not reported by [`physical_sky_notes`]: the preset leaves
    /// the physical sun at its default on purpose.
    pub const SOFT_DAYLIGHT_SUN_INTENSITY: f32 = 1.8;

    /// The `sun_illuminance_lux` that matches a stylised `sun_intensity`: a clear-noon intensity
    /// ([`Self::NOON_SUN_INTENSITY`], `2.6`) is the default sun ([`Self::SUN_NOON_LUX`]) and the
    /// two scale together, so the softer default intensity `2.0` is about 77,000 lux and a dim
    /// stylised light of `0.02` about 770 lux. Negative and non-finite intensities give `0`.
    pub fn lux_from_stylised(sun_intensity: f32) -> f32 {
        if sun_intensity.is_finite() && sun_intensity > 0.0 {
            sun_intensity / Self::NOON_SUN_INTENSITY * Self::SUN_NOON_LUX
        } else {
            0.0
        }
    }

    /// These settings with the physical values derived from the stylised ones: the sun's
    /// illuminance from `sun_intensity` ([`Self::lux_from_stylised`]) and the fog's in-scatter
    /// tint from the hue of the stylised `fog_color` (sRGB; its brightness is not used, because
    /// physical fog is lit by the sky). A starting point for a level tuned for stylised shading,
    /// not a match of the two looks.
    pub fn with_physical_from_stylised(mut self, fog_color: [f32; 3]) -> Self {
        self.sun_illuminance_lux = Self::lux_from_stylised(self.sun_intensity);
        let lin = fog_color.map(|c| if c.is_finite() { c.clamp(0.0, 1.0).powf(2.2) } else { 0.0 });
        let peak = lin[0].max(lin[1]).max(lin[2]);
        if peak > 0.0 {
            self.height_fog.albedo = [lin[0] / peak, lin[1] / peak, lin[2] / peak];
        }
        self
    }
}

fn rgb_text(c: [f32; 3]) -> String {
    format!("[{}, {}, {}]", c[0], c[1], c[2])
}

/// Notes for a level rendered with physical shading: one message for each stylised-only value
/// that was changed from its default while the physical value that replaces it was left at its
/// default, which is the sign of a level tuned for stylised shading only. Empty for default
/// settings and for a level that sets the physical values as well.
///
/// `fog_color` and `fog_density` are the level's ([`LevelMeta`]) or the frame's. The renderer
/// prints one note of each [`SkyNoteKind`] (the first it meets) and keeps them in
/// `Renderer::sky_notes`; `manifold validate --physical` prints them for a level file. The suns of
/// the engine's own presets are not reported: the default, the clear noon
/// ([`SkySettings::NOON_SUN_INTENSITY`]) and [`SkySettings::soft_daylight`]'s
/// ([`SkySettings::SOFT_DAYLIGHT_SUN_INTENSITY`]).
pub fn physical_sky_notes(sky: &SkySettings, fog_color: [f32; 3], fog_density: f32) -> Vec<String> {
    physical_sky_notes_by_kind(sky, fog_color, fog_density).into_iter().map(|(_, note)| note).collect()
}

/// What a note of [`physical_sky_notes`] is about: one kind per stylised-only setting. The text of
/// a note names the value it found, so a game that animates that value would get a new text every
/// frame; a renderer prints one note per kind instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SkyNoteKind {
    /// `sky.sun_intensity` changed while `sky.sun_illuminance_lux` keeps its default.
    SunIntensity,
    /// `sky.sun_color` under `SkyModel::Physical` or `SkyModel::Map`.
    SunColor,
    /// `sky.zenith_color` or `sky.horizon_color` under `SkyModel::Physical` or `SkyModel::Map`.
    SkyColors,
    /// `sky.clouds` under `SkyModel::Map`.
    MapClouds,
    /// `sky.moon` or `sky.night` under a model other than `SkyModel::Physical`.
    MoonAndNight,
    /// The stylised `fog_color` while `sky.height_fog.albedo` keeps its default.
    FogColor,
}

/// [`physical_sky_notes`] with the [`SkyNoteKind`] of each note, in the same order.
pub fn physical_sky_notes_by_kind(
    sky: &SkySettings,
    fog_color: [f32; 3],
    fog_density: f32,
) -> Vec<(SkyNoteKind, String)> {
    let mut out = Vec::new();
    if !sky.enabled {
        return out;
    }
    let def = SkySettings::default();
    let lux_is_default = sky.sun_illuminance_lux == def.sun_illuminance_lux;
    // `Map` takes its sun from the map file, so the lux setting is not what lights the scene.
    // A clear-noon sun (`NOON_SUN_INTENSITY`, the default before #102 and the value many shipped
    // levels set) already matches the default lux, so it is not reported either, and neither is
    // the sun of `SkySettings::soft_daylight`, a stylised preset that keeps the default lux.
    let preset = sky.sun_intensity == SkySettings::NOON_SUN_INTENSITY
        || sky.sun_intensity == SkySettings::SOFT_DAYLIGHT_SUN_INTENSITY;
    if sky.sun_intensity != def.sun_intensity && !preset && lux_is_default && sky.model != SkyModel::Map {
        let lux = SkySettings::lux_from_stylised(sky.sun_intensity);
        let moon = if sky.sun_intensity.is_finite() && sky.sun_intensity < 0.5 {
            format!(
                "; if this light is a moon, a full moon is about {} lux (SkySettings::FULL_MOON_LUX)",
                SkySettings::FULL_MOON_LUX
            )
        } else {
            String::new()
        };
        // The gradient dome still draws its sun halo with `sun_intensity`; only the light ignores it.
        let use_text = if sky.model == SkyModel::Gradient {
            "only shapes the sun's halo in the SkyModel::Gradient dome under physical shading"
        } else {
            "is ignored by physical shading"
        };
        out.push((
            SkyNoteKind::SunIntensity,
            format!(
                "sky.sun_intensity = {} {use_text}: the sun's light stays at sun_illuminance_lux = {} \
             (clear noon). Set sun_illuminance_lux (SkySettings::lux_from_stylised({}) = {lux}){moon}",
                sky.sun_intensity, sky.sun_illuminance_lux, sky.sun_intensity
            ),
        ));
    }
    if sky.model != SkyModel::Gradient {
        let model = if sky.model == SkyModel::Physical { "SkyModel::Physical" } else { "SkyModel::Map" };
        if sky.sun_color != def.sun_color {
            out.push((
                SkyNoteKind::SunColor,
                format!(
                    "sky.sun_color = {} is ignored by {model}: the sun's colour comes from the {}",
                    rgb_text(sky.sun_color),
                    if sky.model == SkyModel::Physical {
                        "atmosphere (sun elevation and turbidity)"
                    } else {
                        "environment map"
                    }
                ),
            ));
        }
        if sky.zenith_color != def.zenith_color || sky.horizon_color != def.horizon_color {
            out.push((
                SkyNoteKind::SkyColors,
                format!(
                    "sky.zenith_color and sky.horizon_color are ignored by {model}: the sky comes from the {}",
                    if sky.model == SkyModel::Physical {
                        "atmosphere (sun_dir, sun_illuminance_lux, turbidity)"
                    } else {
                        "environment map"
                    }
                ),
            ));
        }
    }
    if sky.model == SkyModel::Map && sky.clouds.coverage > 0.0 {
        out.push((
            SkyNoteKind::MapClouds,
            "sky.clouds is ignored by SkyModel::Map: the clouds are those of the environment map".to_string(),
        ));
    }
    if sky.model != SkyModel::Physical && (sky.moon.enabled || sky.night.airglow_lux > 0.0 || sky.night.stars > 0.0) {
        out.push((
            SkyNoteKind::MoonAndNight,
            "sky.moon and sky.night are only used by SkyModel::Physical (set sky.model = \"physical\")".to_string(),
        ));
    }
    // A game that sets `height_fog.density` has set up its physical fog apart from the stylised
    // one (#119): its stylised `fog_color` is no surprise there, and there is nothing to note.
    let fog_on = fog_density.is_finite() && fog_density > 0.0 && sky.height_fog.density.is_none();
    if fog_on && fog_color != LevelMeta::default().fog_color && sky.height_fog.albedo == HeightFog::default().albedo {
        out.push((
            SkyNoteKind::FogColor,
            format!(
                "fog_color = {} is ignored by physical shading: fog scatters the sky's light, tinted by \
             sky.height_fog.albedo (SkySettings::with_physical_from_stylised(fog_color) sets it from the hue)",
                rgb_text(fog_color)
            ),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stylised_night() -> SkySettings {
        // A level tuned for stylised shading: a dim blue "moon" passed as the sun.
        SkySettings {
            enabled: true,
            sun_intensity: 0.12,
            sun_color: [0.6, 0.7, 1.0],
            zenith_color: [0.01, 0.02, 0.05],
            horizon_color: [0.03, 0.04, 0.08],
            ..SkySettings::default()
        }
    }

    #[test]
    fn default_and_disabled_settings_have_no_notes() {
        let def = LevelMeta::default();
        let on = SkySettings { enabled: true, ..SkySettings::default() };
        assert!(physical_sky_notes(&on, def.fog_color, def.fog_density).is_empty());
        assert!(physical_sky_notes(&stylised_night_disabled(), [0.5, 0.2, 0.1], 0.1).is_empty());
        // The old default sun (a clear noon, as the starter levels set it) matches the default lux.
        let noon = SkySettings { sun_intensity: SkySettings::NOON_SUN_INTENSITY, ..on };
        assert!(physical_sky_notes(&noon, def.fog_color, def.fog_density).is_empty());
    }

    fn stylised_night_disabled() -> SkySettings {
        SkySettings { enabled: false, ..stylised_night() }
    }

    #[test]
    fn a_dim_stylised_sun_at_default_lux_is_reported_with_the_mapping() {
        let notes = physical_sky_notes(&stylised_night(), LevelMeta::default().fog_color, 0.0);
        assert_eq!(notes.len(), 1, "gradient model uses the colours: {notes:?}");
        assert!(notes[0].contains("sun_intensity = 0.12"), "{}", notes[0]);
        assert!(notes[0].contains("100000"), "{}", notes[0]);
        assert!(notes[0].contains("full moon"), "{}", notes[0]);
        let lux = SkySettings::lux_from_stylised(0.12);
        assert!((lux - 4_615.385).abs() < 0.01, "{lux}");
        assert!(notes[0].contains(&format!("{lux}")), "{}", notes[0]);
    }

    #[test]
    fn the_sun_intensity_note_says_what_the_gradient_dome_still_uses_it_for() {
        let notes = physical_sky_notes(&stylised_night(), LevelMeta::default().fog_color, 0.0);
        assert!(notes[0].contains("sun's halo") && notes[0].contains("SkyModel::Gradient"), "{}", notes[0]);
        assert!(!notes[0].contains("is ignored"), "{}", notes[0]);
        let physical = SkySettings { model: SkyModel::Physical, ..stylised_night() };
        let notes = physical_sky_notes(&physical, LevelMeta::default().fog_color, 0.0);
        assert!(notes[0].contains("sun_intensity = 0.12 is ignored by physical shading"), "{}", notes[0]);
    }

    #[test]
    fn physical_model_reports_the_ignored_colours() {
        let sky = SkySettings { model: SkyModel::Physical, ..stylised_night() };
        let notes = physical_sky_notes(&sky, [0.2, 0.1, 0.4], 0.03);
        assert_eq!(notes.len(), 4, "{notes:?}");
        assert!(notes[1].contains("sun_color") && notes[1].contains("SkyModel::Physical"));
        assert!(notes[2].contains("zenith_color"));
        assert!(notes[3].contains("fog_color = [0.2, 0.1, 0.4]") && notes[3].contains("height_fog.albedo"));
        // No fog, no fog note.
        assert_eq!(physical_sky_notes(&sky, [0.2, 0.1, 0.4], 0.0).len(), 3);
    }

    #[test]
    fn a_level_that_sets_the_physical_values_has_no_notes() {
        let sky =
            SkySettings { model: SkyModel::Gradient, ..stylised_night() }.with_physical_from_stylised([0.2, 0.1, 0.4]);
        assert!((sky.sun_illuminance_lux - 4_615.385).abs() < 0.01);
        let a = sky.height_fog.albedo;
        assert_eq!(a[2], 1.0, "the strongest channel of the fog hue is 1: {a:?}");
        assert!(a[0] > a[1] && a[1] > 0.0 && a[0] < 1.0, "{a:?}");
        assert!(physical_sky_notes(&sky, [0.2, 0.1, 0.4], 0.03).is_empty());
    }

    #[test]
    fn a_moon_outside_the_physical_sky_model_is_reported() {
        let mut sky = SkySettings { enabled: true, ..SkySettings::default() };
        sky.moon.enabled = true;
        let notes = physical_sky_notes(&sky, LevelMeta::default().fog_color, 0.0);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("sky.moon") && notes[0].contains("SkyModel::Physical"));
        sky.model = SkyModel::Physical;
        assert!(physical_sky_notes(&sky, LevelMeta::default().fog_color, 0.0).is_empty());
    }

    #[test]
    fn lux_from_stylised_maps_the_noon_sun_onto_the_default_lux() {
        assert_eq!(SkySettings::lux_from_stylised(SkySettings::NOON_SUN_INTENSITY), SkySettings::SUN_NOON_LUX);
        assert_eq!(SkySettings::default().sun_illuminance_lux, SkySettings::SUN_NOON_LUX);
        // The softer default stylised sun (2.0, #102) is a little under a clear noon.
        let def = SkySettings::lux_from_stylised(SkySettings::default().sun_intensity);
        assert!((def - 76_923.08).abs() < 0.1, "{def}");
        assert_eq!(SkySettings::lux_from_stylised(1.3), 50_000.0);
        assert_eq!(SkySettings::lux_from_stylised(0.0), 0.0);
        assert_eq!(SkySettings::lux_from_stylised(-1.0), 0.0);
        assert_eq!(SkySettings::lux_from_stylised(f32::NAN), 0.0);
    }
}
