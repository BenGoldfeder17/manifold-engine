//! Where #102 (a softer default sun and `SkySettings::soft_daylight`) meets #104 (notes for
//! stylised-only sky values under physical shading): the engine's own presets are not reported as
//! "tuned for stylised shading only", and every note carries the kind of setting it is about, so
//! a renderer can print one per kind while a game animates the value.

use manifold_core::world::LevelMeta;
use manifold_core::{SkyModel, SkyNoteKind, SkySettings, physical_sky_notes, physical_sky_notes_by_kind};

#[test]
fn the_soft_daylight_preset_has_no_notes() {
    let fog = LevelMeta::default();
    let soft = SkySettings::soft_daylight();
    assert_eq!(soft.sun_intensity, SkySettings::SOFT_DAYLIGHT_SUN_INTENSITY);
    assert_eq!(soft.model, SkyModel::Gradient);
    assert!(physical_sky_notes(&soft, fog.fog_color, fog.fog_density).is_empty(), "{soft:?}");
    assert!(physical_sky_notes(&soft, fog.fog_color, 0.05).is_empty());

    // The other presets stay quiet too.
    let on = SkySettings { enabled: true, ..SkySettings::default() };
    let noon = SkySettings { sun_intensity: SkySettings::NOON_SUN_INTENSITY, ..on };
    for sky in [on, noon] {
        assert!(physical_sky_notes(&sky, fog.fog_color, fog.fog_density).is_empty(), "{sky:?}");
    }
}

#[test]
fn other_stylised_suns_are_still_reported() {
    let fog = LevelMeta::default();
    for sun in [1.7, 1.9, 0.12, 3.0] {
        let sky = SkySettings { sun_intensity: sun, ..SkySettings::soft_daylight() };
        let notes = physical_sky_notes_by_kind(&sky, fog.fog_color, fog.fog_density);
        assert_eq!(notes.len(), 1, "{sun}: {notes:?}");
        assert_eq!(notes[0].0, SkyNoteKind::SunIntensity);
        assert!(notes[0].1.contains(&format!("sky.sun_intensity = {sun} ")), "{}", notes[0].1);
    }
    // With its own lux the preset sun is answered either way.
    let tuned = SkySettings { sun_illuminance_lux: 60_000.0, ..SkySettings::soft_daylight() };
    assert!(physical_sky_notes(&tuned, fog.fog_color, fog.fog_density).is_empty());
}

#[test]
fn the_preset_under_the_physical_model_notes_only_its_ignored_sky_colours() {
    let fog = LevelMeta::default();
    let sky = SkySettings { model: SkyModel::Physical, ..SkySettings::soft_daylight() };
    let kinds: Vec<SkyNoteKind> =
        physical_sky_notes_by_kind(&sky, fog.fog_color, fog.fog_density).into_iter().map(|(k, _)| k).collect();
    assert_eq!(kinds, vec![SkyNoteKind::SkyColors]);
}

#[test]
fn every_note_has_its_own_kind_in_the_order_of_the_plain_list() {
    let mut sky = SkySettings {
        enabled: true,
        model: SkyModel::Map,
        sun_intensity: 0.12,
        sun_color: [0.6, 0.7, 1.0],
        zenith_color: [0.01, 0.02, 0.05],
        ..SkySettings::default()
    };
    sky.clouds.coverage = 0.5;
    sky.moon.enabled = true;
    let fog_color = [0.2, 0.1, 0.4];
    let by_kind = physical_sky_notes_by_kind(&sky, fog_color, 0.02);
    let plain = physical_sky_notes(&sky, fog_color, 0.02);
    assert_eq!(by_kind.iter().map(|(_, n)| n.clone()).collect::<Vec<_>>(), plain);
    let kinds: Vec<SkyNoteKind> = by_kind.iter().map(|(k, _)| *k).collect();
    // `Map` takes its sun from the map, so `sun_intensity` is not reported there.
    assert_eq!(
        kinds,
        vec![
            SkyNoteKind::SunColor,
            SkyNoteKind::SkyColors,
            SkyNoteKind::MapClouds,
            SkyNoteKind::MoonAndNight,
            SkyNoteKind::FogColor
        ]
    );

    let gradient = SkySettings { model: SkyModel::Gradient, ..sky };
    let kinds: Vec<SkyNoteKind> =
        physical_sky_notes_by_kind(&gradient, fog_color, 0.02).into_iter().map(|(k, _)| k).collect();
    assert_eq!(kinds, vec![SkyNoteKind::SunIntensity, SkyNoteKind::MoonAndNight, SkyNoteKind::FogColor]);
}

/// #119: a game that supports both shading models sets the stylised fog (`fog_density`,
/// `fog_color`) and its own physical fog (`height_fog.density`); the physical frames then have
/// nothing to be told about `fog_color`, whether the physical fog is on or off.
#[test]
fn a_game_that_set_its_physical_fog_is_not_told_fog_color_is_ignored() {
    let fog_color = [0.2, 0.1, 0.4];
    let mut sky = SkySettings { enabled: true, ..SkySettings::default() };
    let kinds = |sky: &SkySettings| {
        physical_sky_notes_by_kind(sky, fog_color, 0.03).into_iter().map(|(k, _)| k).collect::<Vec<_>>()
    };
    // Not configured: the physical fog follows `fog_density`, so the colour is worth a note.
    assert_eq!(kinds(&sky), vec![SkyNoteKind::FogColor]);
    // Configured, off or on: no note.
    for density in [0.0, 0.02] {
        sky.height_fog.density = Some(density);
        assert!(kinds(&sky).is_empty(), "height_fog.density = {density}: {:?}", kinds(&sky));
    }
}
