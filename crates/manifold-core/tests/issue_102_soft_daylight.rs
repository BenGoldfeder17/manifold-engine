//! Issue 102: the default sun is unchanged (saved looks depend on it) and
//! `SkySettings::soft_daylight` is the softer setting.

use manifold_core::SkySettings;

#[test]
fn soft_daylight_is_a_weaker_sun_under_a_brighter_sky() {
    let def = SkySettings::default();
    assert_eq!(def.sun_intensity, 2.6, "the default sun did not move");
    assert!(!def.enabled);

    let soft = SkySettings::soft_daylight();
    assert!(soft.enabled);
    assert_eq!(soft.sun_intensity, 1.8);
    for ch in 0..3 {
        assert!(soft.zenith_color[ch] > def.zenith_color[ch], "zenith channel {ch}");
        assert!(soft.horizon_color[ch] > def.horizon_color[ch], "horizon channel {ch}");
    }
    // Everything else is the default: the sun's direction and colour and the physical settings.
    let rest = SkySettings {
        enabled: def.enabled,
        zenith_color: def.zenith_color,
        horizon_color: def.horizon_color,
        sun_intensity: def.sun_intensity,
        ..soft
    };
    assert_eq!(rest, def);
}
