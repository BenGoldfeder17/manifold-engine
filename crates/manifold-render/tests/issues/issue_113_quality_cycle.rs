//! Issue 113 follow-up: the named ray tiers, `medium` included, can be read back from a config
//! and cycled through (the settings menu's ray-quality button and F2 use this).

use manifold_render::{PhysicalOptions, RayQuality, RenderConfig};

fn named(name: &str) -> RenderConfig {
    let mut c = RenderConfig::default();
    assert!(c.set_quality_name(name), "{name}");
    c
}

#[test]
fn every_name_reads_back() {
    for name in ["off", "low", "medium", "high", "ultra"] {
        assert_eq!(named(name).quality_name(), Some(name));
    }
    assert_eq!(RenderConfig::default().quality_name(), Some("high"));
    // A mix of the game's own matches no name.
    let mix = RenderConfig {
        quality: RayQuality::Low,
        physical: PhysicalOptions { reflections: Some(true), ..PhysicalOptions::default() },
        ..RenderConfig::default()
    };
    assert_eq!(mix.quality_name(), None);
}

#[test]
fn cycling_walks_the_five_tiers_and_sets_the_middle_tiers_switch() {
    let mut c = named("off");
    let mut seen = Vec::new();
    for _ in 0..5 {
        c.cycle_quality_name();
        seen.push((c.quality_name().unwrap(), c.traces_reflections(), c.traces_near_field_gi()));
    }
    assert_eq!(
        seen,
        vec![
            ("low", false, false),
            ("medium", true, false),
            ("high", true, true),
            ("ultra", true, true),
            ("off", false, false),
        ]
    );

    // From `--quality medium`, the next tier is High with near-field GI back on.
    let mut c = named("medium");
    c.cycle_quality_name();
    assert_eq!((c.quality, c.physical.near_field_gi), (RayQuality::High, None));
    c.cycle_quality_name();
    assert_eq!((c.quality, c.physical.near_field_gi), (RayQuality::Ultra, None));

    // A custom mix steps to the tier after its quality, and the budgets are left alone.
    let mut c = RenderConfig {
        quality: RayQuality::High,
        physical: PhysicalOptions { reflections: Some(false), ..PhysicalOptions::performance() },
        ..RenderConfig::default()
    };
    c.cycle_quality_name();
    assert_eq!(c.quality_name(), Some("ultra"));
    assert_eq!(c.physical, PhysicalOptions { reflections: None, ..PhysicalOptions::performance() });
}
