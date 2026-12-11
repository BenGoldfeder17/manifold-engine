//! `QualityPreset::from_name` (issue 72): the names `--preset` accepts, case-insensitive, and
//! `None` for anything else.

use manifold_upscale::QualityPreset;

#[test]
fn every_preset_name_parses() {
    let cases = [
        ("native", QualityPreset::NativeAA),
        ("dlaa", QualityPreset::NativeAA),
        ("quality", QualityPreset::Quality),
        ("balanced", QualityPreset::Balanced),
        ("performance", QualityPreset::Performance),
        ("ultra", QualityPreset::UltraPerformance),
        ("ultra_performance", QualityPreset::UltraPerformance),
    ];
    for (name, want) in cases {
        assert_eq!(QualityPreset::from_name(name), Some(want), "{name}");
        let upper = name.to_ascii_uppercase();
        assert_eq!(QualityPreset::from_name(&upper), Some(want), "{upper}");
    }
    assert_eq!(QualityPreset::from_name("Performance"), Some(QualityPreset::Performance));
    assert_eq!(QualityPreset::from_name(" balanced "), Some(QualityPreset::Balanced));
}

#[test]
fn unknown_preset_names_are_none() {
    for bad in ["", "fast", "perf", "ultraperformance", "native_aa_x", "quality2", "50%"] {
        assert_eq!(QualityPreset::from_name(bad), None, "{bad:?}");
    }
}
