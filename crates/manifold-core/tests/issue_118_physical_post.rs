//! Issue 118: physical shading starts from usable post settings (`PostEffectsState::for_physical`)
//! and auto exposure has named limits for day, night and interiors.

use manifold_core::view::{AutoExposure, BloomMode, ExposureMode, PostEffectsState, PostProfile, ToneMapper};

#[test]
fn an_untouched_state_becomes_the_photographic_look_with_day_night_exposure() {
    let session_default = PostEffectsState { profile: PostProfile::CleanModern, ..PostEffectsState::default() };
    assert!(session_default.is_default_look());
    let p = session_default.for_physical();
    assert_eq!(p.exposure_mode, ExposureMode::Auto(AutoExposure::day_night()));
    let look = PostEffectsState::photographic();
    assert_eq!(
        (p.tone_mapper, p.bloom_mode, p.bloom_intensity, p.vignette),
        (look.tone_mapper, look.bloom_mode, look.bloom_intensity, look.vignette)
    );
    assert_eq!((p.tone_mapper, p.bloom_mode), (ToneMapper::Agx, BloomMode::Physical));
    // It is `photographic()` except for the exposure limits.
    assert_eq!(PostEffectsState { exposure_mode: look.exposure_mode, ..p }, look);
    // Applying it again changes nothing (the app applies it every frame).
    assert_eq!(p.for_physical(), p);
    assert!(!p.is_default_look());
}

#[test]
fn what_the_game_set_is_kept() {
    // The game's own state travels through: profile, time, compensation, white balance, effects.
    let game = PostEffectsState {
        profile: PostProfile::HighContrastSciFi,
        time: 12.5,
        exposure: 1.4,
        glitch: 0.3,
        threat: 0.6,
        snow: 0.2,
        white_balance_k: 4200.0,
        white_balance_tint: 0.1,
        ..PostEffectsState::default()
    };
    let p = game.for_physical();
    assert_eq!((p.profile, p.time, p.exposure), (PostProfile::HighContrastSciFi, 12.5, 1.4));
    assert_eq!((p.glitch, p.threat, p.snow), (0.3, 0.6, 0.2));
    assert_eq!((p.white_balance_k, p.white_balance_tint), (4200.0, 0.1));
    assert_eq!(p.tone_mapper, ToneMapper::Agx, "the look was untouched, so it is replaced");

    // An explicit exposure is never replaced.
    for mode in [
        ExposureMode::Manual { ev100: 14.0 },
        ExposureMode::Auto(AutoExposure::interior()),
        ExposureMode::Auto(AutoExposure::default()),
    ] {
        let s = PostEffectsState { exposure_mode: mode, ..PostEffectsState::default() };
        assert_eq!(s.for_physical().exposure_mode, mode);
    }

    // A look the game changed in any one field is kept whole; only the unset exposure is filled in.
    let changed = [
        PostEffectsState { vignette: 0.5, ..PostEffectsState::default() },
        PostEffectsState { bloom_intensity: 0.3, ..PostEffectsState::default() },
        PostEffectsState { tone_mapper: ToneMapper::Agx, ..PostEffectsState::default() },
        PostEffectsState { bloom_mode: BloomMode::Physical, ..PostEffectsState::default() },
    ];
    for s in changed {
        assert!(!s.is_default_look());
        let p = s.for_physical();
        assert_eq!(p, PostEffectsState { exposure_mode: ExposureMode::Auto(AutoExposure::day_night()), ..s });
    }
}

#[test]
fn exposure_presets_keep_night_dark() {
    let range = |a: AutoExposure| (a.min_ev100, a.max_ev100);
    assert_eq!(range(AutoExposure::default()), (-4.0, 16.0), "the default range did not move");
    assert_eq!(range(AutoExposure::daylight()), (8.0, 16.0));
    assert_eq!(range(AutoExposure::day_night()), (2.0, 16.0));
    assert_eq!(range(AutoExposure::interior()), (2.0, 12.0));
    assert_eq!(range(AutoExposure::default().with_range(1.0, 9.0)), (1.0, 9.0));
    for preset in [AutoExposure::daylight(), AutoExposure::day_night(), AutoExposure::interior()] {
        assert_eq!(preset.sanitized(), preset);
        let rest = AutoExposure { min_ev100: -4.0, max_ev100: 16.0, ..preset };
        assert_eq!(rest, AutoExposure::default(), "a preset changes the limits only");
    }

    // A moonlit scene: every meter tile at 0.02 cd/m2 (log2 = -5.6), which middle grey puts at
    // EV100 -2.6. The default limits brighten it all the way (night looks like day); day_night
    // stops at EV100 2, about 4.6 stops darker, so it stays night.
    let moonlit = vec![[0.02f32.log2(), 1.0]; 256];
    let full = AutoExposure::default().target_ev100(&moonlit).unwrap();
    let night = AutoExposure::day_night().target_ev100(&moonlit).unwrap();
    assert!((full + 2.64).abs() < 0.05, "full range meters the moonlit scene to mid grey: {full}");
    assert_eq!(night, 2.0);
    // Daylight (8000 cd/m2) is metered the same by all of them.
    let sunny = vec![[8000.0f32.log2(), 1.0]; 256];
    let d = AutoExposure::default().target_ev100(&sunny).unwrap();
    assert_eq!(AutoExposure::day_night().target_ev100(&sunny).unwrap(), d);
    assert_eq!(AutoExposure::daylight().target_ev100(&sunny).unwrap(), d);
    assert_eq!(AutoExposure::interior().target_ev100(&sunny).unwrap(), 12.0, "interiors let the sun glare");
}
