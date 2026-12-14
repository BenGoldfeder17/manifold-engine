//! `audible_distance` agrees with the mixer's own distance cut-off (#74).

use manifold_audio::{AudioCenter, MIN_AUDIBLE_GAIN, audible_distance};
use manifold_core::view::{SoundCue, SoundKind};

fn voices_after_trigger(distance: f32, gain: f32) -> (usize, usize) {
    let mut ac = AudioCenter::new(48_000);
    let before = ac.inspect().active_voices;
    ac.trigger(SoundCue { kind: SoundKind::ImpactKnock, pan: 0.0, distance, gain });
    (before, ac.inspect().active_voices)
}

#[test]
fn audible_distance_matches_the_mixer() {
    for g in [0.5f32, 1.0, 4.0] {
        let d = audible_distance(g);
        assert!(d > 1.0, "gain {g}: audible distance {d}");
        let (before, after) = voices_after_trigger(d - 0.1, g);
        assert!(after > before, "gain {g}: not played {} cells away (audible_distance {d})", d - 0.1);
        let (before, after) = voices_after_trigger(d + 0.1, g);
        assert_eq!(after, before, "gain {g}: played {} cells away (audible_distance {d})", d + 0.1);
    }
    // The values quoted in the docs: gain 1 about 27 cells, gain 4 about 53.
    assert!((audible_distance(1.0) - 26.67).abs() < 0.05, "{}", audible_distance(1.0));
    assert!((audible_distance(4.0) - 53.43).abs() < 0.05, "{}", audible_distance(4.0));
}

#[test]
fn inaudible_gains_reach_nowhere() {
    assert_eq!(audible_distance(MIN_AUDIBLE_GAIN), 0.0);
    assert_eq!(audible_distance(0.0), 0.0);
    assert_eq!(audible_distance(-3.0), 0.0);
    assert_eq!(audible_distance(f32::NAN), 0.0);
}
