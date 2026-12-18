//! Sounds made in memory are registered by slug (#82): `AudioCenter::register_sound` picks the
//! clip id itself (one above the highest in use), replaces a sound of the same slug in place and
//! refuses clips that cannot be played.

use manifold_audio::{AudioBus, AudioCenter, AudioClip};

const SR: u32 = 22_050;

/// A `secs` long sine at `hz`, mono.
fn sine(hz: f32, secs: f32) -> AudioClip {
    let n = (SR as f32 * secs) as usize;
    let s: Vec<f32> = (0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.3).collect();
    AudioClip::from_mono(s, SR)
}

fn center() -> AudioCenter {
    AudioCenter::builtin_starter(SR)
}

fn highest_entry_id(ac: &AudioCenter) -> u16 {
    ac.entries().iter().map(|e| e.clip_id).max().expect("the starter catalog has entries")
}

#[test]
fn register_then_play() {
    let mut ac = center();
    let top = highest_entry_id(&ac);
    let id = ac.register_sound("game_purr", sine(220.0, 0.2), AudioBus::Ambience, true);
    assert_ne!(id, u16::MAX, "registered");
    assert!(id > top, "new id {id} is above the highest catalog id {top}");
    let e = ac.entry("game_purr").expect("entry registered");
    assert_eq!(e.clip_id, id);
    assert_eq!(e.bus, AudioBus::Ambience);
    assert!(e.looping);
    assert_eq!(e.default_gain, 1.0);
    assert_eq!(e.pitch_variance, 0.0);
    assert!((e.duration_secs - 0.2).abs() < 1e-3, "duration {}", e.duration_secs);
    assert_eq!(ac.clip_id("game_purr"), Some(id));
    assert_eq!(ac.clip("game_purr").expect("clip registered").len_frames(), (SR as f32 * 0.2) as usize);
    assert!(ac.has_pcm("game_purr"));

    let before = ac.inspect().active_voices;
    assert!(ac.play_sfx("game_purr", 0.0, 0.0, 1.0), "known slug");
    assert_eq!(ac.inspect().active_voices, before + 1, "one voice started");

    // A second new slug gets the next id.
    let id2 = ac.register_sound("game_meow", sine(440.0, 0.1), AudioBus::Sfx, false);
    assert_eq!(id2, id + 1);
    assert!(ac.runtime_warnings().is_empty(), "no warnings: {:?}", ac.runtime_warnings());
}

#[test]
fn same_slug_replaces_without_a_new_id() {
    let mut ac = center();
    let id = ac.register_sound("game_purr", sine(220.0, 0.2), AudioBus::Sfx, false);
    let n = ac.entries().len();
    let again = ac.register_sound("game_purr", sine(330.0, 0.5), AudioBus::Ambience, true);
    assert_eq!(again, id, "same slug keeps its id");
    assert_eq!(ac.entries().len(), n, "no second entry");
    let clip = ac.clip("game_purr").unwrap();
    assert_eq!(clip.len_frames(), (SR as f32 * 0.5) as usize, "the new samples");
    let e = ac.entry("game_purr").unwrap();
    assert_eq!((e.bus, e.looping), (AudioBus::Ambience, true), "the new bus and looping");
}

#[test]
fn replaces_a_builtin_slug() {
    let mut ac = center();
    let old = ac.clip_id("footstep_wood").expect("built-in slug");
    let id = ac.register_sound("footstep_wood", sine(110.0, 0.3), AudioBus::Sfx, false);
    assert_eq!(id, old, "the built-in id is kept");
    assert_eq!(ac.clip("footstep_wood").unwrap().len_frames(), (SR as f32 * 0.3) as usize);
    assert_eq!(ac.entries().iter().filter(|e| e.id == "footstep_wood").count(), 1);
    let before = ac.inspect().active_voices;
    assert!(ac.play_sfx("footstep_wood", 0.0, 0.0, 1.0));
    assert_eq!(ac.inspect().active_voices, before + 1);
}

#[test]
fn falls_back_when_the_top_id_is_taken() {
    let mut ac = center();
    ac.register_clip(u16::MAX, sine(440.0, 0.1));
    let id = ac.register_sound("game_purr", sine(220.0, 0.2), AudioBus::Sfx, false);
    assert_eq!(id, 500, "first free id at or above 500");
    let before = ac.inspect().active_voices;
    assert!(ac.play_sfx("game_purr", 0.0, 0.0, 1.0));
    assert_eq!(ac.inspect().active_voices, before + 1);

    // One below the top: one above it would be `u16::MAX`, the "no clip" id, never handed out.
    let mut ac = center();
    ac.register_clip(u16::MAX - 1, sine(440.0, 0.1));
    assert_eq!(ac.register_sound("game_purr", sine(220.0, 0.2), AudioBus::Sfx, false), 500);
    assert!(ac.runtime_warnings().is_empty(), "{:?}", ac.runtime_warnings());
}

#[test]
fn refuses_when_no_id_is_free() {
    let mut ac = center();
    let tiny = AudioClip::from_mono(vec![0.0], SR);
    for id in 500..=u16::MAX {
        ac.register_clip(id, tiny.clone());
    }
    let n = ac.entries().len();
    assert_eq!(ac.register_sound("game_purr", sine(220.0, 0.2), AudioBus::Sfx, false), u16::MAX);
    assert_eq!(ac.entries().len(), n);
    assert!(ac.runtime_warnings().iter().any(|w| w.contains("'game_purr'")), "{:?}", ac.runtime_warnings());
}

#[test]
fn refuses_invalid_clips() {
    let mut nan = sine(220.0, 0.1);
    nan.samples_left[3] = f32::NAN;
    // A stereo clip with the bad sample in its right channel only (a mono clip has no right channel).
    let mut nan_right = AudioClip::from_stereo(sine(220.0, 0.1).samples_left, sine(330.0, 0.1).samples_left, SR);
    nan_right.samples_right[3] = f32::NAN;
    let mut inf = sine(220.0, 0.1);
    inf.samples_left[7] = f32::INFINITY;
    let zero_rate = AudioClip { samples_left: vec![0.1; 100], samples_right: vec![0.1; 100], sample_rate: 0 };
    let empty = AudioClip::from_mono(Vec::new(), SR);
    for (slug, clip) in [
        ("", sine(220.0, 0.1)),
        ("game_empty", empty),
        ("game_nan", nan),
        ("game_nan_right", nan_right),
        ("game_inf", inf),
        ("game_zero_rate", zero_rate),
    ] {
        let mut ac = center();
        let n = ac.entries().len();
        let id = ac.register_sound(slug, clip, AudioBus::Sfx, false);
        assert_eq!(id, u16::MAX, "'{slug}' is refused");
        assert_eq!(ac.entries().len(), n, "'{slug}' registered nothing");
        if !slug.is_empty() {
            assert!(ac.entry(slug).is_none());
        }
        let w = ac.runtime_warnings();
        assert_eq!(w.len(), 1, "one warning for '{slug}': {w:?}");
        assert!(w[0].contains(&format!("'{slug}'")), "the warning names '{slug}': {}", w[0]);
    }
}
