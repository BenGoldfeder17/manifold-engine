//! Pitch (playback rate) for one-shot sounds, palette entries and looping emitters (#75):
//! 2.0 plays an octave up and twice as fast, clamped to 0.25..4.0 (NaN plays as recorded);
//! emitters change pitch in place and a parked emitter resumes at the rate it was playing at.

use manifold_audio::{AudioAssetEntry, AudioBus, AudioCenter, AudioClip, EmitterFrame};

const SR: u32 = 16_000;
const TONE: u16 = 960;
const RAMP: u16 = 961;

fn entry(clip_id: u16, slug: &str, looping: bool, secs: f32) -> AudioAssetEntry {
    AudioAssetEntry {
        clip_id,
        id: slug.into(),
        bus: AudioBus::Sfx,
        category: "test".into(),
        path: String::new(),
        default_gain: 1.0,
        looping,
        pitch_variance: 0.0,
        ref_distance: 2.5,
        duration_secs: secs,
        description: String::new(),
    }
}

/// Unit bus volumes, no hum, a 1 s 440 Hz sine `tone` and a 1 s looping ramp `ramp`
/// (`0.8 * t`, t in seconds).
fn center() -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.0;
    for b in AudioBus::ALL {
        ac.set_bus_volume(b, 1.0);
    }
    let sine: Vec<f32> = (0..SR).map(|i| (i as f32 / SR as f32 * 440.0 * std::f32::consts::TAU).sin() * 0.3).collect();
    ac.register_clip(TONE, AudioClip::from_mono(sine, SR));
    ac.register_entry(entry(TONE, "tone", true, 1.0));
    let ramp: Vec<f32> = (0..SR).map(|i| 0.8 * i as f32 / SR as f32).collect();
    ac.register_clip(RAMP, AudioClip::from_mono(ramp, SR));
    ac.register_entry(entry(RAMP, "ramp", true, 1.0));
    ac
}

/// Left channel of `secs` of rendered audio.
fn render(ac: &mut AudioCenter, secs: f32) -> Vec<f32> {
    let frames = (secs * SR as f32).round() as usize;
    let mut out = vec![0.0f32; frames * 2];
    ac.render_stereo(&mut out);
    out.iter().step_by(2).copied().collect()
}

/// Frequency (Hz) of a sine from its sign changes in `x[from..to]` (sample indices).
fn freq(x: &[f32], from: usize, to: usize) -> f32 {
    let crossings = x[from..to].windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
    crossings as f32 / 2.0 / ((to - from) as f32 / SR as f32)
}

/// Seconds until the last audible sample.
fn end_secs(x: &[f32]) -> f32 {
    x.iter().rposition(|s| s.abs() > 1.0e-4).map(|i| (i + 1) as f32 / SR as f32).unwrap_or(0.0)
}

fn emitter(id: &str, sound: &str, gain: f32, pitch: f32) -> EmitterFrame {
    EmitterFrame { id: id.into(), sound: sound.into(), gain, pitch, ..EmitterFrame::default() }
}

#[test]
fn pitched_one_shot_is_shorter_and_higher() {
    let mut ac = center();
    assert!(ac.play_sfx_pitched("tone", 0.0, 0.0, 1.0, 1.0));
    let x = render(&mut ac, 1.5);
    let (f1, e1) = (freq(&x, 0, SR as usize * 4 / 10), end_secs(&x));
    assert!((f1 - 440.0).abs() < 10.0, "pitch 1: {f1} Hz");
    assert!((e1 - 1.0).abs() < 0.01, "pitch 1 ends after {e1} s");

    let mut ac = center();
    assert!(ac.play_sfx_pitched("tone", 0.0, 0.0, 1.0, 2.0));
    let x = render(&mut ac, 1.5);
    let (f2, e2) = (freq(&x, 0, SR as usize * 4 / 10), end_secs(&x));
    assert!((f2 - 880.0).abs() < 15.0, "pitch 2: {f2} Hz");
    assert!((e2 - 0.5).abs() < 0.01, "pitch 2 ends after {e2} s");

    // play_sfx is the unpitched case.
    let mut a = center();
    let mut b = center();
    a.play_sfx("tone", 0.3, 1.0, 0.7);
    b.play_sfx_pitched("tone", 0.3, 1.0, 0.7, 1.0);
    assert_eq!(render(&mut a, 1.2), render(&mut b, 1.2));
    // Unknown slugs are still refused.
    assert!(!center().play_sfx_pitched("no_such_sound", 0.0, 0.0, 1.0, 2.0));
}

#[test]
fn emitter_cursor_advances_with_pitch() {
    let rate = |pitch: f32| {
        let mut ac = center();
        ac.update_emitters(&[emitter("engine", "tone", 1.0, pitch)]);
        let x = render(&mut ac, 0.6);
        freq(&x, SR as usize / 10, SR as usize * 6 / 10)
    };
    let (full, half) = (rate(1.0), rate(0.5));
    assert!((full - 440.0).abs() < 10.0, "pitch 1: {full} Hz");
    assert!((half - 220.0).abs() < 10.0, "pitch 0.5: {half} Hz");

    // The same emitter changes pitch in place (no restart, no second voice).
    let mut ac = center();
    ac.update_emitters(&[emitter("engine", "tone", 1.0, 1.0)]);
    render(&mut ac, 0.3);
    ac.update_emitters(&[emitter("engine", "tone", 1.0, 1.5)]);
    let x = render(&mut ac, 0.4);
    let f = freq(&x, 0, x.len());
    assert!((f - 660.0).abs() < 12.0, "retuned emitter: {f} Hz");
    assert_eq!(ac.emitter_status().len(), 1);
}

#[test]
fn parked_emitter_resumes_at_its_pitch() {
    // A looping ramp shows the loop position as the level. Pitch 2 throughout.
    let mut ac = center();
    ac.update_emitters(&[emitter("e", "ramp", 1.0, 2.0)]);
    render(&mut ac, 0.25); // cursor 0.5
    ac.update_emitters(&[emitter("e", "ramp", 0.0, 2.0)]);
    render(&mut ac, 0.4); // cursor 1.3 -> 0.3, faded to silence
    ac.update_emitters(&[emitter("e", "ramp", 0.0, 2.0)]);
    assert!(ac.emitter_status().is_empty(), "the silent emitter gave up its slot");
    render(&mut ac, 0.3); // parked: the loop moves on by 0.6 at pitch 2 (0.3 at rate 1)
    ac.update_emitters(&[emitter("e", "ramp", 1.0, 2.0)]);
    let x = render(&mut ac, 0.2);
    // Resumed at 0.9; the last sample is read at 0.9 + 2 * (0.2 - 1/SR), past the loop end.
    let pos = (x[x.len() - 1].atanh() / 0.5f32.sqrt()) / 0.8;
    let want = (0.9 + 2.0 * (0.2 - 1.0 / SR as f32)) % 1.0;
    assert!((pos - want).abs() < 0.01, "resumed loop position {pos}, want {want}");
}

#[test]
fn pitch_is_clamped() {
    let one_shot = |pitch: f32| {
        let mut ac = center();
        assert!(ac.play_sfx_pitched("tone", 0.0, 0.0, 1.0, pitch));
        render(&mut ac, 1.2)
    };
    assert_eq!(one_shot(100.0), one_shot(4.0));
    assert_eq!(one_shot(f32::INFINITY), one_shot(4.0));
    assert_eq!(one_shot(0.01), one_shot(0.25));
    assert_eq!(one_shot(-3.0), one_shot(0.25));
    assert_eq!(one_shot(f32::NAN), one_shot(1.0));
    assert_ne!(one_shot(4.0), one_shot(1.0));

    let looped = |pitch: f32| {
        let mut ac = center();
        ac.update_emitters(&[emitter("engine", "tone", 1.0, pitch)]);
        render(&mut ac, 0.5)
    };
    assert_eq!(looped(100.0), looped(4.0));
    assert_eq!(looped(0.0), looped(0.25));
    assert_eq!(looped(f32::NAN), looped(1.0));
    assert_ne!(looped(4.0), looped(1.0));

    // A frame built from Default plays as recorded.
    assert_eq!(EmitterFrame::default().pitch, 1.0);
}

#[test]
fn palette_entries_are_pitched() {
    let palette = "[sounds.engine_note]\nclips = [\"tone\"]\n";
    let play = |spatial: bool, pitch: f32| {
        let mut ac = center();
        ac.load_palette_toml(palette, "test").unwrap();
        let known = if spatial {
            ac.play_event_at_pitched("engine_note", 0.0, 0.5, 1.0, pitch)
        } else {
            ac.play_event_pitched("engine_note", 1.0, pitch)
        };
        assert!(known);
        render(&mut ac, 1.5)
    };
    for spatial in [false, true] {
        let x = play(spatial, 1.0);
        assert!((end_secs(&x) - 1.0).abs() < 0.01, "spatial {spatial}: pitch 1 ends after {} s", end_secs(&x));
        let x = play(spatial, 2.0);
        assert!((end_secs(&x) - 0.5).abs() < 0.01, "spatial {spatial}: pitch 2 ends after {} s", end_secs(&x));
        let f = freq(&x, 0, SR as usize * 4 / 10);
        assert!((f - 880.0).abs() < 15.0, "spatial {spatial}: pitch 2 at {f} Hz");
        assert_eq!(play(spatial, 100.0), play(spatial, 4.0), "spatial {spatial}: clamped");
    }
    // The unpitched calls are pitch 1.
    let mut a = center();
    a.load_palette_toml(palette, "test").unwrap();
    a.play_event("engine_note", 1.0);
    assert_eq!(render(&mut a, 1.2)[..], play(false, 1.0)[..SR as usize * 6 / 5]);
}
