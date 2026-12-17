//! The luminaire hum is off unless asked for (#164): a new engine is silent, the app's
//! `submit_frame(.., 0.0, ..)` leaves it silent, and `AudioEngine::set_ambient_hum` is the
//! switch (limited to `0..=0.2`, anything not finite is off).

use manifold_audio::{AudioBus, AudioEngine};

/// Peak of the next 0.25 s the engine's center renders.
fn peak(engine: &AudioEngine) -> f32 {
    engine
        .with_center(|ac| {
            let mut out = vec![0.0f32; (ac.sample_rate as usize / 4) * 2];
            ac.render_stereo(&mut out);
            out.iter().fold(0.0f32, |m, s| m.max(s.abs()))
        })
        .unwrap()
}

#[test]
fn a_new_engine_is_silent_until_the_hum_is_asked_for() {
    let engine = AudioEngine::silent();
    engine.set_bus_volume(AudioBus::Master, 1.0);
    engine.set_bus_volume(AudioBus::Ambience, 1.0);
    assert_eq!(engine.with_center(|ac| ac.ambient_hum_gain), Some(0.0));
    assert_eq!(peak(&engine), 0.0, "nothing plays: digital silence, no 60 Hz hum");

    // A frame submitted with no hum (what the app does for a session with `AmbientHum::Off`).
    engine.submit_frame(&[], 0.0, 0.0);
    engine.set_ambient_hum(0.0);
    assert_eq!(peak(&engine), 0.0);

    engine.set_ambient_hum(0.045);
    assert_eq!(engine.with_center(|ac| ac.ambient_hum_gain), Some(0.045));
    let indoor = peak(&engine);
    assert!(indoor > 0.01 && indoor < 0.06, "the old indoor hum level ({indoor})");

    engine.set_ambient_hum(0.0);
    assert_eq!(peak(&engine), 0.0, "and it can be switched off again");
}

#[test]
fn set_ambient_hum_sanitizes_its_gain() {
    let engine = AudioEngine::silent();
    let gain = |g: f32| {
        engine.set_ambient_hum(g);
        engine.with_center(|ac| ac.ambient_hum_gain).unwrap()
    };
    assert_eq!(gain(0.012), 0.012);
    assert_eq!(gain(-1.0), 0.0);
    assert_eq!(gain(f32::NAN), 0.0);
    assert_eq!(gain(f32::INFINITY), 0.0);
    assert_eq!(gain(5.0), 0.2);
}
