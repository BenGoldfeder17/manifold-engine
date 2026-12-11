//! Emitters change in place and sounds carry a pitch (#75): `audio_emitter_mut` moves and
//! retunes an emitter without re-adding it, and the pitched one-shot calls queue their pitch.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{AudioCommand, AudioEmitterDef, GameSession};

/// A 6 x 1 room with the player at the west end of cell 0, facing east; the room's cells.
fn session() -> (GameSession, Vec<u32>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 1, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let cells: Vec<u32> = (0..6).map(|x| r.at(x, 0)).collect();
    let world = b.finish(LevelMeta { spawn: Pose::new(cells[0], 0.5, 0.5, 0.0), ..LevelMeta::default() });
    (GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern), cells)
}

#[test]
fn audio_emitter_mut_moves_and_repitches() {
    let (mut s, cells) = session();
    let def = AudioEmitterDef::default();
    assert_eq!((def.gain, def.radius, def.pitch, def.pos), (1.0, 8.0, 1.0, [0.5, 0.5, 0.0]));
    s.add_audio_emitter(AudioEmitterDef {
        id: "engine".into(),
        cell: cells[0],
        sound: "engine_hum".into(),
        ..AudioEmitterDef::default()
    });
    let f = s.audio_emitter_frames(false, &|_| true);
    assert_eq!(f.len(), 1);
    assert!((f[0].gain - 1.0).abs() < 1e-3, "emitter on the player heard at {}", f[0].gain);
    assert_eq!(f[0].pitch, 1.0);

    // Two cells ahead and a little to the left (+y is north, the player faces east), a fifth up.
    {
        let e = s.audio_emitter_mut("engine").expect("the emitter is there");
        e.cell = cells[2];
        e.pos = [0.5, 0.9, 0.0];
        e.gain = 0.5;
        e.pitch = 1.5;
    }
    let f = s.audio_emitter_frames(false, &|_| true);
    assert_eq!(f.len(), 1, "changed in place, not added");
    let d2 = 2.0f32 * 2.0 + 0.4 * 0.4;
    assert!((f[0].gain - 0.5 / (1.0 + 0.35 * d2)).abs() < 1e-3, "moved emitter heard at {}", f[0].gain);
    assert!(f[0].pan < -0.05, "moved emitter is to the left: pan {}", f[0].pan);
    assert_eq!(f[0].pitch, 1.5);
    assert_eq!(s.audio_emitters()[0].pitch, 1.5);

    assert!(s.audio_emitter_mut("no_such_emitter").is_none());
}

#[test]
fn play_sfx_at_pitched_queues_the_pitch() {
    let (mut s, cells) = session();
    assert!(s.play_sfx_at_pitched(cells[1], [0.5, 0.5, 0.0], "engine_rev", 1.0, 1.8));
    let q = s.queued_positional_sfx.last().expect("queued");
    assert_eq!((q.slug.as_str(), q.pitch), ("engine_rev", 1.8));
    assert!((q.distance - 1.0).abs() < 1e-3, "distance {}", q.distance);
    // The unpitched call queues pitch 1, and the same hearing range applies to both.
    assert!(s.play_sfx_at(cells[1], [0.5, 0.5, 0.0], "engine_rev", 1.0));
    assert_eq!(s.queued_positional_sfx.last().unwrap().pitch, 1.0);
    let n = s.queued_positional_sfx.len();
    assert!(
        !s.play_sfx_at_pitched(cells[5], [0.5, 0.5, 0.0], "engine_rev", 0.01, 2.0),
        "a quiet sound 10 cells away is not heard"
    );
    assert!(!s.play_sfx_at_pitched(10_000, [0.5, 0.5, 0.0], "engine_rev", 1.0, 2.0));
    assert_eq!(s.queued_positional_sfx.len(), n);
}

#[test]
fn play_sound_event_pitched_queues_the_pitch() {
    let (mut s, cells) = session();
    s.play_sound_event_pitched("engine_note", 0.8, 0.6);
    match s.audio.commands.last() {
        Some(AudioCommand::Sound { name, gain, pitch, spatial, .. }) => {
            assert_eq!((name.as_str(), *gain, *pitch, *spatial), ("engine_note", 0.8, 0.6, false));
        }
        other => panic!("no sound queued: {other:?}"),
    }
    s.play_sound_event("engine_note", 0.8);
    assert!(matches!(s.audio.commands.last(), Some(AudioCommand::Sound { pitch, .. }) if *pitch == 1.0));

    assert!(s.play_sound_event_at_pitched(cells[1], [0.5, 0.5, 0.0], "engine_note", 1.0, 2.5));
    match s.audio.commands.last() {
        Some(AudioCommand::Sound { pitch, spatial, distance, .. }) => {
            assert_eq!((*pitch, *spatial), (2.5, true));
            assert!((distance - 1.0).abs() < 1e-3, "distance {distance}");
        }
        other => panic!("no sound queued: {other:?}"),
    }
    assert!(s.play_sound_event_at(cells[1], [0.5, 0.5, 0.0], "engine_note", 1.0));
    assert!(matches!(s.audio.commands.last(), Some(AudioCommand::Sound { pitch, .. }) if *pitch == 1.0));
    let n = s.audio.commands.len();
    assert!(!s.play_sound_event_at_pitched(cells[5], [0.5, 0.5, 0.0], "engine_note", 0.01, 2.0));
    assert_eq!(s.audio.commands.len(), n);
}

/// The game's audio sync (`ManifoldGame::sync_audio`) plays what `queue` set up on a silent
/// engine holding a 1 s 440 Hz looping sine `tone`; returns the left channel of 1.5 s. Only
/// the default `sync_audio` is covered: `LevelManager`'s flush makes the same call.
fn synced(queue: impl FnOnce(&mut GameSession, &[u32])) -> Vec<f32> {
    use manifold_audio::{AudioAssetEntry, AudioBus, AudioClip, AudioEngine};
    use manifold_gameplay::{ManifoldGame, StandardGame};
    const SR: u32 = 16_000;
    let engine = AudioEngine::silent();
    engine
        .with_center(|ac| {
            ac.ambient_hum_gain = 0.0;
            for b in AudioBus::ALL {
                ac.set_bus_volume(b, 1.0);
            }
            let sine: Vec<f32> =
                (0..SR).map(|i| (i as f32 / SR as f32 * 440.0 * std::f32::consts::TAU).sin() * 0.3).collect();
            ac.register_clip(960, AudioClip::from_mono(sine, SR));
            ac.register_entry(AudioAssetEntry {
                clip_id: 960,
                id: "tone".into(),
                bus: AudioBus::Sfx,
                category: "test".into(),
                path: String::new(),
                default_gain: 1.0,
                looping: true,
                pitch_variance: 0.0,
                ref_distance: 2.5,
                duration_secs: 1.0,
                description: String::new(),
            });
        })
        .expect("a silent engine still has a center");
    let (mut s, cells) = session();
    queue(&mut s, &cells);
    let mut game = StandardGame::new("t", s);
    game.sync_audio(&engine);
    engine
        .with_center(|ac| {
            // 1.5 s at the engine's own rate (the clip is resampled by time).
            let mut out = vec![0.0f32; ac.sample_rate as usize * 3];
            ac.render_stereo(&mut out);
            out.iter().step_by(2).copied().collect::<Vec<f32>>()
        })
        .unwrap()
}

/// Seconds until the last audible sample, and the frequency over the first 0.4 s.
fn end_and_freq(x: &[f32]) -> (f32, f32) {
    let sr = x.len() as f32 / 1.5;
    let end = x.iter().rposition(|s| s.abs() > 1.0e-4).map(|i| (i + 1) as f32 / sr).unwrap_or(0.0);
    let n = (0.4 * sr) as usize;
    let crossings = x[..n].windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
    (end, crossings as f32 / 2.0 / 0.4)
}

#[test]
fn sync_audio_plays_the_pitch() {
    let (end, hz) = end_and_freq(&synced(|s, c| assert!(s.play_sfx_at(c[1], [0.5, 0.5, 0.0], "tone", 1.0))));
    assert!((end - 1.0).abs() < 0.01 && (hz - 440.0).abs() < 10.0, "play_sfx_at: {end} s, {hz} Hz");
    let (end, hz) =
        end_and_freq(&synced(|s, c| assert!(s.play_sfx_at_pitched(c[1], [0.5, 0.5, 0.0], "tone", 1.0, 2.0))));
    assert!((end - 0.5).abs() < 0.01 && (hz - 880.0).abs() < 15.0, "play_sfx_at_pitched: {end} s, {hz} Hz");
    let (end, hz) = end_and_freq(&synced(|s, _| s.play_sound_event_pitched("tone", 1.0, 2.0)));
    assert!((end - 0.5).abs() < 0.01 && (hz - 880.0).abs() < 15.0, "play_sound_event_pitched: {end} s, {hz} Hz");
    let (end, hz) =
        end_and_freq(&synced(|s, c| assert!(s.play_sound_event_at_pitched(c[1], [0.5, 0.5, 0.0], "tone", 1.0, 2.0))));
    assert!((end - 0.5).abs() < 0.01 && (hz - 880.0).abs() < 15.0, "play_sound_event_at_pitched: {end} s, {hz} Hz");
    // A looping emitter at pitch 0.5 plays on past the render at half the frequency.
    let (end, hz) = end_and_freq(&synced(|s, c| {
        s.add_audio_emitter(AudioEmitterDef {
            id: "engine".into(),
            cell: c[0],
            sound: "tone".into(),
            pitch: 0.5,
            ..AudioEmitterDef::default()
        })
    }));
    assert!(end > 1.49 && (hz - 220.0).abs() < 10.0, "emitter: {end} s, {hz} Hz");
}
