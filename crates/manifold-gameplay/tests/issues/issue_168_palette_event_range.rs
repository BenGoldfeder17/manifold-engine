//! Issue 168 (review follow-up): the session's hearing range follows a registered sound's
//! options only when the sound is played by its slug. The session does not read the palette,
//! so a palette event of another name that picks a sound registered with a small rolloff is
//! heard within the default range; `GameSession::play_sound_event_at_range` lets the game give
//! such an event the range the sound really carries, and the mixer then plays it with the
//! clip's rolloff.

use manifold_assets::AssetRegistry;
use manifold_audio::{AudioCenter, AudioClip, SoundOptions, audible_distance, audible_distance_with};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{CellId, LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, session_audio};

const SR: u32 = 22_050;

/// A `w` x 1 open-sky hall; the player stands in its west cell.
fn hall(w: u32) -> (World, Vec<CellId>) {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    let cells = (0..w).map(|x| r.at(x, 0)).collect();
    (b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() }), cells)
}

/// A 0.2 s sine made in memory.
fn sine() -> AudioClip {
    let n = (SR as f32 * 0.2) as usize;
    AudioClip::from_mono(
        (0..n).map(|i| (i as f32 / SR as f32 * 180.0 * std::f32::consts::TAU).sin() * 0.3).collect(),
        SR,
    )
}

fn peak(ac: &mut AudioCenter, secs: f32) -> f32 {
    let mut buf = vec![0.0f32; (ac.sample_rate * secs) as usize * 2];
    ac.render_stereo(&mut buf);
    buf.iter().fold(0.0f32, |m, s| m.max(s.abs()))
}

#[test]
fn a_palette_event_gets_its_range_from_the_call_not_from_the_clip_it_picks() {
    let (world, cells) = hall(40);
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.register_sound_with("axe_chop", sine(), SoundOptions::default().with_rolloff(0.05)).unwrap();
    let far = cells[35];
    let at = [0.5, 0.5, 0.0];

    // By its slug the registered rolloff carries it 35 cells; a palette event of another name
    // that picks it is looked up by that name, which the session does not know.
    assert!(s.sound_hearing_range("axe_chop", 1.0) > 35.0);
    assert_eq!(s.sound_hearing_range("chop", 1.0), audible_distance(1.0));
    assert!(s.play_sound_event_at(far, at, "axe_chop", 1.0));
    assert!(!s.play_sound_event_at(far, at, "chop", 1.0), "the default range (about 27 cells) cuts it");

    // An explicit range queues it.
    let range = audible_distance_with(1.0, 0.05);
    assert!(s.play_sound_event_at_range(far, at, "chop", 1.0, range));
    assert!(!s.play_sound_event_at_range(far, at, "chop", 1.0, 20.0), "nearer than the spot");
    assert!(!s.play_sound_event_at_range(far, at, "chop", 1.0, f32::NAN));
    assert!(!s.play_sound_event_at_range(far, at, "chop", 1.0, -1.0));
    assert!(!s.play_sound_event_at_range(9_999, at, "chop", 1.0, range), "a cell outside the world");

    // Through the Audio Center: the palette entry sets no rolloff of its own, so the mixer uses
    // the clip's, and the event is heard at 35 cells (with the default rolloff its gain there,
    // 1 / (1 + 0.35 * 35^2), would be below the mixer's audible floor).
    let (world, cells) = hall(40);
    let mut t = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let mut ac = AudioCenter::new(44_100);
    ac.ambient_hum_gain = 0.0;
    t.register_sound_with("axe_chop", sine(), SoundOptions::default().with_rolloff(0.05)).unwrap();
    session_audio::apply_pending_sounds(&mut t, &mut ac);
    ac.load_palette_toml("[sounds.chop]\nclips = [\"axe_chop\"]\n", "test").unwrap();
    let silence = peak(&mut ac, 0.05);
    assert!(t.play_sound_event_at_range(cells[35], at, "chop", 1.0, range));
    session_audio::apply_session_score_audio(&mut t, &mut ac, &Default::default());
    let heard = peak(&mut ac, 0.15);
    assert!(silence < 1e-6, "{silence}");
    assert!(heard > 0.001, "the event is heard at 35 cells: {heard}");
}
