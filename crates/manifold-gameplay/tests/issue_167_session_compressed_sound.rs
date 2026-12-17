//! Issue 167: a game registers a long bed compressed (`GameSession::register_compressed_sound`
//! with a `manifold_audio::VorbisClip`): it is queued, listed and carried like any registered
//! sound, and the Audio Center keeps it compressed.

use manifold_assets::AssetRegistry;
use manifold_audio::{AudioBus, AudioCenter, SoundOptions, VorbisClip};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, session_audio};

fn room() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn bed() -> VorbisClip {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../manifold-audio/tests/fixtures/bursts_mono.ogg");
    VorbisClip::from_ogg(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_compressed_sound_is_queued_listed_and_kept_compressed() {
    let mut s = GameSession::new(room(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let options = SoundOptions::new(AudioBus::Ambience, true).with_gain(0.6);
    s.register_compressed_sound("forest_bed", bed(), options.clone()).unwrap();
    let r = s.sound_registration("forest_bed").unwrap();
    assert!(r.compressed && r.queued);
    assert_eq!((r.frames, r.channels, r.sample_rate), (44_403, 1, 44_100));
    assert_eq!(r.options, options);

    // Carried through replace_world while still queued.
    s.replace_world(room(), PostProfile::CleanModern);
    assert!(s.sound_registration("forest_bed").is_some_and(|r| r.compressed && r.queued));

    let mut ac = AudioCenter::new(44_100);
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert!(!s.sound_registration("forest_bed").unwrap().queued);
    let held = ac.compressed_clip("forest_bed").expect("kept compressed").clone();
    assert_eq!(held.len_frames(), 44_403);
    assert_eq!(ac.entry("forest_bed").unwrap().default_gain, 0.6);
    assert!(ac.set_ambience("forest_bed", 0.0));
    let mut out = vec![0.0f32; 20_000];
    ac.render_stereo(&mut out);
    assert!(out.iter().any(|s| s.abs() > 0.01), "it plays");

    // A plain registration of the same slug replaces it with a decoded clip.
    s.register_sound("forest_bed", held.decode(), AudioBus::Ambience, true);
    assert!(!s.sound_registration("forest_bed").unwrap().compressed);
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert!(ac.compressed_clip("forest_bed").is_none());
}

#[test]
fn a_refused_compressed_sound_says_why() {
    let mut s = GameSession::new(room(), AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    let e = s.register_compressed_sound("", bed(), SoundOptions::default()).unwrap_err();
    assert!(e.contains("the slug is empty"), "{e}");
    let e = s.register_compressed_sound("x", bed(), SoundOptions::default().with_pitch_variance(2.0)).unwrap_err();
    assert!(e.contains("pitch_variance"), "{e}");
    assert!(s.sound_registrations().is_empty());
    assert_eq!(s.setup_warnings.iter().filter(|w| w.contains("not registered")).count(), 2);
}
