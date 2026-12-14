//! A sound queued by `GameSession::register_sound` and not yet synced survives
//! `GameSession::replace_world` in the same frame: the next audio sync registers it, whichever
//! of the two calls came first.

use manifold_assets::AssetRegistry;
use manifold_audio::{AudioBus, AudioCenter, AudioClip, AudioEngine};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{GameSession, ManifoldGame, session_audio};

const SR: u32 = 22_050;

fn room_world(w: u32, d: u32) -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(w, d, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0);
    b.finish(LevelMeta { spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0), ..LevelMeta::default() })
}

fn session() -> GameSession {
    GameSession::new(room_world(3, 3), AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// A 0.2 s sine at `hz`, made in memory.
fn sine(hz: f32) -> AudioClip {
    let n = (SR as f32 * 0.2) as usize;
    AudioClip::from_mono((0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.3).collect(), SR)
}

struct Game(GameSession);

impl ManifoldGame for Game {
    fn title(&self) -> &str {
        "replace_world sounds"
    }
    fn session(&self) -> &GameSession {
        &self.0
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.0
    }
}

#[test]
fn a_sound_registered_before_replace_world_is_registered_by_the_next_sync() {
    let mut s = session();
    s.register_sound("wind", sine(110.0), AudioBus::Ambience, true);
    s.replace_world(room_world(4, 2), PostProfile::CleanModern);
    assert_eq!(s.world.len(), 8, "the world was replaced");

    let mut ac = AudioCenter::builtin_starter(SR);
    assert!(ac.clip_id("wind").is_none());
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert!(ac.clip_id("wind").is_some(), "the queued registration crossed the swap");
    let entry = ac.entry("wind").expect("entry");
    assert_eq!((entry.bus, entry.looping), (AudioBus::Ambience, true));
    assert!(ac.runtime_warnings().is_empty(), "{:?}", ac.runtime_warnings());

    // Applied once: the queue is empty afterwards.
    let n = ac.entries().len();
    session_audio::apply_pending_sounds(&mut s, &mut ac);
    assert_eq!(ac.entries().len(), n);
}

#[test]
fn either_order_works_through_the_default_sync() {
    let engine = AudioEngine::silent();
    let mut game = Game(session());
    let s = game.session_mut();
    // Before the swap, and the same slug again plus another after it: one entry per slug, the
    // later clip wins (as two registrations before a sync do without a swap).
    s.register_sound("wind", sine(110.0), AudioBus::Ambience, true);
    s.register_sound("gust", sine(150.0), AudioBus::Sfx, false);
    s.replace_world(room_world(2, 2), PostProfile::CleanModern);
    let s = game.session_mut();
    s.register_sound("wind", sine(220.0), AudioBus::Ambience, true);
    s.register_sound("hail", sine(330.0), AudioBus::Sfx, false);
    let n = engine.with_center(|ac| ac.entries().len()).unwrap();
    game.sync_audio(&engine);
    engine
        .with_center(|ac| {
            assert!(ac.runtime_warnings().is_empty(), "{:?}", ac.runtime_warnings());
            assert_eq!(ac.entries().len(), n + 3, "wind, gust and hail, each once");
            for slug in ["wind", "gust", "hail"] {
                assert!(ac.clip_id(slug).is_some(), "{slug} registered");
            }
            let wind = ac.clip("wind").expect("wind clip");
            assert_eq!(wind.samples_left, sine(220.0).samples_left, "the registration made after the swap wins");
            let before = ac.inspect().active_voices;
            assert!(ac.play_sfx("gust", 0.0, 0.0, 1.0));
            assert_eq!(ac.inspect().active_voices, before + 1, "a sound from before the swap plays");
        })
        .unwrap();
}
