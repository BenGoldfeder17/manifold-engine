//! Issue 169: a game binary's `--export-audio <dir>` (`manifold_app::export_game_audio`) runs
//! the game headlessly, without a GPU, and writes the sounds it registers from code where the CLI
//! audio tools can read them (`AudioCenter::load_from_dirs`, `manifold audio list --dir ...`).

use manifold_app::{AppOptions, EXPORT_AUDIO_FRAMES, export_game_audio, run_game};
use manifold_assets::{AssetRegistry, starter_euclidean_blueprint};
use manifold_audio::{AudioBus, AudioCenter, AudioClip, SoundOptions};
use manifold_core::view::PostProfile;
use manifold_gameplay::{GameEvent, GameSession, ManifoldGame};
use std::path::PathBuf;

const SR: u32 = 22_050;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_app_issue169_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn tone(hz: f32, secs: f32) -> AudioClip {
    let n = (secs * SR as f32) as usize;
    AudioClip::from_mono((0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * 0.3).collect(), SR)
}

/// Registers `purr` when built and `chop` on tick `chop_on_tick` (1-based).
struct SoundGame {
    session: GameSession,
    ticks: u32,
    chop_on_tick: u32,
}

impl SoundGame {
    fn new(chop_on_tick: u32) -> Self {
        let world = starter_euclidean_blueprint().compile().expect("starter level compiles");
        let mut session = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
        session.register_sound("purr", tone(55.0, 0.3), AudioBus::Sfx, true);
        Self { session, ticks: 0, chop_on_tick }
    }
}

impl ManifoldGame for SoundGame {
    fn title(&self) -> &str {
        "sound game"
    }
    fn session(&self) -> &GameSession {
        &self.session
    }
    fn session_mut(&mut self) -> &mut GameSession {
        &mut self.session
    }
    fn on_tick(&mut self, _events: &[GameEvent], _dt: f32) {
        self.ticks += 1;
        if self.ticks == self.chop_on_tick {
            let opts =
                SoundOptions::new(AudioBus::Sfx, false).with_gain(0.7).with_pitch_variance(0.05).with_rolloff(0.1);
            self.session.register_sound_with("axe_chop", tone(300.0, 0.15), opts).unwrap();
        }
    }
}

#[test]
fn a_game_exports_the_sounds_it_registers() {
    let dir = temp_dir("export");
    let mut game = SoundGame::new(1);
    let report = export_game_audio(&mut game, 2, &dir).unwrap();
    assert_eq!(game.ticks, 2, "the game ran two frames");
    let slugs: Vec<&str> = report.written.iter().map(|(s, _)| s.as_str()).collect();
    assert_eq!(slugs, ["purr", "axe_chop"]);

    let ac = AudioCenter::load_from_dir(&dir, SR);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
    let chop = ac.entry("axe_chop").expect("exported");
    assert_eq!((chop.bus, chop.looping, chop.default_gain, chop.pitch_variance), (AudioBus::Sfx, false, 0.7, 0.05));
    assert_eq!(ac.sound_rolloff("axe_chop"), 0.1);
    assert!(ac.entry("purr").unwrap().looping);
    assert_eq!(ac.clip("purr").unwrap().samples_left, tone(55.0, 0.3).samples_left, "sample for sample");
}

#[test]
fn a_sound_registered_after_the_exported_frames_is_not_exported() {
    let dir = temp_dir("late");
    let mut game = SoundGame::new(EXPORT_AUDIO_FRAMES + 1);
    let report = export_game_audio(&mut game, EXPORT_AUDIO_FRAMES, &dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(report.written.iter().map(|(s, _)| s.as_str()).collect::<Vec<_>>(), ["purr"]);
}

#[test]
fn the_export_audio_flag_exports_without_a_window() {
    let opts = AppOptions::from_args(&["--export-audio".to_string(), "out/game_audio".to_string()]);
    assert_eq!(opts.export_audio, Some(PathBuf::from("out/game_audio")));
    assert!(opts.unknown_flags.is_empty(), "{:?}", opts.unknown_flags);
    assert_eq!(AppOptions::default().export_audio, None);

    let dir = temp_dir("flag");
    run_game(SoundGame::new(1), AppOptions { export_audio: Some(dir.clone()), ..AppOptions::default() })
        .expect("no window is opened");
    let ac = AudioCenter::load_from_dir(&dir, SR);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ac.entry("purr").is_some() && ac.entry("axe_chop").is_some());
    assert!(ac.load_errors().is_empty(), "{:?}", ac.load_errors());
}
