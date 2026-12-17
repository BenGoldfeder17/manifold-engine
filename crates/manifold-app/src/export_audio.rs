//! `--export-audio <dir>`: run a game headlessly for a few frames and write the sounds it
//! registered from code to an assets folder that the CLI audio tools read
//! (`manifold audio list --dir assets --dir <dir>`), since those tools host no game code.

use crate::{HEADLESS_DT, tick_game};
use manifold_audio::{AudioEngine, AudioExportReport, ExportSounds, REGISTERED_SOUNDS_DIR};
use manifold_gameplay::{ManifoldGame, PlayerInput};
use std::path::Path;

/// Frames `--export-audio` runs before it exports: as many as `--headless-shot` renders.
pub const EXPORT_AUDIO_FRAMES: u32 = 4;

/// Run `game` headlessly (no window, no GPU) on a silent Audio Center with the built-in content
/// and export the sounds it registered from code to `dir`
/// (`AudioCenter::export_sounds(dir, ExportSounds::InMemory)`: WAV files and
/// `registered_sounds/sounds.toml`). The app syncs the audio once, as a window does at start-up,
/// then for each of `frames` frames calls [`tick_game`] with no input and `sync_audio`, which
/// registers the sounds queued by `GameSession::register_sound` / `register_sound_with`. So the
/// sounds registered when the game is built, in its first `frames` ticks and in
/// `on_level_loaded` hooks those ticks trigger are exported. A sound registered later (on a
/// level change, on demand) is exported only by the game itself: call
/// `audio.with_center(|ac| ac.export_sounds(dir, ExportSounds::InMemory))` after it is
/// registered. A game whose own `sync_audio` never registers the queued sounds exports none.
///
/// Errors when the files cannot be written or the Audio Center's lock is poisoned.
pub fn export_game_audio<G: ManifoldGame + ?Sized>(
    game: &mut G,
    frames: u32,
    dir: &Path,
) -> Result<AudioExportReport, String> {
    let audio = AudioEngine::silent();
    game.sync_audio(&audio);
    for _ in 0..frames {
        let _ = tick_game(game, PlayerInput::default(), HEADLESS_DT);
        game.sync_audio(&audio);
    }
    audio
        .with_center(|ac| ac.export_sounds(dir, ExportSounds::InMemory))
        .ok_or_else(|| "the Audio Center's lock is poisoned; no sound was exported".to_string())?
}

/// What `--export-audio` prints: each sound and file, or that there was none, and the command to
/// run next.
pub(crate) fn describe_audio_export(report: &AudioExportReport, dir: &Path, frames: u32) -> String {
    let mut o = if report.written.is_empty() {
        format!(
            "No sound registered from code within {frames} frames; wrote an empty {} (a game that registers sounds later exports them itself with AudioCenter::export_sounds)\n",
            report.manifest.display()
        )
    } else {
        format!(
            "Exported {} sound(s) registered from code to {} (manifest {}):\n",
            report.written.len(),
            dir.join(REGISTERED_SOUNDS_DIR).display(),
            report.manifest.display()
        )
    };
    for (slug, path) in &report.written {
        o.push_str(&format!("  {slug} -> {}\n", path.display()));
    }
    for s in &report.skipped {
        o.push_str(&format!("  skipped {s}\n"));
    }
    o.push_str(&format!(
        "Next: manifold audio list --dir assets --dir {} (also preview <slug>, validate, score and timeline)\n",
        dir.display()
    ));
    o
}
