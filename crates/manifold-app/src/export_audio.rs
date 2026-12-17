//! `--export-audio <dir>`: run a game headlessly for a few frames and write the sounds it
//! registered from code to an assets folder that the CLI audio tools read
//! (`manifold audio list --dir <game assets> --dir <engine assets> --dir <dir>`), since those
//! tools host no game code.

use crate::{HEADLESS_DT, tick_game};
use manifold_audio::{AudioEngine, AudioExportReport, ExportSounds, REGISTERED_SOUNDS_DIR};
use manifold_gameplay::{ManifoldGame, PlayerInput};
use std::path::{Path, PathBuf};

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
/// run next: every folder of the game's assets search path (`assets`, earlier first) and then
/// `dir`, as absolute paths so it can be run from the engine's root.
pub(crate) fn describe_audio_export(report: &AudioExportReport, dir: &Path, frames: u32, assets: &[PathBuf]) -> String {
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
    let dirs: String = assets
        .iter()
        .map(PathBuf::as_path)
        .chain([dir])
        .map(|d| {
            let d = std::path::absolute(d).unwrap_or_else(|_| d.to_path_buf()).display().to_string();
            if d.contains(' ') { format!(" --dir \"{d}\"") } else { format!(" --dir {d}") }
        })
        .collect();
    o.push_str(&format!(
        "Next, from the engine's root: cargo run -p manifold-cli -- audio list{dirs} (also preview <slug>, validate, score and timeline)\n"
    ));
    o
}

#[cfg(test)]
mod tests {
    use super::describe_audio_export;
    use manifold_audio::AudioExportReport;
    use std::path::{Path, PathBuf};

    #[test]
    fn the_next_command_names_the_game_assets_the_engine_assets_and_the_export() {
        let assets = [PathBuf::from("games/purr park/assets"), PathBuf::from("../../assets")];
        let out = describe_audio_export(&AudioExportReport::default(), Path::new("out/game_audio"), 4, &assets);
        // Absolute paths (the command runs from the engine's root), quoted when they hold a space.
        let arg = |p: &str| {
            let d = std::path::absolute(p).unwrap();
            assert!(d.is_absolute());
            let d = d.display().to_string();
            if d.contains(' ') { format!("\"{d}\"") } else { d }
        };
        assert!(arg("games/purr park/assets").starts_with('"'));
        let expected = format!(
            "cargo run -p manifold-cli -- audio list --dir {} --dir {} --dir {} (",
            arg("games/purr park/assets"),
            arg("../../assets"),
            arg("out/game_audio")
        );
        assert!(out.contains(&expected), "{out}\nexpected: {expected}");
        assert!(out.contains("No sound registered from code within 4 frames"), "{out}");
    }
}
