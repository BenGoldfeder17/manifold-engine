//! Sounds registered from code, written to files and read back. The CLI audio tools host no
//! game code, so a game exports the sounds it registered ([`AudioCenter::export_sounds`];
//! `manifold_app::export_game_audio` and the game binaries' `--export-audio <dir>` flag) and the
//! tools load that folder next to the game's assets (`manifold audio list --dir assets --dir
//! <dir>`). [`AudioCenter::load_from_dirs`] registers every sound a folder's
//! [`REGISTERED_SOUNDS_MANIFEST`] lists again, with its options, as the game did.

use crate::{AudioBus, AudioCenter, AudioClip, MAX_PITCH_VARIANCE, SoundOptions, decode_audio_file_report};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Folder of an assets folder that holds exported sounds: one WAV file per sound and the
/// manifest [`REGISTERED_SOUNDS_MANIFEST`]. It is outside `audio/` and `music/`, so the files
/// are not also loaded as dropped files.
pub const REGISTERED_SOUNDS_DIR: &str = "registered_sounds";

/// The manifest of exported sounds, relative to the assets folder.
pub const REGISTERED_SOUNDS_MANIFEST: &str = "registered_sounds/sounds.toml";

/// Which entries [`AudioCenter::export_sounds`] writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExportSounds {
    /// Sounds with no file behind them: those registered from code (`register_sound`,
    /// `register_sound_with`, also embedded files a game decodes itself), entries whose `path`
    /// is empty.
    InMemory,
    /// Every entry that has decoded audio, file-backed and built-in ones included.
    All,
}

/// What [`AudioCenter::export_sounds`] wrote.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct AudioExportReport {
    /// The manifest written (`<dir>/registered_sounds/sounds.toml`).
    pub manifest: PathBuf,
    /// Each exported sound's slug and the WAV file written for it, in catalog order.
    pub written: Vec<(String, PathBuf)>,
    /// Selected entries that were not written, as `<slug>: <reason>` (an entry without decoded
    /// audio).
    pub skipped: Vec<String>,
}

/// `registered_sounds/sounds.toml`.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegisteredSoundsFile {
    #[serde(default)]
    sounds: Vec<RegisteredSound>,
}

/// One `[[sounds]]` entry. Numbers are `f64` so that the file holds the shortest decimal of
/// each `f32` (`0.7`, not `0.699999988079071`); they are read back as the same `f32`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegisteredSound {
    slug: String,
    /// File name inside `registered_sounds/`.
    file: String,
    #[serde(default = "default_bus")]
    bus: AudioBus,
    #[serde(default)]
    looping: bool,
    #[serde(default = "unit_gain")]
    gain: f64,
    #[serde(default)]
    pitch_variance: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rolloff: Option<f64>,
}

fn default_bus() -> AudioBus {
    AudioBus::Sfx
}

fn unit_gain() -> f64 {
    1.0
}

/// `v` as the `f64` of its shortest decimal form.
fn short_f64(v: f32) -> f64 {
    format!("{v}").parse().unwrap_or(v as f64)
}

const MANIFEST_HEADER: &str = "\
# Sounds a game registered from code, exported by AudioCenter::export_sounds
# (`--export-audio <dir>` on a game binary). An Audio Center that loads this assets folder
# (AudioCenter::load_from_dirs, `manifold audio ... --dir <dir>`) registers each sound again
# with these options, as GameSession::register_sound_with does. Written by the engine: an
# export replaces this file.

";

/// A file name for `slug`: ASCII letters, digits, `_`, `-` and `.` kept, anything else `_`, no
/// leading `.`, at most 64 characters, `sound` when nothing is left; made unique (ignoring case,
/// for case-insensitive file systems) among `used` with `_<clip_id>` and then a counter.
fn file_stem_for(slug: &str, clip_id: u16, used: &mut HashSet<String>) -> String {
    let mut stem: String = slug
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') { c } else { '_' })
        .take(64)
        .collect();
    stem = stem.trim_start_matches('.').to_string();
    if stem.is_empty() {
        stem = "sound".into();
    }
    let mut candidate = stem.clone();
    let mut n = 1u32;
    while !used.insert(candidate.to_ascii_lowercase()) {
        candidate = if n == 1 { format!("{stem}_{clip_id}") } else { format!("{stem}_{clip_id}_{n}") };
        n += 1;
    }
    candidate
}

/// `clip` as a 32-bit IEEE float WAV (one channel for a mono clip), so it reads back exactly.
fn encode_clip_wav_f32(clip: &AudioClip) -> Vec<u8> {
    let frames = clip.len_frames();
    let channels = clip.channels();
    let right = clip.right();
    let data_bytes = (frames * channels as usize * 4) as u32;
    let mut wav = Vec::with_capacity(56 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(48 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&clip.sample_rate.to_le_bytes());
    wav.extend_from_slice(&(clip.sample_rate * 4 * channels as u32).to_le_bytes());
    wav.extend_from_slice(&(4 * channels).to_le_bytes());
    wav.extend_from_slice(&32u16.to_le_bytes());
    // Non-PCM formats carry the frame count in a `fact` chunk.
    wav.extend_from_slice(b"fact");
    wav.extend_from_slice(&4u32.to_le_bytes());
    wav.extend_from_slice(&(frames as u32).to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        wav.extend_from_slice(&clip.samples_left[i].to_le_bytes());
        if channels == 2 {
            wav.extend_from_slice(&right[i].to_le_bytes());
        }
    }
    wav
}

/// True for a plain file name: no folder separators, not `.` or `..`.
fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', ':'])
}

impl AudioCenter {
    /// Write sounds to `dir` so that the CLI audio tools, which host no game code, can see them:
    /// one WAV file per sound in `<dir>/registered_sounds/` (32-bit float, mono or stereo as
    /// the clip is, at its own sample rate, so it reads back sample for sample) and the manifest
    /// `<dir>/registered_sounds/sounds.toml` listing each sound's slug, file, bus, looping,
    /// entry gain, pitch variation and rolloff ([`SoundOptions`]).
    /// [`AudioCenter::load_from_dirs`] on `dir` (for example `manifold audio list --dir assets
    /// --dir <dir>`) registers them again, so `list`, `preview`, `validate`, `score` and
    /// `timeline` see the game's sounds next to its files.
    ///
    /// `which` picks the entries: [`ExportSounds::InMemory`] the sounds registered from code (no
    /// file behind them), [`ExportSounds::All`] every entry with decoded audio. File names are
    /// the slugs, with characters other than ASCII letters, digits, `_`, `-` and `.` replaced
    /// by `_` and made unique; the manifest keeps the real slug. The manifest is replaced as a
    /// whole (with no sounds, it lists none); WAV files of an earlier export that this one does
    /// not write again are left in the folder, unused. Category and description are not kept
    /// (a reloaded sound is in category `"game"`), and an `All` export stores a gain below 0 as
    /// 0 and a pitch variation above [`MAX_PITCH_VARIANCE`] as that maximum (the mixer plays
    /// them the same).
    ///
    /// Errors when the folder or a file cannot be written.
    pub fn export_sounds(&self, dir: &Path, which: ExportSounds) -> Result<AudioExportReport, String> {
        let folder = dir.join(REGISTERED_SOUNDS_DIR);
        fs::create_dir_all(&folder).map_err(|e| format!("failed creating '{}': {e}", folder.display()))?;
        let mut report = AudioExportReport { manifest: dir.join(REGISTERED_SOUNDS_MANIFEST), ..Default::default() };
        let mut manifest = RegisteredSoundsFile::default();
        let mut used = HashSet::new();
        for e in &self.entries {
            if which == ExportSounds::InMemory && !e.path.is_empty() {
                continue;
            }
            let Some(clip) = self.clips.get(&e.clip_id).filter(|c| !c.is_empty()) else {
                report.skipped.push(format!("{}: no decoded audio", e.id));
                continue;
            };
            let file = format!("{}.wav", file_stem_for(&e.id, e.clip_id, &mut used));
            let path = folder.join(&file);
            // A clip kept compressed is decoded for the file (and the copy dropped).
            fs::write(&path, encode_clip_wav_f32(&clip.decoded()))
                .map_err(|err| format!("failed writing '{}': {err}", path.display()))?;
            manifest.sounds.push(RegisteredSound {
                slug: e.id.clone(),
                file,
                bus: e.bus,
                looping: e.looping,
                gain: short_f64(if e.default_gain.is_finite() { e.default_gain.max(0.0) } else { 0.0 }),
                pitch_variance: short_f64(if e.pitch_variance.is_finite() {
                    e.pitch_variance.clamp(0.0, MAX_PITCH_VARIANCE)
                } else {
                    0.0
                }),
                rolloff: self.clip_rolloff.get(&e.clip_id).map(|&r| short_f64(r)),
            });
            report.written.push((e.id.clone(), path));
        }
        let body = toml::to_string(&manifest).map_err(|e| format!("failed writing the sound manifest: {e}"))?;
        fs::write(&report.manifest, format!("{MANIFEST_HEADER}{body}"))
            .map_err(|e| format!("failed writing '{}': {e}", report.manifest.display()))?;
        Ok(report)
    }

    /// Register the sounds `dir`'s [`REGISTERED_SOUNDS_MANIFEST`] lists, if it has one (see
    /// [`AudioCenter::export_sounds`]), each as `register_sound_with` would; the entry's `path`
    /// is then its file. Returns the slugs registered; problems go to the load errors and
    /// warnings.
    pub(crate) fn load_registered_sounds(&mut self, dir: &Path) -> Vec<String> {
        let manifest = dir.join(REGISTERED_SOUNDS_MANIFEST);
        let Ok(raw) = fs::read_to_string(&manifest) else {
            return Vec::new();
        };
        let file: RegisteredSoundsFile = match toml::from_str(&raw) {
            Ok(f) => f,
            Err(e) => {
                self.report_load_error(format!("'{}' not used: {e}", manifest.display()));
                return Vec::new();
            }
        };
        let mut registered = Vec::new();
        for s in file.sounds {
            if !is_plain_file_name(&s.file) {
                self.report_load_error(format!(
                    "'{}': sound '{}' not registered: file '{}' must be a file name inside {REGISTERED_SOUNDS_DIR}/",
                    manifest.display(),
                    s.slug,
                    s.file
                ));
                continue;
            }
            let path = dir.join(REGISTERED_SOUNDS_DIR).join(&s.file);
            let clip = match decode_audio_file_report(&path) {
                Ok((clip, warnings)) => {
                    for w in warnings {
                        let msg = format!("'{}': {w}", path.display());
                        eprintln!("manifold-audio: {msg}");
                        if !self.load_warnings.contains(&msg) {
                            self.load_warnings.push(msg);
                        }
                    }
                    clip
                }
                Err(e) => {
                    self.report_load_error(format!("'{}': sound '{}' not registered: {e}", manifest.display(), s.slug));
                    continue;
                }
            };
            let options = SoundOptions {
                bus: s.bus,
                looping: s.looping,
                gain: s.gain as f32,
                pitch_variance: s.pitch_variance as f32,
                rolloff: s.rolloff.map(|r| r as f32),
            };
            match self.register_sound_with(&s.slug, clip, &options) {
                Ok(_) => {
                    if let Some(&idx) = self.slug_to_entry.get(&s.slug) {
                        let e = &mut self.entries[idx];
                        e.path = format!("{REGISTERED_SOUNDS_DIR}/{}", s.file);
                        e.description = format!("Sound '{}' registered from code, exported to a file", s.slug);
                    }
                    registered.push(s.slug);
                }
                Err(e) => self.report_load_error(format!("'{}': {e}", manifest.display())),
            }
        }
        registered
    }

    /// The Audio Center's catalog as `manifold audio list` prints it: a header with the entry,
    /// clip, compressed-clip and sample-memory counts, the load errors and warnings, then one line
    /// per entry (clip id, slug, bus, category, length, channels, sample memory, looping, file;
    /// `(from code)` for a sound registered from code, `[compressed]` for a clip kept compressed).
    /// A game can print it for its own Audio Center
    /// (`AudioEngine::with_center(|ac| print!("{}", ac.describe_catalog()))`).
    pub fn describe_catalog(&self) -> String {
        let status = self.inspect();
        let mut o = format!(
            "=== Manifold Audio Center ({} registered assets, {} loaded PCM clips ({} kept compressed), {:.1} MB of samples) ===\n",
            status.registered_assets,
            status.loaded_pcm_clips,
            status.compressed_clips,
            status.loaded_pcm_bytes as f64 / 1_048_576.0
        );
        for err in &self.load_errors {
            o.push_str(&format!("  [LOAD ERROR] {err}\n"));
        }
        for w in &self.load_warnings {
            o.push_str(&format!("  [LOAD WARN]  {w}\n"));
        }
        for e in &self.entries {
            let (channels, size) = match self.clips.get(&e.clip_id).filter(|c| !c.is_empty()) {
                Some(c) => {
                    (if c.is_mono() { "mono" } else { "stereo" }, format!("{:.1} KB", c.memory_bytes() as f64 / 1024.0))
                }
                None => ("-", "no audio".to_string()),
            };
            let path = if e.path.is_empty() { "(from code)" } else { e.path.as_str() };
            let compressed = self.clips.get(&e.clip_id).is_some_and(|c| c.vorbis().is_some());
            let path = if compressed { format!("{path} [compressed]") } else { path.to_string() };
            o.push_str(&format!(
                "  [{:3}] {:<32} | bus={:<8} | cat={:<11} | {:4.2}s | {:<6} {:>10} | loop={:<5} | {}\n",
                e.clip_id,
                e.id,
                e.bus.as_str(),
                e.category,
                e.duration_secs,
                channels,
                size,
                e.looping,
                path
            ));
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_are_safe_and_unique() {
        let mut used = HashSet::new();
        assert_eq!(file_stem_for("axe_chop", 500, &mut used), "axe_chop");
        assert_eq!(file_stem_for("Axe_Chop", 501, &mut used), "Axe_Chop_501", "unique ignoring case");
        assert_eq!(file_stem_for("../evil/name", 502, &mut used), "_evil_name");
        assert_eq!(file_stem_for("...", 503, &mut used), "sound");
        assert_eq!(file_stem_for("", 504, &mut used), "sound_504");
        assert_eq!(file_stem_for("bird song", 505, &mut used), "bird_song");
        assert_eq!(file_stem_for("bird?song", 505, &mut used), "bird_song_505");
        assert_eq!(file_stem_for("bird*song", 505, &mut used), "bird_song_505_2");
        assert_eq!(file_stem_for(&"x".repeat(100), 506, &mut used).len(), 64);
        assert!(is_plain_file_name("a.wav") && !is_plain_file_name("../a.wav") && !is_plain_file_name("a/b.wav"));
        assert!(!is_plain_file_name("C:a.wav") && !is_plain_file_name("..") && !is_plain_file_name(""));
    }

    #[test]
    fn float_wavs_read_back_exactly() {
        let mono = AudioClip::from_mono(vec![0.1, -0.25, 1.5, 0.0], 11_025);
        let stereo = AudioClip::from_stereo(vec![0.1, 0.2, 0.3], vec![-0.1, -0.2, 0.7], 48_000);
        for clip in [mono, stereo] {
            let back = crate::decode_wav(&encode_clip_wav_f32(&clip)).unwrap();
            assert_eq!(
                (back.samples_left, back.samples_right, back.sample_rate),
                (clip.samples_left, clip.samples_right, clip.sample_rate)
            );
        }
        assert_eq!(short_f64(0.7), 0.7);
        assert_eq!(short_f64(0.7) as f32, 0.7f32);
    }
}
