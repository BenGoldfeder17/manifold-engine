//! # Manifold Audio & Audio Center (`manifold-audio`)
//!
//! Centralized Unreal-Submix-style **Audio Center** for all sound effects, music tracks, ambient
//! environmental beds, UI stingers, and 3D portal-spatialized audio:
//! - **5 Mix Buses (`AudioBus`)**: `Master`, `Music`, `Ambience`, `Sfx`, and `Ui` with per-bus
//!   volume, mute, and automatic **sidechain music ducking** on alerts/UI chimes.
//! - **Dual-Deck Crossfading Music & Ambience Players**: Smooth equal-power crossfades between
//!   level soundtracks (`assets/music/*.wav` or `.ogg`), adaptive AI-chase tension music, and
//!   room/courtyard ambient beds (`assets/audio/ambient_*.wav`).
//! - **Named & Numeric Clip Registry**: Address any SFX, ambient loop, or music track by human-readable
//!   slug (`"laser_turret_pulse"`, `"track_helios_cyber_pulse"`) or `u16` clip ID, loaded from
//!   `assets/audio/audio_center.toml` or synthesized zero-IO via [`AudioCenter::builtin_starter`].
//! - **3D Portal-Aware Spatialization**: Propagates sound across Euclidean rooms and Non-Euclidean
//!   portals via [`manifold_core::view::hear`].
//! - **Cross-Platform Live & Headless Output**: Runs live on Windows (WASAPI), macOS Apple Silicon
//!   (CoreAudio), and Linux (ALSA/PipeWire) via `cpal`, plus deterministic [`AudioCenter::render_offline_wav`].

#![forbid(unsafe_code)]

pub mod authoring;
pub mod center;
mod compressed;
mod director;
mod emitters;
mod export;
mod limiter;
mod ogg_headers;
mod ogg_stream;
pub mod palette;
mod resample;
pub mod score;
mod sound_options;
pub mod tools;

pub use authoring::{
    AudioValidation, PALETTE_TEMPLATE, RenderStats, SCORE_TEMPLATE, TIMELINE_HUM_GAIN, TimelineRender,
};
pub use center::{
    AudioAssetEntry, AudioBus, AudioCenterCatalog, MusicTrackSpec, builtin_audio_catalog_entries,
    builtin_music_track_specs, encode_stereo_music_wav_22khz,
};
pub use compressed::{COMPRESSED_MIN_SECS, VorbisClip};
pub use director::{BindingCondition, BindingSignal, MAX_CURVE_POINTS, MAX_FADE_SECS, MAX_PENDING_STINGERS, MAX_STEMS};
pub use emitters::{EmitterFrame, MAX_EMITTERS};
pub use export::{AudioExportReport, ExportSounds, REGISTERED_SOUNDS_DIR, REGISTERED_SOUNDS_MANIFEST};
pub use limiter::{LIMITER_KNEE, OutputLimiter};
pub use ogg_stream::OggDecode;
pub use palette::{ChooseMode, GAME_EVENT_SOUND_NAMES, PaletteFile, SOUND_CUE_NAMES, SoundDef};
pub use score::{
    AutoRuleDef, BUILTIN_PARAMETERS, BindingDef, EntryPoint, LayerDef, LevelScoreDef, MixRouteDef, MixTarget, ParamDef,
    ScoreFile, ScoreSettings, StateDef, StingerDef, SyncPoint, TimelineCue, TimelineFile, TrackMeta, TransitionDef,
    stock_score,
};
pub use sound_options::{MAX_PITCH_VARIANCE, SoundOptions, audible_distance_with};
pub use tools::{
    AudioCutOptions, AudioCutSegment, AudioLoopOptions, cut_audio_by_loudness, decode_audio_file,
    decode_audio_file_report, encode_clip_wav, make_seamless_loop,
};

use compressed::StoredClip;
use director::{Director, StemDeck};
use ogg_stream::PacketPlan;
use palette::Palette;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use manifold_core::consts::mat;
use manifold_core::view::{SoundAt, SoundCue, SoundKind, hear};
use manifold_core::world::{Pose, World};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Decoded PCM audio clip supporting both mono SFX and stereo music tracks.
///
/// A **mono** clip stores its samples once: `samples_left` holds them and `samples_right` is
/// empty. A stereo clip has two vectors of the same length. Read the right channel through
/// [`AudioClip::right`] (which gives the left samples for a mono clip) and ask
/// [`AudioClip::channels`] for the channel count instead of indexing `samples_right`. A long Ogg
/// Vorbis bed can stay compressed instead ([`VorbisClip`]).
#[derive(Clone, Debug)]
pub struct AudioClip {
    pub samples_left: Vec<f32>,
    /// Right channel; **empty for a mono clip** (see [`AudioClip::right`]).
    pub samples_right: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioClip {
    /// A mono clip: the samples are stored once (`samples_right` stays empty).
    pub fn from_mono(samples_mono: Vec<f32>, sample_rate: u32) -> Self {
        Self { samples_left: samples_mono, samples_right: Vec::new(), sample_rate: sample_rate.max(8_000) }
    }

    /// A stereo clip from two channels; the longer one is cut to the shorter one's length.
    pub fn from_stereo(mut left: Vec<f32>, mut right: Vec<f32>, sample_rate: u32) -> Self {
        let n = left.len().min(right.len());
        left.truncate(n);
        right.truncate(n);
        Self { samples_left: left, samples_right: right, sample_rate: sample_rate.max(8_000) }
    }

    /// Channels stored: 1 for a mono clip (empty `samples_right`), else 2.
    pub fn channels(&self) -> u16 {
        if self.is_mono() { 1 } else { 2 }
    }

    /// True when the clip stores one channel (`samples_right` is empty).
    pub fn is_mono(&self) -> bool {
        self.samples_right.is_empty()
    }

    /// The right channel's samples: `samples_right`, or the left samples for a mono clip.
    pub fn right(&self) -> &[f32] {
        if self.is_mono() { &self.samples_left } else { &self.samples_right }
    }

    /// Bytes of sample memory the clip holds (4 per stored sample).
    pub fn memory_bytes(&self) -> usize {
        (self.samples_left.len() + self.samples_right.len()) * std::mem::size_of::<f32>()
    }

    /// Store a stereo clip whose two channels are identical as mono (empties `samples_right`).
    /// Returns true when the clip changed. The sound is the same; the memory is halved.
    pub fn compact(&mut self) -> bool {
        if self.is_mono() || self.samples_left.len() != self.samples_right.len() {
            return false;
        }
        if self.samples_left.iter().zip(&self.samples_right).any(|(l, r)| l.to_bits() != r.to_bits()) {
            return false;
        }
        self.samples_right = Vec::new();
        true
    }

    pub fn len_frames(&self) -> usize {
        if self.is_mono() { self.samples_left.len() } else { self.samples_left.len().min(self.samples_right.len()) }
    }

    pub fn is_empty(&self) -> bool {
        self.len_frames() == 0
    }

    pub fn duration_secs(&self) -> f32 {
        self.duration_secs_f64() as f32
    }

    /// Clip length in seconds at full precision (used to wrap looping play positions).
    pub fn duration_secs_f64(&self) -> f64 {
        self.len_frames() as f64 / self.sample_rate.max(1) as f64
    }
}

/// Voices quieter than this after distance attenuation are not played.
pub const MIN_AUDIBLE_GAIN: f32 = 0.004;

/// Distance attenuation of built-in cues, and of every clip without a rolloff of its own
/// ([`SoundOptions::rolloff`]): `1 / (1 + 0.35 d^2)` (`d` in cells).
pub const DEFAULT_ROLLOFF: f32 = 0.35;

fn distance_attenuation(d: f32, rolloff: f32) -> f32 {
    1.0 / (1.0 + rolloff * d * d)
}

/// Distance (cells) beyond which a sound of `gain` is inaudible:
/// `sqrt(max(gain / MIN_AUDIBLE_GAIN - 1, 0) / 0.35)`; 0 for `gain <= MIN_AUDIBLE_GAIN` or NaN.
///
/// This is the mixer's cut-off for the default rolloff (0.35) and a catalog entry gain of 1
/// (gain 1 reaches about 27 cells, gain 4 about 53). A palette sound with a smaller `rolloff`
/// or a larger entry gain stays audible farther than this, so a range derived from it can cut
/// such a sound early: give those sounds an explicit range (`GameSession::play_sfx_at_range`).
/// [`audible_distance_with`] is the same for another rolloff.
pub fn audible_distance(gain: f32) -> f32 {
    audible_distance_with(gain, DEFAULT_ROLLOFF)
}

/// A playback-rate multiplier as the mixer uses it: clamped to `0.25..=4.0`, NaN -> `1.0`.
pub(crate) fn clamp_pitch(pitch: f32) -> f32 {
    if pitch.is_nan() { 1.0 } else { pitch.clamp(0.25, 4.0) }
}

#[derive(Clone, Debug)]
struct ActiveVoice {
    kind: SoundKind,
    bus: AudioBus,
    pan: f32,
    gain: f32,
    pitch: f32,
    /// Seconds since the voice started (`f64` so long clips stay sample-accurate).
    age: f64,
    duration: f64,
    /// Palette entry that started the voice (for its voice limit), or [`NO_TAG`].
    tag: u16,
    /// A score stinger or bridge: on the music bus but not ducked.
    music_cue: bool,
}

/// [`ActiveVoice::tag`] of voices no palette entry started.
pub(crate) const NO_TAG: u16 = u16::MAX;
/// Most one-shot voices at once; a new voice beyond it replaces the oldest.
pub(crate) const MAX_VOICES: usize = 48;

/// One looping track on a [`CrossfadeDeck`].
///
/// `fade` is the crossfade parameter in `0..=1`; the track's gain is `sin(fade * PI/2)`, so a
/// track fading in from 0 and one fading out from 1 at the same rate sum to constant power.
/// `fade_rate` is in units per second: positive while fading in, negative while fading out,
/// zero when steady.
#[derive(Clone, Debug)]
struct LoopingDeckTrack {
    slug: String,
    clip_id: u16,
    /// Play position in seconds, kept in `0..clip_duration` (wrapped every sample).
    cursor_secs: f64,
    base_gain: f32,
    fade: f32,
    fade_rate: f32,
}

/// Most tracks a deck mixes at once; a fourth crossfade started inside three overlapping
/// crossfades drops the quietest outgoing track.
const MAX_DECK_TRACKS: usize = 3;

#[derive(Clone, Debug, Default)]
struct CrossfadeDeck {
    tracks: Vec<LoopingDeckTrack>,
    /// Slug of the track that is playing or fading in (the one that will remain).
    current: Option<String>,
}

impl CrossfadeDeck {
    fn current_slug(&self) -> Option<&str> {
        self.current.as_deref()
    }

    fn play(&mut self, slug: String, clip_id: u16, base_gain: f32, crossfade_secs: f32) {
        if self.current.as_deref() == Some(slug.as_str()) {
            return;
        }
        let base_gain = if base_gain.is_finite() { base_gain } else { 0.0 };
        if !crossfade_secs.is_finite() || crossfade_secs <= 0.01 || self.tracks.is_empty() {
            self.tracks.clear();
            self.tracks.push(LoopingDeckTrack {
                slug: slug.clone(),
                clip_id,
                cursor_secs: 0.0,
                base_gain,
                fade: 1.0,
                fade_rate: 0.0,
            });
            self.current = Some(slug);
            return;
        }
        let rate = 1.0 / crossfade_secs;
        // Everything audible fades out from where it is now, so nothing is cut off mid-fade.
        for t in &mut self.tracks {
            t.fade_rate = -rate;
        }
        if let Some(t) = self.tracks.iter_mut().find(|t| t.slug == slug) {
            // Coming back to a track that is still fading out: turn it around in place.
            t.fade_rate = rate;
            t.base_gain = base_gain;
        } else {
            self.tracks.push(LoopingDeckTrack {
                slug: slug.clone(),
                clip_id,
                cursor_secs: 0.0,
                base_gain,
                fade: 0.0,
                fade_rate: rate,
            });
        }
        while self.tracks.len() > MAX_DECK_TRACKS {
            let quietest = self
                .tracks
                .iter()
                .enumerate()
                .filter(|(_, t)| t.slug != slug)
                .min_by(|a, b| a.1.fade.total_cmp(&b.1.fade))
                .map(|(i, _)| i);
            match quietest {
                Some(i) => {
                    self.tracks.remove(i);
                }
                None => break,
            }
        }
        self.current = Some(slug);
    }

    fn stop(&mut self, fade_out_secs: f32) {
        self.current = None;
        if !fade_out_secs.is_finite() || fade_out_secs <= 0.01 {
            self.tracks.clear();
        } else {
            let rate = 1.0 / fade_out_secs;
            for t in &mut self.tracks {
                t.fade_rate = -rate;
            }
        }
    }

    fn sample(&mut self, dt: f64, clips: &HashMap<u16, Arc<StoredClip>>) -> [f32; 2] {
        let mut out = [0.0f32; 2];
        let dt32 = dt as f32;
        for t in &mut self.tracks {
            if t.fade_rate != 0.0 {
                t.fade = (t.fade + t.fade_rate * dt32).clamp(0.0, 1.0);
                if t.fade >= 1.0 && t.fade_rate > 0.0 {
                    t.fade_rate = 0.0;
                }
            }
            // Equal-power crossfade curve
            let g = (t.fade * FRAC_PI_2).sin();
            if let Some(clip) = clips.get(&t.clip_id) {
                let s = clip.sample_stereo_stepped(t.cursor_secs, true, dt * clip.sample_rate() as f64);
                out[0] += s[0] * t.base_gain * g;
                out[1] += s[1] * t.base_gain * g;
                let dur = clip.duration_secs_f64();
                t.cursor_secs += dt;
                if dur > 0.0 && t.cursor_secs >= dur {
                    t.cursor_secs = t.cursor_secs.rem_euclid(dur);
                }
            } else {
                t.cursor_secs += dt;
            }
        }
        self.tracks.retain(|t| !(t.fade_rate < 0.0 && t.fade <= 0.0));
        out
    }
}

/// Serializable inspection snapshot of [`AudioCenter`] for LLMs, HUDs, and CLI diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioCenterStatus {
    pub sample_rate: u32,
    pub registered_assets: usize,
    pub loaded_pcm_clips: usize,
    /// Bytes of sample memory held by the loaded clips: decoded samples
    /// ([`AudioClip::memory_bytes`]), and for clips kept compressed their packets and the blocks
    /// decoded so far ([`VorbisClip::memory_bytes`]).
    #[serde(default)]
    pub loaded_pcm_bytes: usize,
    /// How many of the loaded clips are kept compressed ([`VorbisClip`]).
    #[serde(default)]
    pub compressed_clips: usize,
    pub active_music_track: Option<String>,
    pub exploration_music_track: Option<String>,
    pub adaptive_chase_track: Option<String>,
    pub active_ambience_track: Option<String>,
    pub active_voices: usize,
    pub bus_volumes: HashMap<String, f32>,
    pub muted_buses: Vec<String>,
    /// Music state playing now (score), `None` when no music plays.
    #[serde(default)]
    pub music_state: Option<String>,
    /// State the game or the level asked for.
    #[serde(default)]
    pub base_music_state: Option<String>,
    /// Waiting transition: `(frame, state)`.
    #[serde(default)]
    pub pending_transition: Option<(u64, String)>,
    /// Layers of the playing state as `(clip, current gain)`.
    #[serde(default)]
    pub layer_gains: Vec<(String, f32)>,
    /// Smoothed value of every parameter.
    #[serde(default)]
    pub parameters: std::collections::BTreeMap<String, f32>,
    /// Output frames rendered so far.
    #[serde(default)]
    pub clock_frames: u64,
    /// Recent transitions `(frame, state)`.
    #[serde(default)]
    pub recent_transitions: Vec<(u64, String)>,
    /// `"stock"` or the score file installed.
    #[serde(default)]
    pub score_source: String,
    /// Palette file installed, if any.
    #[serde(default)]
    pub palette_source: Option<String>,
    /// Diegetic emitters `(id, clip, current gain)`.
    #[serde(default)]
    pub emitters: Vec<(String, String, f32)>,
    /// Output limiter in use ([`AudioCenter::set_limiter`]).
    #[serde(default)]
    pub limiter: OutputLimiter,
    /// Unknown names the game asked for at run time (deduplicated).
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Centralized Audio Center managing all SFX, music tracks, ambient loops, mix buses, and 3D spatial voices.
#[derive(Clone, Debug)]
pub struct AudioCenter {
    pub sample_rate: f32,
    /// Gain of the synthesized luminaire hum (60 / 120 / 240 Hz sines on the ambience bus).
    /// `0.0` (off) in a new center; the window app sets it every frame from the session's
    /// `ambient_hum` switch ([`AudioEngine::set_ambient_hum`]).
    pub ambient_hum_gain: f32,
    /// Last stage of the mix ([`AudioCenter::set_limiter`]).
    limiter: OutputLimiter,
    bus_volumes: [f32; 5],
    bus_muted: [bool; 5],
    hum_phase: f32,
    noise_seed: u32,
    voices: Vec<ActiveVoice>,
    /// Music: the score's states on a crossfading deck of sample-locked stems.
    music_deck: StemDeck,
    ambience_deck: CrossfadeDeck,
    /// The level track (`@level` in the score), set by `play_music`.
    exploration_music: Option<String>,
    /// The adaptive chase track (`@chase` in the score).
    chase_music: Option<String>,
    duck_envelope: f32,
    entries: Vec<AudioAssetEntry>,
    slug_to_entry: HashMap<String, usize>,
    id_to_entry: HashMap<u16, usize>,
    clips: HashMap<u16, Arc<StoredClip>>,
    /// Distance rolloff of the clips registered with one ([`SoundOptions::rolloff`]), by clip
    /// id; every other clip uses [`DEFAULT_ROLLOFF`]. Looked up, never iterated.
    clip_rolloff: HashMap<u16, f32>,
    load_errors: Vec<String>,
    /// Files that loaded with a decoder warning (see [`AudioCenter::load_warnings`]).
    load_warnings: Vec<String>,
    /// Score runtime: states, transitions, parameters, stingers, bindings, mix routes.
    director: Director,
    /// Output frames rendered so far (the clock quantized transitions are scheduled on).
    clock: u64,
    palette: Option<Palette>,
    /// Game time reported by the game (`set_game_time`), for palette retrigger gaps.
    game_time: Option<f64>,
    /// Looping sources placed in the world (capacity reserved for `MAX_EMITTERS`).
    emitters: Vec<emitters::Emitter>,
    /// Loop positions of emitters out of earshot that gave up their slot (game thread only).
    parked_emitters: Vec<emitters::ParkedEmitter>,
    /// Unknown names asked for at run time (deduplicated, at most 64).
    warnings: Vec<String>,
}

/// Backwards-compatible alias to [`AudioCenter`].
pub type AudioMixer = AudioCenter;

impl AudioCenter {
    /// Create a fresh Audio Center initialized with the default 5-bus submix and the built-in
    /// 65-entry catalog metadata (49 SFX / ambience entries and 16 music tracks; no decoded
    /// audio yet). The synthesized luminaire hum is off (`ambient_hum_gain` is 0), so a center
    /// that plays nothing renders silence.
    pub fn new(sample_rate: u32) -> Self {
        let catalog = AudioCenterCatalog::default();
        let mut center = Self {
            sample_rate: sample_rate.max(8_000) as f32,
            ambient_hum_gain: 0.0,
            limiter: OutputLimiter::default(),
            bus_volumes: [
                catalog.master_volume,
                catalog.music_volume,
                catalog.ambience_volume,
                catalog.sfx_volume,
                catalog.ui_volume,
            ],
            bus_muted: [false; 5],
            hum_phase: 0.0,
            noise_seed: 0x1234_5678,
            voices: Vec::with_capacity(MAX_VOICES),
            music_deck: StemDeck::with_capacity(),
            ambience_deck: CrossfadeDeck::default(),
            exploration_music: None,
            chase_music: Some("track_chase_tension_percussion".into()),
            duck_envelope: 0.0,
            entries: Vec::new(),
            slug_to_entry: HashMap::new(),
            id_to_entry: HashMap::new(),
            clips: HashMap::new(),
            clip_rolloff: HashMap::new(),
            load_errors: Vec::new(),
            load_warnings: Vec::new(),
            director: Director::empty(sample_rate.max(8_000) as f32),
            clock: 0,
            palette: None,
            game_time: None,
            emitters: Vec::with_capacity(MAX_EMITTERS),
            parked_emitters: Vec::new(),
            warnings: Vec::new(),
        };
        center.apply_catalog(&catalog);
        center.install_stock_score();
        center
    }

    /// Record an unknown name the game asked for at run time (printed once).
    pub(crate) fn warn_once(&mut self, msg: String) {
        if self.warnings.len() < 64 && !self.warnings.contains(&msg) {
            eprintln!("manifold-audio: {msg}");
            self.warnings.push(msg);
        }
    }

    /// Unknown states, parameters, stingers or sounds the game asked for at run time.
    pub fn runtime_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Record a run-time problem (for example an unknown state requested by a rule): printed
    /// once on stderr and kept in [`AudioCenter::runtime_warnings`] and `inspect().warnings`.
    pub fn report_runtime_warning(&mut self, msg: String) {
        self.warn_once(msg);
    }

    /// Add a voice, replacing the oldest non-music voice at the limit so SFX bursts do not steal
    /// an active score stinger or bridge (never grows the reserved capacity).
    pub(crate) fn push_voice(&mut self, v: ActiveVoice) {
        if self.voices.len() >= MAX_VOICES {
            let evict = self.voices.iter().position(|voice| !voice.music_cue).unwrap_or(0);
            self.voices.remove(evict);
        }
        self.voices.push(v);
    }

    /// Zero-IO Audio Center with all 16 built-in music tracks ([`builtin_music_track_specs`], clip
    /// ids 100..115) synthesized in memory, plus the built-in catalog metadata. Sound effects and
    /// any music files come from `assets/` through [`AudioCenter::load_from_dir`] (or
    /// [`AudioCenter::load_from_dirs`]), which starts from this and replaces clips with the files
    /// it finds.
    pub fn builtin_starter(sample_rate: u32) -> Self {
        let mut center = Self::new(sample_rate);
        for spec in builtin_music_track_specs() {
            let wav = encode_stereo_music_wav_22khz(spec.duration_secs, spec.sample_fn);
            if let Ok(clip) = decode_wav(&wav) {
                center.register_clip(spec.clip_id, clip);
            }
        }
        center
    }

    /// Load Audio Center from `assets_dir` (`assets/audio/audio_center.toml`, `assets/audio/*`, `assets/music/*`).
    /// The same as [`AudioCenter::load_from_dirs`] with one folder.
    pub fn load_from_dir(assets_dir: &Path, sample_rate: u32) -> Self {
        Self::load_from_dirs(&[assets_dir.to_path_buf()], sample_rate)
    }

    /// [`AudioCenter::load_from_dir`] over an ordered search path of assets folders (a game's
    /// own folder before the engine's), earlier folders winning. Folders that do not exist are
    /// skipped.
    /// - Catalogs (`audio/audio_center.toml`) are merged: the last folder's catalog is applied
    ///   first, then each earlier folder's entries over it (an earlier folder wins by entry id).
    ///   An earlier folder's entry whose `clip_id` another slug of the merged catalog already
    ///   uses gets a free clip id instead (reported in [`AudioCenter::load_errors`]), so each
    ///   slug plays its own sound. Bus volumes come from the first folder that has a catalog.
    /// - Each entry's file is looked up in the folders in order, starting with the folder whose
    ///   catalog declared it. A clip is reported missing only if no folder has it.
    /// - Dropped `.wav` / `.ogg` files are discovered in every folder. Precedence is by folder,
    ///   not by path: a file of an entry's stem in an earlier folder than the one its clip came
    ///   from replaces that clip (`audio/sfx/footstep_wood.wav` in the game folder overrides the
    ///   engine's `audio/footstep_wood.wav`); a later folder's file of the same stem is skipped.
    ///   Two files of one stem inside one folder are still an error.
    /// - Sounds exported from code ([`AudioCenter::export_sounds`]: the folder's
    ///   `registered_sounds/sounds.toml`) are registered after the files, as
    ///   [`AudioCenter::register_sound_with`] registers them (a slug already in the catalog keeps
    ///   its id and gets the exported sound); an earlier folder's sound of a slug wins.
    /// - `audio/score.toml` and `audio/palette.toml` come from the first folder that has them.
    ///
    /// Entry paths stay relative to the folder their file came from.
    pub fn load_from_dirs(dirs: &[PathBuf], sample_rate: u32) -> Self {
        let mut center = Self::builtin_starter(sample_rate);
        let dirs: Vec<&Path> = dirs.iter().map(PathBuf::as_path).filter(|d| d.is_dir()).collect();

        let mut catalog_present = false;
        let mut catalogs: Vec<(usize, AudioCenterCatalog)> = Vec::new();
        for (fi, dir) in dirs.iter().enumerate() {
            let catalog_path = dir.join("audio/audio_center.toml");
            catalog_present |= catalog_path.is_file();
            if let Ok(raw) = fs::read_to_string(&catalog_path) {
                match toml::from_str::<AudioCenterCatalog>(&raw) {
                    Ok(cat) => catalogs.push((fi, cat)),
                    Err(e) => center.report_load_error(format!(
                        "'{}' is not a valid audio catalog, using the built-in catalog: {e}",
                        catalog_path.display()
                    )),
                }
            }
        }
        // The folder whose catalog declared each entry (none: the built-in catalog).
        let mut declared_in: HashMap<String, usize> = HashMap::new();
        if let Some((last_fi, last)) = catalogs.last() {
            center.apply_catalog(last);
            for e in &last.entries {
                declared_in.insert(e.id.clone(), *last_fi);
            }
            for (fi, cat) in catalogs.iter().rev().skip(1) {
                center.merge_catalog_entries(&cat.entries, dirs[*fi]);
                for e in &cat.entries {
                    declared_in.insert(e.id.clone(), *fi);
                }
            }
            let first = &catalogs[0].1;
            center.bus_volumes = [
                first.master_volume,
                first.music_volume,
                first.ambience_volume,
                first.sfx_volume,
                first.ui_volume,
            ];
        }

        // Load all cataloged WAV/OGG files. A catalog entry whose file is missing and that has
        // no synthesized audio is reported (after discovery, which may supply a dropped
        // replacement), so it never plays as the fallback beep.
        let entries_snapshot = center.entries.clone();
        let mut missing: Vec<String> = Vec::new();
        // The folder each entry's file was found in (by slug).
        let mut clip_from: HashMap<String, usize> = HashMap::new();
        for entry in &entries_snapshot {
            let declared = declared_in.get(&entry.id).copied();
            let found = declared
                .into_iter()
                .chain((0..dirs.len()).filter(|&fi| Some(fi) != declared))
                .map(|fi| (fi, dirs[fi].join(&entry.path)))
                .find(|(_, full)| full.is_file());
            if let Some((fi, full)) = found {
                clip_from.insert(entry.id.clone(), fi);
                if let Err(e) = center.load_clip_file(entry.clip_id, &full) {
                    center.report_load_error(format!("audio clip '{}' not loaded: {e}", entry.id));
                }
            } else if catalog_present && !center.clips.contains_key(&entry.clip_id) {
                missing.push(entry.id.clone());
            }
        }

        // Auto-discover user-dropped `.wav` / `.ogg` files anywhere under `audio/` and `music/`
        // of every folder, addressed by file stem (see `discover_audio_files` for the defaults).
        // Value: the folder and relative path of the dropped file that provides the stem.
        let mut discovered_from: HashMap<String, (usize, String)> = HashMap::new();
        for (fi, dir) in dirs.iter().enumerate() {
            for file in discover_audio_files(dir) {
                let stem = file.stem.as_str();
                if let Some(&idx) = center.slug_to_entry.get(stem) {
                    let own = center.entries[idx].clone();
                    if let Some((first_fi, first)) = discovered_from.get(stem) {
                        if *first_fi == fi {
                            center.report_load_error(format!(
                                "audio file '{}' not loaded: '{}' already provides the clip '{stem}' (clip names are file stems and must be unique)",
                                file.rel_path, first
                            ));
                        }
                        continue; // otherwise an earlier folder's file of this stem wins
                    }
                    if clip_from.get(stem).is_some_and(|&from| from <= fi) {
                        continue; // the catalog entry's own file (this or an earlier folder) wins
                    }
                    // The catalog's file is gone, or only a later folder has it: the dropped file
                    // with the same stem replaces it.
                    match center.load_clip_file(own.clip_id, &file.path) {
                        Ok(()) => {
                            let dur =
                                center.clips.get(&own.clip_id).map(|c| c.duration_secs()).unwrap_or(own.duration_secs);
                            let e = &mut center.entries[idx];
                            e.path = file.rel_path.clone();
                            e.duration_secs = dur;
                            missing.retain(|m| m != stem);
                            discovered_from.insert(stem.to_string(), (fi, file.rel_path.clone()));
                            clip_from.insert(stem.to_string(), fi);
                        }
                        Err(e) => center.report_load_error(format!("audio file not loaded: {e}")),
                    }
                    continue;
                }
                let next_id = center.next_free_clip_id();
                if let Err(e) = center.load_clip_file(next_id, &file.path) {
                    center.report_load_error(format!("audio file not loaded: {e}"));
                } else {
                    let dur = center.clips.get(&next_id).map(|c| c.duration_secs()).unwrap_or(1.0);
                    discovered_from.insert(stem.to_string(), (fi, file.rel_path.clone()));
                    clip_from.insert(stem.to_string(), fi);
                    center.register_entry(AudioAssetEntry {
                        clip_id: next_id,
                        id: stem.to_string(),
                        bus: file.bus,
                        category: file.category.clone(),
                        path: file.rel_path.clone(),
                        default_gain: file.gain,
                        looping: file.looping,
                        pitch_variance: 0.0,
                        ref_distance: 2.5,
                        duration_secs: dur,
                        description: format!("Custom discovered {} asset '{stem}'", file.category),
                    });
                }
            }
        }
        // Sounds a game exported from code (`registered_sounds/sounds.toml`), registered as the
        // game registers them; an earlier folder's sound of a slug wins.
        for dir in dirs.iter().rev() {
            for slug in center.load_registered_sounds(dir) {
                missing.retain(|m| *m != slug);
            }
        }
        let anywhere =
            if dirs.len() > 1 { format!(" in any of the {} assets folders", dirs.len()) } else { String::new() };
        for id in missing {
            let path = center.entry(&id).map(|e| e.path.clone()).unwrap_or_default();
            center.report_load_error(format!(
                "audio clip '{id}' is listed in audio_center.toml but its file '{path}' does not exist{anywhere} (and no file named '{id}.wav' / '{id}.ogg' was found under audio/ or music/)"
            ));
        }

        // The game's score and sound palette (both optional), each from the first folder that
        // has it. A file with errors is reported and not used; the engine's defaults stay in
        // place.
        for (rel, is_score) in [("audio/score.toml", true), ("audio/palette.toml", false)] {
            let Some((path, raw)) = dirs.iter().find_map(|dir| {
                let path = dir.join(rel);
                fs::read_to_string(&path).ok().map(|raw| (path, raw))
            }) else {
                continue;
            };
            let source = path.display().to_string();
            let res =
                if is_score { center.load_score_toml(&raw, &source) } else { center.load_palette_toml(&raw, &source) };
            if let Err(errs) = res {
                for e in errs {
                    center.report_load_error(format!("{rel} not used: {e}"));
                }
            }
        }

        center
    }

    /// Smallest clip id `>= 500` not used by any registered entry or decoded clip.
    fn next_free_clip_id(&self) -> u16 {
        let mut id = 500u16;
        while id < u16::MAX && (self.id_to_entry.contains_key(&id) || self.clips.contains_key(&id)) {
            id += 1;
        }
        id
    }

    /// [`AudioCenter::register_entry`] that also forgets the clip id an entry of the same slug
    /// had before, so the old id no longer leads to this entry.
    fn replace_entry(&mut self, entry: AudioAssetEntry) {
        if let Some(&idx) = self.slug_to_entry.get(&entry.id) {
            let old = self.entries[idx].clip_id;
            if old != entry.clip_id && self.id_to_entry.get(&old) == Some(&idx) {
                self.id_to_entry.remove(&old);
            }
        }
        self.register_entry(entry);
    }

    /// Register an earlier assets folder's catalog `entries` over the merged catalog (see
    /// [`AudioCenter::load_from_dirs`]): an entry replaces the one of the same slug; an entry
    /// whose clip id another slug already uses moves to a free id, with a load error naming both
    /// slugs, so neither plays the other's file.
    ///
    /// Clashes are judged against the catalog as it is after the merge, so the order of the
    /// lines does not matter: a slug that `entries` re-declares with a new id gives up its old id
    /// (a catalog may move `a` to another id and give `a`'s old id to `b`, or swap two ids),
    /// while a slug that keeps its old id or two slugs in `entries` claiming the same id still
    /// clash cleanly without overwriting either clip.
    fn merge_catalog_entries(&mut self, entries: &[AudioAssetEntry], dir: &Path) {
        // If `entries` repeats a slug, only the last declaration takes effect.
        let mut last_idx: HashMap<&str, usize> = HashMap::new();
        for (i, e) in entries.iter().enumerate() {
            last_idx.insert(e.id.as_str(), i);
        }
        let unique: Vec<&AudioAssetEntry> = entries
            .iter()
            .enumerate()
            .filter(|(i, e)| last_idx.get(e.id.as_str()) == Some(i))
            .map(|(_, e)| e)
            .collect();

        // Clip ids owned after the merge: base entries not re-declared keep theirs, and a
        // re-declared slug that keeps its previous clip_id retains ownership of it so a new slug
        // sharing that id is the one moved to a free id.
        let mut claimed: HashMap<u16, String> = self
            .entries
            .iter()
            .filter(|b| !last_idx.contains_key(b.id.as_str()))
            .map(|b| (b.clip_id, b.id.clone()))
            .collect();
        for e in &unique {
            if self.entry(&e.id).is_some_and(|old| old.clip_id == e.clip_id) {
                claimed.entry(e.clip_id).or_insert_with(|| e.id.clone());
            }
        }

        let mut clashing = Vec::new();
        let mut kept = Vec::new();
        for e in unique {
            match claimed.get(&e.clip_id) {
                Some(owner) if owner != &e.id => clashing.push((e.clone(), owner.clone())),
                _ => {
                    claimed.insert(e.clip_id, e.id.clone());
                    kept.push(e.clone());
                }
            }
        }
        for e in kept {
            self.replace_entry(e);
        }
        // Free ids are taken after the rest of this catalog is in, so none of its ids is taken.
        for (mut e, owner) in clashing {
            let free = self.next_free_clip_id();
            self.report_load_error(format!(
                "audio clip '{}' in '{}' has the clip_id {} that '{owner}' already uses; '{}' gets clip_id {free} instead (sounds are played by name)",
                e.id,
                dir.join("audio/audio_center.toml").display(),
                e.clip_id,
                e.id
            ));
            e.clip_id = free;
            self.replace_entry(e);
        }
    }

    /// True when the clip `slug` is registered and has decoded (or synthesized) audio.
    pub fn has_pcm(&self, slug: &str) -> bool {
        self.clip_id(slug).is_some_and(|id| self.clips.get(&id).is_some_and(|c| !c.is_empty()))
    }

    /// Length in seconds of the decoded audio of clip `slug`, if it has any.
    pub fn clip_duration_secs(&self, slug: &str) -> Option<f64> {
        let id = self.clip_id(slug)?;
        self.clips.get(&id).map(|c| c.duration_secs_f64())
    }

    /// Decoded audio of clip `slug`, if it has any. A clip kept compressed
    /// ([`AudioCenter::compressed_clip`]) is decoded in full the first time it is asked for here,
    /// and that copy is kept as long as the clip (it then costs the decoded size too).
    pub fn clip(&self, slug: &str) -> Option<&AudioClip> {
        let id = self.clip_id(slug)?;
        self.clips.get(&id).map(|c| c.pcm())
    }

    /// Clip `slug` when it is kept compressed ([`VorbisClip`]: a long Ogg Vorbis file, or a sound
    /// registered with [`AudioCenter::register_compressed_sound`]); `None` for a decoded clip.
    pub fn compressed_clip(&self, slug: &str) -> Option<&VorbisClip> {
        self.stored_clip(slug)?.vorbis()
    }

    /// Clip `slug` as it is held, without decoding a compressed clip.
    pub(crate) fn stored_clip(&self, slug: &str) -> Option<&StoredClip> {
        let id = self.clip_id(slug)?;
        self.clips.get(&id).map(|c| c.as_ref())
    }

    /// Record a clip or catalog that could not be loaded and print it on stderr, so a broken
    /// file is never silently replaced by the synthesized fallback sound.
    fn report_load_error(&mut self, msg: String) {
        eprintln!("manifold-audio: {msg}");
        self.load_errors.push(msg);
    }

    /// Clips or catalog files that failed to load in [`AudioCenter::load_from_dir`] /
    /// [`AudioCenter::load_from_dirs`] (and catalog entries that had to move to a free clip id).
    pub fn load_errors(&self) -> &[String] {
        &self.load_errors
    }

    /// Clip files that loaded but needed a work-around ([`AudioCenter::load_clip_file`]): an Ogg
    /// Vorbis file with damaged packets that were skipped, or one whose decoding stopped early.
    /// Each line names the file. These are warnings: the clip plays.
    pub fn load_warnings(&self) -> &[String] {
        &self.load_warnings
    }

    pub fn apply_catalog(&mut self, catalog: &AudioCenterCatalog) {
        let vol = |v: f32, cur: f32| if v.is_finite() { v.clamp(0.0, 1.5) } else { cur };
        self.bus_volumes = [
            vol(catalog.master_volume, self.bus_volumes[AudioBus::Master as usize]),
            vol(catalog.music_volume, self.bus_volumes[AudioBus::Music as usize]),
            vol(catalog.ambience_volume, self.bus_volumes[AudioBus::Ambience as usize]),
            vol(catalog.sfx_volume, self.bus_volumes[AudioBus::Sfx as usize]),
            vol(catalog.ui_volume, self.bus_volumes[AudioBus::Ui as usize]),
        ];
        self.entries.clear();
        self.slug_to_entry.clear();
        self.id_to_entry.clear();
        self.clip_rolloff.clear();
        for e in &catalog.entries {
            self.register_entry(e.clone());
        }
    }

    /// Register, or replace by slug, a catalog entry. The entry's clip uses the default distance
    /// rolloff afterwards (a rolloff set by [`AudioCenter::register_sound_with`] for that slug
    /// or clip id is forgotten).
    pub fn register_entry(&mut self, entry: AudioAssetEntry) {
        self.clip_rolloff.remove(&entry.clip_id);
        if let Some(&idx) = self.slug_to_entry.get(&entry.id) {
            self.clip_rolloff.remove(&self.entries[idx].clip_id);
            self.id_to_entry.insert(entry.clip_id, idx);
            self.entries[idx] = entry;
        } else {
            let idx = self.entries.len();
            self.slug_to_entry.insert(entry.id.clone(), idx);
            self.id_to_entry.insert(entry.clip_id, idx);
            self.entries.push(entry);
        }
    }

    pub fn entries(&self) -> &[AudioAssetEntry] {
        &self.entries
    }

    pub fn entry(&self, slug: &str) -> Option<&AudioAssetEntry> {
        let &idx = self.slug_to_entry.get(slug)?;
        self.entries.get(idx)
    }

    pub fn clip_id(&self, slug: &str) -> Option<u16> {
        self.entry(slug).map(|e| e.clip_id)
    }

    pub fn set_bus_volume(&mut self, bus: AudioBus, volume: f32) {
        if !volume.is_finite() {
            return;
        }
        self.bus_volumes[bus as usize] = volume.clamp(0.0, 1.5);
    }

    pub fn bus_volume(&self, bus: AudioBus) -> f32 {
        self.bus_volumes[bus as usize]
    }

    pub fn set_bus_muted(&mut self, bus: AudioBus, muted: bool) {
        self.bus_muted[bus as usize] = muted;
    }

    pub fn is_bus_muted(&self, bus: AudioBus) -> bool {
        self.bus_muted[bus as usize]
    }

    #[inline]
    fn effective_bus_gain(&self, bus: AudioBus) -> f32 {
        if self.bus_muted[AudioBus::Master as usize] || self.bus_muted[bus as usize] {
            return 0.0;
        }
        let master = self.bus_volumes[AudioBus::Master as usize];
        let b = self.bus_volumes[bus as usize];
        let duck = if bus == AudioBus::Music { 1.0 - self.duck_envelope.clamp(0.0, 0.65) } else { 1.0 };
        master * b * duck
    }

    /// Store `clip` under clip id `id`. A stereo clip whose channels are identical is stored as
    /// mono ([`AudioClip::compact`]).
    pub fn register_clip(&mut self, id: u16, mut clip: AudioClip) {
        clip.compact();
        self.clips.insert(id, Arc::new(clip.into()));
    }

    /// Register, or replace, a sound made in memory under `slug`, playable like any clip
    /// (`play_sfx`, positional sounds, emitters, `play_event` by slug). A new slug gets the id one
    /// above the highest clip id in use (or, when that would be `u16::MAX`, the first free id at
    /// or above 500); an existing slug keeps its id and gets the new clip, bus and `looping`
    /// (this also replaces a built-in or file clip of that slug). The entry plays at gain 1 with
    /// no pitch variation and the default distance rolloff, category `"game"`
    /// ([`AudioCenter::register_sound_with`] sets those). Returns the clip id, or `u16::MAX` when
    /// nothing was registered: an empty slug, a clip with no samples, a sample rate of 0, a
    /// non-finite sample, or no free id; a runtime warning ([`AudioCenter::runtime_warnings`])
    /// names the slug.
    ///
    /// The game's own `register_clip`, `register_entry` or `load_clip_file` on that id or slug
    /// replace the sound, and `apply_catalog` drops every registered sound (register again after
    /// it). A palette or score file is checked when it is loaded (at engine start), so it cannot
    /// name a sound registered later; to use one, call `AudioCenter::load_palette_toml`
    /// (palette) or `AudioCenter::load_score_toml` (score) through `AudioEngine::with_center`
    /// after the sound is registered.
    pub fn register_sound(&mut self, slug: &str, clip: AudioClip, bus: AudioBus, looping: bool) -> u16 {
        match self.register_sound_with(slug, clip, &SoundOptions::new(bus, looping)) {
            Ok(id) => id,
            Err(msg) => {
                self.report_runtime_warning(msg);
                u16::MAX
            }
        }
    }

    /// [`AudioCenter::register_sound`] with options ([`SoundOptions`]): the entry's gain, a
    /// random pitch variation per one-shot play, and the distance rolloff of positional plays
    /// of this sound (`play_sfx` with a distance, `GameSession::play_sfx_at`, palette entries
    /// without a `rolloff` of their own). Returns the clip id, or the reason nothing was
    /// registered (`sound '<slug>' not registered: ...`: what `register_sound` refuses, an
    /// option out of range, or no free clip id); nothing is added to the runtime warnings.
    /// Registering a slug again replaces its clip and every option.
    pub fn register_sound_with(&mut self, slug: &str, clip: AudioClip, options: &SoundOptions) -> Result<u16, String> {
        options.check_sound(slug, &clip).map_err(|why| format!("sound '{slug}' not registered: {why}"))?;
        let mut clip = clip;
        clip.compact();
        self.register_stored_sound(slug, clip.into(), options)
    }

    /// [`AudioCenter::register_sound_with`] for a sound kept compressed ([`VorbisClip`], from Ogg
    /// Vorbis bytes): it plays the same as its decoded clip would, but holds about its file size
    /// in memory and is decoded block by block while it plays. Use it for long beds (music,
    /// ambience, long loops). Refused, with the reason, for an empty slug, a clip with no frames
    /// or an option out of range.
    pub fn register_compressed_sound(
        &mut self,
        slug: &str,
        clip: VorbisClip,
        options: &SoundOptions,
    ) -> Result<u16, String> {
        options.check_compressed_sound(slug, &clip).map_err(|why| format!("sound '{slug}' not registered: {why}"))?;
        self.register_stored_sound(slug, clip.into(), options)
    }

    /// The id choice and catalog entry of [`AudioCenter::register_sound_with`] for a checked clip.
    fn register_stored_sound(&mut self, slug: &str, clip: StoredClip, options: &SoundOptions) -> Result<u16, String> {
        let refused = |why: &str| format!("sound '{slug}' not registered: {why}");
        let id = match self.clip_id(slug) {
            Some(id) => id,
            None => {
                // Highest id over entries and over clips registered by id alone (a maximum over
                // map keys does not depend on iteration order).
                let max = self.id_to_entry.keys().chain(self.clips.keys()).copied().max().unwrap_or(0);
                let id = max.checked_add(1).filter(|&id| id < u16::MAX).unwrap_or_else(|| self.next_free_clip_id());
                if self.id_to_entry.contains_key(&id) || self.clips.contains_key(&id) {
                    return Err(refused("no free clip id"));
                }
                id
            }
        };
        // `u16::MAX` is the "no clip" id (and what `next_free_clip_id` returns when 500..65534
        // are all taken): never handed out.
        if id == u16::MAX {
            return Err(refused("no free clip id"));
        }
        let duration_secs = clip.duration_secs();
        self.clips.insert(id, Arc::new(clip));
        self.register_entry(AudioAssetEntry {
            clip_id: id,
            id: slug.to_string(),
            bus: options.bus,
            category: "game".to_string(),
            path: String::new(),
            default_gain: options.gain,
            looping: options.looping,
            pitch_variance: options.pitch_variance,
            // Not read by the mixer; the rolloff is kept per clip id.
            ref_distance: 2.5,
            duration_secs,
            description: format!("Sound '{slug}' registered from memory"),
        });
        if let Some(rolloff) = options.rolloff {
            self.clip_rolloff.insert(id, rolloff);
        }
        Ok(id)
    }

    /// Distance rolloff of positional plays of clip `slug`: the one it was registered with
    /// ([`SoundOptions::rolloff`]), else [`DEFAULT_ROLLOFF`] (also for an unknown slug).
    pub fn sound_rolloff(&self, slug: &str) -> f32 {
        self.clip_id(slug).map_or(DEFAULT_ROLLOFF, |id| self.clip_rolloff_of(id))
    }

    /// Distance rolloff of clip `id` (see [`AudioCenter::sound_rolloff`]).
    pub(crate) fn clip_rolloff_of(&self, id: u16) -> f32 {
        self.clip_rolloff.get(&id).copied().unwrap_or(DEFAULT_ROLLOFF)
    }

    /// Decode the `.wav` / `.ogg` file at `path` and store it under clip id `id`. An Ogg Vorbis
    /// file at least [`COMPRESSED_MIN_SECS`] long is kept compressed ([`VorbisClip`]: about its
    /// file size in memory, decoded block by block while it plays, sample for sample the same
    /// sound). An Ogg Vorbis file with damaged packets still loads ([`decode_ogg_report`]); what
    /// was skipped is printed on stderr and kept in [`AudioCenter::load_warnings`].
    pub fn load_clip_file(&mut self, id: u16, path: &Path) -> Result<(), String> {
        let bytes = fs::read(path).map_err(|e| format!("failed reading '{}': {e}", path.display()))?;
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext != "ogg" {
            let clip = decode_wav(&bytes).map_err(|e| format!("'{}': {e}", path.display()))?;
            self.register_clip(id, clip);
            return Ok(());
        }
        let (d, plan) =
            decode_ogg_with(&bytes, OggMode::PcmAndPlan).map_err(|e| format!("'{}': {e}", path.display()))?;
        let warnings = d.warnings();
        for w in &warnings {
            let msg = format!("'{}': {w}", path.display());
            eprintln!("manifold-audio: {msg}");
            if !self.load_warnings.contains(&msg) {
                self.load_warnings.push(msg);
            }
        }
        match plan {
            Some(plan) if d.clip.duration_secs() >= COMPRESSED_MIN_SECS => {
                self.clips.insert(id, Arc::new(VorbisClip::from_plan(plan, warnings).into()));
            }
            _ => self.register_clip(id, d.clip),
        }
        Ok(())
    }

    /// Set the level's track (the score's `@level` layer) and, when the music state that plays
    /// it is the one playing (stock: `explore`, i.e. not in the chase music), crossfade to it
    /// now in `crossfade_secs`. Returns false for an unknown slug.
    pub fn play_music(&mut self, track_slug: &str, crossfade_secs: f32) -> bool {
        let Some(entry) = self.entry(track_slug).cloned() else {
            return false;
        };
        self.exploration_music = Some(entry.id.clone());
        self.director_play_level_track(crossfade_secs);
        true
    }

    /// Fade the music out, forget the level track and any pending transition or auto rule.
    pub fn stop_music(&mut self, fade_out_secs: f32) {
        self.exploration_music = None;
        self.director_stop(fade_out_secs);
    }

    /// Set the track of the score's `@chase` layer (stock: the music crossfaded in while the
    /// `threat` parameter is above 0.48). `None` disables the stock chase music.
    pub fn set_adaptive_chase_track(&mut self, track_slug: Option<&str>) {
        self.chase_music = track_slug.map(str::to_string);
    }

    /// Set the `threat` parameter (`0..1`). With the stock score this crossfades to the chase
    /// music above 0.48 and back below 0.20, as before; a game score uses it like any parameter.
    pub fn update_threat_mix(&mut self, threat_level: f32) {
        self.set_param_index(director::P_THREAT, threat_level);
    }

    /// Crossfade the continuous environmental Ambience bed to `ambience_slug`.
    pub fn set_ambience(&mut self, ambience_slug: &str, crossfade_secs: f32) -> bool {
        let Some(entry) = self.entry(ambience_slug).cloned() else {
            return false;
        };
        self.ambience_deck.play(entry.id, entry.clip_id, entry.default_gain, crossfade_secs);
        true
    }

    pub fn stop_ambience(&mut self, fade_out_secs: f32) {
        self.ambience_deck.stop(fade_out_secs);
    }

    /// Play a named SFX or UI asset by slug with explicit pan (`-1..1`), distance, and gain
    /// multiplier. A palette entry with that name plays instead when there is one.
    pub fn play_sfx(&mut self, slug: &str, pan: f32, distance: f32, gain: f32) -> bool {
        self.play_sfx_pitched(slug, pan, distance, gain, 1.0)
    }

    /// [`AudioCenter::play_sfx`] at playback rate `pitch`: `2.0` plays an octave up and twice
    /// as fast, `0.5` an octave down and twice as long. Clamped to `0.25..=4.0`; NaN plays as
    /// recorded. It multiplies the entry's own random pitch variation (and a palette entry's
    /// `pitch`).
    pub fn play_sfx_pitched(&mut self, slug: &str, pan: f32, distance: f32, gain: f32, pitch: f32) -> bool {
        let pitch = clamp_pitch(pitch);
        if self.palette.is_some() {
            let bus = self.entry(slug).map(|e| e.bus).unwrap_or(AudioBus::Sfx);
            if self.palette_play(slug, bus, pan, distance, gain, true, pitch).is_some() {
                return true;
            }
        }
        let Some(entry) = self.entry(slug).cloned() else {
            return false;
        };
        self.trigger_with_bus(
            SoundCue { kind: SoundKind::AssetClip(entry.clip_id), pan, distance, gain: gain * entry.default_gain },
            entry.bus,
            entry.pitch_variance,
            pitch,
        );
        true
    }

    /// Play a non-spatialized centered 2D UI sound effect by slug (gently ducking music). A
    /// palette entry with that name plays instead when there is one (its `duck` applies).
    pub fn play_ui(&mut self, slug: &str, gain: f32) -> bool {
        if self.palette.is_some() && self.palette_play(slug, AudioBus::Ui, 0.0, 0.0, gain, false, 1.0).is_some() {
            return true;
        }
        let Some(entry) = self.entry(slug).cloned() else {
            return false;
        };
        self.duck_envelope = self.duck_envelope.max(0.28);
        self.trigger_with_bus(
            SoundCue {
                kind: SoundKind::AssetClip(entry.clip_id),
                pan: 0.0,
                distance: 0.0,
                gain: gain * entry.default_gain,
            },
            AudioBus::Ui,
            0.0,
            1.0,
        );
        true
    }

    /// Spatialize and play a named SFX across Euclidean rooms and Non-Euclidean portals from `source` to `listener`.
    pub fn play_sfx_at(&mut self, world: &World, listener: Pose, source: Pose, slug: &str, gain: f32) -> bool {
        if self.palette_has(slug) {
            let at = SoundAt { kind: SoundKind::ImpactKnock, cell: source.cell, pos: [source.x, source.y], gain };
            if let Some(cue) = hear(world, &listener, &at, 16) {
                let bus = self.entry(slug).map(|e| e.bus).unwrap_or(AudioBus::Sfx);
                self.palette_play(slug, bus, cue.pan, cue.distance, gain, true, 1.0);
            }
            return true;
        }
        let Some(entry) = self.entry(slug).cloned() else {
            return false;
        };
        let raw = SoundAt {
            kind: SoundKind::AssetClip(entry.clip_id),
            cell: source.cell,
            pos: [source.x, source.y],
            gain: gain * entry.default_gain,
        };
        if let Some(cue) = hear(world, &listener, &raw, 16) {
            self.trigger_with_bus(cue, entry.bus, entry.pitch_variance, 1.0);
        }
        true
    }

    /// Trigger a spatialized [`SoundCue`] resolved through the manifold, automatically routing to loaded `.wav` clips when available.
    pub fn trigger(&mut self, cue: SoundCue) {
        if self.palette.is_some() && self.palette_trigger(&cue).is_some() {
            return;
        }
        let (mapped_kind, bus, pitch_var) = self.map_cue_to_catalog(cue.kind);
        self.trigger_with_bus(SoundCue { kind: mapped_kind, ..cue }, bus, pitch_var, 1.0);
    }

    fn map_cue_to_catalog(&mut self, kind: SoundKind) -> (SoundKind, AudioBus, f32) {
        match kind {
            SoundKind::Footstep(m) => {
                // Clips to try in order. Grass falls back to gravel for asset folders baked
                // before `footstep_grass` existed, then to the soft procedural step.
                let slugs: &[&str] = match m {
                    mat::CARPET => &["footstep_carpet"],
                    mat::BRUSHED_STEEL
                    | mat::RUSTED_IRON
                    | mat::DIAMOND_PLATE
                    | mat::COPPER_PATINA
                    | mat::GOLD_LEAF
                    | mat::SCIFI_HULL => &["footstep_metal"],
                    mat::WOOD_PLANKS | mat::PARQUET_WOOD | mat::DARK_WALNUT => &["footstep_wood"],
                    mat::GRASS_TURF => &["footstep_grass", "footstep_gravel"],
                    mat::DIRT_GRAVEL => &["footstep_gravel"],
                    _ => &["footstep_concrete"],
                };
                for slug in slugs {
                    if let Some(cid) = self.clip_id(slug)
                        && self.clips.contains_key(&cid)
                    {
                        return (SoundKind::AssetClip(cid), AudioBus::Sfx, 0.06);
                    }
                }
                (kind, AudioBus::Sfx, 0.05)
            }
            SoundKind::InteractChime => {
                self.duck_envelope = self.duck_envelope.max(0.24);
                if let Some(cid) = self.clip_id("terminal_chime")
                    && self.clips.contains_key(&cid)
                {
                    return (SoundKind::AssetClip(cid), AudioBus::Ui, 0.0);
                }
                (kind, AudioBus::Ui, 0.0)
            }
            SoundKind::ObjectiveComplete => {
                self.duck_envelope = self.duck_envelope.max(0.38);
                if let Some(cid) = self.clip_id("powerup_collect")
                    && self.clips.contains_key(&cid)
                {
                    return (SoundKind::AssetClip(cid), AudioBus::Ui, 0.0);
                }
                (kind, AudioBus::Ui, 0.0)
            }
            SoundKind::AgentAlert => {
                self.duck_envelope = self.duck_envelope.max(0.45);
                if let Some(cid) = self.clip_id("sentinel_alert_horn")
                    && self.clips.contains_key(&cid)
                {
                    return (SoundKind::AssetClip(cid), AudioBus::Sfx, 0.02);
                }
                (kind, AudioBus::Sfx, 0.0)
            }
            SoundKind::GlitchPulse | SoundKind::StaticBurst => {
                if let Some(cid) = self.clip_id("vhs_tape_glitch")
                    && self.clips.contains_key(&cid)
                {
                    return (SoundKind::AssetClip(cid), AudioBus::Sfx, 0.05);
                }
                (kind, AudioBus::Sfx, 0.0)
            }
            SoundKind::AssetClip(id) => {
                let bus = self
                    .id_to_entry
                    .get(&id)
                    .and_then(|&i| self.entries.get(i))
                    .map(|e| e.bus)
                    .unwrap_or(AudioBus::Sfx);
                (kind, bus, 0.0)
            }
            _ => (kind, AudioBus::Sfx, 0.0),
        }
    }

    /// `pitch` is the caller's playback rate (already clamped); it multiplies the jitter.
    fn trigger_with_bus(&mut self, cue: SoundCue, bus: AudioBus, pitch_variance: f32, pitch: f32) {
        if !cue.gain.is_finite() || (bus != AudioBus::Ui && !cue.distance.is_finite()) {
            return;
        }
        let rolloff = match cue.kind {
            SoundKind::AssetClip(id) => self.clip_rolloff_of(id),
            _ => DEFAULT_ROLLOFF,
        };
        let atten = if bus == AudioBus::Ui { 1.0 } else { distance_attenuation(cue.distance, rolloff) };
        let eff_gain = (cue.gain * atten).clamp(0.0, 1.5);
        if !eff_gain.is_finite() || eff_gain < MIN_AUDIBLE_GAIN {
            return;
        }
        let pan = if cue.pan.is_finite() { cue.pan.clamp(-1.0, 1.0) } else { 0.0 };
        let pitch = clamp_pitch(pitch);
        let jitter = if pitch_variance.is_finite() && pitch_variance > 0.0 {
            (1.0 + self.next_white_noise() * pitch_variance).clamp(0.75, 1.35)
        } else {
            1.0
        };

        let base_dur = match cue.kind {
            SoundKind::Footstep(_) => 0.18,
            SoundKind::LightClick | SoundKind::SwitchToggle => 0.09,
            SoundKind::LightBuzz => 0.35,
            SoundKind::ImpactKnock => 0.30,
            SoundKind::AgentStep => 0.24,
            SoundKind::AgentAlert => 0.90,
            SoundKind::Breath => 0.45,
            SoundKind::GlitchPulse | SoundKind::StaticBurst => 0.40,
            SoundKind::MarkerDrop => 0.20,
            SoundKind::ObjectiveComplete | SoundKind::InteractChime => 0.65,
            SoundKind::AmbientWhisper => 0.80,
            SoundKind::AssetClip(id) => self.clips.get(&id).map(|c| c.duration_secs_f64()).unwrap_or(0.5),
        };
        let rate = jitter * pitch;
        // A pitched clip lasts exactly its length at that rate (a short clip played fast must
        // not hold its last sample); unpitched voices keep their 50 ms minimum.
        let min_dur = if pitch == 1.0 { 0.05 } else { 1.0e-3 };
        self.push_voice(ActiveVoice {
            kind: cue.kind,
            bus,
            pan,
            gain: eff_gain,
            pitch: rate,
            age: 0.0,
            duration: (base_dur / rate as f64).max(min_dur),
            tag: NO_TAG,
            music_cue: false,
        });
    }

    /// Snapshot the current state of the Audio Center for HUDs, CLI inspection, or LLM debugging.
    pub fn inspect(&self) -> AudioCenterStatus {
        let mut bus_volumes = HashMap::new();
        let mut muted_buses = Vec::new();
        for b in AudioBus::ALL {
            bus_volumes.insert(b.as_str().into(), self.bus_volume(b));
            if self.is_bus_muted(b) {
                muted_buses.push(b.as_str().into());
            }
        }
        let active_music_track = self
            .music_deck
            .current
            .and_then(|(ids, n)| if n > 0 { self.id_to_entry.get(&ids[0]) } else { None })
            .and_then(|&i| self.entries.get(i))
            .map(|e| e.id.clone());
        AudioCenterStatus {
            sample_rate: self.sample_rate as u32,
            registered_assets: self.entries.len(),
            loaded_pcm_clips: self.clips.len(),
            loaded_pcm_bytes: self.clips.values().map(|c| c.memory_bytes()).sum(),
            compressed_clips: self.clips.values().filter(|c| c.vorbis().is_some()).count(),
            active_music_track,
            exploration_music_track: self.exploration_music.clone(),
            adaptive_chase_track: self.chase_music.clone(),
            active_ambience_track: self.ambience_deck.current_slug().map(str::to_string),
            active_voices: self.voices.len(),
            bus_volumes,
            muted_buses,
            music_state: self.music_state().map(str::to_string),
            base_music_state: self.base_music_state().map(str::to_string),
            pending_transition: self.pending_music_transition(),
            layer_gains: self.layer_gains(),
            parameters: self.parameters(),
            clock_frames: self.clock,
            recent_transitions: self.music_transition_log(),
            score_source: self.score_source().to_string(),
            palette_source: self.palette.as_ref().map(|p| p.source.clone()),
            emitters: self.emitter_status(),
            limiter: self.limiter,
            warnings: self.warnings.clone(),
        }
    }

    /// Choose the output limiter (default [`OutputLimiter::Tanh`]). It takes effect on the next
    /// rendered frame and changes nothing else; the Audio Center outlives sessions, so a game
    /// sets it once at start-up (`audio.with_center(|ac| ac.set_limiter(..))`).
    pub fn set_limiter(&mut self, limiter: OutputLimiter) {
        self.limiter = limiter;
    }

    /// The output limiter in use.
    pub fn limiter(&self) -> OutputLimiter {
        self.limiter
    }

    /// Render interleaved stereo `f32` audio frames (`[L0, R0, L1, R1, ...]`) mixing all 5 buses.
    ///
    /// The buses are summed and each channel then goes through the output limiter
    /// ([`OutputLimiter`], `tanh` by default), so every sample is inside `-1..=1` and a loud mix
    /// is compressed rather than clipped: with the default limiter a summed level of 0.5 comes
    /// out at 0.46 and 0.707 at 0.61.
    pub fn render_stereo(&mut self, out: &mut [f32]) {
        let dt = 1.0 / self.sample_rate;
        let dt64 = 1.0 / self.sample_rate as f64;
        let slew = dt / director::STEM_SLEW_SECS;
        let limiter = self.limiter;
        for frame in out.as_chunks_mut::<2>().0 {
            // Score: due transitions / stingers on this exact frame, parameter smoothing, mix routes.
            self.director_tick();
            if self.duck_envelope > 0.0 {
                self.duck_envelope = (self.duck_envelope - dt * 0.45).max(0.0);
            }

            let mut music_bus = self.effective_bus_gain(AudioBus::Music);
            let mut amb_bus = self.effective_bus_gain(AudioBus::Ambience);
            let mut sfx_bus = self.effective_bus_gain(AudioBus::Sfx);
            let mut ui_bus = self.effective_bus_gain(AudioBus::Ui);
            // Stingers and bridges ride the music bus without being ducked.
            let mut music_cue_bus = self.unducked_music_bus_gain();
            if !self.director.score.mix.is_empty() {
                let g = self.director.mix_gain;
                let m = g[AudioBus::Master as usize];
                music_bus *= g[AudioBus::Music as usize] * m;
                music_cue_bus *= g[AudioBus::Music as usize] * m;
                amb_bus *= g[AudioBus::Ambience as usize] * m;
                sfx_bus *= g[AudioBus::Sfx as usize] * m;
                ui_bus *= g[AudioBus::Ui as usize] * m;
            }

            // 1. Music submix deck (the score's states: sample-locked stems, equal-power crossfades)
            let mut mus = self.music_deck.sample(dt64, &self.clips, &self.director.params, slew);
            if self.director.music_lp_on {
                let cut = self.director.music_cutoff;
                mus = self.director.music_lp.process(mus, cut, self.sample_rate);
            }
            let mut left = mus[0] * music_bus;
            let mut right = mus[1] * music_bus;

            // 2. Ambience submix deck + subtle luminaire hum fallback
            let amb = self.ambience_deck.sample(dt64, &self.clips);
            self.hum_phase = (self.hum_phase + 60.0 * dt).fract();
            let p = self.hum_phase * std::f32::consts::TAU;
            let hum = ((p.sin() * 0.25) + ((2.0 * p).sin() * 0.50) + ((4.0 * p).sin() * 0.15)) * self.ambient_hum_gain;
            left += (amb[0] + hum) * amb_bus;
            right += (amb[1] + hum) * amb_bus;

            // 3. Spatial SFX & 2D UI submixes
            let noise = self.next_white_noise();
            for v in &mut self.voices {
                let s = synth_voice_sample(v, &self.clips, noise, dt64);
                let bus_g = match v.bus {
                    AudioBus::Ui => ui_bus,
                    AudioBus::Ambience => amb_bus,
                    AudioBus::Music if v.music_cue => music_cue_bus,
                    AudioBus::Music => music_bus,
                    _ => sfx_bus,
                };
                // Score cues play at their authored level next to the music deck (no pan law).
                let (l_pan, r_pan) =
                    if v.music_cue { (1.0, 1.0) } else { (((1.0 - v.pan) * 0.5).sqrt(), ((1.0 + v.pan) * 0.5).sqrt()) };
                left += s[0] * v.gain * bus_g * l_pan;
                right += s[1] * v.gain * bus_g * r_pan;
                v.age += dt64;
            }
            self.voices.retain(|v| v.age < v.duration);

            // 4. Diegetic emitters (looping sources placed in the world)
            if !self.emitters.is_empty() {
                let e = self.render_emitters(dt64, [sfx_bus, amb_bus, music_bus, ui_bus]);
                left += e[0];
                right += e[1];
            }

            if self.director.master_lp_on {
                let cut = self.director.master_cutoff;
                [left, right] = self.director.master_lp.process([left, right], cut, self.sample_rate);
            }

            // Output limiter (`tanh` unless the game chose another)
            frame[0] = limiter.apply(left);
            frame[1] = limiter.apply(right);
            self.clock += 1;
        }
    }

    /// Music bus gain without the sidechain duck (for stingers and bridges).
    fn unducked_music_bus_gain(&self) -> f32 {
        if self.bus_muted[AudioBus::Master as usize] || self.bus_muted[AudioBus::Music as usize] {
            return 0.0;
        }
        self.bus_volumes[AudioBus::Master as usize] * self.bus_volumes[AudioBus::Music as usize]
    }

    /// Render `duration_secs` of mixed stereo audio offline into a 16-bit PCM `.wav` byte vector.
    pub fn render_offline_wav(&mut self, duration_secs: f32) -> Vec<u8> {
        let sr = self.sample_rate as u32;
        let frames = ((duration_secs * self.sample_rate) as usize).max(1);
        let mut stereo = vec![0.0f32; frames * 2];
        self.render_stereo(&mut stereo);

        let data_bytes = (stereo.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for s in stereo {
            let pcm = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            wav.extend_from_slice(&pcm.to_le_bytes());
        }
        wav
    }

    /// Render an isolated preview of one catalog asset (`audio preview <slug>`) as a 16-bit
    /// stereo `.wav`: music and ambience assets play on their deck, everything else as a single
    /// centred voice, through this center's bus volumes, score and limiter.
    ///
    /// The preview is rendered on a private copy, so this center is not changed: its clock,
    /// music, ambience, voices, emitters and `ambient_hum_gain` are as before the call. The copy
    /// starts from silence (whatever plays here, and the luminaire hum, is left out), so the file
    /// holds only the asset. Copying the center allocates: call it from tools and game code, not
    /// from an audio callback.
    pub fn preview_wav(&self, slug: &str, duration_secs: f32) -> Result<Vec<u8>, String> {
        let entry = self.entry(slug).cloned().ok_or_else(|| format!("unknown audio asset '{slug}' in Audio Center"))?;
        if !self.clips.contains_key(&entry.clip_id) {
            return Err(format!(
                "audio asset '{slug}' has no decoded audio (file '{}' missing or unreadable)",
                entry.path
            ));
        }
        let mut scratch = self.clone();
        scratch.ambient_hum_gain = 0.0;
        scratch.stop_music(0.0);
        scratch.stop_ambience(0.0);
        scratch.voices.clear();
        scratch.emitters.clear();
        match entry.bus {
            AudioBus::Music => {
                scratch.play_music(slug, 0.0);
            }
            AudioBus::Ambience => {
                scratch.set_ambience(slug, 0.0);
            }
            AudioBus::Ui => {
                scratch.play_ui(slug, 1.0);
            }
            _ => {
                scratch.play_sfx(slug, 0.0, 0.0, 1.0);
            }
        }
        Ok(scratch.render_offline_wav(duration_secs))
    }

    /// [`AudioCenter::preview_wav`] under its older name. It used to start the asset on this
    /// center and switch the luminaire hum off for good; it now leaves the center unchanged.
    pub fn render_preview_wav(&mut self, slug: &str, duration_secs: f32) -> Result<Vec<u8>, String> {
        self.preview_wav(slug, duration_secs)
    }

    fn next_white_noise(&mut self) -> f32 {
        let mut x = self.noise_seed;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.noise_seed = x;
        ((x & 0xFFFF) as f32 / 32767.5) - 1.0
    }
}

/// A `.wav` / `.ogg` file found under `assets/audio/` or `assets/music/` and the catalog defaults
/// it gets when `audio_center.toml` does not list it.
#[derive(Clone, Debug)]
struct DiscoveredAudioFile {
    path: std::path::PathBuf,
    /// Path relative to the assets folder with `/` separators (`music/stems/boss_drums.wav`).
    rel_path: String,
    stem: String,
    bus: AudioBus,
    looping: bool,
    gain: f32,
    category: String,
}

/// Every `.wav` / `.ogg` under `assets/audio/` and `assets/music/` (sub-folders included, four
/// levels deep), sorted by path. Defaults by folder:
/// - files directly in `audio/`: bus `sfx`, one-shot, gain 0.8, category `audio` (as before);
/// - files directly in `music/`: bus `music`, looping, gain 0.8, category `music` (as before);
/// - `audio/ambience/**` or `audio/ambient/**`: bus `ambience`, looping, gain 0.65;
/// - `audio/ui/**`: bus `ui`, one-shot, gain 0.8;
/// - any other `audio/<folder>/**`: bus `sfx`, one-shot, gain 0.8, category `<folder>`;
/// - `music/<folder>/**` (stems, stingers): bus `music`, looping, gain 0.8, category `<folder>`.
fn discover_audio_files(assets_dir: &Path) -> Vec<DiscoveredAudioFile> {
    fn walk(dir: &Path, depth: u32, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                if depth < 4 {
                    walk(&p, depth + 1, out);
                }
            } else if p
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wav") || e.eq_ignore_ascii_case("ogg"))
            {
                out.push(p);
            }
        }
    }
    let mut found = Vec::new();
    for top in ["audio", "music"] {
        let root = assets_dir.join(top);
        let mut paths = Vec::new();
        walk(&root, 0, &mut paths);
        for path in paths {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let rel_inner: Vec<String> = path
                .strip_prefix(&root)
                .map(|r| r.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect())
                .unwrap_or_default();
            let folder = if rel_inner.len() > 1 { Some(rel_inner[0].to_ascii_lowercase()) } else { None };
            let (bus, looping, gain, category) = match (top, folder.as_deref()) {
                ("music", None) => (AudioBus::Music, true, 0.8, "music".to_string()),
                ("music", Some(f)) => (AudioBus::Music, true, 0.8, f.to_string()),
                (_, None) => (AudioBus::Sfx, false, 0.8, "audio".to_string()),
                (_, Some("ambience" | "ambient" | "ambiences")) => {
                    (AudioBus::Ambience, true, 0.65, "ambience".to_string())
                }
                (_, Some("ui")) => (AudioBus::Ui, false, 0.8, "ui".to_string()),
                (_, Some(f)) => (AudioBus::Sfx, false, 0.8, f.to_string()),
            };
            found.push(DiscoveredAudioFile {
                rel_path: format!("{top}/{}", rel_inner.join("/")),
                path: path.clone(),
                stem: stem.to_string(),
                bus,
                looping,
                gain,
                category,
            });
        }
    }
    found
}

/// Encode interleaved `f32` samples (`channels` per frame, clamped to `-1..1`) as a 16-bit PCM
/// RIFF/WAVE file.
pub fn encode_wav_pcm16(interleaved: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let channels = channels.max(1);
    let data_bytes = (interleaved.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2 * channels as u32).to_le_bytes());
    wav.extend_from_slice(&(2 * channels).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for s in interleaved {
        let pcm = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    wav
}

/// One output frame of voice `v`; `dt` is the output frame time in seconds (`1 / sample rate`).
fn synth_voice_sample(v: &ActiveVoice, clips: &HashMap<u16, Arc<StoredClip>>, noise: f32, dt: f64) -> [f32; 2] {
    let t64 = v.age * v.pitch as f64;
    let t = t64 as f32;
    match v.kind {
        SoundKind::AssetClip(id) => {
            if let Some(clip) = clips.get(&id)
                && !clip.is_empty()
            {
                return clip.sample_stereo_stepped(t64, false, dt * v.pitch as f64 * clip.sample_rate() as f64);
            }
            let env = (-t * 7.0).exp();
            let s = (t * 660.0 * std::f32::consts::TAU).sin() * env * 0.4;
            [s, s]
        }
        SoundKind::Footstep(m) => {
            let (freq, crisp) = match m {
                mat::CARPET => (95.0, 0.15),
                mat::GRASS_TURF => (85.0, 0.12),
                mat::BRUSHED_STEEL | mat::RUSTED_IRON | mat::DIAMOND_PLATE => (210.0, 0.55),
                mat::WOOD_PLANKS | mat::PARQUET_WOOD | mat::DARK_WALNUT => (140.0, 0.30),
                _ => (155.0, 0.42),
            };
            let env = (-t * 26.0).exp();
            let thud = (t * freq * std::f32::consts::TAU).sin();
            let s = (thud * (1.0 - crisp) + noise * crisp * (-t * 45.0).exp()) * env * 0.65;
            [s, s]
        }
        SoundKind::InteractChime | SoundKind::ObjectiveComplete => {
            let env = (-t * 5.0).exp();
            let f1 = (t * 880.0 * std::f32::consts::TAU).sin();
            let f2 = (t * 1318.5 * std::f32::consts::TAU).sin();
            let s = (f1 + f2) * 0.35 * env;
            [s, s]
        }
        SoundKind::AgentAlert => {
            let env = (t / 0.08).min(1.0) * (-t * 2.4).exp();
            let f = 145.0 - 35.0 * t;
            let s = ((t * f * std::f32::consts::TAU).sin() * 0.7 + noise * 0.25) * env * 0.7;
            [s, s]
        }
        SoundKind::LightClick | SoundKind::SwitchToggle => {
            let s = noise * (-t * 65.0).exp() * 0.7;
            [s, s]
        }
        SoundKind::LightBuzz | SoundKind::GlitchPulse | SoundKind::StaticBurst => {
            let env = (-t * 6.5).exp();
            let s = ((t * 120.0 * std::f32::consts::TAU).sin() * 0.5 + noise * 0.5) * env * 0.55;
            [s, s]
        }
        _ => {
            let env = (-t * 12.0).exp();
            let s = ((t * 180.0 * std::f32::consts::TAU).sin() * 0.6 + noise * 0.3) * env * 0.5;
            [s, s]
        }
    }
}

/// Live cross-platform audio output handle wrapping a thread-safe [`AudioCenter`] on `cpal::Stream`.
pub struct AudioEngine {
    center: Arc<Mutex<AudioCenter>>,
    _stream: Option<cpal::Stream>,
}

impl AudioEngine {
    /// Start live system audio output loaded from `assets_dir` (or zero-IO built-in fallback) if an audio device exists.
    pub fn start_with_assets(assets_dir: Option<&Path>) -> Self {
        Self::start_with_asset_dirs(&assets_dir.map(Path::to_path_buf).into_iter().collect::<Vec<_>>())
    }

    /// [`AudioEngine::start_with_assets`] over an ordered search path of assets folders, loaded
    /// with [`AudioCenter::load_from_dirs`] (earlier folders win). With no existing folder the
    /// built-in starter content is used.
    pub fn start_with_asset_dirs(dirs: &[PathBuf]) -> Self {
        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return Self::silent_with_asset_dirs(dirs);
        };
        let Ok(config) = device.default_output_config() else {
            return Self::silent_with_asset_dirs(dirs);
        };
        let sr = config.sample_rate();
        let channels = config.channels() as usize;
        let inner = Self::load_center(dirs, sr);
        let center = Arc::new(Mutex::new(inner));
        let center_cb = Arc::clone(&center);

        let stream_cfg: cpal::StreamConfig = config.into();
        // Scratch stereo buffer for devices that are not plain stereo; it only grows, so it is
        // allocated in the first buffer only. (The mix allocates nothing else for decoded clips;
        // a compressed clip allocates while it decodes a block, see `VorbisClip`.)
        let mut scratch: Vec<f32> = Vec::new();
        let mut reported_stream_error = false;
        let stream = device
            .build_output_stream(
                stream_cfg,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let Ok(mut ac) = center_cb.lock() else {
                        data.fill(0.0);
                        return;
                    };
                    if channels == 2 {
                        ac.render_stereo(data);
                    } else {
                        let frames = data.len() / channels.max(1);
                        if scratch.len() < frames * 2 {
                            scratch.resize(frames * 2, 0.0);
                        }
                        let stereo = &mut scratch[..frames * 2];
                        ac.render_stereo(stereo);
                        spread_stereo_to_channels(stereo, data, channels);
                    }
                },
                move |e| {
                    if !reported_stream_error {
                        reported_stream_error = true;
                        eprintln!("manifold-audio: output stream error, sound may stop: {e}");
                    }
                },
                None,
            )
            .map_err(|e| eprintln!("manifold-audio: no audio output stream ({e}), running silent"))
            .ok();

        if let Some(s) = &stream
            && let Err(e) = s.play()
        {
            eprintln!("manifold-audio: could not start the audio output stream: {e}");
        }
        Self { center, _stream: stream }
    }

    pub fn start_or_silent() -> Self {
        let dir = Path::new("assets");
        Self::start_with_assets(if dir.is_dir() { Some(dir) } else { None })
    }

    pub fn silent() -> Self {
        Self::silent_with_assets(None)
    }

    pub fn silent_with_assets(assets_dir: Option<&Path>) -> Self {
        Self::silent_with_asset_dirs(&assets_dir.map(Path::to_path_buf).into_iter().collect::<Vec<_>>())
    }

    /// [`AudioEngine::silent_with_assets`] over an ordered search path of assets folders (see
    /// [`AudioEngine::start_with_asset_dirs`]).
    pub fn silent_with_asset_dirs(dirs: &[PathBuf]) -> Self {
        Self { center: Arc::new(Mutex::new(Self::load_center(dirs, 44_100))), _stream: None }
    }

    /// The Audio Center for `dirs`: [`AudioCenter::load_from_dirs`] over the folders that
    /// exist, or the built-in starter content when none does.
    fn load_center(dirs: &[PathBuf], sample_rate: u32) -> AudioCenter {
        if dirs.iter().any(|d| d.is_dir()) {
            AudioCenter::load_from_dirs(dirs, sample_rate)
        } else {
            AudioCenter::builtin_starter(sample_rate)
        }
    }

    pub fn center(&self) -> &Arc<Mutex<AudioCenter>> {
        &self.center
    }

    pub fn with_center<R>(&self, f: impl FnOnce(&mut AudioCenter) -> R) -> Option<R> {
        let mut guard = self.center.lock().ok()?;
        Some(f(&mut guard))
    }

    pub fn play_music(&self, track_slug: &str, crossfade_secs: f32) {
        self.with_center(|ac| {
            ac.play_music(track_slug, crossfade_secs);
        });
    }

    pub fn set_ambience(&self, ambience_slug: &str, crossfade_secs: f32) {
        self.with_center(|ac| {
            ac.set_ambience(ambience_slug, crossfade_secs);
        });
    }

    pub fn play_sfx(&self, slug: &str, pan: f32, distance: f32, gain: f32) {
        self.with_center(|ac| {
            ac.play_sfx(slug, pan, distance, gain);
        });
    }

    /// [`AudioCenter::play_sfx_pitched`] on the live center.
    pub fn play_sfx_pitched(&self, slug: &str, pan: f32, distance: f32, gain: f32, pitch: f32) {
        self.with_center(|ac| {
            ac.play_sfx_pitched(slug, pan, distance, gain, pitch);
        });
    }

    pub fn play_ui(&self, slug: &str, gain: f32) {
        self.with_center(|ac| {
            ac.play_ui(slug, gain);
        });
    }

    pub fn set_bus_volume(&self, bus: AudioBus, volume: f32) {
        self.with_center(|ac| {
            ac.set_bus_volume(bus, volume);
        });
    }

    /// Set the gain of the synthesized luminaire hum (60 / 120 / 240 Hz on the ambience bus):
    /// `0.0` is off, and a value that is not finite counts as off; the gain is limited to
    /// `0..=0.2`. The window app calls this every frame with the session's
    /// `GameSession::ambient_hum_gain`, so a game picks the hum with `session.audio.ambient_hum`.
    pub fn set_ambient_hum(&self, gain: f32) {
        let gain = if gain.is_finite() { gain.clamp(0.0, 0.2) } else { 0.0 };
        self.with_center(|ac| ac.ambient_hum_gain = gain);
    }

    pub fn submit_cues(&self, cues: &[SoundCue], ambient_hum: f32) {
        self.submit_frame(cues, ambient_hum, 0.0);
    }

    /// Trigger the frame's `cues`, feed the `threat` parameter, and set the luminaire hum gain to
    /// `ambient_hum` as given (`0.0` for none).
    pub fn submit_frame(&self, cues: &[SoundCue], ambient_hum: f32, threat_level: f32) {
        if let Ok(mut ac) = self.center.lock() {
            ac.ambient_hum_gain = ambient_hum;
            ac.update_threat_mix(threat_level);
            for &c in cues {
                ac.trigger(c);
            }
        }
    }
}

/// Write interleaved stereo frames (`[L0, R0, L1, R1, ..]`) into a device buffer with
/// `channels` interleaved channels: mono devices get `(L+R)/2`, stereo and wider devices get
/// left and right on the first two channels and silence on the rest (centre, LFE and surround
/// channels are left empty rather than given a copy that would collapse the stereo image).
pub fn spread_stereo_to_channels(stereo: &[f32], data: &mut [f32], channels: usize) {
    let channels = channels.max(1);
    for (i, chunk) in data.chunks_exact_mut(channels).enumerate() {
        let (l, r) = match stereo.get(i * 2..i * 2 + 2) {
            Some(lr) => (lr[0], lr[1]),
            None => (0.0, 0.0),
        };
        if channels == 1 {
            chunk[0] = 0.5 * (l + r);
        } else {
            chunk[0] = l;
            chunk[1] = r;
            chunk[2..].fill(0.0);
        }
    }
}

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Decode a RIFF/WAVE file into an [`AudioClip`].
///
/// Chunks are found by id (`fmt ` and `data`), with each chunk's size and its pad byte honoured,
/// so files with `LIST`, `JUNK`, `fact`, `cue ` or other chunks before or after the audio decode
/// correctly. Supported encodings: integer PCM at 8 (unsigned), 16, 24 and 32 bits, IEEE float
/// at 32 and 64 bits, and `WAVE_FORMAT_EXTENSIBLE` wrapping either. Channels beyond the first
/// two are dropped; a one-channel file gives a mono clip (`samples_right` empty, see
/// [`AudioClip::channels`]). A `data` chunk whose declared size runs past
/// the end of the file (as written by some streaming recorders) is read up to the end.
pub fn decode_wav(bytes: &[u8]) -> Result<AudioClip, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let rd_u16 = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let rd_u32 = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);

    let mut fmt: Option<&[u8]> = None;
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = rd_u32(bytes, pos + 4) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        match id {
            b"fmt " => fmt = Some(body),
            b"data" => {
                data = Some(body);
                if fmt.is_some() {
                    break;
                }
            }
            _ => {}
        }
        // Chunks are word aligned: an odd-sized chunk is followed by one pad byte.
        pos = body_start.saturating_add(size).saturating_add(size & 1);
    }
    let fmt = fmt.ok_or("WAV file has no 'fmt ' chunk")?;
    let data = data.ok_or("WAV file has no 'data' chunk")?;
    if fmt.len() < 16 {
        return Err(format!("WAV 'fmt ' chunk is {} bytes (need at least 16)", fmt.len()));
    }
    let mut format_tag = rd_u16(fmt, 0);
    let channels = rd_u16(fmt, 2) as usize;
    let sample_rate = rd_u32(fmt, 4);
    let block_align = rd_u16(fmt, 12) as usize;
    let bits = rd_u16(fmt, 14);
    if format_tag == WAVE_FORMAT_EXTENSIBLE {
        // cbSize (2) + valid bits (2) + channel mask (4) + sub-format GUID (16); the first two
        // bytes of the GUID are the real format tag.
        if fmt.len() < 26 {
            return Err("WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk is too short".into());
        }
        format_tag = rd_u16(fmt, 24);
    }
    if channels == 0 {
        return Err("WAV file declares 0 channels".into());
    }
    if sample_rate == 0 {
        return Err("WAV file declares a sample rate of 0".into());
    }
    let bytes_per_sample = (bits as usize).div_ceil(8);
    let decode: fn(&[u8]) -> f32 = match (format_tag, bits) {
        (WAVE_FORMAT_PCM, 8) => |s| (s[0] as f32 - 128.0) / 128.0,
        (WAVE_FORMAT_PCM, 16) => |s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32_768.0,
        (WAVE_FORMAT_PCM, 24) => |s| (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
        (WAVE_FORMAT_PCM, 32) => |s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => |s| {
            let v = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            if v.is_finite() { v } else { 0.0 }
        },
        (WAVE_FORMAT_IEEE_FLOAT, 64) => |s| {
            let v = f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32;
            if v.is_finite() { v } else { 0.0 }
        },
        (WAVE_FORMAT_PCM, b) => return Err(format!("unsupported WAV PCM bit depth {b}")),
        (WAVE_FORMAT_IEEE_FLOAT, b) => return Err(format!("unsupported WAV float bit depth {b}")),
        (tag, _) => {
            return Err(format!("unsupported WAV encoding 0x{tag:04X} (only PCM and IEEE float are supported)"));
        }
    };
    let frame_bytes = block_align.max(channels * bytes_per_sample);
    if frame_bytes < channels * bytes_per_sample {
        return Err("WAV block alignment is smaller than one frame".into());
    }
    let num_frames = data.len() / frame_bytes;
    let mut samples_left = Vec::with_capacity(num_frames);
    // A one-channel file is a mono clip: its samples are stored once.
    let mut samples_right = Vec::with_capacity(if channels >= 2 { num_frames } else { 0 });
    for frame in data.chunks_exact(frame_bytes) {
        samples_left.push(decode(&frame[..bytes_per_sample]));
        if channels >= 2 {
            samples_right.push(decode(&frame[bytes_per_sample..2 * bytes_per_sample]));
        }
    }
    Ok(AudioClip { samples_left, samples_right, sample_rate })
}

/// Decode an Ogg Vorbis file to a clip.
///
/// Only Vorbis is decoded. A file whose Ogg pages hold no Vorbis stream (Opus, FLAC, Speex, ...)
/// fails with an error naming what it holds and how to convert it (an Opus, FLAC or Speex file
/// is named from its first page even when bytes after the pages, such as a tag, stop the full
/// page walk). In a file with several
/// streams per link (a Skeleton index, metadata or video next to the audio) the first Vorbis
/// stream of each link is decoded and the others are dropped. A chained file whose links differ
/// in channel count or sample rate is refused (one clip has one format). When the pages cannot
/// be walked (junk before or between them), the bytes go to the decoder unchanged.
///
/// The clip is exactly as long as the stream's final granule position (the frames a decoder
/// produces past it are dropped, so a loop wraps cleanly), a mono file gives a mono clip, and a
/// damaged audio packet is skipped instead of failing the file: [`decode_ogg_report`] returns
/// the same clip together with what was skipped.
pub fn decode_ogg(bytes: &[u8]) -> Result<AudioClip, String> {
    decode_ogg_report(bytes).map(|d| d.clip)
}

/// [`decode_ogg`] with a report ([`OggDecode`]): how many damaged Vorbis packets were skipped,
/// whether decoding stopped before the end of the file, and how many frames past the final
/// granule position were dropped.
///
/// A packet the decoder cannot read is skipped and the next one is decoded (as libvorbis does).
/// An empty (zero-byte) packet holds no audio: it is passed over, costs no sample and is not
/// damage ([`OggDecode::empty_packets`]). When the Ogg framing itself breaks (a bad page
/// checksum, a file cut short) or a later chain link has a bad header, the audio decoded so far
/// is returned with [`OggDecode::stopped_early`] set. It is an error when nothing could be
/// decoded, or when more than 8 packets and more than a quarter of the (non-empty) audio
/// packets had to be skipped.
pub fn decode_ogg_report(bytes: &[u8]) -> Result<OggDecode, String> {
    decode_ogg_with(bytes, OggMode::Pcm).map(|(d, _)| d)
}

/// What [`decode_ogg_with`] keeps: the samples, the packets a [`VorbisClip`] keeps, or both.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum OggMode {
    Pcm,
    Plan,
    PcmAndPlan,
}

/// [`decode_ogg_report`] that can also record the stream's packets for a [`VorbisClip`]. With
/// [`OggMode::Plan`] the returned clip holds no samples.
pub(crate) fn decode_ogg_with(bytes: &[u8], mode: OggMode) -> Result<(OggDecode, Option<PacketPlan>), String> {
    // The page walk is advisory: when it fails, the original bytes are decoded as they are.
    let walk = ogg_pages(bytes).ok();
    let mut first_vorbis_ident = None;
    let mut filtered = None;
    if let Some(pages) = &walk {
        let links = ogg_links(bytes, pages);
        // (a) A link without a Vorbis stream cannot be played.
        for (i, link) in links.iter().enumerate() {
            if link.vorbis.is_none() {
                let held: Vec<&str> = link.streams.iter().map(|s| ogg_codec_desc(s.1)).collect();
                let which = if links.len() > 1 {
                    format!("link {} of {} of the chained Ogg file", i + 1, links.len())
                } else {
                    "Ogg file".to_string()
                };
                return Err(format!(
                    "{which} holds {}; only Ogg Vorbis (or WAV) is supported: {OGG_CONVERT_HINT}",
                    held.join(" and ")
                ));
            }
        }
        // (b) Links whose Vorbis streams differ in channels or rate would be misread.
        let formats: Vec<(usize, u8, u32)> = links
            .iter()
            .enumerate()
            .filter_map(|(i, link)| {
                let (_, packet) = link.vorbis.clone()?;
                let id = ogg_stream::contain(|| lewton::header::read_header_ident(&bytes[packet]))?.ok()?;
                Some((i, id.audio_channels, id.audio_sample_rate))
            })
            .collect();
        first_vorbis_ident = formats.first().filter(|f| f.0 == 0).map(|f| (f.1, f.2));
        if let Some(&(i0, ch0, rate0)) = formats.first()
            && let Some(&(i, ch, rate)) = formats.iter().find(|f| (f.1, f.2) != (ch0, rate0))
        {
            return Err(format!(
                "chained Ogg file has Vorbis links in different formats ({ch0} ch {rate0} Hz \
                 in link {}, {ch} ch {rate} Hz in link {}); one clip plays one format: \
                 re-encode it as a single stream with any audio tool, e.g. \
                 `ffmpeg -i in.ogg -c:a libvorbis out.ogg`",
                i0 + 1,
                i + 1
            ));
        }
        // (c) Keep only the first Vorbis stream of each link when a link holds several.
        if links.iter().any(|l| l.streams.len() > 1) {
            let serials: Vec<u32> = links.iter().filter_map(|l| l.vorbis.as_ref().map(|v| v.0)).collect();
            filtered = Some(vorbis_only(bytes, pages, &serials));
        }
    }
    // (d) Decode with lewton.
    let input = filtered.as_deref().unwrap_or(bytes);
    // When the walk failed (e.g. a tag after the last page), a whole first page still names
    // the codec of a file that is not Vorbis.
    let first_codec = if walk.is_none() { ogg_first_page_codec(bytes) } else { None };
    let fail = |stage: &str, e: lewton::VorbisError| -> String {
        if !bytes.windows(4).any(|w| w == b"OggS") {
            return "not an Ogg file (no Ogg page found); only Ogg Vorbis (or WAV) is supported".to_string();
        }
        if let Some(codec) = first_codec.filter(|c| matches!(*c, "Opus" | "FLAC" | "Speex")) {
            return format!(
                "Ogg file holds {} (its first stream; the rest of the file is not a run of \
                 Ogg pages); only Ogg Vorbis (or WAV) is supported: {OGG_CONVERT_HINT}",
                ogg_codec_desc(codec)
            );
        }
        let format = match first_vorbis_ident {
            Some((ch, rate)) => format!(" (Vorbis stream: {ch} ch {rate} Hz)"),
            None => String::new(),
        };
        format!("Ogg Vorbis {stage} decode error: {e:?}{format}; if the file plays elsewhere, {OGG_CONVERT_HINT}")
    };
    let decoded = match mode {
        OggMode::Pcm => ogg_stream::decode_stream(input).map(|d| (d, None)),
        _ => ogg_stream::plan_stream(input, mode == OggMode::PcmAndPlan),
    };
    decoded.map_err(|e| match e {
        ogg_stream::StreamError::Header(e) => fail("header", e),
        ogg_stream::StreamError::Packet(e) => fail("packet", e),
        ogg_stream::StreamError::Damaged(skipped, packets) => format!(
            "Ogg Vorbis packet decode error: {skipped} of {packets} audio packets are damaged and \
             were skipped, which leaves too little audio to use; {OGG_CONVERT_HINT}"
        ),
    })
}

const OGG_CONVERT_HINT: &str = "re-encode it as Ogg Vorbis or WAV with any audio tool (for example Audacity, or `ffmpeg -i in.ogg -c:a libvorbis out.ogg`)";

/// One Ogg page as found by [`ogg_pages`]: byte ranges into the file and the header fields
/// the stream filter needs.
struct OggPage {
    /// The whole page (header, segment table and body).
    range: std::ops::Range<usize>,
    /// Header type flags (0x02 = first page of a logical stream).
    header_type: u8,
    serial: u32,
    /// Index of the link (chain element) the page belongs to.
    link: usize,
    /// The bytes of the page's first packet that lie on this page.
    first_packet: std::ops::Range<usize>,
}

impl OggPage {
    fn bos(&self) -> bool {
        self.header_type & 0x02 != 0
    }
}

/// The logical streams of one link, from its beginning-of-stream pages.
struct OggLink {
    /// (serial, codec) of each stream, in page order.
    streams: Vec<(u32, &'static str)>,
    /// Serial and identification-packet bytes of the link's first Vorbis stream.
    vorbis: Option<(u32, std::ops::Range<usize>)>,
}

/// Walk the Ogg pages of `bytes` back to back from offset 0, without checking CRCs (the
/// decoder does). Fails on anything that is not a page where one should start, a bad version,
/// a truncated page, or a first page that does not begin a stream. A link is a run of
/// beginning-of-stream pages and the pages after it up to the next beginning-of-stream page.
fn ogg_pages(bytes: &[u8]) -> Result<Vec<OggPage>, String> {
    let mut pages: Vec<OggPage> = Vec::new();
    let mut links = 0usize;
    let mut at = 0usize;
    while at < bytes.len() {
        let head = bytes.get(at..at + 27).ok_or_else(|| format!("truncated Ogg page header at byte {at}"))?;
        if &head[0..4] != b"OggS" {
            return Err(format!("no Ogg page at byte {at}"));
        }
        if head[4] != 0 {
            return Err(format!("Ogg page version {} at byte {at}", head[4]));
        }
        let header_type = head[5];
        let serial = u32::from_le_bytes([head[14], head[15], head[16], head[17]]);
        let segments = head[26] as usize;
        let lacing = bytes
            .get(at + 27..at + 27 + segments)
            .ok_or_else(|| format!("truncated Ogg segment table at byte {at}"))?;
        let body_start = at + 27 + segments;
        let body_len: usize = lacing.iter().map(|&l| l as usize).sum();
        let end = body_start + body_len;
        if end > bytes.len() {
            return Err(format!("truncated Ogg page at byte {at}"));
        }
        let first_len: usize = match lacing.iter().position(|&l| l < 255) {
            Some(last) => lacing[..=last].iter().map(|&l| l as usize).sum(),
            None => body_len,
        };
        let bos = header_type & 0x02 != 0;
        let link = match pages.last() {
            None if !bos => return Err("the first Ogg page does not begin a stream".into()),
            Some(prev) if !bos || prev.bos() => prev.link,
            _ => {
                links += 1;
                links - 1
            }
        };
        pages.push(OggPage {
            range: at..end,
            header_type,
            serial,
            link,
            first_packet: body_start..body_start + first_len,
        });
        at = end;
    }
    if pages.is_empty() {
        return Err("no Ogg page".into());
    }
    Ok(pages)
}

/// The codec of the stream begun by a whole Ogg page at offset 0, whatever follows it (only
/// used to word an error when [`ogg_pages`] fails on the whole file).
fn ogg_first_page_codec(bytes: &[u8]) -> Option<&'static str> {
    let segments = *bytes.get(26)? as usize;
    let body_len: usize = bytes.get(27..27 + segments)?.iter().map(|&l| l as usize).sum();
    let first = bytes.get(..27 + segments + body_len)?;
    let pages = ogg_pages(first).ok()?;
    Some(ogg_codec(&first[pages.first()?.first_packet.clone()]))
}

/// Group the beginning-of-stream pages of a successful walk into links.
fn ogg_links(bytes: &[u8], pages: &[OggPage]) -> Vec<OggLink> {
    let mut links: Vec<OggLink> = Vec::new();
    for page in pages.iter().filter(|p| p.bos()) {
        if links.len() <= page.link {
            links.push(OggLink { streams: Vec::new(), vorbis: None });
        }
        let link = &mut links[page.link];
        let codec = ogg_codec(&bytes[page.first_packet.clone()]);
        link.streams.push((page.serial, codec));
        if codec == "Vorbis" && link.vorbis.is_none() {
            link.vorbis = Some((page.serial, page.first_packet.clone()));
        }
    }
    links
}

/// The codec of a logical stream, from the magic at the start of its first packet.
fn ogg_codec(first_packet: &[u8]) -> &'static str {
    const MAGICS: [(&[u8], &str); 6] = [
        (b"\x01vorbis", "Vorbis"),
        (b"OpusHead", "Opus"),
        (b"\x7fFLAC", "FLAC"),
        (b"Speex   ", "Speex"),
        (b"fishead\0", "Skeleton"),
        (b"\x80theora", "Theora"),
    ];
    MAGICS.iter().find(|(magic, _)| first_packet.starts_with(magic)).map_or("unknown", |&(_, codec)| codec)
}

/// How an error names a stream of `codec` (a name from [`ogg_codec`]).
fn ogg_codec_desc(codec: &str) -> &'static str {
    match codec {
        "Vorbis" => "Vorbis audio",
        "Opus" => "Opus audio",
        "FLAC" => "FLAC audio",
        "Speex" => "Speex audio",
        "Skeleton" => "a Skeleton index",
        "Theora" => "Theora video",
        _ => "a stream of unknown codec",
    }
}

/// The pages of `bytes` that belong to stream `serials[link]` of their link, unchanged and in
/// order (their CRCs stay valid).
fn vorbis_only(bytes: &[u8], pages: &[OggPage], serials: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for page in pages {
        if serials.get(page.link) == Some(&page.serial) {
            out.extend_from_slice(&bytes[page.range.clone()]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_center_plays_music_crossfades_and_mixes_buses() {
        let mut ac = AudioCenter::builtin_starter(22_050);
        assert_eq!(ac.entries().len(), 65);
        assert!(ac.play_music("track_helios_cyber_pulse", 0.0));
        assert!(ac.set_ambience("ambient_reactor_drone", 0.0));
        ac.trigger(SoundCue { kind: SoundKind::InteractChime, pan: -0.3, distance: 1.0, gain: 1.0 });

        // Crossfade into adaptive chase music under high threat
        ac.update_threat_mix(0.85);
        assert_eq!(ac.inspect().active_music_track.as_deref(), Some("track_chase_tension_percussion"));

        let wav = ac.render_offline_wav(0.30);
        assert_eq!(&wav[0..4], b"RIFF");
        let clip = decode_wav(&wav).expect("decode generated stereo WAV");
        assert!(clip.samples_left.iter().any(|s| s.abs() > 0.03));
        assert!(clip.samples_right.iter().any(|s| s.abs() > 0.03));
    }

    fn music_entry(clip_id: u16, slug: &str, bus: AudioBus) -> AudioAssetEntry {
        AudioAssetEntry {
            clip_id,
            id: slug.into(),
            bus,
            category: "test".into(),
            path: format!("test/{slug}.wav"),
            default_gain: 1.0,
            looping: bus != AudioBus::Ui,
            pitch_variance: 0.0,
            ref_distance: 2.5,
            duration_secs: 1.0,
            description: String::new(),
        }
    }

    /// Render `secs` of audio in one-second blocks (keeps the buffer small for long renders).
    fn render_secs(ac: &mut AudioCenter, secs: usize) -> Vec<f32> {
        let sr = ac.sample_rate as usize;
        let mut last = vec![0.0f32; sr * 2];
        for _ in 0..secs {
            ac.render_stereo(&mut last);
        }
        last
    }

    #[test]
    fn music_deck_position_stays_in_time_past_ten_minutes() {
        let sr = 8_000u32;
        let mut ac = AudioCenter::new(sr);
        // A 6-second ramp clip, like the built-in loops.
        let n = 6 * sr as usize;
        let ramp: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
        ac.register_clip(900, AudioClip::from_mono(ramp, sr));
        ac.register_entry(music_entry(900, "test_ramp", AudioBus::Music));
        assert!(ac.play_music("test_ramp", 0.0));

        // 610 s of deck time: well past the point (512 s) where an f32 seconds counter
        // stepping by 1/8000 s stops advancing at the right rate.
        render_secs(&mut ac, 610);
        let pos = ac.music_deck.tracks[0].cursor_secs;
        assert!(
            (pos - 610.0f64.rem_euclid(6.0)).abs() < 1e-6,
            "deck position {pos} after 610 s, expected {}",
            610.0f64.rem_euclid(6.0)
        );
        // And it still advances exactly one second per second of output.
        render_secs(&mut ac, 1);
        let pos2 = ac.music_deck.tracks[0].cursor_secs;
        assert!((pos2 - 611.0f64.rem_euclid(6.0)).abs() < 1e-6, "deck position {pos2} after 611 s");
        assert!(pos2 < 6.0, "position is wrapped at the clip length");
    }

    #[test]
    fn crossfade_started_during_a_fade_out_does_not_cut_the_fading_track() {
        let sr = 8_000u32;
        let mut ac = AudioCenter::new(sr);
        ac.set_bus_volume(AudioBus::Master, 1.0);
        ac.set_bus_volume(AudioBus::Music, 1.0);
        ac.set_bus_volume(AudioBus::Ambience, 0.0);
        ac.register_clip(901, AudioClip::from_mono(vec![0.4; sr as usize], sr));
        ac.register_clip(902, AudioClip::from_mono(vec![0.4; sr as usize], sr));
        ac.register_entry(music_entry(901, "track_a", AudioBus::Music));
        ac.register_entry(music_entry(902, "track_b", AudioBus::Music));
        ac.play_music("track_a", 0.0);

        let mut out = vec![0.0f32; (sr as usize / 2) * 2];
        let mut all = Vec::new();
        ac.render_stereo(&mut out);
        all.extend_from_slice(&out);
        ac.stop_music(1.0);
        ac.render_stereo(&mut out); // half way through the fade-out
        all.extend_from_slice(&out);
        ac.play_music("track_b", 1.0); // new track while track_a is still fading out
        assert_eq!(ac.music_deck.tracks.len(), 2, "the fading track is kept");
        for _ in 0..4 {
            ac.render_stereo(&mut out);
            all.extend_from_slice(&out);
        }
        let max_step = all
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0])
            .collect::<Vec<_>>()
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.005, "output jumps by {max_step} between samples (click)");
        assert_eq!(ac.inspect().active_music_track.as_deref(), Some("track_b"));
    }

    #[test]
    fn preview_contains_only_the_asset_and_no_hum() {
        let sr = 8_000u32;
        let mut ac = AudioCenter::builtin_starter(sr);
        ac.register_clip(903, AudioClip::from_mono(vec![0.5; (sr / 10) as usize], sr));
        ac.register_entry(music_entry(903, "test_blip", AudioBus::Ui));
        let wav = ac.render_preview_wav("test_blip", 0.5).expect("preview");
        let clip = decode_wav(&wav).expect("decode preview");
        assert!(clip.samples_left[..400].iter().any(|s| s.abs() > 0.1), "the blip is audible");
        assert!(
            clip.samples_left[1200..].iter().all(|&s| s == 0.0),
            "after the blip ends the preview is silent (no luminaire hum)"
        );
        // An asset whose audio is not loaded is an error, not a fallback beep.
        let err = AudioCenter::builtin_starter(sr).render_preview_wav("ui_click_confirm", 0.2).unwrap_err();
        assert!(err.contains("no decoded audio"), "{err}");
    }

    #[test]
    fn undecodable_files_are_reported_by_load_from_dir() {
        let dir = std::env::temp_dir().join(format!("manifold_audio_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("audio")).unwrap();
        fs::write(dir.join("audio/broken_clip.wav"), b"RIFF\x04\x00\x00\x00WAVE").unwrap();
        fs::write(dir.join("audio/good_clip.wav"), test_wav(1, 1, 8_000, 16, &[], &[0, 0, 0x10, 0])).unwrap();
        let ac = AudioCenter::load_from_dir(&dir, 8_000);
        let _ = fs::remove_dir_all(&dir);
        assert!(ac.entry("good_clip").is_some());
        assert!(ac.entry("broken_clip").is_none());
        assert_eq!(ac.load_errors().len(), 1, "{:?}", ac.load_errors());
        assert!(ac.load_errors()[0].contains("broken_clip.wav"));
    }

    #[test]
    fn stereo_is_spread_onto_wide_and_mono_devices() {
        let stereo = [0.5, -0.25, 0.1, 0.3];
        let mut six = [9.0f32; 12];
        spread_stereo_to_channels(&stereo, &mut six, 6);
        assert_eq!(six, [0.5, -0.25, 0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.0, 0.0, 0.0, 0.0]);
        let mut mono = [9.0f32; 2];
        spread_stereo_to_channels(&stereo, &mut mono, 1);
        assert_eq!(mono, [0.125, 0.2]);
    }

    /// Build a WAV file: `fmt ` chunk (optionally WAVE_FORMAT_EXTENSIBLE), any extra chunks
    /// (`(id, body)`) before the data chunk, then the data chunk.
    fn test_wav(
        format_tag: u16,
        channels: u16,
        rate: u32,
        bits: u16,
        extra_before: &[(&[u8; 4], &[u8])],
        data: &[u8],
    ) -> Vec<u8> {
        let mut chunks = Vec::new();
        let push_chunk = |out: &mut Vec<u8>, id: &[u8; 4], body: &[u8]| {
            out.extend_from_slice(id);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
            if body.len() % 2 == 1 {
                out.push(0);
            }
        };
        for (id, body) in extra_before {
            push_chunk(&mut chunks, id, body);
        }
        let block = channels * bits.div_ceil(8);
        let mut fmt = Vec::new();
        let ext = format_tag == WAVE_FORMAT_EXTENSIBLE;
        fmt.extend_from_slice(&format_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&rate.to_le_bytes());
        fmt.extend_from_slice(&(rate * block as u32).to_le_bytes());
        fmt.extend_from_slice(&block.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        if ext {
            fmt.extend_from_slice(&22u16.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&3u32.to_le_bytes());
            // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
            fmt.extend_from_slice(&[
                0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
            ]);
        }
        let mut body = Vec::new();
        push_chunk(&mut body, b"fmt ", &fmt);
        body.extend_from_slice(&chunks);
        push_chunk(&mut body, b"data", data);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn wav_chunks_are_found_by_id_with_padding_honoured() {
        // 16-bit stereo, an odd-sized LIST chunk (pad byte) and a JUNK chunk between fmt and data,
        // and a trailing chunk after data that must not be read as audio.
        let data: Vec<u8> = [1000i16, -1000, 16384, -16384].iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut wav = test_wav(WAVE_FORMAT_PCM, 2, 44_100, 16, &[(b"LIST", b"INFOabc"), (b"JUNK", &[0u8; 28])], &data);
        wav.extend_from_slice(b"id3 ");
        wav.extend_from_slice(&6u32.to_le_bytes());
        wav.extend_from_slice(&[0x7F; 6]);
        let clip = decode_wav(&wav).expect("decode");
        assert_eq!(clip.sample_rate, 44_100);
        assert_eq!(clip.len_frames(), 2);
        assert!((clip.samples_left[0] - 1000.0 / 32768.0).abs() < 1e-6);
        assert!((clip.samples_right[0] + 1000.0 / 32768.0).abs() < 1e-6);
        assert!((clip.samples_left[1] - 0.5).abs() < 1e-6);
        assert!((clip.samples_right[1] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn wav_fmt_chunk_after_other_chunks_is_found() {
        // `JUNK` first, then `fmt `, then `data` (the layout of many recorder files).
        let mut body = Vec::new();
        body.extend_from_slice(b"JUNK");
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&[0xEE; 4]);
        let inner = test_wav(WAVE_FORMAT_PCM, 1, 22_050, 16, &[], &[0x00, 0x40]);
        body.extend_from_slice(&inner[12..]);
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(&body);
        let clip = decode_wav(&wav).expect("decode");
        assert_eq!(clip.sample_rate, 22_050);
        assert_eq!(clip.samples_left, vec![0.5]);
        assert_eq!(clip.right(), [0.5]);
        assert!(clip.is_mono(), "a one-channel file is stored once");
    }

    #[test]
    fn wav_bit_depths_and_float_formats_decode() {
        // 8-bit unsigned mono
        let c = decode_wav(&test_wav(WAVE_FORMAT_PCM, 1, 8_000, 8, &[], &[255, 0, 128])).unwrap();
        assert_eq!(c.samples_left, vec![127.0 / 128.0, -1.0, 0.0]);
        // 24-bit mono: max, min, zero
        let c =
            decode_wav(&test_wav(WAVE_FORMAT_PCM, 1, 8_000, 24, &[], &[0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80, 0, 0, 0]))
                .unwrap();
        assert!((c.samples_left[0] - 1.0).abs() < 1e-6);
        assert_eq!(c.samples_left[1], -1.0);
        assert_eq!(c.samples_left[2], 0.0);
        // 32-bit integer mono
        let d32: Vec<u8> = [i32::MIN, 1 << 30].iter().flat_map(|s| s.to_le_bytes()).collect();
        let c = decode_wav(&test_wav(WAVE_FORMAT_PCM, 1, 8_000, 32, &[], &d32)).unwrap();
        assert_eq!(c.samples_left, vec![-1.0, 0.5]);
        // 32-bit float stereo via WAVE_FORMAT_EXTENSIBLE
        let f32s: Vec<u8> = [0.25f32, -0.5].iter().flat_map(|s| s.to_le_bytes()).collect();
        let c = decode_wav(&test_wav(WAVE_FORMAT_EXTENSIBLE, 2, 48_000, 32, &[], &f32s)).unwrap();
        assert_eq!((c.samples_left[0], c.samples_right[0]), (0.25, -0.5));
        // 64-bit float mono
        let f64s: Vec<u8> = [0.75f64].iter().flat_map(|s| s.to_le_bytes()).collect();
        let c = decode_wav(&test_wav(WAVE_FORMAT_IEEE_FLOAT, 1, 8_000, 64, &[], &f64s)).unwrap();
        assert_eq!(c.samples_left, vec![0.75]);
        // 4-channel 16-bit keeps only the first two channels
        let d4: Vec<u8> = [100i16, 200, 300, 400].iter().flat_map(|s| s.to_le_bytes()).collect();
        let c = decode_wav(&test_wav(WAVE_FORMAT_PCM, 4, 8_000, 16, &[], &d4)).unwrap();
        assert_eq!(c.len_frames(), 1);
        assert_eq!(c.samples_right[0], 200.0 / 32768.0);
    }

    #[test]
    fn wav_errors_are_reported_and_truncated_data_is_read() {
        assert!(decode_wav(b"RIFF\x04\x00\x00\x00WAVE").unwrap_err().contains("fmt"));
        let adpcm = test_wav(0x0002, 1, 8_000, 4, &[], &[0; 4]);
        assert!(decode_wav(&adpcm).unwrap_err().contains("0x0002"));
        let zero_rate = test_wav(WAVE_FORMAT_PCM, 1, 0, 16, &[], &[0; 4]);
        assert!(decode_wav(&zero_rate).unwrap_err().contains("sample rate"));
        let mut no_data = test_wav(WAVE_FORMAT_PCM, 1, 8_000, 16, &[], &[]);
        no_data.truncate(no_data.len() - 8);
        assert!(decode_wav(&no_data).unwrap_err().contains("data"));
        // Streaming recorders write 0xFFFFFFFF as the data size; read to the end of the file.
        let mut stream = test_wav(WAVE_FORMAT_PCM, 1, 8_000, 16, &[], &[0, 0x40, 0, 0xC0]);
        let n = stream.len();
        stream[n - 8..n - 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_wav(&stream).unwrap().samples_left, vec![0.5, -0.5]);
    }

    /// One Ogg page with whole packets and a valid CRC.
    fn ogg_test_page(header_type: u8, serial: u32, sequence: u32, packets: &[&[u8]]) -> Vec<u8> {
        let mut lacing = Vec::new();
        let mut body = Vec::new();
        for p in packets {
            lacing.extend(std::iter::repeat_n(255u8, p.len() / 255));
            lacing.push((p.len() % 255) as u8);
            body.extend_from_slice(p);
        }
        let mut out = b"OggS\0".to_vec();
        out.push(header_type);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
        out.extend_from_slice(&sequence.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.push(lacing.len() as u8);
        out.extend_from_slice(&lacing);
        out.extend_from_slice(&body);
        let mut crc = 0u32;
        for &b in &out {
            crc ^= (b as u32) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 { (crc << 1) ^ 0x04C1_1DB7 } else { crc << 1 };
            }
        }
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    #[test]
    fn skeleton_is_filtered_out() {
        let ident = [b"\x01vorbis".as_slice(), &[0u8; 23]].concat();
        let long_audio = vec![0x42u8; 600]; // spans several lacing values
        let skel_bos = ogg_test_page(0x02, 1, 0, &[b"fishead\0\x03\0\0\0"]);
        let vorbis_bos = ogg_test_page(0x02, 2, 0, &[&ident]);
        let skel_bone = ogg_test_page(0, 1, 1, &[b"fisbone\0\x01\x02"]);
        let vorbis_hdrs = ogg_test_page(0, 2, 1, &[b"\x03vorbis\0\0\0\0\0\0\0\0\x01", b"\x05vorbis"]);
        let skel_eos = ogg_test_page(0x04, 1, 2, &[]);
        let vorbis_audio = ogg_test_page(0x04, 2, 2, &[&long_audio, b"\x00\x01"]);
        let parts = [&skel_bos, &vorbis_bos, &skel_bone, &vorbis_hdrs, &skel_eos, &vorbis_audio];
        let bytes: Vec<u8> = parts.iter().flat_map(|p| p.iter().copied()).collect();

        let pages = ogg_pages(&bytes).expect("walk");
        assert_eq!(pages.len(), 6);
        assert!(pages.iter().all(|p| p.link == 0));
        let links = ogg_links(&bytes, &pages);
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].streams, vec![(1, "Skeleton"), (2, "Vorbis")]);
        assert_eq!(links[0].vorbis.as_ref().map(|v| v.0), Some(2));

        let expected = [vorbis_bos, vorbis_hdrs, vorbis_audio].concat();
        assert_eq!(vorbis_only(&bytes, &pages, &[2]), expected);
    }

    #[test]
    fn decode_wav_sanitizes_non_finite_float_samples() {
        let f32s: Vec<u8> =
            [f32::NAN, 0.25, f32::INFINITY, f32::NEG_INFINITY].iter().flat_map(|s| s.to_le_bytes()).collect();
        let c32 = decode_wav(&test_wav(WAVE_FORMAT_IEEE_FLOAT, 1, 8_000, 32, &[], &f32s)).unwrap();
        assert_eq!(c32.samples_left, vec![0.0, 0.25, 0.0, 0.0]);
        assert_eq!(c32.right(), [0.0, 0.25, 0.0, 0.0]);

        let f64s: Vec<u8> = [f64::NAN, -0.5, f64::INFINITY, 1.0e300].iter().flat_map(|s| s.to_le_bytes()).collect();
        let c64 = decode_wav(&test_wav(WAVE_FORMAT_IEEE_FLOAT, 1, 8_000, 64, &[], &f64s)).unwrap();
        assert_eq!(c64.samples_left, vec![0.0, -0.5, 0.0, 0.0]);

        // Playing the sanitized float clip produces finite mixed stereo output.
        let mut ac = AudioCenter::new(8_000);
        ac.register_clip(910, c32);
        ac.register_entry(music_entry(910, "nan_float", AudioBus::Sfx));
        assert!(ac.play_sfx("nan_float", 0.0, 0.0, 1.0));
        let mut out = vec![0.0f32; 200];
        ac.render_stereo(&mut out);
        assert!(out.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn crossfade_deck_non_finite_fade_and_gain_do_not_poison_mix() {
        let sr = 8_000u32;
        let mut clips = HashMap::new();
        clips.insert(911, Arc::new(StoredClip::from(AudioClip::from_mono(vec![0.4; sr as usize], sr))));
        clips.insert(912, Arc::new(StoredClip::from(AudioClip::from_mono(vec![-0.4; sr as usize], sr))));

        let mut deck = CrossfadeDeck::default();
        deck.play("a".into(), 911, 0.8, 0.0);
        deck.play("b".into(), 912, 0.8, f32::NAN);
        assert_eq!(deck.tracks.len(), 1);
        for _ in 0..64 {
            let s = deck.sample(1.0 / sr as f64, &clips);
            assert!(s[0].is_finite() && s[1].is_finite());
        }

        deck.play("a".into(), 911, f32::NAN, 0.5);
        for _ in 0..64 {
            let s = deck.sample(1.0 / sr as f64, &clips);
            assert!(s[0].is_finite() && s[1].is_finite());
        }

        deck.stop(f32::NAN);
        assert!(deck.tracks.is_empty());
        assert_eq!(deck.sample(1.0 / sr as f64, &clips), [0.0, 0.0]);
    }

    #[test]
    fn non_finite_bus_volumes_and_cues_do_not_poison_mix() {
        let mut ac = AudioCenter::new(8_000);
        let sfx_before = ac.bus_volume(AudioBus::Sfx);
        let master_before = ac.bus_volume(AudioBus::Master);
        ac.set_bus_volume(AudioBus::Sfx, f32::NAN);
        ac.set_bus_volume(AudioBus::Master, f32::INFINITY);
        assert_eq!(ac.bus_volume(AudioBus::Sfx), sfx_before);
        assert_eq!(ac.bus_volume(AudioBus::Master), master_before);

        let cat = AudioCenterCatalog {
            master_volume: f32::NAN,
            music_volume: f32::NEG_INFINITY,
            ..AudioCenterCatalog::default()
        };
        ac.apply_catalog(&cat);
        for b in AudioBus::ALL {
            assert!(ac.bus_volume(b).is_finite(), "bus {b:?} must stay finite");
        }

        // Non-finite gain and distance cues are rejected rather than bypassing MIN_AUDIBLE_GAIN.
        ac.trigger(SoundCue { kind: SoundKind::ImpactKnock, pan: 0.0, distance: 1.0, gain: f32::NAN });
        ac.trigger(SoundCue { kind: SoundKind::ImpactKnock, pan: 0.0, distance: f32::NAN, gain: 1.0 });
        ac.trigger(SoundCue { kind: SoundKind::ImpactKnock, pan: 0.0, distance: 1.0, gain: f32::INFINITY });
        assert_eq!(ac.inspect().active_voices, 0);

        // Non-finite pan is sanitized to center so render_stereo stays finite.
        ac.trigger(SoundCue { kind: SoundKind::ImpactKnock, pan: f32::NAN, distance: 1.0, gain: 1.0 });
        assert_eq!(ac.inspect().active_voices, 1);
        assert_eq!(ac.voices[0].pan, 0.0);

        let mut out = vec![0.0f32; 400];
        ac.render_stereo(&mut out);
        assert!(out.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn sfx_burst_does_not_evict_music_cue_voice() {
        let mut ac = AudioCenter::new(8_000);
        let bridge_id = 777u16;
        ac.push_voice(ActiveVoice {
            kind: SoundKind::AssetClip(bridge_id),
            bus: AudioBus::Music,
            pan: 0.0,
            gain: 1.0,
            pitch: 1.0,
            age: 0.0,
            duration: 4.0,
            tag: NO_TAG,
            music_cue: true,
        });

        for _ in 0..(MAX_VOICES + 16) {
            ac.trigger(SoundCue { kind: SoundKind::ImpactKnock, pan: 0.0, distance: 1.0, gain: 1.0 });
        }
        assert_eq!(ac.voices.len(), MAX_VOICES);
        assert!(
            ac.voices.iter().any(|v| v.music_cue && v.kind == SoundKind::AssetClip(bridge_id)),
            "music cue voice must not be evicted by SFX bursts"
        );

        // If every active slot holds a music cue, the oldest music cue is evicted at the limit.
        let mut all_music = AudioCenter::new(8_000);
        for i in 0..(MAX_VOICES as u16 + 4) {
            all_music.push_voice(ActiveVoice {
                kind: SoundKind::AssetClip(i),
                bus: AudioBus::Music,
                pan: 0.0,
                gain: 1.0,
                pitch: 1.0,
                age: 0.0,
                duration: 4.0,
                tag: NO_TAG,
                music_cue: true,
            });
        }
        assert_eq!(all_music.voices.len(), MAX_VOICES);
        assert_eq!(all_music.voices[0].kind, SoundKind::AssetClip(4));
    }
}
