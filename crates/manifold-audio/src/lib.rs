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

pub mod center;

pub use center::{
    AudioAssetEntry, AudioBus, AudioCenterCatalog, MusicTrackSpec, builtin_audio_catalog_entries,
    builtin_music_track_specs, encode_stereo_music_wav_22khz,
};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use lewton::inside_ogg::OggStreamReader;
use manifold_core::consts::mat;
use manifold_core::view::{SoundAt, SoundCue, SoundKind, hear};
use manifold_core::world::{Pose, World};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Decoded PCM audio clip supporting both mono SFX and stereo music tracks.
#[derive(Clone, Debug)]
pub struct AudioClip {
    pub samples_left: Vec<f32>,
    pub samples_right: Vec<f32>,
    pub sample_rate: u32,
}

impl AudioClip {
    pub fn from_mono(samples_mono: Vec<f32>, sample_rate: u32) -> Self {
        let samples_right = samples_mono.clone();
        Self {
            samples_left: samples_mono,
            samples_right,
            sample_rate: sample_rate.max(8_000),
        }
    }

    pub fn len_frames(&self) -> usize {
        self.samples_left.len().min(self.samples_right.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len_frames() == 0
    }

    pub fn duration_secs(&self) -> f32 {
        self.len_frames() as f32 / self.sample_rate.max(1) as f32
    }

    #[inline]
    fn sample_stereo_at(&self, time_secs: f32, looping: bool) -> [f32; 2] {
        let n = self.len_frames();
        if n == 0 {
            return [0.0, 0.0];
        }
        let pos = time_secs.max(0.0) * self.sample_rate as f32;
        let idx_f = if looping {
            pos.rem_euclid(n as f32)
        } else {
            pos.min((n - 1) as f32)
        };
        let i0 = (idx_f as usize).min(n - 1);
        let i1 = if looping { (i0 + 1) % n } else { (i0 + 1).min(n - 1) };
        let frac = idx_f.fract();
        let l = self.samples_left[i0] + (self.samples_left[i1] - self.samples_left[i0]) * frac;
        let r = self.samples_right[i0] + (self.samples_right[i1] - self.samples_right[i0]) * frac;
        [l, r]
    }
}

#[derive(Clone, Debug)]
struct ActiveVoice {
    kind: SoundKind,
    bus: AudioBus,
    pan: f32,
    gain: f32,
    pitch: f32,
    age: f32,
    duration: f32,
}

#[derive(Clone, Debug)]
struct LoopingDeckTrack {
    slug: String,
    clip_id: u16,
    cursor_secs: f32,
    base_gain: f32,
}

#[derive(Clone, Debug, Default)]
struct CrossfadeDeck {
    current: Option<LoopingDeckTrack>,
    previous: Option<LoopingDeckTrack>,
    fade_elapsed: f32,
    fade_duration: f32,
}

impl CrossfadeDeck {
    fn play(&mut self, slug: String, clip_id: u16, base_gain: f32, crossfade_secs: f32) {
        if let Some(cur) = &self.current
            && cur.slug == slug
        {
            return;
        }
        if crossfade_secs <= 0.01 || self.current.is_none() {
            self.previous = None;
            self.current = Some(LoopingDeckTrack {
                slug,
                clip_id,
                cursor_secs: 0.0,
                base_gain,
            });
            self.fade_elapsed = 1.0;
            self.fade_duration = 0.0;
        } else {
            self.previous = self.current.take();
            self.current = Some(LoopingDeckTrack {
                slug,
                clip_id,
                cursor_secs: 0.0,
                base_gain,
            });
            self.fade_elapsed = 0.0;
            self.fade_duration = crossfade_secs;
        }
    }

    fn stop(&mut self, fade_out_secs: f32) {
        if fade_out_secs <= 0.01 {
            self.current = None;
            self.previous = None;
            self.fade_duration = 0.0;
        } else if self.current.is_some() {
            self.previous = self.current.take();
            self.fade_elapsed = 0.0;
            self.fade_duration = fade_out_secs;
        }
    }

    fn sample(&mut self, dt: f32, clips: &HashMap<u16, Arc<AudioClip>>) -> [f32; 2] {
        let mut out = [0.0f32; 2];
        let t = if self.fade_duration > 0.0 {
            self.fade_elapsed = (self.fade_elapsed + dt).min(self.fade_duration);
            (self.fade_elapsed / self.fade_duration).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if t >= 1.0 {
            self.previous = None;
        }
        // Equal-power crossfade curve
        let gain_in = (t * FRAC_PI_2).sin();
        let gain_out = ((1.0 - t) * FRAC_PI_2).sin();

        if let Some(prev) = &mut self.previous {
            if let Some(clip) = clips.get(&prev.clip_id) {
                let s = clip.sample_stereo_at(prev.cursor_secs, true);
                out[0] += s[0] * prev.base_gain * gain_out;
                out[1] += s[1] * prev.base_gain * gain_out;
            }
            prev.cursor_secs += dt;
        }
        if let Some(cur) = &mut self.current {
            if let Some(clip) = clips.get(&cur.clip_id) {
                let g = if self.fade_duration > 0.0 { gain_in } else { 1.0 };
                let s = clip.sample_stereo_at(cur.cursor_secs, true);
                out[0] += s[0] * cur.base_gain * g;
                out[1] += s[1] * cur.base_gain * g;
            }
            cur.cursor_secs += dt;
        }
        out
    }
}

/// Serializable inspection snapshot of [`AudioCenter`] for LLMs, HUDs, and CLI diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioCenterStatus {
    pub sample_rate: u32,
    pub registered_assets: usize,
    pub loaded_pcm_clips: usize,
    pub active_music_track: Option<String>,
    pub exploration_music_track: Option<String>,
    pub adaptive_chase_track: Option<String>,
    pub active_ambience_track: Option<String>,
    pub active_voices: usize,
    pub bus_volumes: HashMap<String, f32>,
    pub muted_buses: Vec<String>,
}

/// Centralized Audio Center managing all SFX, music tracks, ambient loops, mix buses, and 3D spatial voices.
#[derive(Clone, Debug)]
pub struct AudioCenter {
    pub sample_rate: f32,
    pub ambient_hum_gain: f32,
    bus_volumes: [f32; 5],
    bus_muted: [bool; 5],
    hum_phase: f32,
    noise_seed: u32,
    voices: Vec<ActiveVoice>,
    music_deck: CrossfadeDeck,
    ambience_deck: CrossfadeDeck,
    exploration_music: Option<String>,
    chase_music: Option<String>,
    in_chase_music: bool,
    duck_envelope: f32,
    entries: Vec<AudioAssetEntry>,
    slug_to_entry: HashMap<String, usize>,
    id_to_entry: HashMap<u16, usize>,
    clips: HashMap<u16, Arc<AudioClip>>,
}

/// Backwards-compatible alias to [`AudioCenter`].
pub type AudioMixer = AudioCenter;

impl AudioCenter {
    /// Create a fresh Audio Center initialized with the default 5-bus submix and 28-entry catalog metadata.
    pub fn new(sample_rate: u32) -> Self {
        let catalog = AudioCenterCatalog::default();
        let mut center = Self {
            sample_rate: sample_rate.max(8_000) as f32,
            ambient_hum_gain: 0.04,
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
            voices: Vec::with_capacity(48),
            music_deck: CrossfadeDeck::default(),
            ambience_deck: CrossfadeDeck::default(),
            exploration_music: None,
            chase_music: Some("track_chase_tension_percussion".into()),
            in_chase_music: false,
            duck_envelope: 0.0,
            entries: Vec::new(),
            slug_to_entry: HashMap::new(),
            id_to_entry: HashMap::new(),
            clips: HashMap::new(),
        };
        center.apply_catalog(&catalog);
        center
    }

    /// Zero-IO Audio Center pre-populated with all 8 synthesized music tracks & catalog metadata in memory.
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
    pub fn load_from_dir(assets_dir: &Path, sample_rate: u32) -> Self {
        let mut center = Self::builtin_starter(sample_rate);

        let catalog_path = assets_dir.join("audio/audio_center.toml");
        if let Ok(raw) = fs::read_to_string(&catalog_path)
            && let Ok(cat) = toml::from_str::<AudioCenterCatalog>(&raw)
        {
            center.apply_catalog(&cat);
        }

        // Load all cataloged WAV/OGG files from `assets_dir`
        let entries_snapshot = center.entries.clone();
        for entry in &entries_snapshot {
            let full = assets_dir.join(&entry.path);
            if full.is_file() {
                let _ = center.load_clip_file(entry.clip_id, &full);
            }
        }

        // Auto-discover any extra user-dropped `.wav` / `.ogg` files in `assets/audio/` and `assets/music/`!
        for (subdir, default_bus, looping) in [
            ("audio", AudioBus::Sfx, false),
            ("music", AudioBus::Music, true),
        ] {
            let dir = assets_dir.join(subdir);
            let Ok(rd) = fs::read_dir(&dir) else { continue };
            let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            paths.sort();
            for path in paths {
                let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !ext.eq_ignore_ascii_case("wav") && !ext.eq_ignore_ascii_case("ogg") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if center.slug_to_entry.contains_key(stem) {
                    continue;
                }
                let next_id = 500u16.saturating_add(center.entries.len() as u16);
                if center.load_clip_file(next_id, &path).is_ok() {
                    let dur = center
                        .clips
                        .get(&next_id)
                        .map(|c| c.duration_secs())
                        .unwrap_or(1.0);
                    center.register_entry(AudioAssetEntry {
                        clip_id: next_id,
                        id: stem.to_string(),
                        bus: default_bus,
                        category: subdir.to_string(),
                        path: format!("{subdir}/{}", path.file_name().unwrap_or_default().to_string_lossy()),
                        default_gain: 0.8,
                        looping,
                        pitch_variance: 0.0,
                        ref_distance: 2.5,
                        duration_secs: dur,
                        description: format!("Custom discovered {subdir} asset '{stem}'"),
                    });
                }
            }
        }

        center
    }

    pub fn apply_catalog(&mut self, catalog: &AudioCenterCatalog) {
        self.bus_volumes = [
            catalog.master_volume,
            catalog.music_volume,
            catalog.ambience_volume,
            catalog.sfx_volume,
            catalog.ui_volume,
        ];
        self.entries.clear();
        self.slug_to_entry.clear();
        self.id_to_entry.clear();
        for e in &catalog.entries {
            self.register_entry(e.clone());
        }
    }

    pub fn register_entry(&mut self, entry: AudioAssetEntry) {
        if let Some(&idx) = self.slug_to_entry.get(&entry.id) {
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
        let duck = if bus == AudioBus::Music {
            1.0 - self.duck_envelope.clamp(0.0, 0.65)
        } else {
            1.0
        };
        master * b * duck
    }

    pub fn register_clip(&mut self, id: u16, clip: AudioClip) {
        self.clips.insert(id, Arc::new(clip));
    }

    pub fn load_clip_file(&mut self, id: u16, path: &Path) -> Result<(), String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed reading '{}': {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let clip = if ext == "ogg" {
            decode_ogg(&bytes)?
        } else {
            decode_wav(&bytes)?
        };
        self.register_clip(id, clip);
        Ok(())
    }

    /// Crossfade the Music deck to `track_slug` (sets the level's primary exploration soundtrack).
    pub fn play_music(&mut self, track_slug: &str, crossfade_secs: f32) -> bool {
        let Some(entry) = self.entry(track_slug).cloned() else {
            return false;
        };
        self.exploration_music = Some(entry.id.clone());
        if !self.in_chase_music {
            self.music_deck
                .play(entry.id, entry.clip_id, entry.default_gain, crossfade_secs);
        }
        true
    }

    pub fn stop_music(&mut self, fade_out_secs: f32) {
        self.exploration_music = None;
        self.in_chase_music = false;
        self.music_deck.stop(fade_out_secs);
    }

    /// Configure the adaptive pursuit soundtrack crossfaded in when `update_threat_mix` exceeds `0.45`.
    pub fn set_adaptive_chase_track(&mut self, track_slug: Option<&str>) {
        self.chase_music = track_slug.map(str::to_string);
    }

    /// Automatically crossfade between exploration music and chase tension music based on AI `threat_level`.
    pub fn update_threat_mix(&mut self, threat_level: f32) {
        if threat_level > 0.48 && !self.in_chase_music {
            if let Some(chase_slug) = self.chase_music.clone()
                && let Some(entry) = self.entry(&chase_slug).cloned()
            {
                self.in_chase_music = true;
                self.music_deck
                    .play(entry.id, entry.clip_id, entry.default_gain, 0.75);
            }
        } else if threat_level < 0.20 && self.in_chase_music {
            self.in_chase_music = false;
            if let Some(exp_slug) = self.exploration_music.clone()
                && let Some(entry) = self.entry(&exp_slug).cloned()
            {
                self.music_deck
                    .play(entry.id, entry.clip_id, entry.default_gain, 1.40);
            } else {
                self.music_deck.stop(1.40);
            }
        }
    }

    /// Crossfade the continuous environmental Ambience bed to `ambience_slug`.
    pub fn set_ambience(&mut self, ambience_slug: &str, crossfade_secs: f32) -> bool {
        let Some(entry) = self.entry(ambience_slug).cloned() else {
            return false;
        };
        self.ambience_deck
            .play(entry.id, entry.clip_id, entry.default_gain, crossfade_secs);
        true
    }

    pub fn stop_ambience(&mut self, fade_out_secs: f32) {
        self.ambience_deck.stop(fade_out_secs);
    }

    /// Play a named SFX or UI asset by slug with explicit pan (`-1..1`), distance, and gain multiplier.
    pub fn play_sfx(&mut self, slug: &str, pan: f32, distance: f32, gain: f32) -> bool {
        let Some(entry) = self.entry(slug).cloned() else {
            return false;
        };
        self.trigger_with_bus(
            SoundCue {
                kind: SoundKind::AssetClip(entry.clip_id),
                pan,
                distance,
                gain: gain * entry.default_gain,
            },
            entry.bus,
            entry.pitch_variance,
        );
        true
    }

    /// Play a non-spatialized centered 2D UI sound effect by slug (gently ducking music).
    pub fn play_ui(&mut self, slug: &str, gain: f32) -> bool {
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
        );
        true
    }

    /// Spatialize and play a named SFX across Euclidean rooms and Non-Euclidean portals from `source` to `listener`.
    pub fn play_sfx_at(
        &mut self,
        world: &World,
        listener: Pose,
        source: Pose,
        slug: &str,
        gain: f32,
    ) -> bool {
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
            self.trigger_with_bus(cue, entry.bus, entry.pitch_variance);
        }
        true
    }

    /// Trigger a spatialized [`SoundCue`] resolved through the manifold, automatically routing to loaded `.wav` clips when available.
    pub fn trigger(&mut self, cue: SoundCue) {
        let (mapped_kind, bus, pitch_var) = self.map_cue_to_catalog(cue.kind);
        self.trigger_with_bus(
            SoundCue {
                kind: mapped_kind,
                ..cue
            },
            bus,
            pitch_var,
        );
    }

    fn map_cue_to_catalog(&mut self, kind: SoundKind) -> (SoundKind, AudioBus, f32) {
        match kind {
            SoundKind::Footstep(m) => {
                let slug = match m {
                    mat::CARPET => "footstep_carpet",
                    mat::BRUSHED_STEEL
                    | mat::RUSTED_IRON
                    | mat::DIAMOND_PLATE
                    | mat::COPPER_PATINA
                    | mat::GOLD_LEAF
                    | mat::SCIFI_HULL => "footstep_metal",
                    mat::WOOD_PLANKS | mat::PARQUET_WOOD | mat::DARK_WALNUT => "footstep_wood",
                    mat::GRASS_TURF | mat::DIRT_GRAVEL => "footstep_gravel",
                    _ => "footstep_concrete",
                };
                if let Some(cid) = self.clip_id(slug)
                    && self.clips.contains_key(&cid)
                {
                    return (SoundKind::AssetClip(cid), AudioBus::Sfx, 0.06);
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

    fn trigger_with_bus(&mut self, cue: SoundCue, bus: AudioBus, pitch_variance: f32) {
        let atten = if bus == AudioBus::Ui {
            1.0
        } else {
            1.0 / (1.0 + 0.35 * cue.distance * cue.distance)
        };
        let eff_gain = (cue.gain * atten).clamp(0.0, 1.5);
        if eff_gain < 0.004 {
            return;
        }
        if self.voices.len() >= 48 {
            self.voices.remove(0);
        }
        let jitter = if pitch_variance > 0.0 {
            1.0 + self.next_white_noise() * pitch_variance
        } else {
            1.0
        }
        .clamp(0.75, 1.35);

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
            SoundKind::AssetClip(id) => self
                .clips
                .get(&id)
                .map(|c| c.duration_secs())
                .unwrap_or(0.5),
        };
        self.voices.push(ActiveVoice {
            kind: cue.kind,
            bus,
            pan: cue.pan.clamp(-1.0, 1.0),
            gain: eff_gain,
            pitch: jitter,
            age: 0.0,
            duration: (base_dur / jitter).max(0.05),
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
        AudioCenterStatus {
            sample_rate: self.sample_rate as u32,
            registered_assets: self.entries.len(),
            loaded_pcm_clips: self.clips.len(),
            active_music_track: self.music_deck.current.as_ref().map(|t| t.slug.clone()),
            exploration_music_track: self.exploration_music.clone(),
            adaptive_chase_track: self.chase_music.clone(),
            active_ambience_track: self.ambience_deck.current.as_ref().map(|t| t.slug.clone()),
            active_voices: self.voices.len(),
            bus_volumes,
            muted_buses,
        }
    }

    /// Render interleaved stereo `f32` audio frames (`[L0, R0, L1, R1, ...]`) mixing all 5 buses.
    pub fn render_stereo(&mut self, out: &mut [f32]) {
        let dt = 1.0 / self.sample_rate;
        for frame in out.chunks_exact_mut(2) {
            if self.duck_envelope > 0.0 {
                self.duck_envelope = (self.duck_envelope - dt * 0.45).max(0.0);
            }

            let music_bus = self.effective_bus_gain(AudioBus::Music);
            let amb_bus = self.effective_bus_gain(AudioBus::Ambience);
            let sfx_bus = self.effective_bus_gain(AudioBus::Sfx);
            let ui_bus = self.effective_bus_gain(AudioBus::Ui);

            // 1. Music submix deck (dual-track equal-power crossfade)
            let mus = self.music_deck.sample(dt, &self.clips);
            let mut left = mus[0] * music_bus;
            let mut right = mus[1] * music_bus;

            // 2. Ambience submix deck + subtle luminaire hum fallback
            let amb = self.ambience_deck.sample(dt, &self.clips);
            self.hum_phase = (self.hum_phase + 60.0 * dt).fract();
            let p = self.hum_phase * std::f32::consts::TAU;
            let hum = ((p.sin() * 0.25) + ((2.0 * p).sin() * 0.50) + ((4.0 * p).sin() * 0.15))
                * self.ambient_hum_gain;
            left += (amb[0] + hum) * amb_bus;
            right += (amb[1] + hum) * amb_bus;

            // 3. Spatial SFX & 2D UI submixes
            let noise = self.next_white_noise();
            for v in &mut self.voices {
                let s = synth_voice_sample(v, &self.clips, noise);
                let bus_g = match v.bus {
                    AudioBus::Ui => ui_bus,
                    AudioBus::Ambience => amb_bus,
                    AudioBus::Music => music_bus,
                    _ => sfx_bus,
                };
                let l_pan = ((1.0 - v.pan) * 0.5).sqrt();
                let r_pan = ((1.0 + v.pan) * 0.5).sqrt();
                left += s[0] * v.gain * bus_g * l_pan;
                right += s[1] * v.gain * bus_g * r_pan;
                v.age += dt;
            }
            self.voices.retain(|v| v.age < v.duration);

            // Soft limiter
            frame[0] = left.tanh();
            frame[1] = right.tanh();
        }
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

    fn next_white_noise(&mut self) -> f32 {
        let mut x = self.noise_seed;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.noise_seed = x;
        ((x & 0xFFFF) as f32 / 32767.5) - 1.0
    }
}

fn synth_voice_sample(
    v: &ActiveVoice,
    clips: &HashMap<u16, Arc<AudioClip>>,
    noise: f32,
) -> [f32; 2] {
    let t = v.age * v.pitch;
    match v.kind {
        SoundKind::AssetClip(id) => {
            if let Some(clip) = clips.get(&id)
                && !clip.is_empty()
            {
                return clip.sample_stereo_at(t, false);
            }
            let env = (-t * 7.0).exp();
            let s = (t * 660.0 * std::f32::consts::TAU).sin() * env * 0.4;
            [s, s]
        }
        SoundKind::Footstep(m) => {
            let (freq, crisp) = match m {
                mat::CARPET => (95.0, 0.15),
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
        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return Self::silent_with_assets(assets_dir);
        };
        let Ok(config) = device.default_output_config() else {
            return Self::silent_with_assets(assets_dir);
        };
        let sr = config.sample_rate();
        let channels = config.channels() as usize;
        let inner = match assets_dir {
            Some(dir) if dir.is_dir() => AudioCenter::load_from_dir(dir, sr),
            _ => AudioCenter::builtin_starter(sr),
        };
        let center = Arc::new(Mutex::new(inner));
        let center_cb = Arc::clone(&center);

        let stream_cfg: cpal::StreamConfig = config.into();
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
                        let mut tmp = vec![0.0f32; frames * 2];
                        ac.render_stereo(&mut tmp);
                        for (i, chunk) in data.chunks_exact_mut(channels.max(1)).enumerate() {
                            let mono = 0.5 * (tmp[i * 2] + tmp[i * 2 + 1]);
                            chunk.fill(mono);
                        }
                    }
                },
                |_| {},
                None,
            )
            .ok();

        if let Some(s) = &stream {
            let _ = s.play();
        }
        Self {
            center,
            _stream: stream,
        }
    }

    pub fn start_or_silent() -> Self {
        let dir = Path::new("assets");
        Self::start_with_assets(if dir.is_dir() { Some(dir) } else { None })
    }

    pub fn silent() -> Self {
        Self::silent_with_assets(None)
    }

    pub fn silent_with_assets(assets_dir: Option<&Path>) -> Self {
        let inner = match assets_dir {
            Some(dir) if dir.is_dir() => AudioCenter::load_from_dir(dir, 44_100),
            _ => AudioCenter::builtin_starter(44_100),
        };
        Self {
            center: Arc::new(Mutex::new(inner)),
            _stream: None,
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

    pub fn submit_cues(&self, cues: &[SoundCue], ambient_hum: f32) {
        self.submit_frame(cues, ambient_hum, 0.0);
    }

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

pub fn decode_wav(bytes: &[u8]) -> Result<AudioClip, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid WAV header".into());
    }
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]).max(1) as usize;
    let sample_rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
    if bits != 16 {
        return Err(format!("unsupported WAV bit depth {bits} (expected 16-bit PCM)"));
    }
    let pcm = &bytes[44..];
    let frame_bytes = channels * 2;
    let num_frames = pcm.len() / frame_bytes;
    let mut samples_left = Vec::with_capacity(num_frames);
    let mut samples_right = Vec::with_capacity(num_frames);
    for frame in pcm.chunks_exact(frame_bytes) {
        let l = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
        let r = if channels >= 2 {
            i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0
        } else {
            l
        };
        samples_left.push(l);
        samples_right.push(r);
    }
    Ok(AudioClip {
        samples_left,
        samples_right,
        sample_rate,
    })
}

pub fn decode_ogg(bytes: &[u8]) -> Result<AudioClip, String> {
    let mut reader = OggStreamReader::new(Cursor::new(bytes))
        .map_err(|e| format!("OGG header decode error: {e}"))?;
    let channels = reader.ident_hdr.audio_channels.max(1) as usize;
    let sample_rate = reader.ident_hdr.audio_sample_rate;
    let mut samples_left = Vec::new();
    let mut samples_right = Vec::new();
    while let Some(pkt) = reader
        .read_dec_packet_itl()
        .map_err(|e| format!("OGG packet decode error: {e}"))?
    {
        for frame in pkt.chunks_exact(channels) {
            let l = frame[0] as f32 / 32768.0;
            let r = if channels >= 2 {
                frame[1] as f32 / 32768.0
            } else {
                l
            };
            samples_left.push(l);
            samples_right.push(r);
        }
    }
    Ok(AudioClip {
        samples_left,
        samples_right,
        sample_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_center_plays_music_crossfades_and_mixes_buses() {
        let mut ac = AudioCenter::builtin_starter(22_050);
        assert_eq!(ac.entries().len(), 48);
        assert!(ac.play_music("track_helios_cyber_pulse", 0.0));
        assert!(ac.set_ambience("ambient_reactor_drone", 0.0));
        ac.trigger(SoundCue {
            kind: SoundKind::InteractChime,
            pan: -0.3,
            distance: 1.0,
            gain: 1.0,
        });

        // Crossfade into adaptive chase music under high threat
        ac.update_threat_mix(0.85);
        assert_eq!(
            ac.inspect().active_music_track.as_deref(),
            Some("track_chase_tension_percussion")
        );

        let wav = ac.render_offline_wav(0.30);
        assert_eq!(&wav[0..4], b"RIFF");
        let clip = decode_wav(&wav).expect("decode generated stereo WAV");
        assert!(clip.samples_left.iter().any(|s| s.abs() > 0.03));
        assert!(clip.samples_right.iter().any(|s| s.abs() > 0.03));
    }
}
