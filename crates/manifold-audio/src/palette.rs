//! Sound palette (`assets/audio/palette.toml`): a game re-skins the engine's sounds and adds its
//! own, with variation, without touching engine code.
//!
//! - `[events.<name>]` re-skins a sound the engine makes. `<name>` must be one of: a clip slug
//!   the engine or the game plays (`explosion_thud`, `door_hydraulic_open`, any catalog clip),
//!   a sound cue (`interact_chime`, `agent_alert`, ... see [`SOUND_CUE_NAMES`]), `footstep` or
//!   `footstep.<material>` (`footstep.carpet`, `footstep.brushed_steel`, ... by floor
//!   material), or a game event (`quest_completed`, `npc_defeated`, ... see
//!   [`GAME_EVENT_SOUND_NAMES`]).
//! - `[sounds.<name>]` declares a sound of the game's own, played with
//!   `GameSession::play_sound_event`, the `PlaySfx` rule action or `AudioCenter::play_event`.
//!
//! Each entry picks one of `clips` (`random`, `round_robin`, or `shuffle` = random without an
//! immediate repeat) and varies gain and pitch; `min_gap` drops retriggers closer than that in
//! game time (the session reports it every frame through [`AudioCenter::set_game_time`];
//! without it, rendered audio time), `max_voices` steals the oldest voice of the same entry.
//! Random choices use the palette's own generator seeded by `seed`, drawn the same way whether
//! a trigger plays or is dropped, so a run is reproducible and nothing reaches the simulation.

use crate::score::{did_you_mean, name_list};
use crate::{ActiveVoice, AudioBus, AudioCenter};
use manifold_core::consts::mat;
use manifold_core::view::{SoundCue, SoundKind};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Names of the `GameEvent`s a palette or a score binding can react to (snake_case of the
/// variant). `manifold_gameplay` maps its events onto these names.
pub const GAME_EVENT_SOUND_NAMES: &[&str] = &[
    "actor_interacted",
    "actor_destroyed",
    "trigger_entered",
    "door_opened",
    "player_jumped",
    "player_fired",
    "explosion",
    "exit_reached",
    "player_caught",
    "lights_changed",
    "portal_mirrored",
    "npc_talked",
    "npc_dialogue_choice",
    "quest_started",
    "quest_completed",
    "npc_defeated",
    "npc_damaged",
    "weapon_fired",
    "weapon_dry_fired",
    "weapon_reload_started",
    "weapon_reload_finished",
    "weapon_equipped",
    "jump_pad_launched",
    "player_water_entered",
    "constraint_broken",
    "npc_fell",
    "player_down",
    "player_damaged",
    "npc_blocked",
];

/// Names of the engine's synthesized sound cues ([`SoundKind`]) other than footsteps.
pub const SOUND_CUE_NAMES: &[&str] = &[
    "light_click",
    "light_buzz",
    "impact_knock",
    "agent_step",
    "agent_alert",
    "breath",
    "glitch_pulse",
    "static_burst",
    "marker_drop",
    "objective_complete",
    "ambient_whisper",
    "switch_toggle",
    "interact_chime",
];

/// Palette name of a sound cue kind (`footstep.<material>` for footsteps, the clip slug for
/// asset clips is resolved by the caller).
pub fn sound_cue_name(kind: SoundKind) -> Option<&'static str> {
    Some(match kind {
        SoundKind::LightClick => "light_click",
        SoundKind::LightBuzz => "light_buzz",
        SoundKind::ImpactKnock => "impact_knock",
        SoundKind::AgentStep => "agent_step",
        SoundKind::AgentAlert => "agent_alert",
        SoundKind::Breath => "breath",
        SoundKind::GlitchPulse => "glitch_pulse",
        SoundKind::StaticBurst => "static_burst",
        SoundKind::MarkerDrop => "marker_drop",
        SoundKind::ObjectiveComplete => "objective_complete",
        SoundKind::AmbientWhisper => "ambient_whisper",
        SoundKind::SwitchToggle => "switch_toggle",
        SoundKind::InteractChime => "interact_chime",
        SoundKind::Footstep(_) | SoundKind::AssetClip(_) => return None,
    })
}

/// How an entry picks among its clips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChooseMode {
    #[default]
    Random,
    RoundRobin,
    /// Random, never the same clip twice in a row.
    Shuffle,
}

/// One palette entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SoundDef {
    /// One or more clip slugs.
    pub clips: Vec<String>,
    #[serde(default)]
    pub choose: ChooseMode,
    /// Gain multiplier (on top of each clip's catalog gain).
    #[serde(default = "one")]
    pub gain: f32,
    /// Random gain change, a fraction (`0.1` = +-10 %).
    #[serde(default)]
    pub gain_variance: f32,
    /// Playback rate (`1` = as recorded; `0.25..4`).
    #[serde(default = "one")]
    pub pitch: f32,
    /// Random pitch change, a fraction (`0.05` = +-5 %).
    #[serde(default)]
    pub pitch_variance: f32,
    /// Seconds of game time (rendered audio time if the game reports none) during which a
    /// retrigger is dropped.
    #[serde(default)]
    pub min_gap: f32,
    /// Most voices of this entry at once (`0` = no limit); the oldest is stolen.
    #[serde(default)]
    pub max_voices: u32,
    /// Bus (default: the bus the engine would use for the sound it replaces).
    #[serde(default)]
    pub bus: Option<AudioBus>,
    /// Distance attenuation `1 / (1 + rolloff * d^2)` for positional sounds (default 0.35).
    #[serde(default)]
    pub rolloff: Option<f32>,
    /// Positional sounds farther than this many cells are not played (`0` = no limit).
    #[serde(default)]
    pub max_distance: f32,
    /// Duck the music by this much (`0..0.65`) when the sound starts.
    #[serde(default)]
    pub duck: f32,
}

fn one() -> f32 {
    1.0
}

fn default_seed() -> u64 {
    0x5EED_A1A1
}

/// The whole `palette.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PaletteFile {
    /// Seed of the palette's random choices.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Actors whose blueprint `audio_asset` is a looping clip become diegetic emitters
    /// (default false, as before).
    #[serde(default)]
    pub actor_emitters: bool,
    #[serde(default)]
    pub events: BTreeMap<String, SoundDef>,
    #[serde(default)]
    pub sounds: BTreeMap<String, SoundDef>,
}

impl Default for PaletteFile {
    fn default() -> Self {
        Self { seed: default_seed(), actor_emitters: false, events: BTreeMap::new(), sounds: BTreeMap::new() }
    }
}

impl PaletteFile {
    pub fn from_toml_str(raw: &str) -> Result<Self, String> {
        toml::from_str(raw).map_err(|e| format!("palette.toml: {e}"))
    }
}

#[derive(Clone, Debug)]
struct PEntry {
    clips: Vec<u16>,
    def: SoundDef,
    rr: usize,
    last_pick: Option<usize>,
    /// Game time (seconds) the entry last played.
    last_time: Option<f64>,
}

/// An installed palette.
#[derive(Clone, Debug)]
pub(crate) struct Palette {
    pub(crate) file: PaletteFile,
    pub(crate) source: String,
    entries: Vec<PEntry>,
    index: HashMap<String, u16>,
    rng: u64,
}

impl Palette {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `-1..1`.
    fn next_signed(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Names an `[events.*]` key may have, apart from clip slugs.
fn engine_event_names() -> Vec<String> {
    let mut v: Vec<String> = SOUND_CUE_NAMES.iter().map(|s| s.to_string()).collect();
    v.push("footstep".into());
    for (name, _) in mat::ALL_NAMES {
        v.push(format!("footstep.{name}"));
    }
    v.extend(GAME_EVENT_SOUND_NAMES.iter().map(|s| s.to_string()));
    v
}

fn resolve_palette(file: &PaletteFile, ac: &AudioCenter) -> Result<Palette, Vec<String>> {
    let mut errs = Vec::new();
    let engine_names = engine_event_names();
    let mut entries = Vec::new();
    let mut index = HashMap::new();
    for (section, map) in [("events", &file.events), ("sounds", &file.sounds)] {
        for (name, def) in map {
            let ctx = format!("[{section}.{name}]");
            if section == "events" && ac.entry(name).is_none() && !engine_names.iter().any(|n| n == name) {
                errs.push(format!(
                    "{ctx}: '{name}' is not a sound the engine makes{}. [events.*] takes a clip slug (`manifold audio list`), a sound cue ({}), `footstep` or `footstep.<material>`, or a game event ({}). Put the game's own sounds in [sounds.{name}]",
                    did_you_mean(name, engine_names.iter().map(String::as_str).chain(ac.entries().iter().map(|e| e.id.as_str()))),
                    name_list(SOUND_CUE_NAMES.iter().copied()),
                    name_list(GAME_EVENT_SOUND_NAMES.iter().copied())
                ));
            }
            if section == "sounds" && file.events.contains_key(name) {
                errs.push(format!("{ctx}: '{name}' is also in [events]; a name can be in only one table"));
            }
            if name.is_empty() {
                errs.push(format!("{ctx}: empty name"));
            }
            if def.clips.is_empty() {
                errs.push(format!("{ctx}: `clips` is empty"));
            }
            let mut ids = Vec::new();
            for c in &def.clips {
                match ac.entry(c) {
                    Some(e) => ids.push(e.clip_id),
                    None => errs.push(format!(
                        "{ctx}: unknown clip '{c}'{} (clips are catalog slugs or the stems of .wav/.ogg files under assets/audio/ and assets/music/)",
                        did_you_mean(c, ac.entries().iter().map(|e| e.id.as_str()))
                    )),
                }
            }
            let finite = [
                def.gain,
                def.gain_variance,
                def.pitch,
                def.pitch_variance,
                def.min_gap,
                def.max_distance,
                def.duck,
            ]
            .iter()
            .all(|v| v.is_finite());
            if !finite
                || def.gain < 0.0
                || !(0.0..=1.0).contains(&def.gain_variance)
                || !(0.25..=4.0).contains(&def.pitch)
                || !(0.0..=0.9).contains(&def.pitch_variance)
                || def.min_gap < 0.0
                || def.max_distance < 0.0
                || !(0.0..=0.65).contains(&def.duck)
                || def.rolloff.is_some_and(|r| !(r >= 0.0 && r.is_finite()))
            {
                errs.push(format!(
                    "{ctx}: out of range (gain >= 0, gain_variance 0..1, pitch 0.25..4, pitch_variance 0..0.9, min_gap >= 0, max_distance >= 0, rolloff >= 0, duck 0..0.65)"
                ));
            }
            index.insert(name.clone(), entries.len() as u16);
            entries.push(PEntry { clips: ids, def: def.clone(), rr: 0, last_pick: None, last_time: None });
        }
    }
    if !errs.is_empty() {
        return Err(errs);
    }
    Ok(Palette {
        file: file.clone(),
        source: String::new(),
        entries,
        index,
        rng: if file.seed == 0 { default_seed() } else { file.seed },
    })
}

impl AudioCenter {
    /// Install a palette (replacing any). Every name is checked; on error nothing changes and
    /// all problems are returned.
    pub fn install_palette(&mut self, file: &PaletteFile, source: &str) -> Result<(), Vec<String>> {
        let mut p = resolve_palette(file, self)?;
        p.source = source.to_string();
        self.palette = Some(p);
        Ok(())
    }

    /// Parse and install a `palette.toml`.
    pub fn load_palette_toml(&mut self, raw: &str, source: &str) -> Result<(), Vec<String>> {
        let file = PaletteFile::from_toml_str(raw).map_err(|e| vec![e])?;
        self.install_palette(&file, source)
    }

    /// Report the game's clock in seconds (the session's elapsed time; gameplay's audio sync
    /// calls this every frame). Palette `min_gap` is measured on it, so retrigger gaps and the
    /// random choices after them are the same however much audio the device rendered, also
    /// with a silent engine. A clock that goes back (new level, restored checkpoint) is fine.
    pub fn set_game_time(&mut self, secs: f64) {
        self.game_time = secs.is_finite().then_some(secs);
    }

    /// Remove the palette: every sound plays as the engine's default again.
    pub fn clear_palette(&mut self) {
        self.palette = None;
    }

    /// The installed palette as written.
    pub fn palette_file(&self) -> Option<&PaletteFile> {
        self.palette.as_ref().map(|p| &p.file)
    }

    /// True when the palette has an entry `name` (in `[events]` or `[sounds]`).
    pub fn palette_has(&self, name: &str) -> bool {
        self.palette.as_ref().is_some_and(|p| p.index.contains_key(name))
    }

    /// Play palette entry `name`. `None` when there is no palette or no such entry (the caller
    /// then plays its default sound); `Some(false)` when the entry dropped the trigger
    /// (`min_gap`, `max_distance`, inaudible). `pitch` multiplies the entry's own pitch
    /// (clamped to `0.25..=4.0`, NaN -> 1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn palette_play(
        &mut self,
        name: &str,
        default_bus: AudioBus,
        pan: f32,
        distance: f32,
        gain: f32,
        spatial: bool,
        pitch: f32,
    ) -> Option<bool> {
        let pitch_mul = crate::clamp_pitch(pitch);
        // `min_gap` is measured in game time when the game reports it (`set_game_time`, fed
        // by the session every frame), else in rendered audio time.
        let now = self.game_time.unwrap_or(self.clock as f64 / self.sample_rate as f64);
        let pal = self.palette.as_mut()?;
        let idx = *pal.index.get(name)?;
        let n = pal.entries[idx as usize].clips.len();
        if n == 0 {
            return Some(false);
        }
        let def = pal.entries[idx as usize].def.clone();
        // Random numbers first, as many per trigger as the entry always draws, whether or not
        // the trigger is dropped below: later choices never depend on drop decisions.
        let draw = match def.choose {
            ChooseMode::Random => pal.next_u64(),
            ChooseMode::Shuffle if n > 1 => pal.next_u64(),
            _ => 0,
        };
        let gain_mul = if def.gain_variance > 0.0 { 1.0 + pal.next_signed() * def.gain_variance } else { 1.0 };
        let pitch = (def.pitch
            * if def.pitch_variance > 0.0 { 1.0 + pal.next_signed() * def.pitch_variance } else { 1.0 })
        .clamp(0.25, 4.0)
            * pitch_mul;
        // A clock that went back (a new level, a restored checkpoint) does not drop anything.
        if let Some(last) = pal.entries[idx as usize].last_time
            && def.min_gap > 0.0
            && now >= last
            && now - last < def.min_gap as f64
        {
            return Some(false);
        }
        if !gain.is_finite() {
            return Some(false);
        }
        if spatial && (!distance.is_finite() || (def.max_distance > 0.0 && distance > def.max_distance)) {
            return Some(false);
        }
        let pick = match def.choose {
            ChooseMode::RoundRobin => {
                let e = &mut pal.entries[idx as usize];
                let i = e.rr % n;
                e.rr = e.rr.wrapping_add(1);
                i
            }
            ChooseMode::Random => (draw % n as u64) as usize,
            ChooseMode::Shuffle => {
                if n == 1 {
                    0
                } else {
                    let mut i = (draw % (n as u64 - 1)) as usize;
                    if let Some(last) = pal.entries[idx as usize].last_pick
                        && i >= last
                    {
                        i += 1;
                    }
                    i
                }
            }
        };
        let e = &mut pal.entries[idx as usize];
        e.last_pick = Some(pick);
        e.last_time = Some(now);
        let clip_id = e.clips[pick];
        let bus = def.bus.unwrap_or(default_bus);
        // The entry's own rolloff, else the one its clip was registered with, else the default.
        let rolloff = def.rolloff.unwrap_or_else(|| self.clip_rolloff_of(clip_id));
        let atten = if spatial { 1.0 / (1.0 + rolloff * distance * distance) } else { 1.0 };
        let catalog_gain =
            self.id_to_entry.get(&clip_id).and_then(|&i| self.entries.get(i)).map(|e| e.default_gain).unwrap_or(1.0);
        let eff = (gain * def.gain * gain_mul * catalog_gain * atten).clamp(0.0, 1.5);
        if !eff.is_finite() || eff < 0.004 {
            return Some(false);
        }
        if def.max_voices > 0 {
            let tag = idx;
            let mut count = self.voices.iter().filter(|v| v.tag == tag).count();
            while count >= def.max_voices as usize {
                if let Some(oldest) = self.voices.iter().position(|v| v.tag == tag) {
                    self.voices.remove(oldest);
                }
                count -= 1;
            }
        }
        if def.duck > 0.0 {
            self.duck_envelope = self.duck_envelope.max(def.duck);
        }
        let dur = self.clips.get(&clip_id).map(|c| c.duration_secs_f64()).unwrap_or(0.5);
        self.push_voice(ActiveVoice {
            kind: SoundKind::AssetClip(clip_id),
            bus,
            pan: if spatial && pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 },
            gain: eff,
            pitch,
            age: 0.0,
            // Exactly the clip at this pitch (a short clip must not hold its last sample).
            duration: (dur / pitch as f64).max(1.0e-3),
            tag: idx,
            music_cue: false,
        });
        Some(true)
    }

    /// Palette name for a cue the engine triggers (footsteps by floor material, then
    /// `footstep`; named cues; asset clips by slug), if the palette has an entry for it.
    pub(crate) fn palette_name_for_cue(&self, kind: SoundKind) -> Option<String> {
        let pal = self.palette.as_ref()?;
        match kind {
            SoundKind::Footstep(m) => {
                let specific = format!("footstep.{}", mat::name(m));
                if pal.index.contains_key(&specific) {
                    Some(specific)
                } else if pal.index.contains_key("footstep") {
                    Some("footstep".into())
                } else {
                    None
                }
            }
            SoundKind::AssetClip(id) => {
                let slug = &self.entries.get(*self.id_to_entry.get(&id)?)?.id;
                pal.index.contains_key(slug).then(|| slug.clone())
            }
            other => {
                let n = sound_cue_name(other)?;
                pal.index.contains_key(n).then(|| n.to_string())
            }
        }
    }

    /// Play a palette cue for a [`SoundCue`] the engine triggered; `None` when the palette does
    /// not cover it.
    pub(crate) fn palette_trigger(&mut self, cue: &SoundCue) -> Option<bool> {
        let name = self.palette_name_for_cue(cue.kind)?;
        let bus = match cue.kind {
            SoundKind::InteractChime | SoundKind::ObjectiveComplete => AudioBus::Ui,
            _ => AudioBus::Sfx,
        };
        self.palette_play(&name, bus, cue.pan, cue.distance, cue.gain, true, 1.0)
    }

    /// Play sound `name` centred (not attenuated): a palette entry (`[sounds]` or `[events]`)
    /// or, without one, the clip with that slug on its own bus. Returns whether it was known.
    pub fn play_event(&mut self, name: &str, gain: f32) -> bool {
        self.play_event_pitched(name, gain, 1.0)
    }

    /// [`AudioCenter::play_event`] at playback rate `pitch` (`2.0` = an octave up and twice as
    /// fast; clamped to `0.25..=4.0`, NaN -> 1). A palette entry's own `pitch` is multiplied.
    pub fn play_event_pitched(&mut self, name: &str, gain: f32, pitch: f32) -> bool {
        if let Some(r) = self.palette_play(
            name,
            self.entry(name).map(|e| e.bus).unwrap_or(AudioBus::Sfx),
            0.0,
            0.0,
            gain,
            false,
            pitch,
        ) {
            return r || self.palette_has(name);
        }
        self.play_sfx_pitched(name, 0.0, 0.0, gain, pitch)
    }

    /// Play sound `name` positioned at `pan` (`-1..1`) and `distance` (cells): a palette entry
    /// or the clip with that slug.
    pub fn play_event_at(&mut self, name: &str, pan: f32, distance: f32, gain: f32) -> bool {
        self.play_event_at_pitched(name, pan, distance, gain, 1.0)
    }

    /// [`AudioCenter::play_event_at`] at playback rate `pitch` (as for
    /// [`AudioCenter::play_event_pitched`]).
    pub fn play_event_at_pitched(&mut self, name: &str, pan: f32, distance: f32, gain: f32, pitch: f32) -> bool {
        if let Some(r) = self.palette_play(
            name,
            self.entry(name).map(|e| e.bus).unwrap_or(AudioBus::Sfx),
            pan,
            distance,
            gain,
            true,
            pitch,
        ) {
            return r || self.palette_has(name);
        }
        self.play_sfx_pitched(name, pan, distance, gain, pitch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_event_names_cover_every_material_and_cue() {
        let names = engine_event_names();
        assert!(names.iter().any(|n| n == "footstep.carpet"));
        assert!(names.iter().any(|n| n == "interact_chime"));
        assert!(names.iter().any(|n| n == "quest_completed"));
        for k in [SoundKind::LightClick, SoundKind::InteractChime, SoundKind::AgentAlert] {
            assert!(SOUND_CUE_NAMES.contains(&sound_cue_name(k).unwrap()));
        }
    }

    #[test]
    fn palette_play_rejects_nan_distance_and_sanitizes_nan_pan() {
        let sr = 8_000u32;
        let mut ac = AudioCenter::new(sr);
        ac.ambient_hum_gain = 0.0;
        let clip = crate::AudioClip::from_mono(vec![0.5; 400], sr);
        let clip_id = ac.register_sound("ping", clip, AudioBus::Sfx, false);
        assert_ne!(clip_id, u16::MAX);
        ac.load_palette_toml("[sounds.ping_ev]\nclips = [\"ping\"]\nmax_distance = 10.0\n", "test").unwrap();

        // NaN distance and NaN gain are rejected instead of bypassing max_distance / audibility.
        assert_eq!(ac.palette_play("ping_ev", AudioBus::Sfx, 0.0, f32::NAN, 1.0, true, 1.0), Some(false));
        assert_eq!(ac.palette_play("ping_ev", AudioBus::Sfx, 0.0, 1.0, f32::NAN, true, 1.0), Some(false));
        assert_eq!(ac.inspect().active_voices, 0);

        // NaN pan is sanitized to center and renders finite audio.
        assert_eq!(ac.palette_play("ping_ev", AudioBus::Sfx, f32::NAN, 1.0, 1.0, true, 1.0), Some(true));
        assert_eq!(ac.inspect().active_voices, 1);
        let mut out = vec![0.0f32; 400];
        ac.render_stereo(&mut out);
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(out.iter().any(|s| s.abs() > 0.01));
    }
}
