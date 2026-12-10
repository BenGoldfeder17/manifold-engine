//! Declarative game score: `assets/audio/score.toml` (music states, layers, transitions, auto
//! rules, stingers, bindings, mix routes, per-level states) and the offline-render timeline file.
//!
//! Every table is parsed with `deny_unknown_fields`, so a misspelled key is an error naming the
//! valid keys. Names that refer to other things (states, clips, parameters, stingers) are
//! checked when the score is installed into an [`crate::AudioCenter`]
//! ([`crate::AudioCenter::install_score`]); those errors list the valid names.
//!
//! The engine's own behaviour without a score file is [`stock_score`]: `explore` plays the
//! level's track, `chase` the adaptive chase track, and the `threat` parameter switches between
//! them exactly as the old dual-deck code did.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Clip placeholder for "the track the level asked for" (`play_music`, the playlist's
/// `music_track`, the `PlayMusic` rule action).
pub const LEVEL_TRACK: &str = "@level";
/// Clip placeholder for the adaptive chase track (`set_adaptive_chase_track`).
pub const CHASE_TRACK: &str = "@chase";

/// Parameters every score has; the engine feeds them every frame.
/// - `threat`: highest AI threat this frame, `0..1` (from `AudioEngine::submit_frame`).
/// - `health`: player health as a fraction of maximum, `0..1`.
/// - `speed`: player horizontal speed in cells per second.
/// - `in_water`: `1` while the player is in water, else `0`.
/// - `combat`: `1` right after combat (firing, hits, kills, explosions, damage taken), falling
///   linearly to `0` over 6 seconds.
/// - `level_time`: seconds since the level (session) started.
pub const BUILTIN_PARAMETERS: [&str; 6] = ["threat", "health", "speed", "in_water", "combat", "level_time"];

/// When a quantized transition or stinger happens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncPoint {
    /// Now (on the next rendered frame).
    #[default]
    Immediate,
    /// On the next beat of the playing state (needs `bpm`).
    Beat,
    /// On the next bar line of the playing state (needs `bpm`, `beats_per_bar`).
    Bar,
    /// When the playing state's loop wraps around.
    LoopEnd,
}

impl SyncPoint {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Immediate => "immediate",
            Self::Beat => "beat",
            Self::Bar => "bar",
            Self::LoopEnd => "loop_end",
        }
    }
}

/// Where the incoming state's loop starts playing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryPoint {
    /// From its beginning.
    #[default]
    Start,
    /// From the outgoing state's play position (wrapped to the new loop length): for alternate
    /// mixes or arrangements of the same piece.
    SamePosition,
}

/// `[score]`: global settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ScoreSettings {
    /// State entered when the score is installed and on every level load (unless the level
    /// has its own in `[levels.<id>]`). Default: `explore` if declared, else none.
    pub initial_state: Option<String>,
    /// Fade (seconds) of transitions no rule covers.
    pub default_fade: f32,
    /// Sync point of transitions no rule covers.
    pub default_sync: SyncPoint,
}

impl Default for ScoreSettings {
    fn default() -> Self {
        Self {
            initial_state: None,
            default_fade: 1.0,
            default_sync: SyncPoint::Immediate,
        }
    }
}

/// `[tracks.<clip>]`: tempo and metre of a music clip, used for beat / bar quantization of
/// every state whose first layer is this clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackMeta {
    /// Beats per minute (20..400).
    pub bpm: f32,
    /// Beats in one bar (1..32, default 4).
    #[serde(default = "default_beats_per_bar")]
    pub beats_per_bar: u32,
}

fn default_beats_per_bar() -> u32 {
    4
}

/// `[parameters.<name>]`: a game parameter (or new settings for a built-in one).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ParamDef {
    pub default: f32,
    pub min: f32,
    pub max: f32,
    /// Smoothing time constant in seconds (`0` = the value jumps).
    pub smoothing: f32,
}

impl Default for ParamDef {
    fn default() -> Self {
        Self {
            default: 0.0,
            min: 0.0,
            max: 1.0,
            smoothing: 0.0,
        }
    }
}

/// One stem of a state. All layers of a state share one play position (sample-locked).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerDef {
    /// Clip slug (catalog entry or dropped file stem), `@level` or `@chase`.
    pub clip: String,
    /// Static gain of the layer (default 1).
    #[serde(default = "one")]
    pub gain: f32,
    /// Parameter driving this layer's gain through `curve`.
    #[serde(default)]
    pub param: Option<String>,
    /// Piecewise-linear `[[param, gain], ...]` points (sorted by param, at most 8). Outside the
    /// points the end values hold. Without `curve`, the gain is the parameter clamped to `0..1`.
    #[serde(default)]
    pub curve: Vec<[f32; 2]>,
}

fn one() -> f32 {
    1.0
}

/// `[states.<name>]`: a music state. Use `track` for a single looping track or `layers` for a
/// stack of stems; a state with neither is silence.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateDef {
    /// Shorthand for one layer playing this clip.
    #[serde(default)]
    pub track: Option<String>,
    #[serde(default)]
    pub layers: Vec<LayerDef>,
    /// Gain of the whole state (default 1).
    #[serde(default = "one")]
    pub gain: f32,
    /// Tempo of this state (overrides `[tracks.<first clip>]`).
    #[serde(default)]
    pub bpm: Option<f32>,
    #[serde(default)]
    pub beats_per_bar: Option<u32>,
}

/// `[[transitions]]`: how to go from one state to another. The most specific rule wins:
/// `(from, to)`, then `(from, "*")`, then `("*", to)`, then `("*", "*")`, then `[score]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionDef {
    #[serde(default = "any")]
    pub from: String,
    #[serde(default = "any")]
    pub to: String,
    #[serde(default)]
    pub sync: Option<SyncPoint>,
    /// Crossfade seconds (`0` = a cut with a short declick).
    #[serde(default)]
    pub fade: Option<f32>,
    #[serde(default)]
    pub entry: EntryPoint,
    /// Stinger played on the switch.
    #[serde(default)]
    pub stinger: Option<String>,
    /// Clip played between the states: at the sync point the old state fades out and the bridge
    /// starts; the new state starts when the bridge ends.
    #[serde(default)]
    pub bridge: Option<String>,
}

fn any() -> String {
    "*".into()
}

/// `[[auto]]`: a parameter-driven state with hysteresis (the stock chase music is one).
/// While the parameter is above `above` the music goes to `state`; it returns to the state it
/// would otherwise play when the parameter falls below `below`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutoRuleDef {
    pub param: String,
    pub above: f32,
    /// Default: `above`.
    #[serde(default)]
    pub below: Option<f32>,
    pub state: String,
    /// Only from these states (default: from any other state).
    #[serde(default)]
    pub from: Vec<String>,
}

/// `[stingers.<name>]`: a one-shot musical cue over the music.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StingerDef {
    pub clip: String,
    #[serde(default)]
    pub sync: SyncPoint,
    #[serde(default = "one")]
    pub gain: f32,
    /// Duck the music by this much (`0..0.65`) when the stinger starts.
    #[serde(default)]
    pub duck: f32,
}

/// `[[bindings]]`: ties music to the game world. Exactly one condition (`zone`, a `near_*`
/// key, or `event`) and at least one effect (`state`, `stinger`, `exit_stinger`, `set_param`,
/// `proximity_param`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BindingDef {
    /// While the player stands in a cell with this `zone`.
    #[serde(default)]
    pub zone: Option<u8>,
    /// While a living NPC with this id is within `radius` cells (path distance through portals).
    #[serde(default)]
    pub near_npc: Option<String>,
    /// ... any living NPC with this role (`hostile`, `guard`, ...).
    #[serde(default)]
    pub near_npc_role: Option<String>,
    /// ... any living NPC of this faction.
    #[serde(default)]
    pub near_npc_faction: Option<String>,
    /// ... the living actor with this id.
    #[serde(default)]
    pub near_actor: Option<String>,
    /// ... any living actor with this tag.
    #[serde(default)]
    pub near_actor_tag: Option<String>,
    /// Radius in cells for `near_*` (default 4).
    #[serde(default = "default_radius")]
    pub radius: f32,
    /// When this game event happens (`quest_completed`, `npc_defeated`, ...).
    #[serde(default)]
    pub event: Option<String>,
    /// Only when the event concerns this id (quest, NPC, actor, trigger, door).
    #[serde(default)]
    pub id: Option<String>,
    /// State to play while the condition holds (for `event`: the state the game moves to).
    #[serde(default)]
    pub state: Option<String>,
    /// Stinger fired when the condition starts holding (or the event happens).
    #[serde(default)]
    pub stinger: Option<String>,
    /// Stinger fired when the condition stops holding.
    #[serde(default)]
    pub exit_stinger: Option<String>,
    /// Parameter set to `value` when the condition starts holding (or the event happens).
    #[serde(default)]
    pub set_param: Option<String>,
    #[serde(default = "one")]
    pub value: f32,
    /// Parameter fed every frame with closeness: `1` at the target, `0` at `radius` and beyond.
    #[serde(default)]
    pub proximity_param: Option<String>,
    /// Among bindings whose condition holds, the highest priority picks the state (ties: the
    /// later binding in the file).
    #[serde(default)]
    pub priority: i32,
}

fn default_radius() -> f32 {
    4.0
}

/// What a `[[mix]]` route drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MixTarget {
    /// Cutoff in Hz of a 12 dB/octave low-pass on the music (score) output.
    MusicLowpass,
    /// Cutoff in Hz of a 12 dB/octave low-pass on the whole mix.
    MasterLowpass,
    /// Gain multipliers on top of the bus volumes.
    MasterGain,
    MusicGain,
    AmbienceGain,
    SfxGain,
    UiGain,
}

/// `[[mix]]`: a parameter driving a bus gain or a low-pass cutoff through a curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixRouteDef {
    pub param: String,
    pub target: MixTarget,
    /// `[[param, value], ...]` (value = Hz for low-passes, a multiplier for gains).
    pub curve: Vec<[f32; 2]>,
}

/// `[levels.<level_id>]`: per-level settings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LevelScoreDef {
    /// State entered when this level loads (instead of `initial_state`).
    #[serde(default)]
    pub state: Option<String>,
}

/// The whole `score.toml`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreFile {
    #[serde(default)]
    pub score: ScoreSettings,
    #[serde(default)]
    pub tracks: BTreeMap<String, TrackMeta>,
    #[serde(default)]
    pub parameters: BTreeMap<String, ParamDef>,
    #[serde(default)]
    pub states: BTreeMap<String, StateDef>,
    #[serde(default)]
    pub transitions: Vec<TransitionDef>,
    #[serde(default)]
    pub auto: Vec<AutoRuleDef>,
    #[serde(default)]
    pub stingers: BTreeMap<String, StingerDef>,
    #[serde(default)]
    pub bindings: Vec<BindingDef>,
    #[serde(default)]
    pub mix: Vec<MixRouteDef>,
    #[serde(default)]
    pub levels: BTreeMap<String, LevelScoreDef>,
}

impl ScoreFile {
    /// Parse `score.toml` text (unknown keys are errors).
    pub fn from_toml_str(raw: &str) -> Result<Self, String> {
        toml::from_str(raw).map_err(|e| format!("score.toml: {e}"))
    }
}

/// The engine's behaviour without a score file, written as a score: `explore` plays the
/// level's track, `chase` the adaptive chase track; `threat > 0.48` crossfades to the chase
/// music in 0.75 s and `threat < 0.20` back in 1.40 s.
pub fn stock_score() -> ScoreFile {
    let mut states = BTreeMap::new();
    states.insert(
        "explore".to_string(),
        StateDef {
            track: Some(LEVEL_TRACK.into()),
            gain: 1.0,
            ..StateDef::default()
        },
    );
    states.insert(
        "chase".to_string(),
        StateDef {
            track: Some(CHASE_TRACK.into()),
            gain: 1.0,
            ..StateDef::default()
        },
    );
    let rule = |from: &str, to: &str, fade: f32| TransitionDef {
        from: from.into(),
        to: to.into(),
        sync: Some(SyncPoint::Immediate),
        fade: Some(fade),
        entry: EntryPoint::Start,
        stinger: None,
        bridge: None,
    };
    ScoreFile {
        score: ScoreSettings {
            initial_state: Some("explore".into()),
            ..ScoreSettings::default()
        },
        states,
        transitions: vec![rule("*", "chase", 0.75), rule("chase", "*", 1.40)],
        auto: vec![AutoRuleDef {
            param: "threat".into(),
            above: 0.48,
            below: Some(0.20),
            state: "chase".into(),
            from: Vec::new(),
        }],
        ..ScoreFile::default()
    }
}

/// One timed command of a [`TimelineFile`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimelineCue {
    /// Seconds from the start of the render.
    pub at: f32,
    /// Request a state (quantized by the score's transition rules).
    #[serde(default)]
    pub state: Option<String>,
    /// Switch to a state immediately, with `fade` seconds (default 0.5).
    #[serde(default)]
    pub state_now: Option<String>,
    #[serde(default)]
    pub fade: Option<f32>,
    /// Set parameters (built-in ones included, e.g. `threat`).
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
    /// Fire a stinger.
    #[serde(default)]
    pub stinger: Option<String>,
    /// Play a palette sound (or a clip by slug).
    #[serde(default)]
    pub event: Option<String>,
    /// Set the level track (`play_music`, 1 s fade unless `fade`).
    #[serde(default)]
    pub music: Option<String>,
    /// Stop the music with this fade.
    #[serde(default)]
    pub stop_music: Option<f32>,
    /// Simulate entering a level (its `[levels.<id>]` state, or `initial_state`).
    #[serde(default)]
    pub level: Option<String>,
}

/// A scripted timeline rendered offline (`manifold audio timeline <file>`), e.g.
/// "at 0 s explore; at 4 s combat with intensity 0.8; at 9 s stinger X".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimelineFile {
    /// Length of the render in seconds (0.1..600).
    pub seconds: f32,
    /// Output sample rate (default 22050).
    #[serde(default = "default_timeline_rate")]
    pub sample_rate: u32,
    /// Keep the synthesized luminaire hum in the mix (default false: music and cues only).
    #[serde(default)]
    pub hum: bool,
    /// Ambience bed played from the start.
    #[serde(default)]
    pub ambience: Option<String>,
    #[serde(default)]
    pub cue: Vec<TimelineCue>,
}

fn default_timeline_rate() -> u32 {
    22_050
}

impl TimelineFile {
    pub fn from_toml_str(raw: &str) -> Result<Self, String> {
        let tl: Self = toml::from_str(raw).map_err(|e| format!("timeline: {e}"))?;
        if !(0.1..=600.0).contains(&tl.seconds) {
            return Err(format!("timeline: seconds = {} (must be 0.1..600)", tl.seconds));
        }
        if !(8_000..=192_000).contains(&tl.sample_rate) {
            return Err(format!("timeline: sample_rate = {} (must be 8000..192000)", tl.sample_rate));
        }
        for (i, c) in tl.cue.iter().enumerate() {
            if !(0.0..=tl.seconds).contains(&c.at) {
                return Err(format!("timeline: cue {} at {} s is outside 0..{} s", i + 1, c.at, tl.seconds));
            }
            let max = crate::MAX_FADE_SECS;
            for (key, v) in [("fade", c.fade), ("stop_music", c.stop_music)] {
                if let Some(v) = v
                    && !(0.0..=max).contains(&v)
                {
                    return Err(format!("timeline: cue {} {key} = {v} (seconds, must be 0..{max})", i + 1));
                }
            }
        }
        Ok(tl)
    }
}

/// Levenshtein distance, for "did you mean" hints.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// `" (did you mean 'x'?)"` for the closest candidate within a few edits, else `""`.
pub(crate) fn did_you_mean<'a>(name: &str, candidates: impl IntoIterator<Item = &'a str>) -> String {
    let best = candidates
        .into_iter()
        .map(|c| (edit_distance(name, c), c))
        .min_by_key(|&(d, c)| (d, c.len()));
    match best {
        Some((d, c)) if d <= (name.len() / 3).max(2) => format!(" (did you mean '{c}'?)"),
        _ => String::new(),
    }
}

/// `"a, b, c"` (at most 40 names, then `", ..."`).
pub(crate) fn name_list<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    let v: Vec<&str> = names.into_iter().collect();
    let mut s = v.iter().take(40).copied().collect::<Vec<_>>().join(", ");
    if v.len() > 40 {
        s.push_str(", ...");
    }
    if s.is_empty() {
        s.push_str("none");
    }
    s
}
