//! Authoring and verification helpers for agents: content validation, a printout of the
//! resolved score, a deterministic offline render of a scripted timeline with a click report,
//! and the commented `score.toml` / `palette.toml` templates.

use crate::director::{BindingCondition, ClipRef, RState};
use crate::score::{SyncPoint, TimelineFile};
use crate::{AudioCenter, MixTarget};
use std::fmt::Write as _;

/// Luminaire hum gain of a timeline with `hum = true` rendered on a center whose own
/// `ambient_hum_gain` is 0.
pub const TIMELINE_HUM_GAIN: f32 = 0.04;

/// Problems found by [`AudioCenter::validate_content`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioValidation {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Loudness and click statistics of a render.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderStats {
    /// Largest absolute sample.
    pub peak: f32,
    /// RMS over the whole render (both channels).
    pub rms: f32,
    /// RMS of each whole second (both channels).
    pub rms_per_second: Vec<f32>,
    /// Largest change between consecutive samples of one channel.
    pub max_step: f32,
    /// Frame of `max_step`.
    pub max_step_frame: usize,
    /// Steps larger than `0.25` (on a -1..1 scale a jump that size is heard as a click unless
    /// the material itself is percussive).
    pub clicks: usize,
}

impl RenderStats {
    /// Statistics of interleaved stereo samples at `sample_rate`.
    pub fn of(stereo: &[f32], sample_rate: u32) -> Self {
        let frames = stereo.len() / 2;
        let mut s = Self::default();
        let mut sum = 0.0f64;
        for &x in stereo {
            let a = x.abs();
            if a.is_nan() || s.peak.is_nan() {
                s.peak = f32::NAN;
            } else {
                s.peak = s.peak.max(a);
            }
            sum += (x as f64) * (x as f64);
        }
        s.rms = (sum / stereo.len().max(1) as f64).sqrt() as f32;
        let sr = sample_rate.max(1) as usize;
        for sec in stereo.chunks(sr * 2) {
            let e: f64 = sec.iter().map(|x| (*x as f64) * (*x as f64)).sum();
            s.rms_per_second.push((e / sec.len().max(1) as f64).sqrt() as f32);
        }
        for f in 1..frames {
            for c in 0..2 {
                let d = (stereo[f * 2 + c] - stereo[(f - 1) * 2 + c]).abs();
                if d.is_nan() && !s.max_step.is_nan() {
                    s.max_step = f32::NAN;
                    s.max_step_frame = f;
                } else if !s.max_step.is_nan() && d > s.max_step {
                    s.max_step = d;
                    s.max_step_frame = f;
                }
                if d.is_nan() || d > 0.25 {
                    s.clicks += 1;
                }
            }
        }
        s
    }
}

/// Result of [`AudioCenter::render_timeline`].
#[derive(Clone, Debug, Default)]
pub struct TimelineRender {
    /// Interleaved stereo `[L0, R0, L1, R1, ..]`.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub stats: RenderStats,
    /// Executed music transitions as `(seconds, frame, state)`.
    pub transitions: Vec<(f64, u64, String)>,
    /// Final `inspect()` snapshot.
    pub final_state: Option<crate::AudioCenterStatus>,
}

impl TimelineRender {
    /// The render as a 16-bit stereo `.wav`.
    pub fn to_wav(&self) -> Vec<u8> {
        crate::encode_wav_pcm16(&self.samples, self.sample_rate, 2)
    }
}

fn fmt_curve(c: &crate::director::Curve) -> String {
    let pts = c.points();
    if pts.is_empty() {
        return "value clamped 0..1".into();
    }
    pts.iter().map(|(x, y)| format!("{x}->{y}")).collect::<Vec<_>>().join(", ")
}

impl AudioCenter {
    fn state_name(&self, i: u16) -> &str {
        self.director.score.states.get(i as usize).map(|s| s.name.as_str()).unwrap_or("?")
    }

    fn layer_clip_name(&self, c: &ClipRef) -> String {
        match c {
            ClipRef::Slug(s) => s.clone(),
            ClipRef::Level => format!("@level (now {})", self.exploration_music.as_deref().unwrap_or("none")),
            ClipRef::Chase => format!("@chase (now {})", self.chase_music.as_deref().unwrap_or("none")),
        }
    }

    fn state_tempo_desc(&self, st: &RState) -> Option<(f32, u32)> {
        if let Some(t) = st.tempo {
            return Some((t.bpm, t.beats_per_bar));
        }
        let lead = match st.layers.first().map(|l| &l.clip) {
            Some(ClipRef::Slug(s)) => s.clone(),
            Some(ClipRef::Level) => self.exploration_music.clone()?,
            Some(ClipRef::Chase) => self.chase_music.clone()?,
            None => return None,
        };
        self.director.score.track_tempo.get(&lead).map(|t| (t.bpm, t.beats_per_bar))
    }

    /// Human- and agent-readable printout of the resolved score: parameters, states with their
    /// layers and tempo, transitions in lookup order, auto rules, stingers, bindings, mix
    /// routes, levels, and what plays now.
    pub fn describe_score(&self) -> String {
        let d = &self.director;
        let s = &d.score;
        let mut o = String::new();
        let _ = writeln!(o, "Score: {}", d.source);
        let _ = writeln!(o, "Parameters:");
        for (i, n) in d.param_names.iter().enumerate() {
            let p = d.params[i];
            let smoothing = if p.coeff >= 1.0 {
                "none".to_string()
            } else {
                format!("{:.3} s", -1.0 / ((1.0 - p.coeff).ln() * self.sample_rate))
            };
            let _ = writeln!(o, "  {n}: range {}..{}, smoothing {smoothing}, now {:.3}", p.min, p.max, p.value);
        }
        let _ = writeln!(o, "States:");
        for st in &s.states {
            let layers = if st.layers.is_empty() {
                "silence".to_string()
            } else {
                st.layers
                    .iter()
                    .map(|l| {
                        let mut t = self.layer_clip_name(&l.clip);
                        if l.gain != 1.0 {
                            let _ = write!(t, " x{}", l.gain);
                        }
                        if l.param != crate::director::NO_PARAM {
                            let _ = write!(t, " [{}: {}]", d.param_names[l.param as usize], fmt_curve(&l.curve));
                        }
                        t
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            let tempo = self
                .state_tempo_desc(st)
                .map(|(b, m)| format!(", {b} bpm, {m} beats per bar"))
                .unwrap_or_else(|| ", no tempo (beat/bar sync switches immediately)".into());
            let _ = writeln!(o, "  {}: {layers} (gain {}{tempo})", st.name, st.gain);
        }
        let _ = writeln!(o, "Transitions (lookup: from->to, from->*, *->to, *->*, default):");
        for t in &s.transitions {
            let from = t.from.map(|i| self.state_name(i).to_string()).unwrap_or("*".into());
            let to = t.to.map(|i| self.state_name(i).to_string()).unwrap_or("*".into());
            let mut extra = String::new();
            if let Some(st) = t.stinger {
                let _ = write!(extra, ", stinger {}", s.stingers[st as usize].name);
            }
            if let Some(b) = &t.bridge {
                let _ = write!(extra, ", bridge {b}");
            }
            if t.entry == crate::EntryPoint::SamePosition {
                extra.push_str(", enters at the same position");
            }
            let _ = writeln!(o, "  {from} -> {to}: sync {}, fade {} s{extra}", t.sync.as_str(), t.fade);
        }
        let _ = writeln!(o, "  default: sync {}, fade {} s", s.default_sync.as_str(), s.default_fade);
        if !s.auto.is_empty() {
            let _ = writeln!(o, "Auto rules:");
            for a in &s.auto {
                let from = if a.from.is_empty() {
                    String::new()
                } else {
                    format!(" (from {})", a.from.iter().map(|&f| self.state_name(f)).collect::<Vec<_>>().join(", "))
                };
                let _ = writeln!(
                    o,
                    "  {} > {} -> {}, back below {}{from}",
                    d.param_names[a.param as usize],
                    a.above,
                    self.state_name(a.state),
                    a.below
                );
            }
        }
        if !s.stingers.is_empty() {
            let _ = writeln!(o, "Stingers:");
            for st in &s.stingers {
                let _ = writeln!(
                    o,
                    "  {}: {} (sync {}, gain {}, duck {})",
                    st.name,
                    st.clip,
                    st.sync.as_str(),
                    st.gain,
                    st.duck
                );
            }
        }
        if !s.bindings.is_empty() {
            let _ = writeln!(o, "Bindings:");
            for (i, b) in s.bindings.iter().enumerate() {
                let cond = match &b.cond {
                    BindingCondition::Zone(z) => format!("player in zone {z}"),
                    BindingCondition::NearNpc { id, radius } => format!("NPC '{id}' within {radius} cells"),
                    BindingCondition::NearNpcRole { role, radius } => format!("a {role} NPC within {radius} cells"),
                    BindingCondition::NearNpcFaction { faction, radius } => {
                        format!("a '{faction}' NPC within {radius} cells")
                    }
                    BindingCondition::NearActor { id, radius } => format!("actor '{id}' within {radius} cells"),
                    BindingCondition::NearActorTag { tag, radius } => {
                        format!("an actor tagged '{tag}' within {radius} cells")
                    }
                    BindingCondition::Event { name, id } => match id {
                        Some(id) => format!("event {name} ({id})"),
                        None => format!("event {name}"),
                    },
                };
                let mut fx = Vec::new();
                if let Some(st) = b.state {
                    fx.push(format!("state {}", self.state_name(st)));
                }
                if let Some(st) = b.stinger {
                    fx.push(format!("stinger {}", s.stingers[st as usize].name));
                }
                if let Some(st) = b.exit_stinger {
                    fx.push(format!("exit stinger {}", s.stingers[st as usize].name));
                }
                if let Some((p, v)) = b.set_param {
                    fx.push(format!("{} = {v}", d.param_names[p as usize]));
                }
                if let Some(p) = b.proximity_param {
                    fx.push(format!("closeness -> {}", d.param_names[p as usize]));
                }
                let active = d.binding_active.get(i).copied().unwrap_or(false);
                let _ = writeln!(
                    o,
                    "  {}: {cond} => {} (priority {}{})",
                    i + 1,
                    fx.join(", "),
                    b.priority,
                    if active { ", holding" } else { "" }
                );
            }
        }
        if !s.mix.is_empty() {
            let _ = writeln!(o, "Mix routes:");
            for m in &s.mix {
                let target = match m.target {
                    MixTarget::MusicLowpass => "music low-pass (Hz)",
                    MixTarget::MasterLowpass => "master low-pass (Hz)",
                    MixTarget::MasterGain => "master gain",
                    MixTarget::MusicGain => "music gain",
                    MixTarget::AmbienceGain => "ambience gain",
                    MixTarget::SfxGain => "sfx gain",
                    MixTarget::UiGain => "ui gain",
                };
                let _ = writeln!(o, "  {} -> {target}: {}", d.param_names[m.param as usize], fmt_curve(&m.curve));
            }
        }
        if !s.levels.is_empty() {
            let _ = writeln!(o, "Levels:");
            let mut levels: Vec<_> = s.levels.iter().collect();
            levels.sort();
            for (id, st) in levels {
                let _ = writeln!(o, "  {id}: {}", self.state_name(*st));
            }
        }
        let _ = writeln!(o, "Initial state: {}", s.initial.map(|i| self.state_name(i)).unwrap_or("none"));
        let _ = writeln!(
            o,
            "Now: playing {}, base {}, pending {}",
            self.music_state().unwrap_or("nothing"),
            self.base_music_state().unwrap_or("none"),
            self.pending_music_transition().map(|(f, s)| format!("{s} at frame {f}")).unwrap_or("none".into())
        );
        o
    }

    /// Check the loaded audio content: load errors, files that loaded with skipped packets (as
    /// warnings), clips the score and palette use that have
    /// no decoded audio, stems of one state with different lengths, tempo data, beat / bar
    /// sync from states without tempo, and a game score in which nothing plays the level track.
    pub fn validate_content(&self) -> AudioValidation {
        let mut v = AudioValidation::default();
        v.errors.extend(self.load_errors.iter().cloned());
        v.warnings.extend(self.load_warnings.iter().map(|w| format!("audio file loaded with a work-around: {w}")));
        let d = &self.director;
        let s = &d.score;
        let needs_pcm = |slug: &str, ctx: &str, v: &mut AudioValidation| {
            if self.entry(slug).is_some() && !self.has_pcm(slug) {
                v.errors.push(format!(
                    "{ctx}: clip '{slug}' has no decoded audio (its file is missing or did not decode; see `manifold audio list`)"
                ));
            }
        };
        for st in &s.states {
            let ctx = format!("state '{}'", st.name);
            let mut lens: Vec<(String, f64, u32)> = Vec::new();
            for l in &st.layers {
                if let ClipRef::Slug(slug) = &l.clip {
                    needs_pcm(slug, &ctx, &mut v);
                    if let Some(c) = self.stored_clip(slug) {
                        lens.push((slug.clone(), c.duration_secs_f64(), c.sample_rate()));
                    }
                }
            }
            if let Some((first, d0, r0)) = lens.first().cloned() {
                for (slug, d1, r1) in &lens[1..] {
                    let tol = 1.0 / r0.min(*r1).max(1) as f64 + 1e-9;
                    if (d1 - d0).abs() > tol {
                        v.errors.push(format!(
                            "{ctx}: stems must have equal length to stay in phase: '{first}' is {d0:.4} s, '{slug}' is {d1:.4} s"
                        ));
                    }
                }
                if let Some((bpm, bpb)) = self.state_tempo_desc(st) {
                    let bar = 60.0 / bpm as f64 * bpb as f64;
                    let bars = d0 / bar;
                    if (bars - bars.round()).abs() * bar > 0.002 || bars.round() < 1.0 {
                        v.warnings.push(format!(
                            "{ctx}: the loop is {d0:.3} s = {bars:.2} bars of {bpb} beats at {bpm} bpm; bar sync also falls on the loop end"
                        ));
                    }
                }
            }
        }
        for t in &s.transitions {
            if !matches!(t.sync, SyncPoint::Beat | SyncPoint::Bar) {
                continue;
            }
            let sources: Vec<&RState> = match t.from {
                Some(f) => vec![&s.states[f as usize]],
                None => {
                    s.states.iter().filter(|st| Some(st.name.as_str()) != t.to.map(|i| self.state_name(i))).collect()
                }
            };
            let untimed: Vec<&str> = sources
                .iter()
                .filter(|st| !st.layers.is_empty() && self.state_tempo_desc(st).is_none())
                .map(|st| st.name.as_str())
                .collect();
            if !untimed.is_empty() {
                let to = t.to.map(|i| self.state_name(i)).unwrap_or("*");
                v.warnings.push(format!(
                    "transition to {to} syncs to the {} but these source states have no tempo (bpm), so it switches immediately from them: {}",
                    t.sync.as_str(),
                    untimed.join(", ")
                ));
            }
        }
        for st in &s.stingers {
            needs_pcm(&st.clip, &format!("stinger '{}'", st.name), &mut v);
        }
        for t in &s.transitions {
            if let Some(b) = &t.bridge {
                needs_pcm(b, "transition bridge", &mut v);
            }
        }
        if d.source != "stock"
            && !d.file.states.is_empty()
            && !s.states.iter().any(|st| st.layers.iter().any(|l| l.clip == ClipRef::Level))
        {
            v.warnings.push(
                "no state plays \"@level\": the playlist's music_track and PlayMusic rule actions will not be heard with this score".into(),
            );
        }
        if let Some(p) = &self.palette {
            for (section, map) in [("events", &p.file.events), ("sounds", &p.file.sounds)] {
                for (name, def) in map {
                    for c in &def.clips {
                        needs_pcm(c, &format!("palette [{section}.{name}]"), &mut v);
                    }
                }
            }
        }
        v
    }

    /// Render a scripted timeline offline, deterministically: cues are applied on the exact
    /// frame `round(at * sample_rate)` in time order (cues at the same time in file order).
    /// Unknown names are errors. Render the center fresh from the same assets at
    /// `timeline.sample_rate` for reproducible results.
    ///
    /// The synthesized luminaire hum is left out unless the timeline says `hum = true`; it then
    /// plays at this center's `ambient_hum_gain`, or at [`TIMELINE_HUM_GAIN`] when that is 0 (as
    /// in a fresh center). Either way `ambient_hum_gain` is the caller's value again when this
    /// returns, also on an error. What the cues start (music, ambience, voices) stays on the center.
    pub fn render_timeline(&mut self, tl: &TimelineFile) -> Result<TimelineRender, String> {
        let hum = self.ambient_hum_gain;
        self.ambient_hum_gain = match (tl.hum, hum > 0.0) {
            (false, _) => 0.0,
            (true, true) => hum,
            (true, false) => TIMELINE_HUM_GAIN,
        };
        let render = self.render_timeline_cues(tl);
        self.ambient_hum_gain = hum;
        render
    }

    fn render_timeline_cues(&mut self, tl: &TimelineFile) -> Result<TimelineRender, String> {
        let sr = self.sample_rate;
        if (sr as u32) != tl.sample_rate {
            return Err(format!(
                "timeline sample_rate {} differs from this Audio Center's {} (load the center at the timeline's rate)",
                tl.sample_rate, sr as u32
            ));
        }
        if let Some(a) = &tl.ambience
            && !self.set_ambience(a, 0.0)
        {
            return Err(format!("timeline ambience: unknown clip '{a}'"));
        }
        let total = ((tl.seconds as f64) * sr as f64).round() as usize;
        let mut cues: Vec<(usize, usize)> =
            tl.cue.iter().enumerate().map(|(i, c)| (((c.at as f64) * sr as f64).round() as usize, i)).collect();
        cues.sort();
        let mut out = vec![0.0f32; total * 2];
        let mut frame = 0usize;
        let start_clock = self.clock;
        for (at, i) in cues {
            let at = at.min(total);
            if at > frame {
                self.render_stereo(&mut out[frame * 2..at * 2]);
                frame = at;
            }
            let c = &tl.cue[i];
            let ctx = |e: String| format!("timeline cue {} (at {} s): {e}", i + 1, c.at);
            if let Some(l) = &c.level {
                self.on_level_loaded(l);
            }
            if let Some(m) = &c.music
                && !self.play_music(m, c.fade.unwrap_or(1.0))
            {
                return Err(ctx(format!("unknown music clip '{m}'")));
            }
            if let Some(f) = c.stop_music {
                self.stop_music(f);
            }
            for (p, v) in &c.params {
                if p == "threat" {
                    self.update_threat_mix(*v);
                } else {
                    self.set_param(p, *v).map_err(ctx)?;
                }
            }
            if let Some(s) = &c.state {
                self.request_music_state(s).map_err(ctx)?;
            }
            if let Some(s) = &c.state_now {
                self.set_music_state_now(s, c.fade.unwrap_or(0.5)).map_err(ctx)?;
            }
            if let Some(s) = &c.stinger {
                self.fire_stinger(s).map_err(ctx)?;
            }
            if let Some(e) = &c.event
                && !self.play_event(e, 1.0)
            {
                return Err(ctx(format!("unknown sound '{e}' (not in the palette and not a clip)")));
            }
        }
        if frame < total {
            self.render_stereo(&mut out[frame * 2..]);
        }
        // The log keeps the last 32 transitions; a longer timeline reports those.
        let log = self.music_transition_log();
        let transitions = log
            .into_iter()
            .filter(|(f, _)| *f >= start_clock)
            .map(|(f, s)| ((f - start_clock) as f64 / sr as f64, f - start_clock, s))
            .collect();
        let stats = RenderStats::of(&out, tl.sample_rate);
        Ok(TimelineRender {
            samples: out,
            sample_rate: tl.sample_rate,
            stats,
            transitions,
            final_state: Some(self.inspect()),
        })
    }
}

/// Commented `score.toml` a game starts from (`manifold audio init-score`). It uses starter
/// clips, so it validates against the baked starter pack; replace them with the game's own.
pub const SCORE_TEMPLATE: &str = r#"# score.toml: the game's music, driven by gameplay. Written by `manifold audio init-score`.
#
# Every key is checked: unknown keys, states, clips, parameters, stingers and events are errors
# that list the valid names. Clips are catalog slugs or the file stems of .wav / .ogg files you
# drop anywhere under assets/audio/ or assets/music/ (`manifold audio list` shows them).
#
#   manifold audio validate                 check this file, the palette and every clip
#   manifold audio score                    print the resolved state machine
#   manifold audio timeline <file.toml>     render a scripted timeline to a WAV
#
# Without this file the engine plays its stock score: `explore` = the level's track, `chase` =
# the chase track while the `threat` parameter is above 0.48. A score with no [states] keeps
# those two and adds what it declares (stingers, bindings, mix routes...).

[score]
initial_state = "explore"       # entered on start and on every level load
default_fade = 1.0              # seconds, for transitions no rule covers
default_sync = "immediate"      # immediate | beat | bar | loop_end

# Tempo and metre of music clips, for beat / bar quantization.
[tracks.track_chase_tension_percussion]
bpm = 150
beats_per_bar = 4

# Game parameters (built-ins always exist: threat, health, speed, in_water, combat, level_time).
[parameters.intensity]
default = 0.0
min = 0.0
max = 1.0
smoothing = 0.5                 # seconds

# States: `track` for one looping clip, `layers` for sample-locked stems (equal length).
[states.explore]
track = "@level"                # the level's music_track / the PlayMusic rule action

[states.combat]
layers = [
  { clip = "track_chase_tension_percussion" },
  # fades in between intensity 0.3 and 0.6
  { clip = "track_boss_anomaly_overdrive", param = "intensity", curve = [[0.3, 0.0], [0.6, 1.0]] },
]

[states.victory]
track = "track_victory_horizon_theme"
gain = 0.9

# Transitions: the most specific rule wins (from->to, from->*, *->to, *->*, [score]).
[[transitions]]
from = "explore"
to = "combat"
sync = "immediate"
fade = 0.75
stinger = "alarm"               # played on the switch

[[transitions]]
from = "combat"
to = "*"
sync = "bar"                    # leave combat on its next bar line
fade = 2.0

# Parameter-driven states with hysteresis.
[[auto]]
param = "threat"
above = 0.48
below = 0.20
state = "combat"

# Stingers: one-shot cues over the music, optionally on the beat / bar, ducking the music.
[stingers.alarm]
clip = "sentinel_alert_horn"
duck = 0.4

[stingers.quest_done]
clip = "npc_quest_complete"
sync = "beat"
duck = 0.3

# Bindings: music as data. Conditions: zone, near_npc, near_npc_role, near_npc_faction,
# near_actor, near_actor_tag (radius in cells, through portals), or event (+ optional id).
[[bindings]]
event = "quest_completed"
stinger = "quest_done"

[[bindings]]
near_npc_role = "hostile"
radius = 6.0
proximity_param = "intensity"   # 1 next to a hostile NPC, 0 at 6 cells

# Mix routes: parameters drive bus gains or low-pass cutoffs (Hz).
[[mix]]
param = "in_water"
target = "music_lowpass"
curve = [[0.0, 20000.0], [1.0, 700.0]]

[[mix]]
param = "health"
target = "master_lowpass"
curve = [[0.0, 900.0], [0.35, 20000.0]]

# Per-level start states (level ids from the playlist).
# [levels.my_boss_level]
# state = "combat"
"#;

/// Commented `palette.toml` a game starts from (`manifold audio init-score`).
pub const PALETTE_TEMPLATE: &str = r#"# palette.toml: the game's sound design. Written by `manifold audio init-score`.
#
# [events.<name>] re-skins a sound the engine makes: a clip slug the engine plays
# (explosion_thud, door_hydraulic_open, hitmarker_ping, ...), a sound cue (interact_chime,
# agent_alert, glitch_pulse, ...), `footstep` or `footstep.<material>` (footstep.carpet,
# footstep.brushed_steel, ...), or a game event (quest_completed, npc_defeated, player_fired,
# explosion, door_opened, ...).
# [sounds.<name>] adds the game's own sounds: play them with session.play_sound_event("name"),
# the PlaySfx rule action, or bind them in code.
#
# Keys of an entry: clips (one or more), choose = random | round_robin | shuffle, gain,
# gain_variance (fraction), pitch, pitch_variance (fraction), min_gap (s), max_voices,
# bus = master | music | ambience | sfx | ui, rolloff, max_distance (cells), duck (0..0.65).

seed = 1234                     # random choices are reproducible for a given seed
actor_emitters = false          # true: actors whose audio_asset is a looping clip become emitters

[events.explosion_thud]
clips = ["explosion_thud", "crate_wood_smash"]
choose = "shuffle"
pitch_variance = 0.06
gain_variance = 0.1
max_voices = 3

[events."footstep.carpet"]
clips = ["footstep_carpet"]
pitch_variance = 0.08
min_gap = 0.08

# Game-event sounds play in addition to the engine's own sound for that moment (a door
# already plays door_hydraulic_open); re-skin the clip slug to replace it instead.
[events.door_hydraulic_open]
clips = ["door_hydraulic_open"]
pitch = 0.9

[events.quest_started]
clips = ["npc_quest_accepted"]
bus = "ui"

[sounds.creature_roar]
clips = ["sentinel_alert_horn"]
pitch = 0.8
rolloff = 0.2
max_distance = 12.0
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_stats_propagates_non_finite_samples() {
        let with_nan = RenderStats::of(&[0.1, -0.2, f32::NAN, 0.0, 0.2, 0.1], 8_000);
        assert!(!with_nan.peak.is_finite());
        assert!(!with_nan.rms.is_finite());
        assert!(!with_nan.max_step.is_finite());
        assert!(with_nan.clicks > 0);

        let single_nan = RenderStats::of(&[f32::NAN, 0.0], 8_000);
        assert!(!single_nan.peak.is_finite());
        assert!(!single_nan.rms.is_finite());

        let finite = RenderStats::of(&[0.0, 0.0, 0.5, -0.25], 8_000);
        assert!((finite.peak - 0.5).abs() < 1e-6);
        assert!((finite.max_step - 0.5).abs() < 1e-6);
        assert_eq!(finite.max_step_frame, 1);
        assert_eq!(finite.clicks, 1);
    }
}
