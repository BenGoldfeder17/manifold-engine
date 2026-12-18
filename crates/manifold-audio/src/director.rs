//! Runtime music director of the [`AudioCenter`]: named parameters with smoothing, the stem deck
//! (states made of sample-locked layers), quantized transitions scheduled in output frames,
//! stingers, auto rules, world bindings and parameter-driven mix routes.
//!
//! Real-time rules: everything the audio callback touches here is plain data with no heap
//! (stems live in fixed arrays, states / clips / parameters are referenced by index). Name
//! lookups, clip resolution and boundary computation run on the game thread when a request is
//! made; the callback only compares the frame counter with precomputed frames and moves
//! prebuilt values. The exception is a stem whose clip is kept compressed
//! ([`crate::VorbisClip`]): reading it decodes a block when it reaches one, which allocates.

use crate::compressed::StoredClip;
use crate::score::{
    BUILTIN_PARAMETERS, CHASE_TRACK, EntryPoint, LEVEL_TRACK, MixTarget, ScoreFile, SyncPoint, did_you_mean, name_list,
    stock_score,
};
use crate::{ActiveVoice, AudioBus, AudioCenter};
use manifold_core::view::SoundKind;
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::FRAC_PI_2;
use std::sync::Arc;

/// Most layers (stems) in one state.
pub const MAX_STEMS: usize = 8;
/// Most points in one curve.
pub const MAX_CURVE_POINTS: usize = 8;
/// Quantized stingers waiting for their beat / bar at once (a ninth replaces the soonest).
pub const MAX_PENDING_STINGERS: usize = 8;
/// Longest fade `set_music_state_now` and timeline cues accept, in seconds (longer ones are
/// clamped; a non-finite fade is a cut).
pub const MAX_FADE_SECS: f32 = 60.0;
/// Most tracks the music deck mixes at once (as the old dual deck).
pub(crate) const MAX_DECK_TRACKS: usize = 3;
const LOG_LEN: usize = 32;
pub(crate) const NO_PARAM: u16 = u16::MAX;
/// Time for a parameter-driven layer gain to travel from 0 to 1 at most (declick).
pub(crate) const STEM_SLEW_SECS: f32 = 0.02;

/// Indices of the built-in parameters (same order as [`BUILTIN_PARAMETERS`]).
pub(crate) const P_THREAT: u16 = 0;
pub(crate) const P_HEALTH: u16 = 1;
pub(crate) const P_SPEED: u16 = 2;
pub(crate) const P_IN_WATER: u16 = 3;
pub(crate) const P_COMBAT: u16 = 4;
pub(crate) const P_LEVEL_TIME: u16 = 5;

/// Piecewise-linear curve; with no points it is the identity clamped to `0..1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Curve {
    pts: [(f32, f32); MAX_CURVE_POINTS],
    n: u8,
}

impl Curve {
    pub(crate) const IDENTITY: Self = Self { pts: [(0.0, 0.0); MAX_CURVE_POINTS], n: 0 };

    pub(crate) fn from_points(points: &[[f32; 2]]) -> Result<Self, String> {
        if points.len() > MAX_CURVE_POINTS {
            return Err(format!("curve has {} points (at most {MAX_CURVE_POINTS})", points.len()));
        }
        let mut c = Self::IDENTITY;
        for (i, p) in points.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() {
                return Err("curve points must be finite numbers".into());
            }
            if i > 0 && p[0] < points[i - 1][0] {
                return Err(format!(
                    "curve points must be sorted by parameter value ({} comes after {})",
                    p[0],
                    points[i - 1][0]
                ));
            }
            c.pts[i] = (p[0], p[1]);
        }
        c.n = points.len() as u8;
        Ok(c)
    }

    pub(crate) fn points(&self) -> &[(f32, f32)] {
        &self.pts[..self.n as usize]
    }

    #[inline]
    pub(crate) fn eval(&self, x: f32) -> f32 {
        let n = self.n as usize;
        if n == 0 {
            return x.clamp(0.0, 1.0);
        }
        let p = &self.pts[..n];
        if x <= p[0].0 {
            return p[0].1;
        }
        for w in p.windows(2) {
            if x <= w[1].0 {
                let span = w[1].0 - w[0].0;
                if span <= 0.0 {
                    return w[1].1;
                }
                return w[0].1 + (w[1].1 - w[0].1) * (x - w[0].0) / span;
            }
        }
        p[n - 1].1
    }
}

/// One named parameter: the value set by the game (`target`) and the smoothed value the audio
/// uses (`value`), moved toward the target once per output frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ParamSlot {
    pub(crate) target: f32,
    pub(crate) value: f32,
    /// One-pole coefficient per output frame (`1` = no smoothing).
    pub(crate) coeff: f32,
    pub(crate) min: f32,
    pub(crate) max: f32,
}

impl ParamSlot {
    fn new(default: f32, min: f32, max: f32, smoothing_secs: f32, sample_rate: f32) -> Self {
        let coeff = if smoothing_secs > 0.0 { 1.0 - (-1.0 / (smoothing_secs * sample_rate)).exp() } else { 1.0 };
        let v = default.clamp(min, max);
        Self { target: v, value: v, coeff, min, max }
    }

    fn set(&mut self, v: f32) {
        let v = if v.is_finite() { v.clamp(self.min, self.max) } else { self.min };
        self.target = v;
        if self.coeff >= 1.0 {
            self.value = v;
        }
    }

    #[inline]
    fn tick(&mut self) {
        if self.value != self.target {
            let next = self.value + (self.target - self.value) * self.coeff;
            // Snap when close, or when the step is below the float resolution (an f32 one-pole
            // would otherwise stall just short of the target).
            if next == self.value || (self.target - next).abs() < 1.0e-5 {
                self.value = self.target;
            } else {
                self.value = next;
            }
        }
    }
}

/// One layer of a playing state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stem {
    pub(crate) clip_id: u16,
    pub(crate) static_gain: f32,
    pub(crate) param: u16,
    pub(crate) curve: Curve,
    /// Current gain; it moves toward [`Stem::target_gain`] (at once only when they are equal).
    pub(crate) gain: f32,
    /// Speed (gain per second) of a state-change ramp in progress; `0` = none: a
    /// parameter-driven layer then follows its curve at the 20 ms declick slew.
    pub(crate) rate: f32,
}

impl Stem {
    const EMPTY: Self =
        Self { clip_id: u16::MAX, static_gain: 0.0, param: NO_PARAM, curve: Curve::IDENTITY, gain: 0.0, rate: 0.0 };

    #[inline]
    fn target_gain(&self, params: &[ParamSlot]) -> f32 {
        if self.param == NO_PARAM {
            self.static_gain
        } else {
            let v = params.get(self.param as usize).map(|p| p.value).unwrap_or(0.0);
            self.static_gain * self.curve.eval(v)
        }
    }
}

/// Identity of the music a deck track plays: the clip ids of its layers. Two states with the
/// same clips are the same music (switching between them changes only the layer gains).
pub(crate) type StemKey = ([u16; MAX_STEMS], u8);

/// One looping state on the [`StemDeck`]: up to [`MAX_STEMS`] layers sharing one cursor.
/// Gain = `sum(layer * layer_gain) * base_gain * sin(fade * PI/2)`, so a one-layer state with
/// unit gains is exactly the old deck's `sample * default_gain * sin(fade * PI/2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StemTrack {
    pub(crate) stems: [Stem; MAX_STEMS],
    pub(crate) n: u8,
    /// Play position in seconds, kept in `0..lead_clip_duration`.
    pub(crate) cursor_secs: f64,
    /// Current state gain; it ramps toward `base_target` at `base_rate` (gain per second).
    pub(crate) base_gain: f32,
    pub(crate) base_target: f32,
    pub(crate) base_rate: f32,
    pub(crate) fade: f32,
    pub(crate) fade_rate: f32,
}

impl StemTrack {
    pub(crate) fn key(&self) -> StemKey {
        let mut ids = [u16::MAX; MAX_STEMS];
        for (i, s) in self.stems[..self.n as usize].iter().enumerate() {
            ids[i] = s.clip_id;
        }
        (ids, self.n)
    }

    pub(crate) fn lead_clip(&self) -> u16 {
        self.stems[0].clip_id
    }

    /// Take the mix (gains, parameters, curves) of `other` (same clips), keeping the current
    /// gains: the state gain and every layer gain ramp linearly to their new values over
    /// `ramp_secs` (at least the 20 ms declick slew), so a state change on the same music
    /// follows the transition's fade instead of stepping. Equal values do not move.
    fn adopt_mix(&mut self, other: &StemTrack, ramp_secs: f32) {
        let ramp = ramp_secs.max(STEM_SLEW_SECS);
        let rate = |from: f32, to: f32| if from != to { (to - from).abs() / ramp } else { 0.0 };
        self.base_target = other.base_target;
        self.base_rate = rate(self.base_gain, self.base_target);
        for i in 0..self.n as usize {
            let keep = self.stems[i].gain;
            self.stems[i] = other.stems[i];
            self.stems[i].gain = keep;
            // `other`'s gain is its target when it was built (current parameter values).
            self.stems[i].rate = rate(keep, other.stems[i].gain);
        }
    }
}

/// Crossfading deck of [`StemTrack`]s with the same semantics as the ambience deck: a new track
/// fades in while everything audible fades out from where it is; coming back to a track that
/// is still fading out turns it around in place.
#[derive(Clone, Debug, Default)]
pub(crate) struct StemDeck {
    pub(crate) tracks: Vec<StemTrack>,
    pub(crate) current: Option<StemKey>,
}

impl StemDeck {
    pub(crate) fn with_capacity() -> Self {
        Self { tracks: Vec::with_capacity(MAX_DECK_TRACKS + 1), current: None }
    }

    pub(crate) fn current_track(&self) -> Option<&StemTrack> {
        let key = self.current?;
        self.tracks.iter().find(|t| t.key() == key)
    }

    /// Play `track` (never allocates: the vector's capacity is reserved for one more track than
    /// the deck keeps). A non-finite crossfade is a cut (it would otherwise never complete).
    pub(crate) fn play(&mut self, mut track: StemTrack, crossfade_secs: f32) {
        let crossfade_secs = if crossfade_secs.is_finite() { crossfade_secs } else { 0.0 };
        let key = track.key();
        if self.current == Some(key) {
            if let Some(t) = self.tracks.iter_mut().find(|t| t.key() == key) {
                t.adopt_mix(&track, crossfade_secs);
            }
            return;
        }
        if crossfade_secs <= 0.01 || self.tracks.is_empty() {
            self.tracks.clear();
            track.fade = 1.0;
            track.fade_rate = 0.0;
            self.tracks.push(track);
            self.current = Some(key);
            return;
        }
        let rate = 1.0 / crossfade_secs;
        for t in &mut self.tracks {
            t.fade_rate = -rate;
        }
        if let Some(t) = self.tracks.iter_mut().find(|t| t.key() == key) {
            t.fade_rate = rate;
            t.adopt_mix(&track, crossfade_secs);
        } else {
            track.fade = 0.0;
            track.fade_rate = rate;
            self.tracks.push(track);
        }
        while self.tracks.len() > MAX_DECK_TRACKS {
            let quietest = self
                .tracks
                .iter()
                .enumerate()
                .filter(|(_, t)| t.key() != key)
                .min_by(|a, b| a.1.fade.total_cmp(&b.1.fade))
                .map(|(i, _)| i);
            match quietest {
                Some(i) => {
                    self.tracks.remove(i);
                }
                None => break,
            }
        }
        self.current = Some(key);
    }

    pub(crate) fn stop(&mut self, fade_out_secs: f32) {
        self.current = None;
        if !(fade_out_secs > 0.01 && fade_out_secs.is_finite()) {
            self.tracks.clear();
        } else {
            let rate = 1.0 / fade_out_secs;
            for t in &mut self.tracks {
                t.fade_rate = -rate;
            }
        }
    }

    pub(crate) fn sample(
        &mut self,
        dt: f64,
        clips: &HashMap<u16, Arc<StoredClip>>,
        params: &[ParamSlot],
        slew: f32,
    ) -> [f32; 2] {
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
            if t.base_gain != t.base_target {
                let d = t.base_target - t.base_gain;
                let step = t.base_rate * dt32;
                if d.abs() <= step || step.is_nan() || step <= 0.0 {
                    t.base_gain = t.base_target;
                } else {
                    t.base_gain += step * d.signum();
                }
            }
            if let Some(lead) = clips.get(&t.lead_clip()) {
                let mut acc = [0.0f32; 2];
                for s in &mut t.stems[..t.n as usize] {
                    let target = s.target_gain(params);
                    if s.gain != target {
                        // A state-change ramp, else the declick slew of a parameter-driven layer.
                        let step = if s.rate > 0.0 { s.rate * dt32 } else { slew };
                        let d = target - s.gain;
                        if d.abs() <= step {
                            s.gain = target;
                            s.rate = 0.0;
                        } else {
                            s.gain += step * d.signum();
                        }
                    }
                    if let Some(clip) = clips.get(&s.clip_id) {
                        let x = clip.sample_stereo_stepped(t.cursor_secs, true, dt * clip.sample_rate() as f64);
                        acc[0] += x[0] * s.gain;
                        acc[1] += x[1] * s.gain;
                    }
                }
                out[0] += acc[0] * t.base_gain * g;
                out[1] += acc[1] * t.base_gain * g;
                let dur = lead.duration_secs_f64();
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

/// 12 dB/octave low-pass (two one-pole stages), stereo.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Lowpass2 {
    s1: [f32; 2],
    s2: [f32; 2],
}

impl Lowpass2 {
    #[inline]
    pub(crate) fn process(&mut self, x: [f32; 2], cutoff_hz: f32, sample_rate: f32) -> [f32; 2] {
        let a = if !sample_rate.is_finite()
            || sample_rate <= 0.0
            || !cutoff_hz.is_finite()
            || cutoff_hz >= 0.45 * sample_rate
        {
            1.0
        } else {
            (1.0 - (-std::f32::consts::TAU * cutoff_hz.max(10.0) / sample_rate).exp()).clamp(0.0, 1.0)
        };
        for c in 0..2 {
            let xc = if x[c].is_finite() { x[c] } else { 0.0 };
            if !self.s1[c].is_finite() {
                self.s1[c] = 0.0;
            }
            if !self.s2[c].is_finite() {
                self.s2[c] = 0.0;
            }
            self.s1[c] += a * (xc - self.s1[c]);
            self.s2[c] += a * (self.s1[c] - self.s2[c]);
            if !self.s1[c].is_finite() {
                self.s1[c] = 0.0;
            }
            if !self.s2[c].is_finite() {
                self.s2[c] = 0.0;
            }
        }
        self.s2
    }
}

/// A music clip scheduled to start on an exact output frame (a stinger or a bridge).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DueVoice {
    pub(crate) at: u64,
    pub(crate) clip_id: u16,
    pub(crate) gain: f32,
    pub(crate) duck: f32,
    pub(crate) duration: f64,
}

/// A transition waiting for its sync point. Built completely on the game thread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PendingTransition {
    pub(crate) at: u64,
    pub(crate) target: u16,
    pub(crate) sync: SyncPoint,
    pub(crate) track: Option<StemTrack>,
    pub(crate) fade: f32,
    pub(crate) stinger: Option<DueVoice>,
    /// Bridge voice and its length in frames; the target starts when it ends.
    pub(crate) bridge: Option<(DueVoice, u64)>,
    /// The bridge is playing (stage two: start the target at `at`).
    pub(crate) bridged: bool,
    /// Where the incoming track starts. `SamePosition` is resolved at the switch frame from
    /// the play position of the music playing then (see `run_pending_transition`).
    pub(crate) entry: EntryPoint,
    /// Loop length of the incoming track's lead clip in seconds (`0` = unknown).
    pub(crate) lead_secs: f64,
    /// Play position the music would have reached at the end of the bridge (set when the
    /// bridge starts; used by `SamePosition` after a bridge, when no music is playing).
    pub(crate) bridge_end_pos: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tempo {
    pub(crate) bpm: f32,
    pub(crate) beats_per_bar: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ClipRef {
    Slug(String),
    Level,
    Chase,
}

#[derive(Clone, Debug)]
pub(crate) struct RLayer {
    pub(crate) clip: ClipRef,
    pub(crate) gain: f32,
    pub(crate) param: u16,
    pub(crate) curve: Curve,
}

#[derive(Clone, Debug)]
pub(crate) struct RState {
    pub(crate) name: String,
    pub(crate) layers: Vec<RLayer>,
    pub(crate) gain: f32,
    pub(crate) tempo: Option<Tempo>,
}

#[derive(Clone, Debug)]
pub(crate) struct RTransition {
    pub(crate) from: Option<u16>,
    pub(crate) to: Option<u16>,
    pub(crate) sync: SyncPoint,
    pub(crate) fade: f32,
    pub(crate) entry: EntryPoint,
    pub(crate) stinger: Option<u16>,
    pub(crate) bridge: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct RAuto {
    pub(crate) param: u16,
    pub(crate) above: f32,
    pub(crate) below: f32,
    pub(crate) state: u16,
    pub(crate) from: Vec<u16>,
}

#[derive(Clone, Debug)]
pub(crate) struct RStinger {
    pub(crate) name: String,
    pub(crate) clip: String,
    pub(crate) sync: SyncPoint,
    pub(crate) gain: f32,
    pub(crate) duck: f32,
}

/// What a world binding watches. Gameplay evaluates these against the session every frame
/// (see `manifold_gameplay::session_audio`) and reports [`BindingSignal`]s.
#[derive(Clone, Debug, PartialEq)]
pub enum BindingCondition {
    /// The player is in a cell with this zone.
    Zone(u8),
    /// A living NPC with this id is within `radius` cells.
    NearNpc { id: String, radius: f32 },
    /// Any living NPC with this role (`NpcRole::as_str`) is within `radius` cells.
    NearNpcRole { role: String, radius: f32 },
    /// Any living NPC of this faction is within `radius` cells.
    NearNpcFaction { faction: String, radius: f32 },
    /// The living actor with this id is within `radius` cells.
    NearActor { id: String, radius: f32 },
    /// Any living actor with this tag is within `radius` cells.
    NearActorTag { tag: String, radius: f32 },
    /// A game event (handled by [`AudioCenter::notify_game_event`], never "holding").
    Event { name: String, id: Option<String> },
}

/// Result of evaluating one [`BindingCondition`] this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BindingSignal {
    pub active: bool,
    /// `1` at the target, `0` at the radius (only for `Near*`).
    pub proximity: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct RBinding {
    pub(crate) cond: BindingCondition,
    pub(crate) state: Option<u16>,
    pub(crate) stinger: Option<u16>,
    pub(crate) exit_stinger: Option<u16>,
    pub(crate) set_param: Option<(u16, f32)>,
    pub(crate) proximity_param: Option<u16>,
    pub(crate) priority: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct RMix {
    pub(crate) param: u16,
    pub(crate) target: MixTarget,
    pub(crate) curve: Curve,
}

/// A score with every name resolved to an index.
#[derive(Clone, Debug, Default)]
pub(crate) struct ResolvedScore {
    pub(crate) states: Vec<RState>,
    pub(crate) state_index: HashMap<String, u16>,
    pub(crate) track_tempo: HashMap<String, Tempo>,
    pub(crate) transitions: Vec<RTransition>,
    pub(crate) auto: Vec<RAuto>,
    pub(crate) stingers: Vec<RStinger>,
    pub(crate) stinger_index: HashMap<String, u16>,
    pub(crate) bindings: Vec<RBinding>,
    pub(crate) mix: Vec<RMix>,
    pub(crate) levels: HashMap<String, u16>,
    pub(crate) initial: Option<u16>,
    pub(crate) default_fade: f32,
    pub(crate) default_sync: SyncPoint,
}

/// Runtime state of the music director.
#[derive(Clone, Debug)]
pub(crate) struct Director {
    pub(crate) file: ScoreFile,
    pub(crate) source: String,
    pub(crate) score: ResolvedScore,
    pub(crate) params: Vec<ParamSlot>,
    pub(crate) param_names: Vec<String>,
    pub(crate) param_index: HashMap<String, u16>,
    /// State whose music is playing (after the last executed transition).
    pub(crate) current: Option<u16>,
    /// State the game (or the level, or an event binding) asked for.
    pub(crate) base: Option<u16>,
    pub(crate) auto_active: Option<u16>,
    pub(crate) binding_active: Vec<bool>,
    pub(crate) pending: Option<PendingTransition>,
    pub(crate) stingers_due: [Option<DueVoice>; MAX_PENDING_STINGERS],
    log: [(u64, u16); LOG_LEN],
    log_count: usize,
    pub(crate) mix_gain: [f32; 5],
    pub(crate) music_cutoff: f32,
    pub(crate) master_cutoff: f32,
    pub(crate) music_lp: Lowpass2,
    pub(crate) master_lp: Lowpass2,
    pub(crate) music_lp_on: bool,
    pub(crate) master_lp_on: bool,
    /// Music-state requests so far (game requests and event bindings), to tell whether work
    /// carried over a level change asked for a state.
    pub(crate) state_requests: u64,
    /// Requests only record the base state while a level change applies carried work whose
    /// state the level's own start state replaces (no switch to a state that never sounds).
    pub(crate) hold_retarget: bool,
}

impl Director {
    /// A director with no score at all (states are installed by `AudioCenter::new`).
    pub(crate) fn empty(sample_rate: f32) -> Self {
        let mut d = Self {
            file: ScoreFile::default(),
            source: String::new(),
            score: ResolvedScore::default(),
            params: Vec::new(),
            param_names: Vec::new(),
            param_index: HashMap::new(),
            current: None,
            base: None,
            auto_active: None,
            binding_active: Vec::new(),
            pending: None,
            stingers_due: [None; MAX_PENDING_STINGERS],
            log: [(0, 0); LOG_LEN],
            log_count: 0,
            mix_gain: [1.0; 5],
            music_cutoff: f32::MAX,
            master_cutoff: f32::MAX,
            music_lp: Lowpass2::default(),
            master_lp: Lowpass2::default(),
            music_lp_on: false,
            master_lp_on: false,
            state_requests: 0,
            hold_retarget: false,
        };
        let (params, names) = builtin_params(sample_rate);
        d.params = params;
        d.param_index = names.iter().enumerate().map(|(i, n)| (n.clone(), i as u16)).collect();
        d.param_names = names;
        d
    }

    fn log_transition(&mut self, frame: u64, state: u16) {
        self.log[self.log_count % LOG_LEN] = (frame, state);
        self.log_count += 1;
    }

    /// The state the bindings or the game ask for (ignoring auto rules).
    fn desired_without_auto(&self) -> Option<u16> {
        let mut best: Option<(i32, u16)> = None;
        for (i, b) in self.score.bindings.iter().enumerate() {
            if let Some(s) = b.state
                && self.binding_active.get(i).copied().unwrap_or(false)
                && best.is_none_or(|(p, _)| b.priority >= p)
            {
                best = Some((b.priority, s));
            }
        }
        best.map(|(_, s)| s).or(self.base)
    }

    fn desired(&self) -> Option<u16> {
        match self.auto_active {
            Some(a) => Some(self.score.auto[a as usize].state),
            None => self.desired_without_auto(),
        }
    }

    fn auto_applies(&self, rule: &RAuto, from: Option<u16>) -> bool {
        if rule.from.is_empty() { from != Some(rule.state) } else { from.is_some_and(|f| rule.from.contains(&f)) }
    }
}

fn builtin_params(sample_rate: f32) -> (Vec<ParamSlot>, Vec<String>) {
    let slots = vec![
        ParamSlot::new(0.0, 0.0, 1.0, 0.0, sample_rate),    // threat
        ParamSlot::new(1.0, 0.0, 1.0, 0.0, sample_rate),    // health
        ParamSlot::new(0.0, 0.0, 1000.0, 0.0, sample_rate), // speed
        ParamSlot::new(0.0, 0.0, 1.0, 0.0, sample_rate),    // in_water
        ParamSlot::new(0.0, 0.0, 1.0, 0.0, sample_rate),    // combat
        ParamSlot::new(0.0, 0.0, 1.0e9, 0.0, sample_rate),  // level_time
    ];
    (slots, BUILTIN_PARAMETERS.iter().map(|s| s.to_string()).collect())
}

/// Resolve every name in `file` against the clip registry of `ac`. All problems are returned
/// together.
fn resolve_score(
    file: &ScoreFile,
    ac: &AudioCenter,
) -> Result<(ResolvedScore, Vec<ParamSlot>, Vec<String>), Vec<String>> {
    let mut errs: Vec<String> = Vec::new();
    // A score without states keeps the engine's explore / chase music and adds the rest.
    let merged;
    let file = if file.states.is_empty() {
        let stock = stock_score();
        let mut f = file.clone();
        f.states = stock.states;
        let mut tr = stock.transitions;
        tr.extend(f.transitions);
        f.transitions = tr;
        let mut au = stock.auto;
        au.extend(f.auto);
        f.auto = au;
        if f.score.initial_state.is_none() {
            f.score.initial_state = stock.score.initial_state;
        }
        merged = f;
        &merged
    } else {
        file
    };

    // Parameters: built-ins first (fixed indices), then the game's own.
    let (mut params, mut names) = builtin_params(ac.sample_rate);
    for (name, def) in &file.parameters {
        if name.is_empty() {
            errs.push("parameters: empty parameter name".into());
            continue;
        }
        if def.min.is_nan()
            || def.max.is_nan()
            || def.min > def.max
            || !def.default.is_finite()
            || def.smoothing.is_nan()
            || def.smoothing < 0.0
        {
            errs.push(format!(
                "parameter '{name}': needs min <= max, a finite default and smoothing >= 0 (got min {}, max {}, default {}, smoothing {})",
                def.min, def.max, def.default, def.smoothing
            ));
            continue;
        }
        let slot = ParamSlot::new(def.default, def.min, def.max, def.smoothing, ac.sample_rate);
        if let Some(i) = BUILTIN_PARAMETERS.iter().position(|b| b == name) {
            params[i] = slot;
        } else {
            params.push(slot);
            names.push(name.clone());
        }
    }
    let param_index: HashMap<&str, u16> = names.iter().enumerate().map(|(i, n)| (n.as_str(), i as u16)).collect();
    let param = |name: &str, ctx: &str, errs: &mut Vec<String>| -> Option<u16> {
        match param_index.get(name) {
            Some(&i) => Some(i),
            None => {
                errs.push(format!(
                    "{ctx}: unknown parameter '{name}'{}; parameters: {} (declare your own in [parameters.<name>])",
                    did_you_mean(name, names.iter().map(String::as_str)),
                    name_list(names.iter().map(String::as_str))
                ));
                None
            }
        }
    };
    let clip_ok = |slug: &str, ctx: &str, errs: &mut Vec<String>| -> bool {
        if ac.entry(slug).is_some() {
            return true;
        }
        errs.push(format!(
            "{ctx}: unknown clip '{slug}'{} (clips are catalog slugs or the stems of .wav/.ogg files under assets/audio/ and assets/music/; `manifold audio list` shows them)",
            did_you_mean(slug, ac.entries().iter().map(|e| e.id.as_str()))
        ));
        false
    };
    let tempo = |bpm: f32, bpb: u32, ctx: &str, errs: &mut Vec<String>| -> Option<Tempo> {
        if !(20.0..=400.0).contains(&bpm) || !(1..=32).contains(&bpb) {
            errs.push(format!("{ctx}: bpm must be 20..400 and beats_per_bar 1..32 (got {bpm}, {bpb})"));
            return None;
        }
        Some(Tempo { bpm, beats_per_bar: bpb })
    };

    let mut out = ResolvedScore {
        default_fade: file.score.default_fade.max(0.0),
        default_sync: file.score.default_sync,
        ..ResolvedScore::default()
    };
    if !file.score.default_fade.is_finite() || file.score.default_fade < 0.0 {
        errs.push(format!("[score] default_fade = {} (must be >= 0)", file.score.default_fade));
    }

    for (slug, meta) in &file.tracks {
        let ctx = format!("[tracks.{slug}]");
        if clip_ok(slug, &ctx, &mut errs)
            && let Some(t) = tempo(meta.bpm, meta.beats_per_bar, &ctx, &mut errs)
        {
            out.track_tempo.insert(slug.clone(), t);
        }
    }

    // States (with the implicit `silence`).
    let mut state_defs: Vec<(&String, crate::score::StateDef)> =
        file.states.iter().map(|(k, v)| (k, v.clone())).collect();
    let silence = "silence".to_string();
    if !file.states.contains_key("silence") {
        state_defs.push((&silence, crate::score::StateDef { gain: 1.0, ..Default::default() }));
    }
    for (i, (name, _)) in state_defs.iter().enumerate() {
        out.state_index.insert((*name).clone(), i as u16);
    }
    for (name, def) in &state_defs {
        let ctx = format!("state '{name}'");
        if name.is_empty() || name.as_str() == "*" || name.starts_with('@') {
            errs.push(format!("{ctx}: state names cannot be empty, '*' or start with '@'"));
        }
        if def.track.is_some() && !def.layers.is_empty() {
            errs.push(format!("{ctx}: give either `track` or `layers`, not both"));
        }
        if def.layers.len() > MAX_STEMS {
            errs.push(format!("{ctx}: {} layers (at most {MAX_STEMS})", def.layers.len()));
        }
        if !(def.gain >= 0.0 && def.gain.is_finite()) {
            errs.push(format!("{ctx}: gain {} (must be >= 0)", def.gain));
        }
        let layer_defs: Vec<crate::score::LayerDef> = match &def.track {
            Some(t) => vec![crate::score::LayerDef { clip: t.clone(), gain: 1.0, param: None, curve: Vec::new() }],
            None => def.layers.clone(),
        };
        let mut layers = Vec::new();
        for (li, l) in layer_defs.iter().enumerate().take(MAX_STEMS) {
            let lctx = format!("{ctx} layer {}", li + 1);
            let clip = match l.clip.as_str() {
                LEVEL_TRACK => ClipRef::Level,
                CHASE_TRACK => ClipRef::Chase,
                s => {
                    clip_ok(s, &lctx, &mut errs);
                    ClipRef::Slug(s.to_string())
                }
            };
            if !(l.gain >= 0.0 && l.gain.is_finite()) {
                errs.push(format!("{lctx}: gain {} (must be >= 0)", l.gain));
            }
            let p = match &l.param {
                Some(pn) => param(pn, &lctx, &mut errs).unwrap_or(NO_PARAM),
                None => {
                    if !l.curve.is_empty() {
                        errs.push(format!("{lctx}: `curve` needs `param`"));
                    }
                    NO_PARAM
                }
            };
            let curve = Curve::from_points(&l.curve).unwrap_or_else(|e| {
                errs.push(format!("{lctx}: {e}"));
                Curve::IDENTITY
            });
            layers.push(RLayer { clip, gain: l.gain, param: p, curve });
        }
        let st_tempo = match (def.bpm, def.beats_per_bar) {
            (Some(b), bpb) => tempo(b, bpb.unwrap_or(4), &ctx, &mut errs),
            (None, Some(_)) => {
                errs.push(format!("{ctx}: beats_per_bar needs bpm"));
                None
            }
            (None, None) => None,
        };
        out.states.push(RState { name: (*name).clone(), layers, gain: def.gain, tempo: st_tempo });
    }
    let state_names: Vec<String> = out.states.iter().map(|s| s.name.clone()).collect();
    let state = |name: &str, ctx: &str, errs: &mut Vec<String>| -> Option<u16> {
        match out.state_index.get(name) {
            Some(&i) => Some(i),
            None => {
                errs.push(format!(
                    "{ctx}: unknown state '{name}'{}; states: {}",
                    did_you_mean(name, state_names.iter().map(String::as_str)),
                    name_list(state_names.iter().map(String::as_str))
                ));
                None
            }
        }
    };

    // Stingers before transitions and bindings, which refer to them.
    for (i, (name, s)) in file.stingers.iter().enumerate() {
        let ctx = format!("stinger '{name}'");
        clip_ok(&s.clip, &ctx, &mut errs);
        if !(s.gain >= 0.0 && s.gain.is_finite()) || !(0.0..=0.65).contains(&s.duck) {
            errs.push(format!("{ctx}: gain must be >= 0 and duck 0..0.65 (got {}, {})", s.gain, s.duck));
        }
        out.stinger_index.insert(name.clone(), i as u16);
        out.stingers.push(RStinger {
            name: name.clone(),
            clip: s.clip.clone(),
            sync: s.sync,
            gain: s.gain,
            duck: s.duck,
        });
    }
    let stinger_names: Vec<String> = file.stingers.keys().cloned().collect();
    let stinger = |name: &str, ctx: &str, errs: &mut Vec<String>| -> Option<u16> {
        match out.stinger_index.get(name) {
            Some(&i) => Some(i),
            None => {
                errs.push(format!(
                    "{ctx}: unknown stinger '{name}'{}; stingers: {}",
                    did_you_mean(name, stinger_names.iter().map(String::as_str)),
                    name_list(stinger_names.iter().map(String::as_str))
                ));
                None
            }
        }
    };

    let mut seen_pairs: Vec<(String, String)> = Vec::new();
    for (i, t) in file.transitions.iter().enumerate() {
        let ctx = format!("transition {} ({} -> {})", i + 1, t.from, t.to);
        let end = |n: &str, errs: &mut Vec<String>| if n == "*" { Some(None) } else { state(n, &ctx, errs).map(Some) };
        let from = end(&t.from, &mut errs);
        let to = end(&t.to, &mut errs);
        if seen_pairs.contains(&(t.from.clone(), t.to.clone())) {
            errs.push(format!("{ctx}: another transition already covers {} -> {}", t.from, t.to));
        }
        seen_pairs.push((t.from.clone(), t.to.clone()));
        let fade = t.fade.unwrap_or(out.default_fade);
        if !(fade >= 0.0 && fade.is_finite()) {
            errs.push(format!("{ctx}: fade {fade} (must be >= 0)"));
        }
        let st = t.stinger.as_deref().and_then(|s| stinger(s, &ctx, &mut errs));
        if let Some(b) = &t.bridge {
            clip_ok(b, &format!("{ctx} bridge"), &mut errs);
        }
        if let (Some(from), Some(to)) = (from, to) {
            out.transitions.push(RTransition {
                from,
                to,
                sync: t.sync.unwrap_or(out.default_sync),
                fade: fade.max(0.0),
                entry: t.entry,
                stinger: st,
                bridge: t.bridge.clone(),
            });
        }
    }

    for (i, a) in file.auto.iter().enumerate() {
        let ctx = format!("auto rule {} ({} -> {})", i + 1, a.param, a.state);
        let p = param(&a.param, &ctx, &mut errs);
        let s = state(&a.state, &ctx, &mut errs);
        let below = a.below.unwrap_or(a.above);
        if below.is_nan() || a.above.is_nan() || below > a.above {
            errs.push(format!("{ctx}: below ({below}) must not be above `above` ({})", a.above));
        }
        let from: Vec<u16> = a.from.iter().filter_map(|f| state(f, &ctx, &mut errs)).collect();
        if let (Some(param), Some(state)) = (p, s) {
            out.auto.push(RAuto { param, above: a.above, below, state, from });
        }
    }

    for (i, b) in file.bindings.iter().enumerate() {
        let ctx = format!("binding {}", i + 1);
        let r = b.radius;
        let mut conds: Vec<BindingCondition> = Vec::new();
        if let Some(z) = b.zone {
            conds.push(BindingCondition::Zone(z));
        }
        if let Some(id) = &b.near_npc {
            conds.push(BindingCondition::NearNpc { id: id.clone(), radius: r });
        }
        if let Some(role) = &b.near_npc_role {
            conds.push(BindingCondition::NearNpcRole { role: role.clone(), radius: r });
        }
        if let Some(f) = &b.near_npc_faction {
            conds.push(BindingCondition::NearNpcFaction { faction: f.clone(), radius: r });
        }
        if let Some(id) = &b.near_actor {
            conds.push(BindingCondition::NearActor { id: id.clone(), radius: r });
        }
        if let Some(tag) = &b.near_actor_tag {
            conds.push(BindingCondition::NearActorTag { tag: tag.clone(), radius: r });
        }
        if let Some(ev) = &b.event {
            if !crate::palette::GAME_EVENT_SOUND_NAMES.contains(&ev.as_str()) {
                errs.push(format!(
                    "{ctx}: unknown game event '{ev}'{}; events: {}",
                    did_you_mean(ev, crate::palette::GAME_EVENT_SOUND_NAMES.iter().copied()),
                    name_list(crate::palette::GAME_EVENT_SOUND_NAMES.iter().copied())
                ));
            }
            conds.push(BindingCondition::Event { name: ev.clone(), id: b.id.clone() });
        }
        if conds.len() != 1 {
            errs.push(format!(
                "{ctx}: needs exactly one condition (zone, near_npc, near_npc_role, near_npc_faction, near_actor, near_actor_tag or event), found {}",
                conds.len()
            ));
            continue;
        }
        // Targets that can never match: empty names and unknown roles.
        for (key, v) in [
            ("near_npc", &b.near_npc),
            ("near_npc_role", &b.near_npc_role),
            ("near_npc_faction", &b.near_npc_faction),
            ("near_actor", &b.near_actor),
            ("near_actor_tag", &b.near_actor_tag),
            ("id", &b.id),
        ] {
            if v.as_deref().is_some_and(|s| s.trim().is_empty()) {
                errs.push(format!("{ctx}: `{key}` is empty"));
            }
        }
        if let Some(role) = &b.near_npc_role
            && !role.trim().is_empty()
        {
            let roles = npc_role_names();
            if !roles.contains(&role.as_str()) {
                errs.push(format!(
                    "{ctx}: unknown NPC role '{role}'{}; roles: {}",
                    did_you_mean(role, roles.iter().copied()),
                    name_list(roles.iter().copied())
                ));
            }
        }
        let cond = conds.remove(0);
        let is_near = !matches!(cond, BindingCondition::Zone(_) | BindingCondition::Event { .. });
        let is_event = matches!(cond, BindingCondition::Event { .. });
        if b.id.is_some() && !is_event {
            errs.push(format!("{ctx}: `id` only applies to `event` bindings"));
        }
        if is_near && !(r > 0.0 && r.is_finite()) {
            errs.push(format!("{ctx}: radius {r} (must be > 0)"));
        }
        if b.proximity_param.is_some() && !is_near {
            errs.push(format!("{ctx}: `proximity_param` needs a near_* condition"));
        }
        if b.exit_stinger.is_some() && is_event {
            errs.push(format!("{ctx}: an event has no exit; `exit_stinger` needs a zone or near_* condition"));
        }
        if b.state.is_none()
            && b.stinger.is_none()
            && b.exit_stinger.is_none()
            && b.set_param.is_none()
            && b.proximity_param.is_none()
        {
            errs.push(format!("{ctx}: has no effect (state, stinger, exit_stinger, set_param or proximity_param)"));
        }
        let rb = RBinding {
            cond,
            state: b.state.as_deref().and_then(|s| state(s, &ctx, &mut errs)),
            stinger: b.stinger.as_deref().and_then(|s| stinger(s, &ctx, &mut errs)),
            exit_stinger: b.exit_stinger.as_deref().and_then(|s| stinger(s, &ctx, &mut errs)),
            set_param: b.set_param.as_deref().and_then(|p| param(p, &ctx, &mut errs)).map(|p| (p, b.value)),
            proximity_param: b.proximity_param.as_deref().and_then(|p| param(p, &ctx, &mut errs)),
            priority: b.priority,
        };
        out.bindings.push(rb);
    }

    for (i, m) in file.mix.iter().enumerate() {
        let ctx = format!("mix route {} ({})", i + 1, m.param);
        let p = param(&m.param, &ctx, &mut errs);
        if m.curve.is_empty() {
            errs.push(format!("{ctx}: needs a curve"));
        }
        let curve = Curve::from_points(&m.curve).unwrap_or_else(|e| {
            errs.push(format!("{ctx}: {e}"));
            Curve::IDENTITY
        });
        if matches!(m.target, MixTarget::MusicLowpass | MixTarget::MasterLowpass) && m.curve.iter().any(|p| p[1] < 10.0)
        {
            errs.push(format!("{ctx}: low-pass cutoffs are in Hz and must be >= 10"));
        }
        if let Some(param) = p {
            out.mix.push(RMix { param, target: m.target, curve });
        }
    }

    for (id, l) in &file.levels {
        if let Some(s) = &l.state
            && let Some(si) = state(s, &format!("[levels.{id}]"), &mut errs)
        {
            out.levels.insert(id.clone(), si);
        }
    }
    out.initial = match &file.score.initial_state {
        Some(s) => state(s, "[score] initial_state", &mut errs),
        None => out.state_index.get("explore").copied(),
    };

    if errs.is_empty() { Ok((out, params, names)) } else { Err(errs) }
}

/// Names `near_npc_role` accepts (`NpcRole::as_str` of every role).
pub(crate) fn npc_role_names() -> Vec<&'static str> {
    use manifold_core::world::NpcRole::{self, *};
    const ALL: [NpcRole; 8] = [Villager, QuestGiver, Merchant, Guard, Companion, Scholar, Hostile, Patrol];
    // Exhaustive on purpose: a new role fails to compile here until it is added to `ALL`.
    let _every_role_listed = |r: NpcRole| match r {
        Villager | QuestGiver | Merchant | Guard | Companion | Scholar | Hostile | Patrol => (),
    };
    ALL.iter().map(|r| r.as_str()).collect()
}

/// The effects of a binding (copied out so no binding is cloned under the audio lock).
struct BindingEffects {
    stinger: Option<u16>,
    exit_stinger: Option<u16>,
    set_param: Option<(u16, f32)>,
    proximity_param: Option<u16>,
}

/// A transition rule after the lookup (`(from,to)`, `(from,*)`, `(*,to)`, `(*,*)`, defaults).
struct RuleChoice {
    sync: SyncPoint,
    fade: f32,
    entry: EntryPoint,
    stinger: Option<u16>,
    bridge: Option<String>,
}

impl AudioCenter {
    /// Make sure the vectors the audio callback pushes into have their full capacity (a cloned
    /// center starts with capacity == length). Game thread only.
    fn reserve_realtime_capacity(&mut self) {
        let deck = &mut self.music_deck.tracks;
        if deck.capacity() < MAX_DECK_TRACKS + 1 {
            deck.reserve(MAX_DECK_TRACKS + 1 - deck.len());
        }
        if self.voices.capacity() < crate::MAX_VOICES {
            self.voices.reserve(crate::MAX_VOICES - self.voices.len());
        }
    }

    /// Install the engine's stock score (done by every constructor).
    pub(crate) fn install_stock_score(&mut self) {
        let stock = stock_score();
        // The stock score refers only to placeholders, so it always resolves.
        if let Err(e) = self.install_score(&stock, "stock") {
            debug_assert!(false, "stock score does not resolve: {e:?}");
        }
    }

    /// Replace the score with `file` (`source` names it in `inspect`). Every name is checked;
    /// on error nothing changes and all problems are returned. The level and chase tracks,
    /// the music now playing and the values of parameters that exist in both scores are kept;
    /// the music moves to the new score's initial state.
    pub fn install_score(&mut self, file: &ScoreFile, source: &str) -> Result<(), Vec<String>> {
        let (score, mut params, names) = resolve_score(file, self)?;
        for (i, n) in names.iter().enumerate() {
            if let Some(&old) = self.director.param_index.get(n) {
                let v = self.director.params[old as usize].target;
                params[i].set(v);
                params[i].value = params[i].target;
            }
        }
        let d = &mut self.director;
        d.file = file.clone();
        d.source = source.to_string();
        d.param_index = names.iter().enumerate().map(|(i, n)| (n.clone(), i as u16)).collect();
        d.param_names = names;
        d.params = params;
        d.binding_active = vec![false; score.bindings.len()];
        d.base = score.initial;
        d.auto_active = None;
        d.pending = None;
        d.stingers_due = [None; MAX_PENDING_STINGERS];
        d.current = None;
        // Logged state indices belong to the old score.
        d.log_count = 0;
        d.music_lp_on = score.mix.iter().any(|m| m.target == MixTarget::MusicLowpass);
        d.master_lp_on = score.mix.iter().any(|m| m.target == MixTarget::MasterLowpass);
        d.mix_gain = [1.0; 5];
        d.score = score;
        // Whatever plays now keeps playing until the new score asks for something else.
        if self.music_deck.current.is_some() {
            self.retarget(None, true);
        } else {
            let desired = self.director.desired();
            self.director.current = desired;
            if let Some(s) = desired
                && self.state_track(s, EntryPoint::Start).is_some()
            {
                self.director.current = None;
                self.retarget(None, true);
            }
        }
        Ok(())
    }

    /// Parse and install a `score.toml`. Errors are returned (all of them) and nothing changes.
    pub fn load_score_toml(&mut self, raw: &str, source: &str) -> Result<(), Vec<String>> {
        let file = ScoreFile::from_toml_str(raw).map_err(|e| vec![e])?;
        self.install_score(&file, source)
    }

    /// The installed score as written (the stock score when no file was installed).
    pub fn score_file(&self) -> &ScoreFile {
        &self.director.file
    }

    /// Where the installed score came from (`"stock"` or a file path).
    pub fn score_source(&self) -> &str {
        &self.director.source
    }

    /// Names of every state of the installed score (including the implicit `silence`).
    pub fn music_state_names(&self) -> Vec<String> {
        self.director.score.states.iter().map(|s| s.name.clone()).collect()
    }

    /// Names of every parameter (built-ins first).
    pub fn parameter_names(&self) -> &[String] {
        &self.director.param_names
    }

    /// Names of every stinger.
    pub fn stinger_names(&self) -> Vec<String> {
        self.director.score.stingers.iter().map(|s| s.name.clone()).collect()
    }

    fn state_by_name(&self, name: &str) -> Result<u16, String> {
        self.director.score.state_index.get(name).copied().ok_or_else(|| {
            let names = self.music_state_names();
            format!(
                "unknown music state '{name}'{}; states: {}",
                did_you_mean(name, names.iter().map(String::as_str)),
                name_list(names.iter().map(String::as_str))
            )
        })
    }

    fn param_by_name(&self, name: &str) -> Result<u16, String> {
        self.director.param_index.get(name).copied().ok_or_else(|| {
            let names = &self.director.param_names;
            format!(
                "unknown audio parameter '{name}'{}; parameters: {}",
                did_you_mean(name, names.iter().map(String::as_str)),
                name_list(names.iter().map(String::as_str))
            )
        })
    }

    /// Ask for music state `name`. It becomes the base state; the switch follows the score's
    /// transition rule (it may wait for the next beat, bar or loop end). A request made while
    /// another transition is pending replaces it (latest wins); asking for the state that is
    /// playing cancels a pending transition. Auto rules (such as the chase music) and active
    /// zone / proximity bindings still take precedence while they hold.
    pub fn request_music_state(&mut self, name: &str) -> Result<(), String> {
        let s = self.state_by_name(name)?;
        self.director.base = Some(s);
        self.director.state_requests += 1;
        self.release_auto_if_not_applicable();
        self.retarget(None, false);
        Ok(())
    }

    /// Switch to music state `name` now, with a `fade_secs` crossfade, ignoring sync points.
    /// The fade is clamped to `0..=MAX_FADE_SECS`; a non-finite fade switches at once.
    pub fn set_music_state_now(&mut self, name: &str, fade_secs: f32) -> Result<(), String> {
        let s = self.state_by_name(name)?;
        self.director.base = Some(s);
        self.director.state_requests += 1;
        self.release_auto_if_not_applicable();
        let fade = if fade_secs.is_finite() { fade_secs.clamp(0.0, MAX_FADE_SECS) } else { 0.0 };
        self.retarget(Some(fade), true);
        Ok(())
    }

    /// State whose music is playing now (`None` before any music or after `stop_music`).
    pub fn music_state(&self) -> Option<&str> {
        let s = self.director.current?;
        Some(self.director.score.states[s as usize].name.as_str())
    }

    /// The state the game (or the level) asked for.
    pub fn base_music_state(&self) -> Option<&str> {
        let s = self.director.base?;
        Some(self.director.score.states[s as usize].name.as_str())
    }

    /// Set parameter `name` (clamped to its range; smoothed per its `smoothing`).
    pub fn set_param(&mut self, name: &str, value: f32) -> Result<(), String> {
        let i = self.param_by_name(name)?;
        self.set_param_index(i, value);
        Ok(())
    }

    /// Smoothed value of parameter `name` (what the audio uses now).
    pub fn param(&self, name: &str) -> Option<f32> {
        let &i = self.director.param_index.get(name)?;
        Some(self.director.params[i as usize].value)
    }

    /// Last value set for parameter `name` (before smoothing).
    pub fn param_target(&self, name: &str) -> Option<f32> {
        let &i = self.director.param_index.get(name)?;
        Some(self.director.params[i as usize].target)
    }

    /// Feed the built-in gameplay parameters (called by the gameplay sync every frame).
    pub fn set_builtin_parameters(&mut self, health: f32, speed: f32, in_water: f32, combat: f32, level_time: f32) {
        self.set_param_index(P_HEALTH, health);
        self.set_param_index(P_SPEED, speed);
        self.set_param_index(P_IN_WATER, in_water);
        self.set_param_index(P_COMBAT, combat);
        self.set_param_index(P_LEVEL_TIME, level_time);
    }

    pub(crate) fn set_param_index(&mut self, i: u16, value: f32) {
        let Some(p) = self.director.params.get_mut(i as usize) else { return };
        p.set(value);
        let v = p.target;
        self.evaluate_auto_rules(i, v);
    }

    fn evaluate_auto_rules(&mut self, param: u16, v: f32) {
        if let Some(a) = self.director.auto_active {
            let rule = &self.director.score.auto[a as usize];
            if rule.param == param && v < rule.below {
                self.director.auto_active = None;
                self.retarget(None, false);
            }
            return;
        }
        let from = self.director.desired_without_auto();
        let hit = self.director.score.auto.iter().enumerate().find(|(_, r)| {
            r.param == param && v > r.above && self.director.auto_applies(r, from) && self.state_playable(r.state)
        });
        if let Some((i, _)) = hit {
            self.director.auto_active = Some(i as u16);
            self.retarget(None, false);
        }
    }

    fn release_auto_if_not_applicable(&mut self) {
        if let Some(a) = self.director.auto_active {
            let from = self.director.desired_without_auto();
            let rule = &self.director.score.auto[a as usize];
            if !self.director.auto_applies(rule, from) {
                self.director.auto_active = None;
            }
        }
    }

    /// Fire stinger `name` over the music (on its sync point).
    pub fn fire_stinger(&mut self, name: &str) -> Result<(), String> {
        let i = self.director.score.stinger_index.get(name).copied().ok_or_else(|| {
            let names = self.stinger_names();
            format!(
                "unknown stinger '{name}'{}; stingers: {}",
                did_you_mean(name, names.iter().map(String::as_str)),
                name_list(names.iter().map(String::as_str))
            )
        })?;
        self.fire_stinger_index(i);
        Ok(())
    }

    fn fire_stinger_index(&mut self, i: u16) {
        self.reserve_realtime_capacity();
        let s = &self.director.score.stingers[i as usize];
        let (sync, gain, duck) = (s.sync, s.gain, s.duck);
        let Some(mut v) = self.due_voice(&s.clip.clone(), gain, duck) else {
            return;
        };
        match self.next_sync_frame(sync) {
            None => self.start_due_voice(v),
            Some(at) => {
                v.at = at;
                let slots = &mut self.director.stingers_due;
                let slot = match slots.iter().position(Option::is_none) {
                    Some(free) => free,
                    None => slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.map(|v| v.at).unwrap_or(0))
                        .map(|(i, _)| i)
                        .unwrap_or(0),
                };
                slots[slot] = Some(v);
            }
        }
    }

    /// The level `level_id` was loaded: its `[levels.<id>]` state (or `initial_state`)
    /// becomes the base state, zone / proximity bindings start over and quantized stingers of
    /// the old level that have not started are dropped.
    pub fn on_level_loaded(&mut self, level_id: &str) {
        self.on_level_loaded_with(level_id, false, |_| {});
    }

    /// The level `level_id` was loaded (or a checkpoint in it restored), and `carried` applies
    /// the audio work queued in the old session's last frame (state requests, parameters,
    /// stingers, game events). The carried work runs first, then the level starts:
    ///
    /// - a `[levels.<id>]` state always becomes the base state (a carried state request is
    ///   recorded but never switched to);
    /// - for a level without one, a state the carried work asked for stays when
    ///   `keep_carried_state` is true (a level change in the frame of the request), otherwise
    ///   (and when nothing asked) the score's `initial_state` becomes the base state.
    ///
    /// Zone / proximity bindings start over, and quantized stingers of the old level that have
    /// not started are dropped (stingers the carried work fires are kept).
    pub fn on_level_loaded_with(
        &mut self,
        level_id: &str,
        keep_carried_state: bool,
        carried: impl FnOnce(&mut AudioCenter),
    ) {
        self.director.stingers_due = [None; MAX_PENDING_STINGERS];
        let configured = self.director.score.levels.get(level_id).copied();
        let requests_before = self.director.state_requests;
        self.director.hold_retarget = configured.is_some() || !keep_carried_state;
        carried(self);
        self.director.hold_retarget = false;
        let d = &mut self.director;
        let requested = d.state_requests != requests_before;
        d.base = match configured {
            Some(s) => Some(s),
            None if keep_carried_state && requested => d.base,
            None => d.score.initial,
        };
        d.binding_active.fill(false);
        self.release_auto_if_not_applicable();
        self.retarget(None, false);
    }

    /// Conditions of the score's bindings, in order (evaluate them and pass the results to
    /// [`AudioCenter::update_bindings`]).
    pub fn binding_conditions(&self) -> Vec<BindingCondition> {
        self.director.score.bindings.iter().map(|b| b.cond.clone()).collect()
    }

    /// Report this frame's binding results (same order as [`AudioCenter::binding_conditions`];
    /// `Event` bindings are ignored here). Entering a binding fires its stinger and sets its
    /// parameter, leaving fires its exit stinger; the state of the highest-priority holding
    /// binding is requested.
    pub fn update_bindings(&mut self, signals: &[BindingSignal]) {
        let before = self.director.desired_without_auto();
        for i in 0..self.director.score.bindings.len().min(signals.len()) {
            let b = &self.director.score.bindings[i];
            if matches!(b.cond, BindingCondition::Event { .. }) {
                continue;
            }
            let b = BindingEffects {
                stinger: b.stinger,
                exit_stinger: b.exit_stinger,
                set_param: b.set_param,
                proximity_param: b.proximity_param,
            };
            let sig = signals[i];
            let was = self.director.binding_active[i];
            if let Some(p) = b.proximity_param {
                self.set_param_index(p, if sig.active { sig.proximity } else { 0.0 });
            }
            if sig.active == was {
                continue;
            }
            self.director.binding_active[i] = sig.active;
            if sig.active {
                if let Some(s) = b.stinger {
                    self.fire_stinger_index(s);
                }
                if let Some((p, v)) = b.set_param {
                    self.set_param_index(p, v);
                }
            } else if let Some(s) = b.exit_stinger {
                self.fire_stinger_index(s);
            }
        }
        if self.director.desired_without_auto() != before {
            self.release_auto_if_not_applicable();
            self.retarget(None, false);
        }
    }

    /// A game event happened (`name` from `GAME_EVENT_SOUND_NAMES`, `id` the quest / NPC /
    /// actor / trigger / door it concerns): run the matching event bindings.
    pub fn notify_game_event(&mut self, name: &str, id: Option<&str>) {
        for i in 0..self.director.score.bindings.len() {
            let b = &self.director.score.bindings[i];
            let BindingCondition::Event { name: n, id: want } = &b.cond else { continue };
            if n != name || want.as_deref().is_some_and(|w| Some(w) != id) {
                continue;
            }
            let (stinger, set_param, state) = (b.stinger, b.set_param, b.state);
            if let Some(s) = stinger {
                self.fire_stinger_index(s);
            }
            if let Some((p, v)) = set_param {
                self.set_param_index(p, v);
            }
            if let Some(s) = state {
                self.director.base = Some(s);
                self.director.state_requests += 1;
                self.release_auto_if_not_applicable();
                self.retarget(None, false);
            }
        }
    }

    /// Output frames rendered so far (the music clock transitions are scheduled on).
    pub fn music_clock_frames(&self) -> u64 {
        self.clock
    }

    /// The last executed music transitions as `(frame, state)`, oldest first (at most 32).
    pub fn music_transition_log(&self) -> Vec<(u64, String)> {
        let d = &self.director;
        let n = d.log_count.min(LOG_LEN);
        (d.log_count - n..d.log_count)
            .map(|k| {
                let (f, s) = d.log[k % LOG_LEN];
                (f, d.score.states.get(s as usize).map(|s| s.name.clone()).unwrap_or_default())
            })
            .collect()
    }

    /// Frame of the pending music transition and its target state, if one is waiting.
    pub fn pending_music_transition(&self) -> Option<(u64, String)> {
        let p = self.director.pending?;
        Some((p.at, self.director.score.states[p.target as usize].name.clone()))
    }

    /// Frame of the next `sync` point of the playing music (`None` = immediately: nothing is
    /// playing, or beat / bar sync without tempo data).
    pub fn next_sync_frame(&self, sync: SyncPoint) -> Option<u64> {
        if sync == SyncPoint::Immediate {
            return None;
        }
        let cur = self.director.current?;
        let track = self.music_deck.current_track()?;
        let dur = self.clips.get(&track.lead_clip())?.duration_secs_f64();
        if dur <= 0.0 {
            return None;
        }
        let unit = match sync {
            SyncPoint::Immediate => return None,
            SyncPoint::LoopEnd => dur,
            SyncPoint::Beat | SyncPoint::Bar => {
                let t = self.state_tempo(cur, track.lead_clip())?;
                let beat = 60.0 / t.bpm as f64;
                if sync == SyncPoint::Beat { beat } else { beat * t.beats_per_bar as f64 }
            }
        };
        let pos = track.cursor_secs;
        // A cursor within half a sample past a boundary (f64 rounding noise of the per-frame
        // cursor step) is on that boundary: the switch happens now, not a whole unit later.
        let half_sample = 0.5 / self.sample_rate as f64;
        let boundary = (((pos - half_sample) / unit).ceil().max(0.0) * unit).min(dur);
        let frames = ((boundary - pos) * self.sample_rate as f64).round().max(0.0) as u64;
        Some(self.clock + frames)
    }

    fn state_tempo(&self, state: u16, lead_clip: u16) -> Option<Tempo> {
        let st = &self.director.score.states[state as usize];
        if let Some(t) = st.tempo {
            return Some(t);
        }
        let slug = &self.entries[*self.id_to_entry.get(&lead_clip)?].id;
        self.director.score.track_tempo.get(slug).copied()
    }

    fn resolve_layer_slug(&self, clip: &ClipRef) -> Option<String> {
        match clip {
            ClipRef::Slug(s) => Some(s.clone()),
            ClipRef::Level => self.exploration_music.clone(),
            ClipRef::Chase => self.chase_music.clone(),
        }
    }

    pub(crate) fn state_uses_level(&self, state: u16) -> bool {
        self.director.score.states[state as usize].layers.iter().any(|l| l.clip == ClipRef::Level)
    }

    fn state_playable(&self, state: u16) -> bool {
        let st = &self.director.score.states[state as usize];
        !st.layers.is_empty()
            && st.layers.iter().all(|l| self.resolve_layer_slug(&l.clip).is_some_and(|s| self.entry(&s).is_some()))
    }

    /// Deck track of `state` (`None` when none of its layers resolves to a clip: silence).
    pub(crate) fn state_track(&self, state: u16, entry: EntryPoint) -> Option<StemTrack> {
        let st = &self.director.score.states[state as usize];
        let mut stems = [Stem::EMPTY; MAX_STEMS];
        let mut n = 0usize;
        for l in &st.layers {
            let Some(slug) = self.resolve_layer_slug(&l.clip) else { continue };
            let Some(e) = self.entry(&slug) else { continue };
            let mut s = Stem {
                clip_id: e.clip_id,
                static_gain: l.gain * e.default_gain,
                param: l.param,
                curve: l.curve,
                gain: 0.0,
                rate: 0.0,
            };
            s.gain = s.target_gain(&self.director.params);
            stems[n] = s;
            n += 1;
        }
        if n == 0 {
            return None;
        }
        let mut cursor = 0.0;
        if entry == EntryPoint::SamePosition
            && let Some(cur) = self.music_deck.current_track()
            && let Some(lead) = self.clips.get(&stems[0].clip_id)
        {
            let dur = lead.duration_secs_f64();
            if dur > 0.0 {
                cursor = cur.cursor_secs.rem_euclid(dur);
            }
        }
        Some(StemTrack {
            stems,
            n: n as u8,
            cursor_secs: cursor,
            base_gain: st.gain,
            base_target: st.gain,
            base_rate: 0.0,
            fade: 0.0,
            fade_rate: 0.0,
        })
    }

    fn rule_for(&self, from: Option<u16>, to: u16) -> RuleChoice {
        let s = &self.director.score;
        let pick = |f: Option<u16>, t: Option<u16>| s.transitions.iter().find(|r| r.from == f && r.to == t);
        let found = from
            .and_then(|f| pick(Some(f), Some(to)).or_else(|| pick(Some(f), None)))
            .or_else(|| pick(None, Some(to)))
            .or_else(|| pick(None, None));
        match found {
            Some(r) => {
                RuleChoice { sync: r.sync, fade: r.fade, entry: r.entry, stinger: r.stinger, bridge: r.bridge.clone() }
            }
            None => RuleChoice {
                sync: s.default_sync,
                fade: s.default_fade,
                entry: EntryPoint::Start,
                stinger: None,
                bridge: None,
            },
        }
    }

    fn due_voice(&self, slug: &str, gain: f32, duck: f32) -> Option<DueVoice> {
        let e = self.entry(slug)?;
        let clip = self.clips.get(&e.clip_id)?;
        Some(DueVoice {
            at: self.clock,
            clip_id: e.clip_id,
            gain: gain * e.default_gain,
            duck,
            duration: clip.duration_secs_f64(),
        })
    }

    /// Start a scheduled music voice now (game thread or audio callback; never allocates
    /// because the voice list never grows past its reserved capacity).
    pub(crate) fn start_due_voice(&mut self, v: DueVoice) {
        if v.duck > 0.0 {
            self.duck_envelope = self.duck_envelope.max(v.duck);
        }
        self.push_voice(ActiveVoice {
            kind: SoundKind::AssetClip(v.clip_id),
            bus: AudioBus::Music,
            pan: 0.0,
            gain: v.gain.clamp(0.0, 1.5),
            pitch: 1.0,
            age: 0.0,
            duration: v.duration.max(0.05),
            tag: crate::NO_TAG,
            music_cue: true,
        });
    }

    /// Move the music toward the desired state. `fade_override` and `immediate` come from
    /// `set_music_state_now`; otherwise the transition rule decides.
    fn retarget(&mut self, fade_override: Option<f32>, immediate: bool) {
        if self.director.hold_retarget {
            return;
        }
        self.reserve_realtime_capacity();
        let Some(desired) = self.director.desired() else { return };
        let d = &self.director;
        if let Some(p) = d.pending {
            if p.target == desired && !immediate {
                return;
            }
            if !p.bridged && d.current == Some(desired) {
                // Back to what is playing: the pending switch is cancelled.
                self.director.pending = None;
                return;
            }
        } else if d.current == Some(desired) {
            return;
        }
        let from = self.director.current;
        let rule = self.rule_for(from, desired);
        let fade = fade_override.unwrap_or(rule.fade);
        let sync = if immediate { SyncPoint::Immediate } else { rule.sync };
        let track = self.state_track(desired, rule.entry);
        let lead_secs =
            track.and_then(|t| self.clips.get(&t.lead_clip())).map(|c| c.duration_secs_f64()).unwrap_or(0.0);
        let at = self.next_sync_frame(sync).unwrap_or(self.clock);
        let stinger = rule.stinger.and_then(|i| {
            let s = &self.director.score.stingers[i as usize];
            self.due_voice(&s.clip.clone(), s.gain, s.duck)
        });
        let bridge = rule.bridge.as_deref().and_then(|b| {
            let v = self.due_voice(b, 1.0, 0.0)?;
            let frames = (v.duration * self.sample_rate as f64).round() as u64;
            Some((v, frames))
        });
        let mut p = PendingTransition {
            at,
            target: desired,
            sync,
            track,
            fade,
            stinger,
            bridge: if immediate { None } else { bridge },
            bridged: false,
            entry: rule.entry,
            lead_secs,
            bridge_end_pos: None,
        };
        if let Some(old) = self.director.pending
            && old.bridged
        {
            // The bridge is already playing: the new target starts when it ends.
            p.at = old.at;
            p.bridged = true;
            p.bridge = None;
            p.stinger = None;
            p.bridge_end_pos = old.bridge_end_pos;
        }
        self.director.pending = Some(p);
        if p.at <= self.clock && !p.bridged {
            self.run_pending_transition();
        }
    }

    /// Execute the pending transition (its frame has come). Runs in the audio callback; moves
    /// prebuilt values only.
    pub(crate) fn run_pending_transition(&mut self) {
        let Some(mut p) = self.director.pending.take() else { return };
        if let Some((bridge, frames)) = p.bridge.take() {
            // Music time keeps running through the bridge (for `entry = "same_position"`).
            p.bridge_end_pos =
                self.music_deck.current_track().map(|t| t.cursor_secs + frames as f64 / self.sample_rate as f64);
            self.music_deck.stop(p.fade);
            self.start_due_voice(bridge);
            if let Some(s) = p.stinger.take() {
                self.start_due_voice(s);
            }
            p.at = self.clock + frames;
            p.bridged = true;
            self.director.pending = Some(p);
            return;
        }
        let fade = if p.bridged { 0.02 } else { p.fade };
        match p.track {
            Some(mut t) => {
                if p.entry == EntryPoint::SamePosition && p.lead_secs > 0.0 {
                    // The play position of this frame (or, after a bridge, where the music
                    // would be had it kept playing), so the new state stays on the grid.
                    let pos = if p.bridged {
                        p.bridge_end_pos
                    } else {
                        self.music_deck.current_track().map(|c| c.cursor_secs)
                    };
                    if let Some(pos) = pos {
                        t.cursor_secs = pos.rem_euclid(p.lead_secs);
                    }
                }
                self.music_deck.play(t, fade)
            }
            None => self.music_deck.stop(fade),
        }
        if let Some(s) = p.stinger {
            self.start_due_voice(s);
        }
        self.director.current = Some(p.target);
        self.director.log_transition(self.clock, p.target);
    }

    /// Per-frame director work in the audio callback: due transitions and stingers, parameter
    /// smoothing and mix routes.
    #[inline]
    pub(crate) fn director_tick(&mut self) {
        if let Some(p) = &self.director.pending
            && self.clock >= p.at
        {
            self.run_pending_transition();
        }
        for i in 0..MAX_PENDING_STINGERS {
            if let Some(v) = self.director.stingers_due[i]
                && self.clock >= v.at
            {
                self.director.stingers_due[i] = None;
                self.start_due_voice(v);
            }
        }
        for p in &mut self.director.params {
            p.tick();
        }
        if !self.director.score.mix.is_empty() {
            let d = &mut self.director;
            let mut gains = [1.0f32; 5];
            let mut music_cut = f32::MAX;
            let mut master_cut = f32::MAX;
            for m in &d.score.mix {
                let v = m.curve.eval(d.params.get(m.param as usize).map(|p| p.value).unwrap_or(0.0));
                match m.target {
                    MixTarget::MusicLowpass => music_cut = music_cut.min(v),
                    MixTarget::MasterLowpass => master_cut = master_cut.min(v),
                    MixTarget::MasterGain => gains[AudioBus::Master as usize] *= v.max(0.0),
                    MixTarget::MusicGain => gains[AudioBus::Music as usize] *= v.max(0.0),
                    MixTarget::AmbienceGain => gains[AudioBus::Ambience as usize] *= v.max(0.0),
                    MixTarget::SfxGain => gains[AudioBus::Sfx as usize] *= v.max(0.0),
                    MixTarget::UiGain => gains[AudioBus::Ui as usize] *= v.max(0.0),
                }
            }
            d.mix_gain = gains;
            d.music_cutoff = music_cut;
            d.master_cutoff = master_cut;
        }
    }

    /// Current gains of the playing state's layers as `(clip slug, gain)`.
    pub fn layer_gains(&self) -> Vec<(String, f32)> {
        let Some(t) = self.music_deck.current_track() else { return Vec::new() };
        t.stems[..t.n as usize]
            .iter()
            .map(|s| {
                let slug = self
                    .id_to_entry
                    .get(&s.clip_id)
                    .and_then(|&i| self.entries.get(i))
                    .map(|e| e.id.clone())
                    .unwrap_or_default();
                (slug, s.gain)
            })
            .collect()
    }

    /// Smoothed values of every parameter.
    pub fn parameters(&self) -> BTreeMap<String, f32> {
        self.director.param_names.iter().zip(&self.director.params).map(|(n, p)| (n.clone(), p.value)).collect()
    }

    /// Set the level track (`@level`) as `play_music` does; see `AudioCenter::play_music`.
    pub(crate) fn director_play_level_track(&mut self, crossfade_secs: f32) {
        let Some(desired) = self.director.desired() else { return };
        if !self.state_uses_level(desired) {
            return;
        }
        let d = &self.director;
        if let Some(p) = d.pending {
            if p.target == desired {
                // Rebuild the waiting switch with the new level track.
                let entry = self.rule_for(d.current, desired).entry;
                let track = self.state_track(desired, entry);
                let lead_secs =
                    track.and_then(|t| self.clips.get(&t.lead_clip())).map(|c| c.duration_secs_f64()).unwrap_or(0.0);
                if let Some(pp) = self.director.pending.as_mut() {
                    pp.track = track;
                    pp.lead_secs = lead_secs;
                }
            }
            return;
        }
        if d.current.is_some() && d.current != Some(desired) {
            return;
        }
        let before = self.music_deck.current;
        match self.state_track(desired, EntryPoint::Start) {
            Some(t) => self.music_deck.play(t, crossfade_secs),
            None => return,
        }
        if self.director.current != Some(desired) || self.music_deck.current != before {
            self.director.current = Some(desired);
            self.director.log_transition(self.clock, desired);
        }
    }

    /// `stop_music`: silence, forget auto rules, pending switches and quantized stingers that
    /// have not started.
    pub(crate) fn director_stop(&mut self, fade_out_secs: f32) {
        self.director.auto_active = None;
        self.director.pending = None;
        self.director.stingers_due = [None; MAX_PENDING_STINGERS];
        self.director.current = None;
        self.music_deck.stop(fade_out_secs);
    }
}

#[cfg(test)]
mod tests {
    //! Reference-model proof that the stock score reproduces the old dual-deck music logic
    //! sample for sample (on any platform: both sides run the same float operations).
    use super::*;
    use crate::{AudioAssetEntry, AudioClip, CrossfadeDeck};

    /// The pre-score music logic, verbatim: `play_music`, `stop_music`,
    /// `set_adaptive_chase_track` and `update_threat_mix` on a [`CrossfadeDeck`].
    struct Legacy {
        deck: CrossfadeDeck,
        exploration: Option<String>,
        chase: Option<String>,
        in_chase: bool,
    }

    impl Legacy {
        fn play_music(&mut self, ac: &AudioCenter, slug: &str, fade: f32) {
            let Some(e) = ac.entry(slug).cloned() else { return };
            self.exploration = Some(e.id.clone());
            if !self.in_chase {
                self.deck.play(e.id, e.clip_id, e.default_gain, fade);
            }
        }
        fn stop_music(&mut self, fade: f32) {
            self.exploration = None;
            self.in_chase = false;
            self.deck.stop(fade);
        }
        fn threat(&mut self, ac: &AudioCenter, t: f32) {
            if t > 0.48 && !self.in_chase {
                if let Some(c) = self.chase.clone()
                    && let Some(e) = ac.entry(&c).cloned()
                {
                    self.in_chase = true;
                    self.deck.play(e.id, e.clip_id, e.default_gain, 0.75);
                }
            } else if t < 0.20 && self.in_chase {
                self.in_chase = false;
                if let Some(x) = self.exploration.clone()
                    && let Some(e) = ac.entry(&x).cloned()
                {
                    self.deck.play(e.id, e.clip_id, e.default_gain, 1.40);
                } else {
                    self.deck.stop(1.40);
                }
            }
        }
    }

    fn entry(clip_id: u16, slug: &str, gain: f32) -> AudioAssetEntry {
        AudioAssetEntry {
            clip_id,
            id: slug.into(),
            bus: AudioBus::Music,
            category: "test".into(),
            path: String::new(),
            default_gain: gain,
            looping: true,
            pitch_variance: 0.0,
            ref_distance: 0.0,
            duration_secs: 1.0,
            description: String::new(),
        }
    }

    const SR: u32 = 8_000;
    /// A game frame in output frames, deliberately not a divisor of anything.
    const BLOCK: usize = 133;

    /// A center at 8 kHz with four music clips and the legacy model in its starting state.
    fn reference_setup() -> (AudioCenter, Legacy) {
        let sr = SR;
        let mut ac = AudioCenter::new(sr);
        // Clips of different lengths and sample rates, with content that is not periodic in
        // the deck's step, so any cursor or gain difference shows.
        let mk = |n: usize, rate: u32, k: f32| {
            AudioClip::from_mono((0..n).map(|i| (i as f32 * k).sin() * 0.6 + (i % 97) as f32 / 300.0).collect(), rate)
        };
        ac.register_clip(900, mk(13_000, 8_000, 0.031));
        ac.register_clip(901, mk(9_100, 11_025, 0.057));
        ac.register_clip(902, mk(20_000, 22_050, 0.013));
        ac.register_clip(903, mk(7_700, 8_000, 0.071));
        ac.register_entry(entry(900, "level_a", 0.75));
        ac.register_entry(entry(901, "level_b", 0.6));
        ac.register_entry(entry(902, "chaser", 0.9));
        ac.register_entry(entry(903, "chaser_2", 0.8));
        ac.set_adaptive_chase_track(Some("chaser"));
        let old =
            Legacy { deck: CrossfadeDeck::default(), exploration: None, chase: Some("chaser".into()), in_chase: false };
        (ac, old)
    }

    /// A threat curve crossing both chase thresholds many times.
    fn threat(f: usize) -> f32 {
        let t = f as f32 / SR as f32;
        ((t * 1.3).sin() * 0.55 + (t * 0.37).cos() * 0.4 + 0.3).clamp(0.0, 1.0)
    }

    /// The scripted game-thread calls of game frame `frame_i`, applied to both.
    fn script(frame_i: usize, ac: &mut AudioCenter, old: &mut Legacy) {
        let f = frame_i * BLOCK;
        {
            match frame_i {
                3 => {
                    ac.play_music("level_a", 0.8);
                    old.play_music(ac, "level_a", 0.8);
                }
                400 => {
                    ac.play_music("level_b", 1.25);
                    old.play_music(ac, "level_b", 1.25);
                }
                900 => {
                    ac.stop_music(1.0);
                    old.stop_music(1.0);
                }
                1100 => {
                    ac.play_music("level_a", 0.0);
                    old.play_music(ac, "level_a", 0.0);
                }
                1500 => {
                    ac.set_adaptive_chase_track(Some("chaser_2"));
                    old.chase = Some("chaser_2".into());
                }
                1800 => {
                    ac.set_adaptive_chase_track(None);
                    old.chase = None;
                }
                2000 => {
                    ac.set_adaptive_chase_track(Some("chaser"));
                    old.chase = Some("chaser".into());
                    ac.play_music("chaser", 1.0);
                    old.play_music(ac, "chaser", 1.0);
                }
                _ => {}
            }
            ac.update_threat_mix(threat(f));
            old.threat(ac, threat(f));
        }
    }

    #[test]
    fn stock_score_matches_the_old_music_logic_sample_for_sample() {
        let (mut ac, mut old) = reference_setup();
        let sr = SR;
        let mut max_diff = 0.0f32;
        let mut compared = 0usize;
        for frame_i in 0..(40 * sr as usize / BLOCK) {
            script(frame_i, &mut ac, &mut old);
            for _ in 0..BLOCK {
                let a = ac.music_deck.sample(1.0 / sr as f64, &ac.clips, &ac.director.params, 1.0);
                let b = old.deck.sample(1.0 / sr as f64, &ac.clips);
                assert_eq!(
                    (a[0].to_bits(), a[1].to_bits()),
                    (b[0].to_bits(), b[1].to_bits()),
                    "music differs at frame {} (new {a:?}, old {b:?})",
                    compared
                );
                max_diff = max_diff.max((a[0] - b[0]).abs());
                compared += 1;
            }
            assert_eq!(
                ac.inspect().active_music_track,
                old.deck.current_slug().map(str::to_string),
                "active track differs at game frame {frame_i}"
            );
        }
        assert_eq!(max_diff, 0.0);
        assert!(ac.music_transition_log().iter().any(|(_, s)| s == "chase"), "the chase music was entered");
    }

    /// The same proof one level up: the full `render_stereo` callback (director tick, parameter
    /// smoothing, the skipped mix-route and low-pass paths, the stem deck, bus gains with mute
    /// and volume changes, the emitter path skipped, the soft limiter) against the old deck
    /// through the old music-bus gain and limiter, frame by frame. Ambience, hum and one-shot
    /// voices are silent here: their code is unchanged and not modelled.
    #[test]
    fn stock_score_matches_the_old_music_logic_through_render_stereo() {
        let (mut ac, mut old) = reference_setup();
        ac.ambient_hum_gain = 0.0;
        let dt = 1.0 / SR as f64;
        let mut frame = [0.0f32; 2];
        let mut compared = 0usize;
        for frame_i in 0..(40 * SR as usize / BLOCK) {
            script(frame_i, &mut ac, &mut old);
            match frame_i {
                600 => ac.set_bus_volume(AudioBus::Music, 0.37),
                1300 => ac.set_bus_muted(AudioBus::Music, true),
                1400 => ac.set_bus_muted(AudioBus::Music, false),
                1700 => ac.set_bus_volume(AudioBus::Master, 0.8),
                _ => {}
            }
            for _ in 0..BLOCK {
                ac.render_stereo(&mut frame);
                // The old callback: deck * music bus (master * music * (1 - duck), 0 when
                // muted), plus the silent ambience and hum (+0.0), through tanh.
                let b = old.deck.sample(dt, &ac.clips);
                let bus = if ac.is_bus_muted(AudioBus::Master) || ac.is_bus_muted(AudioBus::Music) {
                    0.0
                } else {
                    ac.bus_volume(AudioBus::Master) * ac.bus_volume(AudioBus::Music) * (1.0 - 0.0f32)
                };
                let want = [(b[0] * bus + 0.0).tanh(), (b[1] * bus + 0.0).tanh()];
                assert_eq!(
                    (frame[0].to_bits(), frame[1].to_bits()),
                    (want[0].to_bits(), want[1].to_bits()),
                    "render_stereo differs at frame {compared} (new {frame:?}, old {want:?})"
                );
                compared += 1;
            }
        }
        assert!(ac.music_transition_log().iter().any(|(_, s)| s == "chase"), "the chase music was entered");
        assert_eq!(ac.inspect().active_voices, 0, "nothing but the music deck played");
    }

    #[test]
    fn curves_interpolate_and_hold_their_ends() {
        let c = Curve::from_points(&[[0.3, 0.0], [0.6, 1.0]]).unwrap();
        assert_eq!(c.eval(0.0), 0.0);
        assert_eq!(c.eval(0.3), 0.0);
        assert!((c.eval(0.45) - 0.5).abs() < 1e-6);
        assert_eq!(c.eval(0.6), 1.0);
        assert_eq!(c.eval(5.0), 1.0);
        assert_eq!(Curve::IDENTITY.eval(0.25), 0.25);
        assert_eq!(Curve::IDENTITY.eval(-1.0), 0.0);
        assert!(Curve::from_points(&[[0.5, 0.0], [0.2, 1.0]]).is_err());
    }

    #[test]
    fn parameter_smoothing_is_a_one_pole_with_the_given_time_constant() {
        let sr = 10_000.0;
        let mut p = ParamSlot::new(0.0, 0.0, 1.0, 0.1, sr);
        p.set(1.0);
        assert_eq!(p.value, 0.0, "a smoothed parameter does not jump");
        for _ in 0..1_000 {
            p.tick();
        }
        // After one time constant a one-pole reaches 1 - 1/e.
        assert!((p.value - (1.0 - (-1.0f32).exp())).abs() < 0.01, "value after 0.1 s: {}", p.value);
        for _ in 0..20_000 {
            p.tick();
        }
        assert_eq!(p.value, 1.0, "it settles exactly on the target");
        let mut q = ParamSlot::new(0.0, 0.0, 1.0, 0.0, sr);
        q.set(0.7);
        assert_eq!(q.value, 0.7, "no smoothing: the value jumps");
        q.set(3.0);
        assert_eq!(q.target, 1.0, "values are clamped to the range");
    }

    #[test]
    fn lowpass2_recovers_from_nan_and_guards_invalid_sample_rate() {
        let mut lp = Lowpass2::default();
        let y0 = lp.process([f32::NAN, f32::INFINITY], 1_000.0, 48_000.0);
        assert!(y0[0].is_finite() && y0[1].is_finite());

        let mut last = [0.0f32; 2];
        for _ in 0..400 {
            last = lp.process([0.5, -0.5], 1_000.0, 48_000.0);
            assert!(last[0].is_finite() && last[1].is_finite());
            assert!(last[0].abs() <= 1.0 && last[1].abs() <= 1.0);
        }
        assert!((last[0] - 0.5).abs() < 0.02 && (last[1] + 0.5).abs() < 0.02, "{last:?}");

        // Corrupted filter state is reset instead of latching NaN.
        lp.s1 = [f32::NAN, f32::NEG_INFINITY];
        lp.s2 = [f32::INFINITY, f32::NAN];
        let recovered = lp.process([0.25, -0.25], 1_000.0, 48_000.0);
        assert!(recovered[0].is_finite() && recovered[1].is_finite());

        // Negative, zero, or non-finite sample rates and non-finite cutoffs stay finite and bounded.
        for (cut, sr) in [
            (-30_000.0, -48_000.0),
            (1_000.0, -48_000.0),
            (1_000.0, 0.0),
            (1_000.0, f32::NAN),
            (f32::NAN, 48_000.0),
        ] {
            let mut lp_bad = Lowpass2::default();
            for _ in 0..256 {
                let y = lp_bad.process([0.5, -0.5], cut, sr);
                assert!(y[0].is_finite() && y[1].is_finite(), "cut={cut}, sr={sr}, y={y:?}");
                assert!(y[0].abs() <= 1.0 && y[1].abs() <= 1.0, "cut={cut}, sr={sr}, y={y:?}");
            }
        }
    }
}
