//! Gameplay side of the Audio Center's score and palette.
//!
//! Game code never touches the audio thread: [`GameSession`] methods queue work in
//! [`SessionAudio`], and [`ManifoldGame::sync_audio`](crate::ManifoldGame::sync_audio) (or the
//! [`LevelManager`](crate::LevelManager) flush) applies it to the [`AudioCenter`] once per
//! frame together with the built-in parameters, the frame's game events (palette sounds and
//! score event bindings), zone / proximity bindings and diegetic emitters. Everything works
//! headlessly with `AudioEngine::silent()`. Nothing here feeds back into the simulation: no RNG
//! is consumed and no simulation state is changed.

use crate::{GameEvent, GameSession, PositionalSfx};
use manifold_audio::{
    AudioBus, AudioCenter, AudioClip, AudioEngine, BindingCondition, BindingSignal, EmitterFrame, SoundOptions,
    VorbisClip,
};
use manifold_core::topo::{pass_sight, unfold};
use manifold_core::view::{SoundAt, SoundKind, hear};
use manifold_core::world::CellId;
use std::collections::BTreeMap;

/// Seconds the built-in `combat` parameter takes to fall from 1 to 0 after combat.
pub const COMBAT_DECAY_SECS: f32 = 6.0;
/// Portal steps searched for bindings and emitters (as for heard sounds).
const AUDIO_REACH_STEPS: u32 = 10;

/// A request queued for the Audio Center.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioCommand {
    /// Ask for a music state (switches on the score's sync point).
    RequestState(String),
    /// Switch to a music state now with this fade (seconds).
    SetStateNow(String, f32),
    /// Set a score parameter.
    SetParam(String, f32),
    /// Fire a stinger.
    Stinger(String),
    /// Play a palette sound (or a clip by slug), already resolved relative to the listener
    /// ([`GameSession::listener_pose`]). `pitch` is the playback rate (`1` as recorded, `2` an
    /// octave up and twice as fast; the Audio Center clamps it to `0.25..=4.0`).
    Sound { name: String, pan: f32, distance: f32, gain: f32, spatial: bool, pitch: f32 },
}

/// A looping sound placed in the world (a radio, a machine), heard through portals.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioEmitterDef {
    /// Stable id. Re-adding the same id replaces the emitter: with the same sound it keeps its
    /// loop position; with another sound the old one fades out and the new one starts.
    pub id: String,
    pub cell: CellId,
    /// Position in the cell's chart (`z` is unused for now: hearing is planar, as for sounds).
    pub pos: [f32; 3],
    /// Looping clip slug.
    pub sound: String,
    pub gain: f32,
    /// Playback rate: `1` as recorded, `2` an octave up and twice as fast (an engine note
    /// following RPM). Clamped by the Audio Center to `0.25..=4.0`; NaN plays at `1`.
    pub pitch: f32,
    /// Not heard beyond this many cells (path distance through portals).
    pub radius: f32,
}

impl Default for AudioEmitterDef {
    /// Empty id and sound in cell 0 at `[0.5, 0.5, 0.0]`, gain 1, pitch 1, radius 8 cells.
    fn default() -> Self {
        AudioEmitterDef {
            id: String::new(),
            cell: 0,
            pos: [0.5, 0.5, 0.0],
            sound: String::new(),
            gain: 1.0,
            pitch: 1.0,
            radius: 8.0,
        }
    }
}

/// The synthesized luminaire hum (60 / 120 / 240 Hz sines on the ambience bus), chosen per
/// session with `session.audio.ambient_hum`. It is not a clip: for a hum that is part of a
/// level's sound, play the `ambient_fluorescent_hum` ambience instead.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AmbientHum {
    /// No hum (the default).
    #[default]
    Off,
    /// The level picks, as the engine did before the switch existed: [`AMBIENT_HUM_SKY`]
    /// (0.012) in a world with a sky, [`AMBIENT_HUM_INDOOR`] (0.045) in one without.
    Auto,
    /// This gain, limited to `0..=0.2`; a value that is not finite is off.
    Level(f32),
}

/// Hum gain of [`AmbientHum::Auto`] in a world with a sky (`world.meta.sky.enabled`).
pub const AMBIENT_HUM_SKY: f32 = 0.012;
/// Hum gain of [`AmbientHum::Auto`] in a world without a sky.
pub const AMBIENT_HUM_INDOOR: f32 = 0.045;

/// A game event seen this frame, for palette sounds and score bindings.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeardEvent {
    name: &'static str,
    id: Option<String>,
    /// `(pan, distance)` for events that happen at a place the player can hear.
    cue: Option<(f32, f32)>,
    /// The event happens at a place (and is not played when the place cannot be heard).
    positional: bool,
}

/// A sound made in memory waiting to be registered ([`GameSession::register_sound`]).
#[derive(Clone, Debug)]
pub(crate) struct PendingSound {
    slug: String,
    clip: PendingClip,
    options: SoundOptions,
}

/// The audio of a [`PendingSound`]: decoded samples, or a clip kept compressed
/// ([`GameSession::register_compressed_sound`]).
#[derive(Clone, Debug)]
enum PendingClip {
    Pcm(AudioClip),
    Compressed(VorbisClip),
}

impl PendingClip {
    /// `(frames, channels, sample rate, seconds)`.
    fn format(&self) -> (usize, u16, u32, f32) {
        match self {
            PendingClip::Pcm(c) => (c.len_frames(), c.channels(), c.sample_rate, c.duration_secs()),
            PendingClip::Compressed(c) => (c.len_frames(), c.channels(), c.sample_rate(), c.duration_secs()),
        }
    }
}

/// What a session knows about a sound it registered ([`GameSession::register_sound`] /
/// [`GameSession::register_sound_with`]): the options and the clip's format, without its
/// samples. Read it with [`GameSession::sound_registrations`]; no `AudioCenter` is needed.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SoundRegistration {
    pub slug: String,
    /// Bus, looping, entry gain, pitch variation and rolloff the sound was registered with.
    pub options: SoundOptions,
    /// Length of the clip in frames.
    pub frames: usize,
    /// Channels the sound is stored with: 1 (mono, also a stereo clip whose two channels are
    /// identical, which is stored once) or 2 (stereo).
    pub channels: u16,
    pub sample_rate: u32,
    pub duration_secs: f32,
    /// True while the sound waits in this session's queue: until an audio sync registers it
    /// with the Audio Center, or a `LevelManager` takes it at the end of its tick to register
    /// at its next sync. After `replace_world` the new session lists a carried sound that is
    /// still waiting as queued.
    pub queued: bool,
    /// Registered with [`GameSession::register_compressed_sound`]: kept as Ogg Vorbis packets
    /// and decoded while it plays.
    pub compressed: bool,
}

impl SoundRegistration {
    fn of(sound: &PendingSound) -> Self {
        let (frames, channels, sample_rate, duration_secs) = sound.clip.format();
        Self {
            slug: sound.slug.clone(),
            options: sound.options.clone(),
            frames,
            channels,
            sample_rate,
            duration_secs,
            queued: true,
            compressed: matches!(sound.clip, PendingClip::Compressed(_)),
        }
    }
}

/// Record `reg` in `list`, replacing the record of the same slug in place (one per slug).
fn record_registration(list: &mut Vec<SoundRegistration>, reg: SoundRegistration) {
    match list.iter_mut().find(|r| r.slug == reg.slug) {
        Some(r) => *r = reg,
        None => list.push(reg),
    }
}

/// Audio state the session keeps for the Audio Center ([`GameSession::audio`]).
#[derive(Clone, Debug, Default)]
pub struct SessionAudio {
    /// Requests waiting for the next `sync_audio`.
    pub commands: Vec<AudioCommand>,
    /// The synthesized luminaire hum under the mix: off unless the game asks for it. The window
    /// app reads it every frame ([`GameSession::ambient_hum_gain`]). `GameSession::replace_world`
    /// keeps it, and a checkpoint restore puts back the value the checkpoint was taken with; a
    /// level loaded by a `LevelManager` starts a new session with it off again (its entry
    /// checkpoint too), so a managed game sets it in `on_level_loaded`, which also runs after
    /// every respawn and restore.
    pub ambient_hum: AmbientHum,
    /// Values of parameters as last set from this session (built-ins included).
    params: BTreeMap<String, f32>,
    pub(crate) events: Vec<HeardEvent>,
    combat_secs: f32,
    last_health: Option<f32>,
    emitters: Vec<AudioEmitterDef>,
    /// Sounds made in memory for the next sync to register (one per slug; not checkpointed).
    pending_sounds: Vec<PendingSound>,
    /// One record per slug this session (or one it took over from) registered, in the order of
    /// first registration (not checkpointed; a restore in place keeps the live list).
    registrations: Vec<SoundRegistration>,
}

impl SessionAudio {
    /// Take the sounds waiting to be registered (the level manager keeps them across a level
    /// change). Their records stay, no longer `queued`.
    pub(crate) fn take_pending_sounds(&mut self) -> Vec<PendingSound> {
        for r in &mut self.registrations {
            r.queued = false;
        }
        std::mem::take(&mut self.pending_sounds)
    }

    /// Queue sounds taken with [`SessionAudio::take_pending_sounds`] here, one entry per slug
    /// (`GameSession::replace_world` carries the old session's queue into the new one).
    pub(crate) fn queue_pending_sounds(&mut self, sounds: Vec<PendingSound>) {
        for s in sounds {
            self.queue_pending_sound(s);
        }
    }

    /// Queue one sound and record it (replacing the queued sound and the record of its slug).
    fn queue_pending_sound(&mut self, sound: PendingSound) {
        record_registration(&mut self.registrations, SoundRegistration::of(&sound));
        queue_pending_sound(&mut self.pending_sounds, sound);
    }

    /// Records carried from another session: each is added unless this session already has one
    /// for its slug.
    fn inherit_registrations(&mut self, carried: &[SoundRegistration]) {
        for r in carried {
            if !self.registrations.iter().any(|own| own.slug == r.slug) {
                self.registrations.push(r.clone());
            }
        }
    }

    /// The record of the sound registered as `slug`, if this session knows one.
    fn registration(&self, slug: &str) -> Option<&SoundRegistration> {
        self.registrations.iter().find(|r| r.slug == slug)
    }

    /// The part of the session's audio a checkpoint keeps: runtime emitters, the combat timer
    /// and the hum switch (no queued work, events or parameter mirror).
    pub(crate) fn checkpoint(&self) -> SessionAudio {
        SessionAudio {
            emitters: self.emitters.clone(),
            combat_secs: self.combat_secs,
            ambient_hum: self.ambient_hum,
            ..SessionAudio::default()
        }
    }
}

/// Audio requests a session has queued and no sync has applied yet
/// (`GameSession::replace_world` carries them into the new session).
pub(crate) struct AudioOutbox {
    music: Option<String>,
    ambience: Option<String>,
    sfx: Vec<String>,
    positional_sfx: Vec<PositionalSfx>,
    commands: Vec<AudioCommand>,
    events: Vec<HeardEvent>,
    sounds: Vec<PendingSound>,
    /// Records of the sounds already handed to the Audio Center.
    registrations: Vec<SoundRegistration>,
}

impl GameSession {
    /// Take every queued audio request: `queued_music`, `queued_ambience`, `queued_sfx`,
    /// `queued_positional_sfx`, `audio.commands`, `audio.events` and the sounds queued by
    /// `register_sound` (each left empty / `None`).
    pub(crate) fn take_audio_outbox(&mut self) -> AudioOutbox {
        AudioOutbox {
            music: self.queued_music.take(),
            ambience: self.queued_ambience.take(),
            sfx: std::mem::take(&mut self.queued_sfx),
            positional_sfx: std::mem::take(&mut self.queued_positional_sfx),
            commands: std::mem::take(&mut self.audio.commands),
            events: std::mem::take(&mut self.audio.events),
            sounds: self.audio.take_pending_sounds(),
            registrations: std::mem::take(&mut self.audio.registrations),
        }
    }

    /// Put requests taken with `take_audio_outbox` in front of this session's own: each list
    /// becomes the outbox's entries followed by the session's (so a request made after the
    /// swap, for example in `on_level_loaded`, is applied after them); `queued_music` and
    /// `queued_ambience` keep the session's value when it has one, else take the outbox's;
    /// the sounds go through `queue_pending_sounds` before the session's own (one per slug,
    /// the session's replacing a carried one of the same slug).
    pub(crate) fn put_audio_outbox(&mut self, outbox: AudioOutbox) {
        /// `own` becomes `carried` followed by `own`'s entries (no allocation when `own` is empty).
        fn put_in_front<T>(own: &mut Vec<T>, mut carried: Vec<T>) {
            carried.append(own);
            *own = carried;
        }
        let AudioOutbox { music, ambience, sfx, positional_sfx, commands, events, sounds, registrations } = outbox;
        self.queued_music = self.queued_music.take().or(music);
        self.queued_ambience = self.queued_ambience.take().or(ambience);
        put_in_front(&mut self.queued_sfx, sfx);
        put_in_front(&mut self.queued_positional_sfx, positional_sfx);
        put_in_front(&mut self.audio.commands, commands);
        put_in_front(&mut self.audio.events, events);
        let own = self.audio.take_pending_sounds();
        // The carried records come first (the still queued ones are recorded again as queued),
        // then this session's own, in the order the sounds were first registered.
        let own_records = std::mem::replace(&mut self.audio.registrations, registrations);
        self.audio.queue_pending_sounds(sounds);
        for r in own_records {
            record_registration(&mut self.audio.registrations, r);
        }
        self.audio.queue_pending_sounds(own);
    }

    /// Take over the sound records of the session this one replaces (a level load, reload or
    /// checkpoint restore of a `LevelManager`): the Audio Center still holds those sounds, so
    /// their options keep applying to hearing ranges and emitters here.
    pub(crate) fn inherit_sound_registrations(&mut self, old: &GameSession) {
        self.audio.inherit_registrations(&old.audio.registrations);
    }

    /// The sounds this session registered from memory, one record per slug in the order of
    /// first registration: options, length, channels and whether the sound is still waiting for
    /// an audio sync. The list survives [`GameSession::replace_world`], `LevelManager` level
    /// loads and checkpoint restores; a session the game builds itself with
    /// [`GameSession::new`] starts with an empty list (the Audio Center may still hold sounds
    /// an earlier session registered: register them again, for example in `on_level_loaded`).
    pub fn sound_registrations(&self) -> &[SoundRegistration] {
        &self.audio.registrations
    }

    /// The record of the sound registered as `slug` ([`GameSession::sound_registrations`]).
    pub fn sound_registration(&self, slug: &str) -> Option<&SoundRegistration> {
        self.audio.registration(slug)
    }

    /// How far a positional play of `name` at `gain` carries, in cells (at most
    /// [`crate::MAX_SFX_RANGE`]): `manifold_audio::audible_distance(gain)` for a sound this
    /// session did not register, and for one it did, the distance at which its entry gain and
    /// rolloff ([`SoundOptions`]) make it inaudible.
    ///
    /// `name` is looked up among the registered slugs only: the session does not read the
    /// palette, so a palette event of another name gets the default range even when its entry
    /// picks a clip registered with a smaller rolloff (which the mixer then uses). Give such an
    /// event its range with [`GameSession::play_sound_event_at_range`].
    pub fn sound_hearing_range(&self, name: &str, gain: f32) -> f32 {
        let range = match self.audio.registration(name) {
            Some(r) => manifold_audio::audible_distance_with(gain * r.options.gain, r.options.effective_rolloff()),
            None => manifold_audio::audible_distance(gain),
        };
        range.min(crate::MAX_SFX_RANGE)
    }
}

/// Name (from `manifold_audio::GAME_EVENT_SOUND_NAMES`) and subject id of a game event.
///
/// Events added later fall into the wildcard arm and make no sound until a name is added here
/// and to `GAME_EVENT_SOUND_NAMES`.
pub fn game_event_sound_name(ev: &GameEvent) -> Option<(&'static str, Option<String>)> {
    Some(match ev {
        GameEvent::ActorInteracted { actor_id, .. } => ("actor_interacted", Some(actor_id.clone())),
        GameEvent::ActorDestroyed { actor_id } => ("actor_destroyed", Some(actor_id.clone())),
        GameEvent::TriggerEntered { trigger_id, .. } => ("trigger_entered", Some(trigger_id.clone())),
        GameEvent::DoorOpened { door_id } => ("door_opened", Some(door_id.clone())),
        GameEvent::PlayerJumped => ("player_jumped", None),
        GameEvent::PlayerFired => ("player_fired", None),
        GameEvent::Explosion { .. } => ("explosion", None),
        GameEvent::ExitReached { .. } => ("exit_reached", None),
        GameEvent::PlayerCaught { by_actor_id } => ("player_caught", Some(by_actor_id.clone())),
        GameEvent::LightsChanged { .. } => ("lights_changed", None),
        GameEvent::PortalMirrored { .. } => ("portal_mirrored", None),
        GameEvent::NpcTalked { npc_id } => ("npc_talked", Some(npc_id.clone())),
        GameEvent::NpcDialogueChoice { npc_id, .. } => ("npc_dialogue_choice", Some(npc_id.clone())),
        GameEvent::QuestStarted { quest_id } => ("quest_started", Some(quest_id.clone())),
        GameEvent::QuestCompleted { quest_id } => ("quest_completed", Some(quest_id.clone())),
        GameEvent::NpcDefeated { npc_id } => ("npc_defeated", Some(npc_id.clone())),
        GameEvent::NpcDamaged { npc_id, .. } => ("npc_damaged", Some(npc_id.clone())),
        GameEvent::WeaponFired { weapon_id, .. } => ("weapon_fired", Some(weapon_id.clone())),
        GameEvent::WeaponDryFired { weapon_id } => ("weapon_dry_fired", Some(weapon_id.clone())),
        GameEvent::WeaponReloadStarted { weapon_id } => ("weapon_reload_started", Some(weapon_id.clone())),
        GameEvent::WeaponReloadFinished { weapon_id } => ("weapon_reload_finished", Some(weapon_id.clone())),
        GameEvent::WeaponEquipped { weapon_id } => ("weapon_equipped", Some(weapon_id.clone())),
        GameEvent::NpcFell { npc_id } => ("npc_fell", Some(npc_id.clone())),
        GameEvent::PlayerDown { player } => ("player_down", Some(player.to_string())),
        GameEvent::PlayerDamaged { source, .. } => ("player_damaged", Some(source.clone())),
        GameEvent::NpcBlocked { npc_id, .. } => ("npc_blocked", Some(npc_id.clone())),
        GameEvent::JumpPadLaunched { field_id } => ("jump_pad_launched", Some(field_id.clone())),
        GameEvent::PlayerWaterEntered => ("player_water_entered", None),
        GameEvent::ConstraintBroken { name } => ("constraint_broken", Some(name.clone())),
        #[allow(unreachable_patterns)]
        _ => return None,
    })
}

fn is_combat_event(ev: &GameEvent) -> bool {
    matches!(
        ev,
        GameEvent::PlayerFired
            | GameEvent::NpcDefeated { .. }
            | GameEvent::ActorDestroyed { .. }
            | GameEvent::Explosion { .. }
            | GameEvent::PlayerCaught { .. }
            | GameEvent::PlayerDamaged { .. }
    )
}

impl GameSession {
    /// Gain of the synthesized luminaire hum this session asks for (`session.audio.ambient_hum`):
    /// 0 for [`AmbientHum::Off`], the level's value for `Auto`, the given gain for `Level`
    /// (limited to `0..=0.2`, 0 when not finite). The window app passes it to
    /// `AudioEngine::set_ambient_hum` every frame, also while the game is paused.
    pub fn ambient_hum_gain(&self) -> f32 {
        match self.audio.ambient_hum {
            AmbientHum::Off => 0.0,
            AmbientHum::Auto if self.world.meta.sky.enabled => AMBIENT_HUM_SKY,
            AmbientHum::Auto => AMBIENT_HUM_INDOOR,
            AmbientHum::Level(g) if g.is_finite() => g.clamp(0.0, 0.2),
            AmbientHum::Level(_) => 0.0,
        }
    }

    /// Ask the score for music state `state`. It switches on the score's sync point (beat,
    /// bar, loop end or now); auto rules and holding bindings still take precedence. Unknown
    /// names are reported in `AudioCenter::runtime_warnings`.
    pub fn request_music_state(&mut self, state: &str) {
        self.audio.commands.push(AudioCommand::RequestState(state.to_string()));
    }

    /// Switch to music state `state` now with a `fade_secs` crossfade, ignoring sync points.
    pub fn set_music_state_now(&mut self, state: &str, fade_secs: f32) {
        self.audio.commands.push(AudioCommand::SetStateNow(state.to_string(), fade_secs));
    }

    /// Set score parameter `name` (a game parameter from `score.toml` or a built-in).
    pub fn set_audio_param(&mut self, name: &str, value: f32) {
        self.audio.params.insert(name.to_string(), value);
        self.audio.commands.push(AudioCommand::SetParam(name.to_string(), value));
    }

    /// Last value of parameter `name` set from this session, or the built-in value the session
    /// computed last frame (`health`, `speed`, `in_water`, `combat`, `level_time`). No audio
    /// lock is taken. `threat` is fed by the app from the step result and is not mirrored.
    pub fn audio_param(&self, name: &str) -> Option<f32> {
        self.audio.params.get(name).copied()
    }

    /// Fire score stinger `name`.
    pub fn fire_stinger(&mut self, name: &str) {
        self.audio.commands.push(AudioCommand::Stinger(name.to_string()));
    }

    /// Play sound `name` (a palette entry or a clip slug) centred.
    pub fn play_sound_event(&mut self, name: &str, gain: f32) {
        self.play_sound_event_pitched(name, gain, 1.0);
    }

    /// [`GameSession::play_sound_event`] at playback rate `pitch` (`2` = an octave up and twice
    /// as fast; clamped to `0.25..=4.0` when played): a centred sound such as an engine note
    /// heard from inside the vehicle.
    pub fn play_sound_event_pitched(&mut self, name: &str, gain: f32, pitch: f32) {
        self.audio.commands.push(AudioCommand::Sound {
            name: name.to_string(),
            pan: 0.0,
            distance: 0.0,
            gain,
            spatial: false,
            pitch,
        });
    }

    /// Play sound `name` (a palette entry or a clip slug) at `pos` in `cell`, panned and
    /// attenuated relative to the listener ([`GameSession::listener_pose`]: view 0's game
    /// camera, else the player) through portals. Heard as far as it is audible, as for
    /// [`GameSession::play_sfx_at`]: within `manifold_audio::audible_distance(gain)` cells, at
    /// most [`crate::MAX_SFX_RANGE`], in straight-line distance (for a sound registered with its
    /// own gain or rolloff and played by its slug, as far as those carry it:
    /// [`GameSession::sound_hearing_range`]; a palette event that picks such a sound needs
    /// [`GameSession::play_sound_event_at_range`]). Returns false (and queues nothing) when the
    /// listener cannot hear the spot.
    pub fn play_sound_event_at(&mut self, cell: CellId, pos: [f32; 3], name: &str, gain: f32) -> bool {
        self.play_sound_event_at_pitched(cell, pos, name, gain, 1.0)
    }

    /// [`GameSession::play_sound_event_at`] with an explicit hearing range: queued only when the
    /// listener is within `max_dist` cells of the spot (as [`GameSession::play_sfx_at_range`]).
    /// Use it for a palette event whose sounds carry farther than its name's range says: a
    /// palette `rolloff` below 0.35, a larger entry gain, or a clip registered with a smaller
    /// rolloff ([`SoundOptions::with_rolloff`]), for example
    /// `manifold_audio::audible_distance_with(gain, 0.1)`. A non-finite or negative `max_dist`
    /// queues nothing. Returns whether it was queued.
    pub fn play_sound_event_at_range(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        name: &str,
        gain: f32,
        max_dist: f32,
    ) -> bool {
        self.queue_sound_event_at(cell, pos, name, gain, 1.0, max_dist)
    }

    /// [`GameSession::play_sound_event_at`] at playback rate `pitch` (as for
    /// [`GameSession::play_sound_event_pitched`]); heard within the same range.
    pub fn play_sound_event_at_pitched(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        name: &str,
        gain: f32,
        pitch: f32,
    ) -> bool {
        let range = self.sound_hearing_range(name, gain);
        self.queue_sound_event_at(cell, pos, name, gain, pitch, range)
    }

    /// Queue sound `name` at `pos` in `cell` when the listener is within `range` cells of it.
    fn queue_sound_event_at(
        &mut self,
        cell: CellId,
        pos: [f32; 3],
        name: &str,
        gain: f32,
        pitch: f32,
        range: f32,
    ) -> bool {
        if (cell as usize) >= self.world.len() {
            return false;
        }
        let at = SoundAt { kind: SoundKind::ImpactKnock, cell, pos: [pos[0], pos[1]], gain };
        let Some(cue) = manifold_core::view::hear_within(&self.world, &self.listener_pose(), &at, range) else {
            return false;
        };
        self.audio.commands.push(AudioCommand::Sound {
            name: name.to_string(),
            pan: cue.pan,
            distance: cue.distance,
            gain,
            spatial: true,
            pitch,
        });
        true
    }

    /// Add (or replace, by id) a looping diegetic emitter.
    pub fn add_audio_emitter(&mut self, def: AudioEmitterDef) {
        self.audio.emitters.retain(|e| e.id != def.id);
        self.audio.emitters.push(def);
    }

    /// Remove an emitter added with [`GameSession::add_audio_emitter`]; it fades out.
    pub fn remove_audio_emitter(&mut self, id: &str) -> bool {
        let n = self.audio.emitters.len();
        self.audio.emitters.retain(|e| e.id != id);
        self.audio.emitters.len() != n
    }

    /// The emitter with id `id`, to move it or change its gain, pitch or radius in place (it
    /// keeps its loop and glides to the new gain and pan); `None` when there is no such emitter.
    /// Changing `sound` restarts it as re-adding would; to change `id`, remove it and add it
    /// again. Actor emitters are not listed here.
    pub fn audio_emitter_mut(&mut self, id: &str) -> Option<&mut AudioEmitterDef> {
        self.audio.emitters.iter_mut().find(|e| e.id == id)
    }

    /// Emitters added at runtime.
    pub fn audio_emitters(&self) -> &[AudioEmitterDef] {
        &self.audio.emitters
    }

    /// Make a sound made in memory (synthesised or embedded) playable by `slug`, like any clip:
    /// [`GameSession::play_sfx_at`], [`GameSession::play_sound_event`] and its variants,
    /// emitters ([`AudioEmitterDef::sound`]). It plays on `bus` at gain 1 with no pitch
    /// variation and the default distance rolloff, looping when `looping` (for emitters and
    /// ambience); [`GameSession::register_sound_with`] sets gain, pitch variation and rolloff
    /// and returns whether the sound was accepted. The Audio Center gives it
    /// a clip id (`AudioCenter::register_sound`): one above the highest in use for a new slug;
    /// an existing slug, built-in or file clips included, keeps its id and gets the new clip.
    ///
    /// Applied by the next audio sync before that sync's other requests (the default
    /// [`ManifoldGame::sync_audio`](crate::ManifoldGame::sync_audio),
    /// [`apply_session_score_audio`] and the [`LevelManager`](crate::LevelManager) flush), so a
    /// sound registered and played in the same frame plays. The Audio Center outlives sessions:
    /// a registered sound stays across level loads and [`GameSession::replace_world`] (which
    /// carries the sounds still queued into the new session), and registering the same slug
    /// again (for example in `on_level_loaded`) replaces it without a new id; until the sync, registering
    /// a slug again replaces the queued one. With a `LevelManager`, a level change made through
    /// `process_events` keeps sounds registered that frame; one requested by calling
    /// `load_level` / `load_next_level` / `load_prev_level` / `reload_current_level` /
    /// `restore_checkpoint` / `respawn` directly in the same frame drops them, so register in
    /// `on_level_loaded`. When the
    /// audio lock is poisoned (`AudioEngine::with_center` returns `None`) the registration is
    /// dropped like every other request of that sync.
    ///
    /// An empty slug, a clip with no samples, a sample rate of 0 or a non-finite sample is not
    /// queued; a warning naming the slug goes to `setup_warnings`. A palette or score file is
    /// checked when the engine starts, so it cannot name a sound registered later unless the
    /// game reloads it afterwards (`AudioCenter::load_palette_toml` / `load_score_toml` through
    /// `AudioEngine::with_center`).
    pub fn register_sound(&mut self, slug: &str, clip: AudioClip, bus: AudioBus, looping: bool) {
        // A refusal is already in `setup_warnings`.
        let _ = self.register_sound_with(slug, clip, SoundOptions::new(bus, looping));
    }

    /// [`GameSession::register_sound`] with options (`manifold_audio::SoundOptions`): the
    /// entry's gain (multiplied with the gain of every play), a random pitch variation per
    /// one-shot play, and the distance rolloff of positional plays, which
    /// [`GameSession::play_sfx_at`] and [`GameSession::play_sound_event_at`] given this slug then
    /// use for their hearing range and attenuation ([`GameSession::sound_hearing_range`]), and
    /// emitters of this sound for their attenuation only (an emitter is heard within its own
    /// radius). A palette event of another name that picks this sound is attenuated with its
    /// rolloff but heard within the default range unless played with
    /// [`GameSession::play_sound_event_at_range`].
    ///
    /// Returns `Err` with the reason when the sound is refused (what `register_sound` refuses,
    /// or an option out of range); the same text goes to `setup_warnings`. On `Ok` the sound is
    /// queued and listed in [`GameSession::sound_registrations`] at once, with
    /// `queued == true` until the next audio sync registers it.
    pub fn register_sound_with(&mut self, slug: &str, clip: AudioClip, options: SoundOptions) -> Result<(), String> {
        if let Err(why) = options.check_sound(slug, &clip) {
            let msg = format!("sound '{slug}' not registered: {why}");
            self.setup_warnings.push(msg.clone());
            return Err(msg);
        }
        // Store identical stereo channels as mono now, as the Audio Center would, so the record
        // (`SoundRegistration::channels`) says how the sound is stored.
        let mut clip = clip;
        clip.compact();
        self.audio.queue_pending_sound(PendingSound { slug: slug.to_string(), clip: PendingClip::Pcm(clip), options });
        Ok(())
    }

    /// [`GameSession::register_sound_with`] for a sound kept compressed
    /// (`manifold_audio::VorbisClip::from_ogg(&bytes)?`): it plays exactly as its decoded clip
    /// would, but the Audio Center holds about the Ogg file's size instead of 4 bytes per sample
    /// and channel, and decodes it block by block while it plays. Use it for long beds (music,
    /// ambience, long loops); short sounds are better decoded once (`decode_ogg` and
    /// `register_sound_with`). Queued, recorded (`SoundRegistration::compressed`) and refused
    /// like `register_sound_with`: an empty slug, a clip with no frames or an option out of range
    /// gives `Err` and a `setup_warnings` entry.
    pub fn register_compressed_sound(
        &mut self,
        slug: &str,
        clip: VorbisClip,
        options: SoundOptions,
    ) -> Result<(), String> {
        if let Err(why) = options.check_compressed_sound(slug, &clip) {
            let msg = format!("sound '{slug}' not registered: {why}");
            self.setup_warnings.push(msg.clone());
            return Err(msg);
        }
        self.audio.queue_pending_sound(PendingSound {
            slug: slug.to_string(),
            clip: PendingClip::Compressed(clip),
            options,
        });
        Ok(())
    }

    /// Record the frame's game events for the audio and update the built-in parameters.
    /// Called once at the end of [`GameSession::step`]; it reads the session and changes
    /// nothing the simulation uses.
    pub(crate) fn note_audio_frame(&mut self, events: &[GameEvent], dt: f32) {
        let hp = self.player.health;
        let a = &mut self.audio;
        a.combat_secs = (a.combat_secs - dt).max(0.0);
        if a.last_health.is_some_and(|h| hp < h) {
            a.combat_secs = COMBAT_DECAY_SECS;
        }
        a.last_health = Some(hp);
        self.note_audio_events(events);
        self.mirror_builtin_audio_params();
    }

    fn mirror_builtin_audio_params(&mut self) {
        let [health, speed, in_water, combat, level_time] = self.builtin_audio_params();
        for (k, v) in [
            ("health", health),
            ("speed", speed),
            ("in_water", in_water),
            ("combat", combat),
            ("level_time", level_time),
        ] {
            self.audio.params.insert(k.to_string(), v);
        }
    }

    /// Put back the audio part of a checkpoint (see [`SessionAudio::checkpoint`]) after the
    /// player was restored: emitters and the combat timer as they were, the restored health as
    /// the reference for "lost health" (so a restore to lower health is not combat), and no
    /// game events of the abandoned timeline. Queued requests and the parameter values the
    /// game set stay (the Audio Center keeps them too).
    pub(crate) fn restore_audio(&mut self, saved: &SessionAudio) {
        self.audio.emitters = saved.emitters.clone();
        self.audio.combat_secs = saved.combat_secs;
        self.audio.ambient_hum = saved.ambient_hum;
        self.audio.last_health = Some(self.player.health);
        self.audio.events.clear();
        self.mirror_builtin_audio_params();
    }

    /// Record game events for the audio (palette sounds, score event bindings, the `combat`
    /// parameter). Called by [`GameSession::step`] and for events raised outside it, such as a
    /// dialogue choice picked in the UI ([`GameSession::select_dialogue_choice`]). Changes
    /// nothing the simulation uses.
    pub(crate) fn note_audio_events(&mut self, events: &[GameEvent]) {
        if events.iter().any(is_combat_event) {
            self.audio.combat_secs = COMBAT_DECAY_SECS;
        }
        for ev in events {
            if let Some((name, id)) = game_event_sound_name(ev) {
                let (cue, positional) = match ev {
                    GameEvent::Explosion { cell, pos, .. } => {
                        let at =
                            SoundAt { kind: SoundKind::ImpactKnock, cell: *cell, pos: [pos[0], pos[1]], gain: 1.0 };
                        let cue = ((*cell as usize) < self.world.len())
                            .then(|| hear(&self.world, &self.listener_pose(), &at, AUDIO_REACH_STEPS))
                            .flatten()
                            .map(|c| (c.pan, c.distance));
                        (cue, true)
                    }
                    _ => (None, false),
                };
                self.audio.events.push(HeardEvent { name, id, cue, positional });
            }
        }
        // Keep the queues bounded if nobody syncs audio (headless runs without an engine).
        let a = &mut self.audio;
        if a.events.len() > 256 {
            let drop = a.events.len() - 256;
            a.events.drain(..drop);
        }
        if a.commands.len() > 1024 {
            let drop = a.commands.len() - 1024;
            a.commands.drain(..drop);
        }
    }

    /// `[health, speed, in_water, combat, level_time]` as the score's built-in parameters.
    pub fn builtin_audio_params(&self) -> [f32; 5] {
        let p = &self.player;
        [
            if p.max_health > 0.0 { (p.health / p.max_health).clamp(0.0, 1.0) } else { 0.0 },
            p.phys.vel[0].hypot(p.phys.vel[1]),
            if p.phys.in_water { 1.0 } else { 0.0 },
            (self.audio.combat_secs / COMBAT_DECAY_SECS).clamp(0.0, 1.0),
            self.elapsed_secs,
        ]
    }

    /// Distance (cells, through portals) from the player to `pos` in `cell` within the audio
    /// reach, using a precomputed unfold of the player's neighbourhood.
    fn path_distance(&self, unfolded: &[manifold_core::topo::Unfolded], cell: CellId, pos: [f32; 2]) -> Option<f32> {
        let me = [self.player.pose.x, self.player.pose.y];
        unfolded
            .iter()
            .filter(|u| u.cell == cell)
            .map(|u| {
                let p = u.to_root.point(pos);
                (p[0] - me[0]).hypot(p[1] - me[1])
            })
            .min_by(|a, b| a.total_cmp(b))
    }

    /// Evaluate the score's zone / proximity bindings against this session.
    pub fn audio_binding_signals(&self, conds: &[BindingCondition]) -> Vec<BindingSignal> {
        let needs_unfold =
            conds.iter().any(|c| !matches!(c, BindingCondition::Zone(_) | BindingCondition::Event { .. }));
        let unfolded = if needs_unfold && (self.player.pose.cell as usize) < self.world.len() {
            unfold(&self.world, self.player.pose.cell, AUDIO_REACH_STEPS, 1024, pass_sight)
        } else {
            Vec::new()
        };
        let near = |targets: &mut dyn Iterator<Item = (CellId, [f32; 2])>, radius: f32| -> BindingSignal {
            let best = targets.filter_map(|(c, p)| self.path_distance(&unfolded, c, p)).min_by(|a, b| a.total_cmp(b));
            match best {
                Some(d) if d <= radius => BindingSignal { active: true, proximity: (1.0 - d / radius).clamp(0.0, 1.0) },
                _ => BindingSignal::default(),
            }
        };
        let npcs = || self.npcs.iter().filter(|n| n.alive);
        let actors = || self.actors.iter().filter(|a| a.alive);
        conds
            .iter()
            .map(|c| match c {
                BindingCondition::Zone(z) => BindingSignal {
                    active: (self.player.pose.cell as usize) < self.world.len()
                        && self.world.cell(self.player.pose.cell).zone == *z,
                    proximity: 0.0,
                },
                BindingCondition::NearNpc { id, radius } => {
                    near(&mut npcs().filter(|n| &n.id == id).map(|n| (n.pose.cell, [n.pose.x, n.pose.y])), *radius)
                }
                BindingCondition::NearNpcRole { role, radius } => near(
                    &mut npcs().filter(|n| n.role.as_str() == role).map(|n| (n.pose.cell, [n.pose.x, n.pose.y])),
                    *radius,
                ),
                BindingCondition::NearNpcFaction { faction, radius } => near(
                    &mut npcs().filter(|n| &n.faction == faction).map(|n| (n.pose.cell, [n.pose.x, n.pose.y])),
                    *radius,
                ),
                BindingCondition::NearActor { id, radius } => {
                    near(&mut actors().filter(|a| &a.id == id).map(|a| (a.pose.cell, [a.pose.x, a.pose.y])), *radius)
                }
                BindingCondition::NearActorTag { tag, radius } => near(
                    &mut actors()
                        .filter(|a| a.tag.as_deref() == Some(tag.as_str()))
                        .map(|a| (a.pose.cell, [a.pose.x, a.pose.y])),
                    *radius,
                ),
                BindingCondition::Event { .. } => BindingSignal::default(),
            })
            .collect()
    }

    /// This frame's emitter mix: runtime emitters plus, when `actor_emitters` is on, living
    /// actors whose blueprint `audio_asset` is a looping clip.
    pub fn audio_emitter_frames(&self, actor_emitters: bool, looping: &dyn Fn(&str) -> bool) -> Vec<EmitterFrame> {
        let mut defs: Vec<AudioEmitterDef> = self.audio.emitters.clone();
        if actor_emitters {
            for a in self.actors.iter().filter(|a| a.alive) {
                let Some(sound) =
                    self.world.meta.actors.iter().find(|d| d.id == a.id).and_then(|d| d.audio_asset.clone())
                else {
                    continue;
                };
                if looping(&sound) {
                    defs.push(AudioEmitterDef {
                        id: format!("actor:{}", a.id),
                        cell: a.pose.cell,
                        pos: [a.pose.x, a.pose.y, a.z_offset],
                        sound,
                        ..AudioEmitterDef::default()
                    });
                }
            }
        }
        let listener = self.listener_pose();
        defs.iter()
            .map(|e| {
                let at =
                    SoundAt { kind: SoundKind::ImpactKnock, cell: e.cell, pos: [e.pos[0], e.pos[1]], gain: e.gain };
                let cue = if (e.cell as usize) < self.world.len() {
                    hear(&self.world, &listener, &at, AUDIO_REACH_STEPS)
                } else {
                    None
                };
                // A sound this session registered with its own rolloff keeps it here.
                let rolloff = self
                    .audio
                    .registration(&e.sound)
                    .map_or(manifold_audio::DEFAULT_ROLLOFF, |r| r.options.effective_rolloff());
                let (gain, pan) = match cue {
                    Some(c) if c.distance <= e.radius => (e.gain / (1.0 + rolloff * c.distance * c.distance), c.pan),
                    Some(c) => (0.0, c.pan),
                    None => (0.0, 0.0),
                };
                EmitterFrame { id: e.id.clone(), sound: e.sound.clone(), gain, pan, pitch: e.pitch }
            })
            .collect()
    }
}

/// Everything the session's audio needs this frame, computed without the audio lock.
#[derive(Clone, Debug, Default)]
pub struct AudioFrameInputs {
    pub signals: Vec<BindingSignal>,
    pub emitters: Vec<EmitterFrame>,
}

/// Compute this frame's binding signals and emitter mix for `sess`, taking the audio lock
/// only briefly to read the score's binding conditions.
pub fn audio_frame_inputs(sess: &GameSession, audio: &AudioEngine) -> AudioFrameInputs {
    let (conds, actor_emitters, looping_clips) = audio
        .with_center(|ac| {
            let actor = ac.palette_file().is_some_and(|p| p.actor_emitters);
            let looping: Vec<String> = if actor {
                ac.entries().iter().filter(|e| e.looping).map(|e| e.id.clone()).collect()
            } else {
                Vec::new()
            };
            (ac.binding_conditions(), actor, looping)
        })
        .unwrap_or_default();
    audio_frame_inputs_for(sess, &conds, actor_emitters, &looping_clips)
}

fn audio_frame_inputs_for(
    sess: &GameSession,
    conds: &[BindingCondition],
    actor_emitters: bool,
    looping_clips: &[String],
) -> AudioFrameInputs {
    let signals = if conds.is_empty() { Vec::new() } else { sess.audio_binding_signals(conds) };
    let emitters = if sess.audio.emitters.is_empty() && !actor_emitters {
        Vec::new()
    } else {
        sess.audio_emitter_frames(actor_emitters, &|s| looping_clips.iter().any(|l| l == s))
    };
    AudioFrameInputs { signals, emitters }
}

/// Compute the frame inputs directly from an [`AudioCenter`] (when the caller already holds it).
pub fn audio_frame_inputs_from_center(sess: &GameSession, ac: &AudioCenter) -> AudioFrameInputs {
    let actor = ac.palette_file().is_some_and(|p| p.actor_emitters);
    let looping: Vec<String> =
        if actor { ac.entries().iter().filter(|e| e.looping).map(|e| e.id.clone()).collect() } else { Vec::new() };
    audio_frame_inputs_for(sess, &ac.binding_conditions(), actor, &looping)
}

/// Apply a queued command; unknown names become runtime warnings of the Audio Center.
pub fn apply_audio_command(ac: &mut AudioCenter, cmd: &AudioCommand) {
    let res = match cmd {
        AudioCommand::RequestState(s) => ac.request_music_state(s),
        AudioCommand::SetStateNow(s, f) => ac.set_music_state_now(s, *f),
        AudioCommand::SetParam(p, v) => ac.set_param(p, *v),
        AudioCommand::Stinger(s) => ac.fire_stinger(s),
        AudioCommand::Sound { name, pan, distance, gain, spatial, pitch } => {
            let known = if *spatial {
                ac.play_event_at_pitched(name, *pan, *distance, *gain, *pitch)
            } else {
                ac.play_event_pitched(name, *gain, *pitch)
            };
            if known { Ok(()) } else { Err(format!("unknown sound '{name}' (not in the palette and not a clip)")) }
        }
    };
    if let Err(e) = res {
        ac.report_runtime_warning(e);
    }
}

/// Apply queued commands and recorded game events (palette sounds, score event bindings).
pub(crate) fn apply_audio_queue(ac: &mut AudioCenter, commands: &[AudioCommand], events: &[HeardEvent]) {
    for cmd in commands {
        apply_audio_command(ac, cmd);
    }
    for ev in events {
        if ac.palette_has(ev.name) {
            match ev.cue {
                Some((pan, distance)) => {
                    ac.play_event_at(ev.name, pan, distance, 1.0);
                }
                None if ev.positional => {}
                None => {
                    ac.play_event(ev.name, 1.0);
                }
            }
        }
        ac.notify_game_event(ev.name, ev.id.as_deref());
    }
}

/// Feed the live session state: built-in parameters, binding results and emitters.
pub(crate) fn apply_audio_live(sess: &GameSession, ac: &mut AudioCenter, inputs: &AudioFrameInputs) {
    let [health, speed, in_water, combat, level_time] = sess.builtin_audio_params();
    ac.set_builtin_parameters(health, speed, in_water, combat, level_time);
    ac.set_game_time(sess.elapsed_secs as f64);
    if !inputs.signals.is_empty() {
        ac.update_bindings(&inputs.signals);
    }
    if !inputs.emitters.is_empty() || !ac.emitter_status().is_empty() {
        ac.update_emitters(&inputs.emitters);
    }
}

/// Apply this frame's score work for `sess` to `ac`: built-in parameters, queued commands,
/// the frame's game events (palette sounds, score event bindings), bindings and emitters.
/// The legacy queues (`queued_music`, `queued_sfx`, ...) are not touched here. Sounds queued by
/// [`GameSession::register_sound`] are registered first ([`apply_pending_sounds`]).
pub fn apply_session_score_audio(sess: &mut GameSession, ac: &mut AudioCenter, inputs: &AudioFrameInputs) {
    apply_pending_sounds(sess, ac);
    let commands = std::mem::take(&mut sess.audio.commands);
    let events = std::mem::take(&mut sess.audio.events);
    apply_audio_live(sess, ac, inputs);
    apply_audio_queue(ac, &commands, &events);
}

/// Queue `sound` for registration, replacing a queued sound of the same slug in place, so a
/// queue holds one entry per slug however often a game registers it before a sync.
pub(crate) fn queue_pending_sound(queue: &mut Vec<PendingSound>, sound: PendingSound) {
    match queue.iter_mut().find(|p| p.slug == sound.slug) {
        Some(queued) => *queued = sound,
        None => queue.push(sound),
    }
}

/// Register `sounds` with `ac` in the order they were queued (refusals become runtime warnings
/// of the Audio Center).
pub(crate) fn register_pending_sounds(ac: &mut AudioCenter, sounds: Vec<PendingSound>) {
    for s in sounds {
        let registered = match s.clip {
            PendingClip::Pcm(clip) => ac.register_sound_with(&s.slug, clip, &s.options),
            PendingClip::Compressed(clip) => ac.register_compressed_sound(&s.slug, clip, &s.options),
        };
        if let Err(msg) = registered {
            ac.report_runtime_warning(msg);
        }
    }
}

/// Register every sound queued by [`GameSession::register_sound`] with `ac` (and empty the
/// queue). Called first by [`apply_session_score_audio`] and by the default
/// [`ManifoldGame::sync_audio`](crate::ManifoldGame::sync_audio) before it plays the queued
/// sounds; a game with its own `sync_audio` that plays sounds before calling
/// `apply_session_score_audio` calls this first.
pub fn apply_pending_sounds(sess: &mut GameSession, ac: &mut AudioCenter) {
    register_pending_sounds(ac, sess.audio.take_pending_sounds());
}
