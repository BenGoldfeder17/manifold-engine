# Music and Sound Design for Your Game (Audio Center)

The Audio Center (`manifold-audio`) plays a game's music as a **score** (states, stems, quantized
transitions, stingers, bindings, parameters, mix routes) and its sound effects through a **sound
palette** (re-skinned engine sounds, variation, voice limits). Both are declared in TOML, checked
strictly, driven from Rust or from blueprint rules, and verified headlessly with
`manifold audio validate` and deterministic offline renders. Without `score.toml` and
`palette.toml` the engine sounds as before: the built-in stock score makes the same music
decisions as the old exploration / chase music, frame for frame (its samples differ slightly
from the old engine's where a clip is resampled, section 4). One sound is gone unless a game
asks for it: the synthesized 60 Hz luminaire hum that used to play under every game is off by
default (section 4, *The luminaire hum*).

## 1. Drop your files

Put `.wav` / `.ogg` files anywhere under `assets/audio/` (sound effects) or `assets/music/`
(music, stems, stingers), up to four folders deep. Each file is a clip named by its file stem; no
catalog entry is needed. Folder defaults:

| Folder | Bus | Looping |
|---|---|---|
| `audio/` (top level) | sfx (gain 0.8) | no |
| `audio/ambience/`, `audio/ambient/` | ambience (gain 0.65) | yes |
| `audio/ui/` | UI | no |
| `audio/<anything else>/` | sfx, category `<folder>` | no |
| `music/**` | music (gain 0.8) | yes |

`.ogg` means Ogg **Vorbis**. Ogg Opus, FLAC and Speex files are not decoded: loading one fails
with an error that names the codec it holds and suggests re-encoding it with any audio tool
(for example Audacity, or `ffmpeg -i in.ogg -c:a libvorbis out.ogg`; neither is bundled); the
codec is read from the file's first Ogg page,
so a file that does not begin with one (junk before the first page) gets the decoder's own
error instead. Ogg Vorbis files that carry other streams next to the audio (a Skeleton index,
metadata or a video stream) are read: the first Vorbis stream is decoded and the rest is
ignored. A chained Ogg file (several Vorbis streams one after another) plays as one clip when
every link has the same channel count and sample rate; one whose links differ in either is
refused, with both formats in the error. When the decoder itself rejects a file, the error names
its error kind (for example `BadHeader(HeaderBadFormat)`) and the stream's channels and sample
rate when they could be read.

An Ogg Vorbis clip is exactly as long as the file's final granule position: the frames a Vorbis
decoder produces past the end of the stream (up to one block, a few hundred frames) are
dropped, so a loop exported at an exact length wraps without a click. A stream whose first page
holds more frames than its granule position loses those frames from its start, as in libvorbis.
An Ogg Vorbis file of 10 s or more (`COMPRESSED_MIN_SECS`) is kept compressed in memory and
decoded while it plays, with the same samples (see *Long beds kept compressed* below).

A damaged file loads when enough of it is readable. An empty (zero-byte) audio packet, which
lewton reports as `BadAudio(EndOfPacket)` and some muxers write at the end of a stream, holds no
audio: it is passed over without a warning and the clip loses nothing. A Vorbis packet the
decoder cannot read (cut off, or a header where audio belongs) is skipped, as libvorbis does,
which shortens the clip by about one block. When the Ogg pages themselves break (a bad checksum,
a file cut short), the audio before the break is kept. Both are reported as warnings, on stderr
when the file loads and by `manifold audio list` / `manifold audio validate`
(`AudioCenter::load_warnings` in code; `decode_ogg_report` returns the counts for one file). It
stays an error when nothing could be decoded, or when more than 8 packets and more than a
quarter of the audio packets are unreadable (empty packets count for neither). A header that
declares more than its packet holds, or codebooks larger than any encoder writes (more than
262,144 entries or 256 dimensions in one codebook or 2^20 entries in all, more than 2^21 vector
values in one or 2^23 in all, a codeword longer than 32 bits, more than 65,536 comments), is an
error too (in a later link of a chained file it stops the decode there); the decoder would
otherwise try to reserve that memory, which can end the process. So is a codebook of 0
dimensions. Other header mistakes make the decoder (lewton) panic on the audio packets;
the engine catches those panics, skips each such packet as damaged (so such a file is
normally an error), and a clip kept compressed whose decoding panics while it plays goes
silent and is not decoded again. Catching relies on unwinding: a game built with
`panic = "abort"` still aborts on such a file. The process's panic hook still runs for each
caught panic (the default one prints a line on stderr). Stems cut by a
skipped packet can end up with unequal lengths, which `validate` reports as usual.

An entry in `audio/audio_center.toml` still overrides bus, gain and id (note that an
`audio_center.toml` replaces the whole built-in catalog, as before; across several assets
folders the catalogs are merged, see below). A dropped file replaces a
catalog clip whose file is missing; two files with the same stem, or a catalog clip with neither a
file nor synthesized audio, are load errors. A file that does not decode is reported
(`manifold audio list`, `manifold audio validate`), never replaced by a beep. Stems of one state
must have the same length (validate checks it).

A game can keep its sounds in its own folder and still hear the engine's (from the game's folder
`--assets assets --assets ../../assets`, or `AudioCenter::load_from_dirs(&[game, engine],
sample_rate)`). Earlier folders win:

- **Catalogs.** The `audio_center.toml` files of all folders are merged. An entry wins over a
  later folder's entry with the same id. Bus volumes come from the first folder that has a
  catalog.
- **Clip id clashes.** Suppose a game entry has a new name but reuses another entry's
  `clip_id`. It is moved to a free id, and a load error names both clips. Sounds are played by
  name, so this changes nothing for the game. Ids are compared after the merge, so a game
  catalog may move an engine entry to another id and give its old id to a new entry, or swap
  two entries' ids, without a clash, whatever the order of its lines.
- **Files.** A clip's file and a dropped file both come from the earliest folder that has the
  clip's name, even at another path inside the folder: `audio/sfx/footstep_wood.wav` in the game
  folder replaces the engine's `audio/footstep_wood.wav`. A later folder's file with the same
  name is skipped without a message. Two files with the same name in one folder are still an
  error. A clip is missing only if no folder has it.
- **Score and palette.** `score.toml` and `palette.toml` come from the first folder that has
  them.

`manifold audio list`, `preview`, `validate`, `score` and `timeline` read several folders the
same way: give `--dir` once per folder, earlier folders first (`--dir assets --dir
../../assets`); `validate` takes the levels from the first folder that exists. A folder named
with `--dir` that does not exist is skipped with a note on stderr when more than one is given.

```
assets/music/night_shift/explore_pad.ogg      (8 bars at 96 bpm = 20 s)
assets/music/night_shift/hunt_bass.wav        (same 20 s)
assets/music/night_shift/hunt_drums.wav       (same 20 s)
assets/music/night_shift/hunt_strings.wav     (same 20 s)
assets/music/night_shift/sting_spotted.wav
assets/music/night_shift/bridge_to_hunt.wav   (1 bar)
assets/music/night_shift/theme_warden.wav     (the warden's leitmotif)
assets/audio/foley/step_tile_1.wav ... step_tile_4.wav
assets/audio/foley/door_creak_1.wav, door_creak_2.wav
assets/audio/ambience/hvac_loop.wav
```

## 2. The score: `assets/audio/score.toml`

`manifold audio init-score [--dir assets] [--force]` writes commented templates of
`audio/score.toml` and `audio/palette.toml`.

- A **state** is a stack of 1 to 8 **layers** (stems) sharing one play cursor (sample-locked).
  Each layer has a clip, a gain and optionally a parameter with a piecewise-linear `curve` (up to
  8 points) giving its gain; stem gains slew over at most 20 ms, so parameter jumps do not click.
  A one-layer state (`track = "clip"`) is an ordinary looping track. `track = "@level"` is the
  level's `music_track` from the playlist, `"@chase"` the chase track the engine sets. Two states
  with the same clips are the same music: switching between them only re-targets the layer
  curves (vertical re-orchestration), ramping the state gain and every layer gain linearly over
  the transition's fade (at least the 20 ms declick slew) instead of stepping.
- **Tempo** (`bpm`, `beats_per_bar`) comes from `[tracks.<clip>]` or the state.
- **Transitions** are looked up most specific first: `(from, to)`, `(from, *)`, `(*, to)`,
  `(*, *)`, then the score's defaults. Each gives `sync` (`immediate`, `beat`, `bar`, `loop_end`),
  `fade` (seconds), `entry` (`start` or `same_position`), an optional `stinger` played at the
  switch and an optional `bridge` clip played between the two states. Without tempo, beat and bar
  sync switch immediately (validate warns). With `entry = "same_position"` the incoming state
  takes the play position the music has at the switch frame (the beat, bar or loop end), wrapped
  to the incoming loop's length, so it stays on the bar grid; after a bridge, the position the old
  music would have reached had it kept playing through the bridge.
- The **desired state** is: an active auto rule's state (parameter thresholds with hysteresis) >
  the highest-priority active binding's state (zone, proximity) > the base state the game
  requested. A request that arrives while a transition is pending replaces it (latest wins);
  asking for the state already playing cancels the pending one.
- **Parameters** are named floats with `default`, `min`, `max` and `smoothing` (seconds). The
  engine feeds the built-ins every frame: `threat` (the engine's chase threat: the larger of the
  built-in stalkers' threat and the game's `session.extra_threat`), `health` (0..1),
  `speed` (cells/s), `in_water` (0/1), `combat` (1 after firing, kills, explosions, being caught
  or losing health, falling to 0 over 6 s) and `level_time` (seconds). With local guests,
  `health`, `speed` and `in_water` are player 0's. Declare your own in `[parameters.<name>]`.
  `set_audio_param` on a built-in is overwritten by the next frame's value; to raise `threat` for
  enemies of your own, set `session.extra_threat` (0..1, values above 1 count as 1, NaN and
  infinities add nothing; the session never lowers it, so set it back to 0 when the enemy is
  gone). It also drives the camcorder glitch (`post.threat`), as the stalkers' threat does.
  While the game is not `Playing`, `threat` is fed 0.
- **Stingers** (`[stingers.<name>]`: `clip`, `sync`, `gain`, `duck`) play on the music bus over
  the music, at most 8 pending at a time.
- **Bindings** (`[[bindings]]`) react to `zone`, `near_npc`, `near_npc_role`, `near_npc_faction`,
  `near_actor`, `near_actor_tag` (with `radius` in cells, measured as path distance through
  portals) or a game `event` (with an optional `id`), and set a `state` (with `priority`), fire a
  `stinger` / `exit_stinger`, set a parameter (`set_param`, `value`) or drive one by closeness
  (`proximity_param`: 1 at the target, 0 at the radius). Event names are the snake_case game
  events (`manifold_audio::GAME_EVENT_SOUND_NAMES`, e.g. `player_caught`, `npc_defeated`,
  `player_down` with `id` = the local player's index, and `player_damaged` with `id` = the
  damage's source: `npc:<id>`, a turret's id, `explosion`, `fall`, `rule` or the text a game
  passed to `damage_player`). An empty target or `id` is an error, and
  `near_npc_role` must be an NPC role name (`villager`, `quest_giver`, `merchant`, `guard`,
  `companion`, `scholar`, `hostile`, `patrol`); `manifold audio validate` warns about a binding
  whose NPC id, role, faction, actor id or tag no level contains (the game may spawn one at run
  time). Event-binding ids are not checked against levels. Dialogue choices picked with the mouse
  or the UI (`select_dialogue_choice`) reach event bindings like choices taken with the interact
  key.
- **Mix routes** (`[[mix]]`) map a parameter through a curve onto `music_lowpass` or
  `master_lowpass` (cut-off in Hz) or `<bus>_gain` multipliers.
- `[levels.<id>]` gives a level its start state. On a level change the score work queued in the
  old level's last frame (requests, parameters, stingers, game events) is applied first, then the
  new level starts: a `[levels.<id>]` state always wins; a level without one keeps a state
  requested in the frame of the change, else enters `initial_state`. A checkpoint restore or
  respawn, also in the same level, re-enters the level's state the same way, drops the runtime
  emitters added after the checkpoint, restores the combat timer, and does not count the restore
  to a lower health as combat. A level load, a restore and `stop_music` drop quantized stingers
  that have not started yet.

A score with errors is reported and not used (the stock score stays). A score without `[states]`
keeps the stock exploration / chase music and adds its stingers, bindings, parameters and mix
routes.

```toml
[score]
initial_state = "explore"
default_fade = 1.5
default_sync = "bar"

[tracks.explore_pad]
bpm = 96
beats_per_bar = 4
[tracks.hunt_bass]
bpm = 96

[parameters.intensity]          # how close the hunt is; set by the game
smoothing = 0.75
[parameters.warden_near]        # fed by a proximity binding

[states.explore]
track = "explore_pad"

[states.hunt]                   # one piece, three stems; drums and strings follow parameters
layers = [
  { clip = "hunt_bass" },
  { clip = "hunt_drums",   param = "intensity",   curve = [[0.3, 0.0], [0.6, 1.0]] },
  { clip = "hunt_strings", param = "warden_near", curve = [[0.0, 0.0], [1.0, 0.9]] },
]

[states.safe_room]
track = "@level"                # the level's music_track from the playlist

[[transitions]]
from = "explore"
to = "hunt"
sync = "bar"
fade = 0.5
bridge = "bridge_to_hunt"       # one bar of bridge, then the hunt starts on the downbeat

[[transitions]]
from = "hunt"
to = "*"
sync = "loop_end"               # let the hunt finish its phrase
fade = 3.0

[[auto]]                        # the engine's threat drives the hunt (hysteresis)
param = "threat"
above = 0.5
below = 0.15
state = "hunt"

[stingers.spotted]
clip = "sting_spotted"
sync = "beat"
duck = 0.5

[stingers.warden_motif]
clip = "theme_warden"
sync = "bar"
duck = 0.3

[[bindings]]                    # the warden's theme: data, not code
near_npc = "warden"
radius = 6.0
stinger = "warden_motif"
proximity_param = "warden_near"

[[bindings]]                    # zone 4 is the safe room
zone = 4
state = "safe_room"
priority = 10

[[bindings]]
event = "player_caught"
stinger = "spotted"

[[mix]]                         # muffled sound when hurt
param = "health"
target = "master_lowpass"
curve = [[0.0, 800.0], [0.3, 20000.0]]

[levels.basement]
state = "hunt"
```

The stock score (used when there is no `score.toml`) has the states `explore` (`@level`), `chase`
(`@chase`) and `silence`, the auto rule `threat > 0.48 -> chase`, `< 0.20 -> back`, and the
transitions `* -> chase` (immediate, 0.75 s) and `chase -> *` (immediate, 1.40 s).

## 3. The sound palette: `assets/audio/palette.toml`

`[events.<engine sound>]` re-skins a sound the engine plays: a hard-coded engine slug, any catalog
clip slug, a sound-cue name, `footstep` / `footstep.<material>`, or a game event by its snake_case
name (`npc_defeated`, `weapon_fired`, `explosion`, `player_down`, `player_damaged`, ...;
`manifold_audio::GAME_EVENT_SOUND_NAMES` lists them). `[sounds.<any name>]` defines sounds of your
own. An entry has `clips` (one or more), `choose` (`random`, `round_robin`, `shuffle` = random
without immediate repeats), gain and pitch with variance, `min_gap` (seconds between retriggers,
in game time: the session's clock, reported every frame by the audio sync; without it, as in
offline timelines, in rendered audio time; a clock that goes back after a level load or restore
drops nothing, and a dropped trigger still draws its random numbers, so later choices do not
shift), `max_voices` (steals the entry's oldest
voice), `bus`, `rolloff`, `max_distance` and `duck`. Random choices come from the palette's own
generator seeded by `seed`, never from the simulation, so playtests are unaffected. Game-event
sounds play in addition to the engine's own sound for that moment (a door already plays
`door_hydraulic_open`); re-skin that slug to replace it. With `actor_emitters = true`, blueprint
actors with an `audio_asset` become looping emitters (off by default, so stock levels sound
unchanged).

```toml
seed = 7

[events."footstep.white_tile"]  # re-skin footsteps on one floor material
clips = ["step_tile_1", "step_tile_2", "step_tile_3", "step_tile_4"]
choose = "shuffle"
pitch_variance = 0.05
gain_variance = 0.15
min_gap = 0.08

[events.door_hydraulic_open]    # re-skin an engine sound by its slug
clips = ["door_creak_1", "door_creak_2"]
choose = "round_robin"

[events.npc_defeated]           # a game event gets a sound
clips = ["sting_spotted"]
bus = "sfx"
max_voices = 1

[sounds.radio_static]           # a sound of the game's own
clips = ["hvac_loop"]
rolloff = 0.5
max_distance = 10.0
```

## 4. Drive it from Rust and from blueprints

```rust
use manifold_gameplay::AudioEmitterDef;

// In ManifoldGame::on_tick or before_step; nothing here touches the audio thread.
let s = game.session_mut();
s.set_audio_param("intensity", hunters_close as f32 / 3.0);
s.extra_threat = if my_enemy_close { 0.9 } else { 0.0 };   // your own enemies drive `threat`
if alarm_raised { s.request_music_state("hunt"); }         // waits for the bar, bridge, then hunt
s.fire_stinger("spotted");                                  // on the next beat, ducks the music
s.play_sound_event("radio_static", 0.8);                    // a palette sound, centred
s.play_sound_event_at(cell, [0.5, 0.5, 0.4], "radio_static", 1.0); // through portals
s.add_audio_emitter(AudioEmitterDef {                       // a looping radio in the world
    id: "lobby_radio".into(), cell, pos: [0.5, 0.5, 0.4],
    sound: "hvac_loop".into(), gain: 0.8, radius: 6.0,
    ..AudioEmitterDef::default()                            // pitch 1.0
});
if let Some(e) = s.audio_emitter_mut("kart_engine") {      // move and retune it in place
    e.cell = kart.cell; e.pos = kart.pos;
    e.gain = 0.4 + 0.6 * throttle; e.pitch = 0.8 + rpm / 4000.0;
}
s.play_sfx_at_pitched(cell, pos, "tyre_squeal", 1.0, 1.3); // one-shot, a little higher
s.play_sound_event_pitched("engine_note", 0.7, 1.5);       // centred, e.g. heard from inside
let health_param = s.audio_param("health");                 // read without the audio lock
```

`sync_audio` (called by default, by `ManagedGame` and by the templates) applies all of it every
frame and feeds the built-in parameters. `set_music_state_now(state, fade)` switches at once
(the fade is clamped to 0..60 s, `MAX_FADE_SECS`; a fade that is not a finite number is a cut);
`remove_audio_emitter(id)` fades an emitter out. `audio_emitter_mut(id)` returns the emitter to
change in place (`None` for an unknown id): a new `cell`/`pos`, `gain`, `radius` or `pitch`
applies at the next `sync_audio`; the loop keeps playing and gain and pan glide to the new values
(pitch changes at once, without a glide). Changing its `sound` restarts it as re-adding would; to
change its `id`, remove it and add it again. Actor emitters (`actor_emitters = true`) are not in
that list and always play at pitch 1. Emitters are heard through portals with the same
attenuation as other positional sounds (their height is ignored, hearing is planar). At most 16
play at once: an emitter out of earshot gives up its slot once it has faded to silence and,
heard again, continues where its loop would be; with all 16 slots taken, a newcomer louder than
the quietest playing emitter makes that one fade out (30 ms) and takes its slot, a quieter one
waits. Re-adding an id with the same sound keeps the loop position; with another sound the old
one fades out and the new one starts from its beginning.

How far a positional sound carries: `play_sound_event_at` and `play_sfx_at` are heard within
`manifold_audio::audible_distance(gain)` cells of the listener (`session.listener_pose()`: player
0, or view 0's game camera when the game set one), the distance at which the mixer's attenuation
`1 / (1 + 0.35 d^2)` brings the sound below `MIN_AUDIBLE_GAIN` (0.004): about 27 cells (54 m) at
gain 1 and 53 cells at gain 4, never more than `MAX_SFX_RANGE` (64 cells). The distance is
straight-line, measured in the listener's unfolded chart through open portals and see-through
edges (walls and closed doors still block), so in an open area the range is a circle, not a
count of cell crossings. The range assumes the default rolloff (0.35) and a catalog gain of 1,
and `play_sound_event_at` derives it from its `gain` argument alone: a palette sound with
`rolloff = 0.1` or a larger catalog gain is still audible past it and would be cut short (the
palette's own `max_distance` is not consulted), so play such a sound with
`play_sfx_at_range(cell, pos, slug, gain, max_dist)` or `play_sound_event_at_range(cell, pos,
name, gain, max_dist)` and the range you want. A sound registered from code with its own gain or
rolloff (`register_sound_with`, under *Sounds made in code*) and played by its slug needs no
explicit range: the session uses its options. Built-in cues
(footsteps, alerts, impacts), emitters and zone / proximity bindings keep their reach of
10 portal steps. Where portals make a place appear more than once, the sound is heard from the
appearance reached first through nearer squares, which can be farther than the nearest
appearance (the built-in 10-step cues may pick the nearer one, so the same sound can be heard at
a different distance and pan through the two paths). A heard sound costs about `pi * d^2` cells
of search for a sound `d` cells away in the open (0.07 ms at 6 cells); one that is not heard
costs the whole area within the range (up to about 7 ms at 64 cells in a fully open grid).

**Pitch.** `pitch` is a playback rate: `1.0` plays as recorded, `2.0` an octave up and twice as
fast, `0.5` an octave down and twice as long. It is clamped to `0.25..=4.0`; NaN plays at `1.0`.
It exists on emitters (`AudioEmitterDef::pitch`, default 1) and on one-shots:
`play_sfx_at_pitched(cell, pos, slug, gain, pitch)` (same hearing range as `play_sfx_at`),
`play_sound_event_pitched(name, gain, pitch)` and
`play_sound_event_at_pitched(cell, pos, name, gain, pitch)`; on the `AudioCenter`,
`play_sfx_pitched`, `play_event_pitched` and `play_event_at_pitched` (and
`AudioEngine::play_sfx_pitched`). A one-shot at pitch 2 lasts half as long. The pitch multiplies
the sound's own variation: a catalog entry's `pitch_variance` jitter, and a palette entry's
`pitch` and `pitch_variance` (an entry with `pitch = 0.8` played at 2.0 plays at 1.6; the
product is not clamped again, so it can go from 1/16 to 16). An emitter that gave up its slot
while out of earshot keeps moving through its loop at the pitch it had when it went silent.
Not pitched: built-in engine cues (footsteps, alerts and other `SoundCue`s), `queued_sfx` /
`play_ui` UI sounds, music and ambience beds; there is no Doppler shift. `AudioEmitterDef`,
`EmitterFrame`, `PositionalSfx` and `AudioCommand::Sound` have a `pitch: f32` field: full struct
literals add `..AudioEmitterDef::default()` / `..EmitterFrame::default()`, or `pitch: 1.0` (for
`PositionalSfx` and `Sound { .. }`, which have no `Default`).

**Resampling.** A clip keeps the sample rate it was made or recorded at and is converted while it
plays, to the output rate times its pitch. The *step* is how many clip frames one output frame
moves on: `pitch x clip rate / output rate`.

- **Step 1 or less** (a clip at or below the device's rate, at pitch 1 or lower): a 4-point,
  3rd-order Hermite (Catmull-Rom) interpolation between the clip's frames. A clip at the
  device's rate played at pitch 1 is passed through sample for sample.
- **Step above 1** (a pitch above 1, or a clip rate above the device's): a Kaiser-windowed sinc
  low-pass, 8 output frames long and stretched by the step (about `8 x step` clip frames per
  read, at most 48), so the clip is band-limited to what the output can carry before frames are
  skipped. At any step from 1.05 to 6 the pass band is flat within 0.11 dB up to half the
  output's Nyquist frequency (11 kHz on a 44.1 kHz device), then rolls off: -0.4 dB at 13 kHz,
  -1.2 dB at 15 kHz, -2.6 dB at 17 kHz, -4.8 dB at 19 kHz. A tone that would land above the
  Nyquist frequency comes out as a weakened alias: -12 dB if it would land at 23 kHz, -23 dB at
  26 kHz, 53 dB or more down from 30 kHz up.
- Between a step of 1 and 1.05 the two reads are crossfaded, so a pitch sweep through 1 changes
  tone smoothly.

Measured against 2-point linear interpolation (what the engine did before), as RMS error from
the ideal tone at amplitude 0.5: a 5 kHz tone in a 44.1 kHz clip on a 48 kHz device 0.0020
against 0.0162; in a 48 kHz clip on a 44.1 kHz device 0.0007 against 0.0137; pitched up 1.05 to
1.5 on a 44.1 kHz device 0.0004 to 0.0008 against 0.016; and a 15 kHz tone at pitch 2, which can
only come out as an alias at 14.1 kHz, is 54 dB down where linear interpolation passed it at full
level. At a whole-number step (pitch 2, 3 or 4 on a clip at the device's rate) linear
interpolation read the clip's own frames, so it lost nothing in the pass band but let every
alias through; the low-pass trades the roll-off above for that. What it is not: nothing is
converted when a clip is loaded, so a 22.05 kHz clip has no content above 11 kHz however it is
played; the Hermite read softens the top octave of a clip it plays at a step below 1; and above
a step of 6 the kernel is squeezed into 48 clip frames, so its cutoff rises with the step and
aliases come back. A clip at the device's rate never gets there (pitch 4 with the most pitch
variation, a rate of 1.35, is a step of 5.4); a clip whose rate is well above the device's can
(a 96 kHz clip at pitch 3 on a 44.1 kHz device is at 6.5). Cost, 32 one-shot voices
at once on one core of the development machine in a `dev` build (a shared machine, so give or
take a third): 3 to 5 % of real time at a step of 1 or less, 6 to 9 % pitched up 1.2 to 2, 11 to
15 % all at pitch 4 (a read above a step of 4 sums up to half as many frames again, so budget
about 1.5 times that for voices pitched further up).

Blueprint rules (TOML):

```toml
[[rules]]
id = "boss_reveal"
when = { type = "on_trigger_entered", trigger_id = "warden_door" }
actions = [
  { type = "set_music_state", state = "hunt" },
  { type = "set_audio_param", param = "intensity", value = 1.0 },
  { type = "play_stinger", stinger = "spotted" },
]
```

### Sounds made in code

A game that synthesises or embeds its own audio registers it by slug from the session; it then
plays like any clip by slug (`play_sfx_at`, `play_sound_event*`, emitters); a palette or score
file that names it must be loaded again after it is registered (see the last point below):

```rust
use manifold_audio::{AudioBus, AudioClip};
use manifold_gameplay::AudioEmitterDef;

// A 0.4 s purr made in memory (mono, any sample rate; each clip plays at its own rate).
let sr = 22_050;
let purr: Vec<f32> = (0..(sr as f32 * 0.4) as usize)
    .map(|i| { let t = i as f32 / sr as f32; (t * 55.0 * std::f32::consts::TAU).sin() * 0.3 })
    .collect();
let s = game.session_mut();
s.register_sound("cat_purr", AudioClip::from_mono(purr, sr), AudioBus::Sfx, true);
s.play_sfx_at(cat.cell, cat.pos, "cat_purr", 0.8);             // plays this frame already
s.add_audio_emitter(AudioEmitterDef {                           // a looping purr that follows the cat
    id: "purr".into(), cell: cat.cell, pos: cat.pos, sound: "cat_purr".into(),
    ..AudioEmitterDef::default()
});
```

- **When it is applied.** `register_sound` is queued like every other audio request and applied by
  the next audio sync *before* that sync plays anything: by the default
  `ManifoldGame::sync_audio`, by `session_audio::apply_session_score_audio` (a game with its own
  `sync_audio` that plays sounds before calling that function calls
  `session_audio::apply_pending_sounds(sess, ac)` first) and by `LevelManager`'s flush. So a sound
  registered and played in the same frame plays. Registering a slug again before the sync
  replaces the queued one. Headless runs that never sync audio keep at most one queued entry per
  slug, in the session and in a `LevelManager` driven by `process_events` without a flush.
- **Ids.** You never pick a clip id. A new slug gets the id one above the highest clip id in use
  (catalog entries and clips registered by id); when that would be 65535 (`u16::MAX`, the "no
  clip" id), the first free id at or above 500. An existing slug keeps its id and gets the new
  clip, bus and looping. `AudioCenter::register_sound(slug, clip, bus, looping) -> u16` (the call
  the sync makes; also usable through `AudioEngine::with_center`) returns the id, or `u16::MAX`
  when nothing was registered. The built-in clips use ids 0-47 and 100-116 (116 is
  `footstep_grass`, which grass floors play). A game that registers clips under ids it picks
  itself (`register_entry` + `register_clip`) should use ids from 500 up, or `register_sound`,
  which picks a free id: an id shared with a built-in entry makes that entry play the game's clip
  (with id 116, every grass footstep).
- **What is refused.** An empty slug, a clip with no samples, a sample rate of 0 (build such a
  clip only as a struct literal: `AudioClip::from_mono` raises the rate to at least 8000) or a
  non-finite sample (it would turn the whole mix into NaN). `GameSession::register_sound` does not
  queue it and adds a warning naming the slug to `session.setup_warnings`;
  `AudioCenter::register_sound` adds one to `runtime_warnings()` and returns `u16::MAX`.
- **Mono and stereo clips.** A mono clip stores its samples once: `samples_left` holds them and
  `samples_right` is **empty**. `AudioClip::from_mono`, a one-channel WAV and a one-channel Ogg
  Vorbis file all give such a clip, and the Audio Center stores a stereo clip whose two channels
  are identical the same way (`AudioClip::compact`), so a mono sound takes 4 bytes per frame, not
  8. `clip.channels()` is 1 or 2 (`is_mono()`), `clip.right()` is the right channel of either
  kind (the left samples for a mono clip), `clip.len_frames()` the length, and
  `clip.memory_bytes()` the sample memory; `AudioClip::from_stereo(left, right, rate)` builds a
  stereo clip. Code that indexes `samples_right` directly, or takes the shorter of the two
  vectors as the length, must use `right()` / `len_frames()` instead: for a mono clip
  `samples_right` has no samples. A struct literal with samples in `samples_left` and an empty
  `samples_right` is a mono clip. A decoded clip is held as 32-bit floats for its whole length (a
  30 s stereo bed at 44.1 kHz is about 10.6 MB). `AudioCenter::inspect().loaded_pcm_bytes` is the
  total sample memory and `inspect().compressed_clips` the number of clips kept compressed.
- **Long beds kept compressed.** An Ogg Vorbis sound can stay compressed: a
  `manifold_audio::VorbisClip` keeps the stream's packets (about the file's size: a 3-minute
  stereo bed at 128 kbit/s is about 3 MB instead of 64 MB), plus the decoder's tables built from
  the stream's headers (130 to 370 KB per chain link on the test files, not counted by
  `memory_bytes()`), and decodes 4096 frames at a time, when the mixer reaches them, into a few
  cached blocks (more while many voices play the clip at different places, up to two per
  voice, emitter and deck track the mixer can have; a block is never dropped while it is in
  use, so such voices do not take turns decoding). It plays exactly like the decoded clip,
  sample for sample (music stems, the ambience deck, emitters and one-shot voices, at any
  pitch). The Audio Center keeps every `.ogg` file of at least `COMPRESSED_MIN_SECS` (10 s)
  compressed; shorter files are decoded once.

  The decoding is done **in the audio callback**, while the Audio Center is locked: when a
  reader reaches a block that is not cached, that callback decodes the whole block (and the
  packet before it) before it goes on, and the decoder allocates while it does (about 600 small
  allocations per block). A decoded clip allocates nothing on the audio thread; a compressed one
  does. Measured in a `dev` build with 256-frame buffers (5.8 ms at 44.1 kHz): one 44.1 kHz mono
  bed costs about 0.35 % of real time, and the buffer in which it decodes a block takes 0.15 to
  0.25 ms longer. Compressed clips that started together (the stems of a music state do) reach
  their next block in the same callback, every 93 ms at 44.1 kHz: with 8 of them that buffer
  took 2.3 to 2.5 ms, with 16 of them 3.4 to 4.2 ms, against under 0.25 ms for the same mix
  decoded, and a game thread calling `AudioEngine::with_center` meanwhile waits for it. With
  small device buffers, or many stems in sync, decode the stems once instead (`decode_ogg` and
  `register_sound_with`, or keep each file under 10 s). From code:

  ```rust
  use manifold_audio::{AudioBus, SoundOptions, VorbisClip};
  let bed = VorbisClip::from_ogg(include_bytes!("../sounds/forest_bed.ogg"))?; // refuses what decode_ogg refuses
  s.register_compressed_sound("forest_bed", bed, SoundOptions::new(AudioBus::Ambience, true))?;
  ```

  `VorbisClip` has `len_frames()`, `channels()`, `sample_rate()`, `duration_secs()`,
  `memory_bytes()`, `warnings()` (skipped damaged packets) and `decode()` / `decode_range(start,
  frames)` (the same samples as `decode_ogg`). `AudioCenter::register_compressed_sound(slug, clip,
  &options)` is the same on the Audio Center, `AudioCenter::compressed_clip(slug)` returns a clip
  that is held compressed, `manifold audio list` marks it `[compressed]`, and
  `SoundRegistration::compressed` says how a session registered it. `AudioCenter::clip(slug)`
  still returns the decoded audio of a compressed clip, but it decodes the whole clip the first
  time and keeps that copy, so use it only in tools. An export (`export_sounds`) writes a
  compressed sound as a decoded WAV file. Only Ogg Vorbis is kept compressed (WAV files and clips
  made in memory are always decoded), and nothing is read from disk while playing: the packets
  are in memory.
- **The entry.** Gain 1 (scale it with the gain you play it at), no pitch variation and the
  default distance rolloff (0.35) unless the options below set them, category `"game"`,
  `ref_distance` 2.5 (not read by the mixer), an empty `path`, the clip's duration.
- **Gain, pitch variation and rolloff.** `register_sound_with` takes a `SoundOptions` instead of
  bus and looping:

  ```rust
  use manifold_audio::{AudioBus, SoundOptions};
  let opts = SoundOptions::new(AudioBus::Sfx, false)
      .with_gain(0.7)            // the entry's gain, times the gain of every play (>= 0, default 1)
      .with_pitch_variance(0.08) // each one-shot plays at a random rate of 1 +/- 0.08 (0..=0.9)
      .with_rolloff(0.1);        // 1 / (1 + 0.1 d^2) with distance d in cells (>= 0; default 0.35)
  s.register_sound_with("axe_chop", clip, opts)?; // Err(reason) when refused, also in setup_warnings
  ```

  The pitch variation is deterministic (the mixer's own seeded random numbers), applies to
  one-shots only (not to the ambience deck, score layers or emitters), and the mixer keeps the
  resulting rate within `0.75..=1.35`. The rolloff is used by every positional play of the sound
  (`play_sfx_at`, `play_sound_event_at`, `AudioCenter::play_sfx` with a distance, palette entries
  that name the clip and set no `rolloff` of their own) and by emitters of it; rolloff 0 does not
  fade with distance. The session's hearing range follows the options when the sound is played
  by its slug: a sound registered with rolloff 0.1 at gain 1 is heard about 50 cells away instead
  of 27 (`session.sound_hearing_range(slug, gain)`; `manifold_audio::audible_distance_with(gain,
  rolloff)` is the formula, still capped at `MAX_SFX_RANGE`). The session does not read the
  palette, so a palette event of another name that picks the sound is still heard only within
  the default range for its gain (while the mixer attenuates it with the sound's rolloff) and is
  cut early: play such an event with `session.play_sound_event_at_range(cell, pos, name, gain,
  audible_distance_with(gain, 0.1))`. Out-of-range options (a negative,
  NaN or infinite gain or rolloff, a variance outside `0..=0.9`) refuse the sound, naming the
  option. `AudioCenter::register_sound_with(slug, clip, &options) -> Result<u16, String>` is the
  same on the Audio Center (it does not add the reason to `runtime_warnings()`), and
  `AudioCenter::sound_rolloff(slug)` reads the rolloff back. Registering the slug again, or the
  game's own `register_entry` for it, replaces every option (back to the default rolloff when
  none is given). The rolloff is not a catalog field, so it is not written to
  `audio_center.toml`.
- **Inspecting registrations.** `session.sound_registrations()` lists every sound the session
  registered, one `SoundRegistration` per slug in the order of first registration: `slug`,
  `options`, `frames`, `channels` (as stored: 1 for a stereo clip whose two channels are
  identical), `sample_rate`, `duration_secs` and `queued` (true until an
  audio sync, or a `LevelManager` at the end of its tick, takes it); `sound_registration(slug)`
  finds one. No `AudioCenter` is needed, so a test can check a game's sounds right after
  `on_level_loaded`. The list (no samples) survives `replace_world`, `LevelManager` level loads,
  reloads, respawns and checkpoint restores. A session the game builds itself with
  `GameSession::new` starts with an empty list while the Audio Center still holds the earlier
  sounds; their hearing range then falls back to the default rolloff until they are registered
  again.
- **Loops must meet at their ends.** What loops is decided by how a clip is played, not by its
  `looping` flag: an emitter, the ambience bed and a music stem always loop, whatever the flag
  says, and a one-shot (`play_sfx_at`, `play_sound_event*`, palette sounds, stingers) never does,
  so a clip registered with `looping = true` and played with `play_sfx_at` plays once. (The flag
  only decides which clips an actor's `audio_asset` turns into an emitter when the palette sets
  `actor_emitters = true`, and is written to the catalog.) A looping play reaches the clip's last
  frame and then its first, with no crossfade and no gap; the interpolator reads across that
  seam as if the clip were a circle. So
  the two ends must fit: the same value and the same slope, which for a synthesized tone means a
  whole number of cycles in the clip (the 55 Hz purr above lasts 0.4 s = 22 cycles; at 0.41 s it
  would click on every pass). For a recording, make the loop with
  `manifold_audio::make_seamless_loop(&clip, &AudioLoopOptions::default())`, which picks the
  steadiest stretch and crossfades its seam, or with `manifold audio loop <in.wav|.ogg>`. A
  one-shot is different: past its last frame it holds that frame until the voice ends, so end it
  at (or fade it to) zero.
- **Sample rate.** Any rate from 8000 Hz works, mono or stereo, and each clip is resampled as it
  plays (*Resampling* above), so nothing has to match the device. The device rate is usually
  44100 or 48000 Hz (headless engines, `AudioEngine::silent`, run at 44100). Use 44100 or
  48000 Hz for recordings; a lower rate saves memory and only costs the highs above half of it,
  so 22050 Hz is enough for rumbles, drones and synthesized tones below about 8 kHz (the built-in
  music is 22050 Hz). `AudioClip::from_mono` stores the samples once (a mono clip, *Mono and
  stereo clips* above) and raises a rate below 8000 to 8000, as does
  `AudioClip::from_stereo(left, right, rate)` (the shorter side sets the length).
- **Level.** What reaches the speakers from one sound is `sample x entry gain x the gain you
  play it at x distance attenuation x bus volume x pan law`, summed with everything else and
  then put through the output limiter (*Levels, headroom and the output limiter* below, with a
  table). A registered sound's entry gain is 1 unless its options set another
  (`SoundOptions::with_gain`), while the built-in catalog entries have gains of
  0.55 to 0.95 (`default_gain` in `audio_center.toml`), so a clip of yours normalised to full scale
  and played at gain 1 is louder than any built-in clip can be. Keep the peak of a clip times the
  gain you play it at near 0.5 (-6 dBFS); sounds that overlap themselves (growls, impacts,
  crowds) want less.
- **Embedding recordings.** A game that ships its sounds inside the executable decodes them from
  memory, with no file and no catalog entry:

  ```rust
  use manifold_audio::AudioBus;
  let growl = manifold_audio::decode_ogg(include_bytes!("../assets/growl.ogg"))?;   // or decode_wav
  game.session_mut().register_sound("growl", growl, AudioBus::Sfx, false);
  ```

  Both return `Result<AudioClip, String>`. `decode_ogg` reads Ogg Vorbis only; `decode_wav` reads
  integer PCM at 8, 16, 24 and 32 bits and float at 32 and 64 bits (channels beyond the first two
  are dropped). Either decodes the whole file at once on the thread that calls it, so do it at
  start-up or in `on_level_loaded`, not in a frame that must be on time: `decode_wav` took 15 to
  25 ms for one minute of 16-bit stereo at 44.1 kHz (10 MB) on the development machine in a `dev`
  build; `decode_ogg` has not been timed on a whole file (the repository's Ogg Vorbis files are
  short test fixtures) and does far more work per sample, so measure it with your own files.
  Nothing is streamed from disk: a decoded clip stays in memory as `f32` samples, 8 bytes per
  frame in stereo and 4 in mono (21 MB for a minute of stereo at 44.1 kHz, half that at
  22.05 kHz or in mono, whatever the size of the compressed file), for as long as it is
  registered, shared between all voices that play it. A long Ogg Vorbis bed can be registered
  compressed instead (`VorbisClip::from_ogg` and `register_compressed_sound`, *Long beds kept
  compressed* above), at about the file's size. `include_bytes!` also keeps the compressed bytes
  in the executable; files under `assets/audio/` (section 1) are decoded the same way at engine
  start, except Ogg Vorbis files of 10 s or more, which are kept compressed.
- **How long it lasts.** The Audio Center outlives sessions: a registered sound stays across level
  loads, checkpoints, respawns and `GameSession::replace_world` (registrations are not part of
  checkpoints; `replace_world` carries the sounds still queued into the new session, so
  registering before or after the swap in the same frame both work). Registering the same slug
  again (for example in `on_level_loaded`) replaces it without a new id. With a `LevelManager`, a
  level change made through `process_events` (exits, `queued_load_level`, respawns) keeps the
  sounds registered that frame; calling `load_level` / `load_next_level` / `load_prev_level` /
  `reload_current_level` / `restore_checkpoint` / `respawn` directly in the same frame, before the
  sync, drops them, so register in `on_level_loaded`. If the audio lock is poisoned
  (`AudioEngine::with_center` returns `None`) the registration is dropped like every other request
  of that sync.
- **Replacing.** A registered sound replaces a built-in or file clip of the same slug (files are
  loaded only when the engine starts, before any session registers), and nothing the engine does
  replaces it afterwards. The game's own `AudioCenter::register_clip` or `load_clip_file` on its
  id, or `register_entry` on its slug, do; `AudioCenter::apply_catalog` clears every entry and so
  drops every registered sound (register again after it).
- **Palette and score files.** They are checked when they are loaded (at engine start), so a
  `palette.toml` or `score.toml` that names a sound registered later fails its check (reported in
  `load_errors()`, and the file is not used). To use one, load the file again after the sound is
  registered: `AudioCenter::load_palette_toml` (palette) or `AudioCenter::load_score_toml`
  (score) through `AudioEngine::with_center`.
- **Checking them with the CLI tools.** `manifold audio` hosts no game code, so it cannot run
  `register_sound` itself; the game writes its sounds out instead. Run the game binary with
  `--export-audio <dir>` (`cargo run -- --export-audio out/game_audio`): without a window or GPU
  it builds the game, syncs the audio, runs 4 frames (`manifold_app::EXPORT_AUDIO_FRAMES`) with
  no input, writes every sound registered by then to `<dir>/registered_sounds/` (one 32-bit
  float WAV per sound, sample for sample, at the clip's own rate and channel count, plus
  `sounds.toml` with slug, file, bus, looping, gain, pitch variation and rolloff), prints the
  list and exits. Then, from the engine's root, `manifold audio list --dir games/<slug>/assets
  --dir assets --dir games/<slug>/out/game_audio` (the game's own folder, the engine's, the
  export) lists them next to the game's files (path `registered_sounds/<slug>.wav`), and
  `preview <slug>`, `validate`,
  `score` and `timeline` take the same `--dir`s, so a palette or score in `assets/audio/` that
  names a sound made in code validates. Any Audio Center that loads a folder with
  `registered_sounds/sounds.toml` (`AudioCenter::load_from_dirs`, a game run with `--assets` on
  that folder too) registers those sounds again as `register_sound_with` does, an earlier
  folder's sound of a slug winning, and does not change the catalog otherwise; the WAV files are
  outside `audio/` and `music/`, so they are not also loaded as dropped files. A sound the game
  registers later (on a level change, on demand) is exported by the game itself:
  `manifold_app::export_game_audio(&mut game, frames, dir)` from a test or a mode of the game, or
  `audio.with_center(|ac| ac.export_sounds(dir, ExportSounds::InMemory))` once it is registered
  (`ExportSounds::All` also writes file-backed and built-in sounds). An export replaces
  `sounds.toml`; WAV files of sounds no longer exported stay in the folder, unused. Category and
  description are not exported. `AudioCenter::describe_catalog()` returns the table `list`
  prints, for a game to print for its own Audio Center.

### The luminaire hum

The mixer can synthesize a mains hum on the ambience bus: 60, 120 and 240 Hz sines, the sound of
a fluorescent ballast. It used to play under every game (louder indoors) with no way to turn it
off; it is now **off unless the game asks for it**, per session:

```rust
use manifold_gameplay::AmbientHum;

fn on_level_loaded(&mut self) {
    self.session_mut().audio.ambient_hum = AmbientHum::Auto;   // or AmbientHum::Level(0.02)
}
```

| `session.audio.ambient_hum` | Hum gain |
|---|---|
| `AmbientHum::Off` (default) | 0: none |
| `AmbientHum::Auto` | what the engine used to play: 0.012 in a level with a sky, 0.045 in one without |
| `AmbientHum::Level(g)` | `g`, limited to `0..=0.2` (not finite: none) |

The window app reads `session.ambient_hum_gain()` every frame, paused or not, and passes it to
`AudioEngine::set_ambient_hum`; a game with its own loop does the same, or leaves the hum off.
`GameSession::replace_world` keeps the switch, and a checkpoint saves it: a restore puts it back
as it was when the checkpoint was taken. A level loaded by a `LevelManager` is a new session with
the hum off, and its entry checkpoint is taken as it loads, before `on_level_loaded` runs, so a
respawn or restore to that checkpoint turns the hum off again. `on_level_loaded` runs after every
load, respawn and restore, so a managed game that sets the hum there, as above, keeps it. The
hum is a plain tone under the mix, not a clip: for a hum that belongs to a place,
play the `ambient_fluorescent_hum` ambience (a level's `ambience_track`) or put it on an emitter.
An `AudioCenter` you make yourself (`AudioCenter::new`, `builtin_starter`, `load_from_dirs`) has
`ambient_hum_gain` 0, so its offline renders hold only what you play.

### Levels, headroom and the output limiter

Every output sample is the sum of the buses put through a limiter, per channel and per sample.
The default limiter is `tanh`: it never clips and has no corner, but it is never transparent
either, and it squeezes hardest where a dense mix lives.

| Summed mix | `Tanh` (default) | `Knee` | `Clip` |
|---|---|---|---|
| 0.25 (-12 dBFS) | 0.245 (-0.2 dB) | 0.25 | 0.25 |
| 0.5 (-6 dBFS) | 0.462 (-0.7 dB) | 0.5 | 0.5 |
| 0.707 (-3 dBFS) | 0.609 (-1.3 dB) | 0.707 | 0.707 |
| 1.0 (full scale) | 0.762 (-2.4 dB) | 0.928 | 1.0 |
| 2.0 | 0.964 (-6.3 dB) | 1.000 | 1.0 (clipped) |

What goes into that sum from one voice is `sample x entry gain x play gain x distance attenuation
x bus x pan`:

- **Bus volumes** (defaults, also the Audio Center sliders): master 0.82, music 0.62, ambience
  0.55, sfx 0.88, ui 0.85. A sound effect is scaled by master x sfx = 0.72, music by 0.51, an
  ambience bed by 0.45.
- **Pan law**: equal power. A centred voice or emitter gets `sqrt(0.5)` = 0.707 on each side, one
  panned hard to a side 1.0 there and 0 on the other. Music and ambience decks and score
  stingers are not panned (1.0 on both sides).
- **Distance**: `1 / (1 + 0.35 d^2)` for `d` cells (1.0 at the listener, 0.74 one cell away),
  unless the sound has a rolloff of its own (a palette `rolloff`, `SoundOptions::with_rolloff`).

So a full-scale clip at gain 1 with every bus at 1.0, centred and at the listener, sums to 0.707
per side and leaves the default limiter at 0.61, 1.3 dB low; with the default bus volumes it sums
to 0.51 and leaves at 0.47. Four such sounds at once sum to 2.0 and leave at 0.97: they are not
four times as loud, they are squashed. To keep a dense layer intact, keep what it sums to under
about 0.5, by playing its sounds quieter or by limiting how many play (`max_voices` in the
palette, section 3).

The limiter is the game's choice, set once on the Audio Center (it outlives sessions):

```rust
use manifold_audio::OutputLimiter;

audio.with_center(|ac| ac.set_limiter(OutputLimiter::Knee));
```

- `OutputLimiter::Tanh`: the default, as described.
- `OutputLimiter::Knee`: unchanged up to `LIMITER_KNEE` (0.7, about -3 dBFS), then
  `0.7 + 0.3 * tanh((|x| - 0.7) / 0.3)`: smooth at the knee, never above 1. The mix below the
  knee is exactly what was summed.
- `OutputLimiter::Clip`: a hard clamp to `-1..=1`: unchanged below full scale, distorted above.

None of the three has attack or release (each sample is shaped on its own), so none pumps and
none looks ahead. `ac.limiter()` and `inspect().limiter` read the choice back, and offline
renders (`render_offline_wav`, previews, timelines) use the center's limiter.

## 5. Verify without speakers

```bash
cargo run -p manifold-cli -- audio validate          # exit 1 on any error (names, clips, stems, tempo, rules)
cargo run -p manifold-cli -- audio score             # the resolved state machine and palette
cargo run -p manifold-cli -- audio timeline out/hunt.toml --out out/hunt.wav
# sounds the game registers from code: export them from the game binary (run in games/<slug>),
# then, from the engine's root, name the game's folder, the engine's and the export
cargo run -- --export-audio out/game_audio
cargo run -p manifold-cli -- audio validate --dir games/<slug>/assets --dir assets --dir games/<slug>/out/game_audio
```

`validate` checks load errors, clips used by the score, palette, stingers and bridges that have
no decoded audio, stems of one state with different lengths, tempo and metre ranges, loops that
are not whole bars (warning), beat / bar sync from states without tempo (warning), a game score
that never plays `@level` (warning), every level's `music_track` / `ambience_track`, every audio
rule action in levels and NPC dialogue choices, and `[levels.<id>]` ids against the playlist.
Unknown names are errors that list the valid ones ("did you mean").

`manifold audio init-score` checks both files before writing either, so a refusal writes nothing.
The score printout and validate give the metre as "N beats per bar" (the score has no beat unit).

`out/hunt.toml`, a timeline (keys: `seconds`, `sample_rate`, `hum`, `ambience`, and `[[cue]]`
entries with `at`, `state`, `state_now`, `fade`, `params`, `stinger`, `event`, `music`,
`stop_music`, `level`; a `fade` or `stop_music` fade outside 0..60 s is an error). `hum = true`
adds the luminaire hum (section 4) to the render, at the center's `ambient_hum_gain` or at 0.04
(`TIMELINE_HUM_GAIN`) when that is 0, as it is for the CLI; the default `hum = false` leaves it
out. `AudioCenter::render_timeline` puts the center's `ambient_hum_gain` back when it returns:

```toml
seconds = 30.0
[[cue]]
at = 0.0
state_now = "explore"
[[cue]]
at = 6.0
params = { threat = 0.8 }       # the auto rule takes the music to the hunt on the next bar
[[cue]]
at = 12.0
params = { intensity = 0.8 }    # the drums come in
[[cue]]
at = 20.0
stinger = "spotted"
[[cue]]
at = 24.0
params = { threat = 0.0 }       # back to explore at the end of the hunt loop
```

The command prints the frame of every transition (a bar-synced switch lands exactly on the bar),
peak, RMS per second and a click count (sample steps above 0.25); the WAV is identical on every
run. `AudioCenter::inspect()` (in a game: `audio.with_center(|ac| ac.inspect())`) shows the
current and requested state, the pending transition, layer gains and parameter values.

Offline renders hold only what was played. `AudioCenter::render_offline_wav(secs)` renders the
center as it is and moves it on by that time; a center that plays nothing renders digital
silence. `manifold audio preview <slug>` and `AudioCenter::preview_wav(slug, secs)` render one
asset alone, on a private copy of the center: the center's own music, ambience, voices, clock and
hum gain are the same after the call as before it (`render_preview_wav` is the older name of the
same call).

## 6. How it runs, and limits

- Transitions are scheduled in output frames: a request computes on the game thread the frame of
  the next beat, bar or loop end and stores a fully built deck track; the audio callback swaps it
  in on that exact frame. The callback never parses, reads files, formats strings or looks up
  names (states, clips and parameters are indices; stems live in fixed arrays). It allocates
  nothing for decoded clips; a clip kept compressed is decoded there, a block at a time, which
  allocates and takes time (*Long beds kept compressed*, section 4).
- Limits: 8 stems per state, 8 curve points, 8 pending stingers, 16 emitters playing at once.
- Not available yet: an `[[emitters]]` blueprint section (use `add_audio_emitter`, or actor
  `audio_asset` with `actor_emitters = true`), emitter height, per-level overrides outside
  `[levels.<id>]`, a partial `audio_center.toml` that only adds entries (across several assets
  folders the catalogs are merged, section 1), pitch for built-in engine cues (footsteps,
  alerts), for UI sounds and for music, and Doppler; a steeper (longer-kernel) resampler and a
  windowed-sinc read for steps below 1, conversion to the device rate at load time, streaming
  of long files from disk (every clip is held in memory: decoded, or as Ogg Vorbis packets,
  section 4, *Long beds kept compressed*), and a limiter with attack, release or look-ahead
  (section 4).
- **Verification status**: the score, palette and emitter behaviour is tested by deterministic
  offline renders and numeric checks (sample-exact transition frames, crossfade continuity, stem
  phase and gain, parameter smoothing, low-pass and gain routes, palette choices and limits; the
  stock score makes the same music decisions, frame for frame, as the earlier engine's logic run
  through the same mixer). The resampler and the `Knee` and `Clip` limiters are checked the same
  way (error and alias level against the ideal signal, curve shape). It has not been checked by
  ear, and the live output-device path has been exercised only through the same mixer offline.
