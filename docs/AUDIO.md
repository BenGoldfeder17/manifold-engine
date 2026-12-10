# Music and Sound Design for Your Game (Audio Center)

The Audio Center (`manifold-audio`) plays a game's music as a **score** (states, stems, quantized
transitions, stingers, bindings, parameters, mix routes) and its sound effects through a **sound
palette** (re-skinned engine sounds, variation, voice limits). Both are declared in TOML, checked
strictly, driven from Rust or from blueprint rules, and verified headlessly with
`manifold audio validate` and deterministic offline renders. Without `score.toml` and
`palette.toml` the engine sounds exactly as before: the built-in stock score reproduces the old
exploration / chase music sample for sample.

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

An entry in `audio/audio_center.toml` still overrides bus, gain and id (note that an
`audio_center.toml` replaces the whole built-in catalog, as before). A dropped file replaces a
catalog clip whose file is missing; two files with the same stem, or a catalog clip with neither a
file nor synthesized audio, are load errors. A file that does not decode is reported
(`manifold audio list`, `manifold audio validate`), never replaced by a beep. Stems of one state
must have the same length (validate checks it).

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
  engine feeds the built-ins every frame: `threat` (the engine's chase threat), `health` (0..1),
  `speed` (cells/s), `in_water` (0/1), `combat` (1 after firing, kills, explosions, being caught
  or losing health, falling to 0 over 6 s) and `level_time` (seconds). With local guests,
  `health`, `speed` and `in_water` are player 0's. Declare your own in `[parameters.<name>]`.
- **Stingers** (`[stingers.<name>]`: `clip`, `sync`, `gain`, `duck`) play on the music bus over
  the music, at most 8 pending at a time.
- **Bindings** (`[[bindings]]`) react to `zone`, `near_npc`, `near_npc_role`, `near_npc_faction`,
  `near_actor`, `near_actor_tag` (with `radius` in cells, measured as path distance through
  portals) or a game `event` (with an optional `id`), and set a `state` (with `priority`), fire a
  `stinger` / `exit_stinger`, set a parameter (`set_param`, `value`) or drive one by closeness
  (`proximity_param`: 1 at the target, 0 at the radius). Event names are the snake_case game
  events (`manifold_audio::GAME_EVENT_SOUND_NAMES`, e.g. `player_caught`, `npc_defeated`, and
  `player_down` with `id` = the local player's index). An empty target or `id` is an error, and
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
name (`npc_defeated`, `weapon_fired`, `explosion`, `player_down`, ...;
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
// In ManifoldGame::on_tick or before_step; nothing here touches the audio thread.
let s = game.session_mut();
s.set_audio_param("intensity", hunters_close as f32 / 3.0);
if alarm_raised { s.request_music_state("hunt"); }         // waits for the bar, bridge, then hunt
s.fire_stinger("spotted");                                  // on the next beat, ducks the music
s.play_sound_event("radio_static", 0.8);                    // a palette sound, centred
s.play_sound_event_at(cell, [0.5, 0.5, 0.4], "radio_static", 1.0); // through portals
s.add_audio_emitter(AudioEmitterDef {                       // a looping radio in the world
    id: "lobby_radio".into(), cell, pos: [0.5, 0.5, 0.4],
    sound: "hvac_loop".into(), gain: 0.8, radius: 6.0,
});
let health_param = s.audio_param("health");                 // read without the audio lock
```

`sync_audio` (called by default, by `ManagedGame` and by the templates) applies all of it every
frame and feeds the built-in parameters. `set_music_state_now(state, fade)` switches at once
(the fade is clamped to 0..60 s, `MAX_FADE_SECS`; a fade that is not a finite number is a cut);
`remove_audio_emitter(id)` fades an emitter out. Emitters are heard through portals with the same
attenuation as other positional sounds (their height is ignored, hearing is planar). At most 16
play at once: an emitter out of earshot gives up its slot once it has faded to silence and,
heard again, continues where its loop would be; with all 16 slots taken, a newcomer louder than
the quietest playing emitter makes that one fade out (30 ms) and takes its slot, a quieter one
waits. Re-adding an id with the same sound keeps the loop position; with another sound the old
one fades out and the new one starts from its beginning.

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

## 5. Verify without speakers

```bash
cargo run -p manifold-cli -- audio validate          # exit 1 on any error (names, clips, stems, tempo, rules)
cargo run -p manifold-cli -- audio score             # the resolved state machine and palette
cargo run -p manifold-cli -- audio timeline out/hunt.toml --out out/hunt.wav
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
`stop_music`, `level`; a `fade` or `stop_music` fade outside 0..60 s is an error):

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

## 6. How it runs, and limits

- Transitions are scheduled in output frames: a request computes on the game thread the frame of
  the next beat, bar or loop end and stores a fully built deck track; the audio callback swaps it
  in on that exact frame. The callback never parses, reads files, formats strings or looks up
  names (states, clips and parameters are indices; stems live in fixed arrays).
- Limits: 8 stems per state, 8 curve points, 8 pending stingers, 16 emitters playing at once.
- Not available yet: an `[[emitters]]` blueprint section (use `add_audio_emitter`, or actor
  `audio_asset` with `actor_emitters = true`), emitter height, per-level overrides outside
  `[levels.<id>]`, and a partial `audio_center.toml` that only adds entries.
- **Verification status**: the score, palette and emitter behaviour is tested by deterministic
  offline renders and numeric checks (sample-exact transition frames, crossfade continuity, stem
  phase and gain, parameter smoothing, low-pass and gain routes, palette choices and limits; the
  stock music renders bit-identically to the earlier engine). It has not been checked by ear, and
  the live output-device path has been exercised only through the same mixer offline.
