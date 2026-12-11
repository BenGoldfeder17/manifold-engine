//! Review fixes of the score, palette and emitters: each test reproduces a reviewed defect on
//! the rendered audio or the public state.

use manifold_audio::{AudioAssetEntry, AudioBus, AudioCenter, AudioClip};

const SR: u32 = 8_000;

fn entry(clip_id: u16, slug: &str, bus: AudioBus) -> AudioAssetEntry {
    AudioAssetEntry {
        clip_id,
        id: slug.into(),
        bus,
        category: "test".into(),
        path: String::new(),
        default_gain: 1.0,
        looping: true,
        pitch_variance: 0.0,
        ref_distance: 0.0,
        duration_secs: 1.0,
        description: String::new(),
    }
}

/// An Audio Center at 8 kHz with unit bus volumes, no hum and these clips (4 s = two 4/4 bars
/// at 120 bpm unless noted): `ramp_up` (sample i = 0.5 i / n) and `ramp_down` (= -0.5 i / n),
/// so the level tells the play position; `dc` (0.25); `dc_other` (0.125); `blip_a/b/c`
/// (50 frames of 0.1 / 0.2 / 0.3, sfx bus); `loop_a` / `loop_b` (1 s of 0.2 / -0.2, sfx bus).
fn center() -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.0;
    for b in AudioBus::ALL {
        ac.set_bus_volume(b, 1.0);
    }
    let n = 4 * SR as usize;
    let clips: Vec<(&str, Vec<f32>, AudioBus)> = vec![
        ("ramp_up", (0..n).map(|i| 0.5 * i as f32 / n as f32).collect(), AudioBus::Music),
        ("ramp_down", (0..n).map(|i| -0.5 * i as f32 / n as f32).collect(), AudioBus::Music),
        ("dc", vec![0.25; n], AudioBus::Music),
        ("dc_other", vec![0.125; n], AudioBus::Music),
        ("blip_a", vec![0.1; 50], AudioBus::Sfx),
        ("blip_b", vec![0.2; 50], AudioBus::Sfx),
        ("blip_c", vec![0.3; 50], AudioBus::Sfx),
        ("loop_a", vec![0.2; SR as usize], AudioBus::Sfx),
        ("loop_b", vec![-0.2; SR as usize], AudioBus::Sfx),
    ];
    for (i, (slug, pcm, bus)) in clips.into_iter().enumerate() {
        let id = 900 + i as u16;
        ac.register_clip(id, AudioClip::from_mono(pcm, SR));
        ac.register_entry(entry(id, slug, bus));
    }
    ac
}

/// Left channel of `frames` rendered frames.
fn render(ac: &mut AudioCenter, frames: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * 2];
    ac.render_stereo(&mut out);
    out.as_chunks::<2>().0.iter().map(|f| f[0]).collect()
}

// ---------------------------------------------------------------------------------------------
// Finding 1: `entry = "same_position"` takes the play position at the switch, not the request.

#[test]
fn same_position_entry_uses_the_play_position_of_the_switch_frame() {
    let mut ac = center();
    ac.load_score_toml(
        r#"
[tracks.ramp_up]
bpm = 120
[tracks.ramp_down]
bpm = 120
[states.a]
track = "ramp_up"
[states.b]
track = "ramp_down"
[score]
initial_state = "a"
[[transitions]]
sync = "bar"
fade = 0.0
entry = "same_position"
"#,
        "test",
    )
    .unwrap();
    render(&mut ac, 5_000);
    ac.request_music_state("b").unwrap();
    assert_eq!(ac.pending_music_transition(), Some((16_000, "b".to_string())));
    let out = render(&mut ac, 12_000); // frames 5000..17000
    // At frame 16000 `b` must play its own position 16000 (level -0.25), as if it had been
    // running from the start; from the request's position 5000 it would be -0.078.
    let want = (-0.5f32 * 16_000.0 / 32_000.0).tanh();
    let got = out[16_000 - 5_000];
    assert!((got - want).abs() < 1e-4, "b enters at {got}, same position gives {want}");
    // and it keeps running on the bar grid: the next frame is one sample further.
    let next = (-0.5f32 * 16_001.0 / 32_000.0).tanh();
    assert!((out[16_001 - 5_000] - next).abs() < 1e-4);
}

#[test]
fn same_position_entry_after_a_bridge_continues_the_music_time() {
    let mut ac = center();
    ac.register_clip(990, AudioClip::from_mono(vec![0.0; 4_000], SR)); // a silent half-second bridge
    ac.register_entry(entry(990, "bridge", AudioBus::Music));
    ac.load_score_toml(
        r#"
[tracks.ramp_up]
bpm = 120
[tracks.ramp_down]
bpm = 120
[states.a]
track = "ramp_up"
[states.b]
track = "ramp_down"
[score]
initial_state = "a"
[[transitions]]
sync = "bar"
fade = 0.0
entry = "same_position"
bridge = "bridge"
"#,
        "test",
    )
    .unwrap();
    render(&mut ac, 5_000);
    ac.request_music_state("b").unwrap();
    // The bridge starts on the bar (16000) and lasts 4000 frames; b starts at 20000 where the
    // music would be had it kept playing: position 20000.
    let out = render(&mut ac, 16_000); // 5000..21000
    assert_eq!(ac.music_transition_log().last(), Some(&(20_000u64, "b".to_string())));
    let want = (-0.5f32 * 20_000.0 / 32_000.0).tanh();
    let got = out[20_000 - 5_000];
    assert!((got - want).abs() < 1e-4, "b enters at {got}, want {want}");
}

// ---------------------------------------------------------------------------------------------
// Finding 2: switching between states that share their clips ramps the gains over the fade.

fn max_step(x: &[f32]) -> f32 {
    x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max)
}

#[test]
fn states_on_the_same_clips_ramp_layer_gains_over_the_transition_fade() {
    let mut ac = center();
    ac.load_score_toml(
        r#"
[states.loud]
layers = [{ clip = "dc", gain = 1.0 }]
[states.quiet]
layers = [{ clip = "dc", gain = 0.2 }]
[score]
initial_state = "loud"
default_fade = 3.0
default_sync = "immediate"
"#,
        "test",
    )
    .unwrap();
    let before = render(&mut ac, 100);
    assert!((before[99] - 0.25f32.tanh()).abs() < 1e-6);
    ac.request_music_state("quiet").unwrap();
    assert_eq!(ac.music_state(), Some("quiet"));
    let out = render(&mut ac, 4 * SR as usize);
    // No jump: a 3 s linear ramp from 0.25 to 0.05 moves 0.2 / 24000 per sample.
    let step = max_step(&[&before[99..], &out[..]].concat());
    assert!(step < 1.0e-4, "gain jumped by {step} in one sample");
    let mid = out[(1.5 * SR as f32) as usize];
    assert!((mid - 0.15f32.tanh()).abs() < 2e-3, "half way through the fade: {mid}");
    assert!((out[out.len() - 1] - 0.05f32.tanh()).abs() < 1e-6, "ends at the new gain");
}

#[test]
fn set_music_state_now_between_states_on_one_track_ramps_the_state_gain() {
    let mut ac = center();
    ac.load_score_toml(
        r#"
[states.soft]
track = "dc"
gain = 0.4
[states.full]
track = "dc"
gain = 1.0
[score]
initial_state = "soft"
"#,
        "test",
    )
    .unwrap();
    let before = render(&mut ac, 100);
    assert!((before[99] - 0.1f32.tanh()).abs() < 1e-6);
    ac.set_music_state_now("full", 2.0).unwrap();
    let out = render(&mut ac, 3 * SR as usize);
    let step = max_step(&[&before[99..], &out[..]].concat());
    assert!(step < 1.0e-4, "gain jumped by {step} in one sample");
    let mid = out[SR as usize];
    assert!((mid - 0.175f32.tanh()).abs() < 2e-3, "half way through the 2 s fade: {mid}");
    assert!((out[out.len() - 1] - 0.25f32.tanh()).abs() < 1e-6);
    // A zero fade still glides over the 20 ms declick slew instead of stepping.
    ac.set_music_state_now("soft", 0.0).unwrap();
    let out2 = render(&mut ac, 400);
    let step = max_step(&[&out[out.len() - 1..], &out2[..]].concat());
    assert!(step < 0.01, "zero-fade gain change stepped by {step}");
    assert!((out2[399] - 0.1f32.tanh()).abs() < 1e-6);
}

// ---------------------------------------------------------------------------------------------
// Finding 6: a non-finite fade completes (as a cut) and timelines reject one.

const TWO_DC_STATES: &str = r#"
[states.a]
track = "dc"
[states.b]
track = "dc_other"
[score]
initial_state = "a"
"#;

#[test]
fn a_non_finite_fade_switches_at_once_and_the_reported_state_is_heard() {
    for fade in [f32::INFINITY, f32::NAN, f32::NEG_INFINITY] {
        let mut ac = center();
        ac.load_score_toml(TWO_DC_STATES, "test").unwrap();
        render(&mut ac, 100);
        ac.set_music_state_now("b", fade).unwrap();
        let out = render(&mut ac, 2 * SR as usize);
        assert_eq!(ac.music_state(), Some("b"));
        assert!(out.iter().all(|s| s.is_finite()), "fade {fade}: output stays finite");
        assert!(
            (out[out.len() - 1] - 0.125f32.tanh()).abs() < 1e-6,
            "fade {fade}: after 2 s only b is heard, got {}",
            out[out.len() - 1]
        );
    }
    // A finite fade above the limit is clamped to 60 s, so it ends.
    let mut ac = center();
    ac.load_score_toml(TWO_DC_STATES, "test").unwrap();
    ac.set_music_state_now("b", 1.0e30).unwrap();
    render(&mut ac, 61 * SR as usize);
    let out = render(&mut ac, 10);
    assert!((out[9] - 0.125f32.tanh()).abs() < 1e-6, "a clamped fade completes: {}", out[9]);
}

#[test]
fn timeline_fades_must_be_finite_and_in_range() {
    use manifold_audio::TimelineFile;
    for bad in [
        "fade = inf",
        "fade = nan",
        "fade = -1.0",
        "fade = 61.0",
        "stop_music = inf",
        "stop_music = -0.5",
    ] {
        let raw = format!("seconds = 1.0\n[[cue]]\nat = 0.0\nstate_now = \"a\"\n{bad}\n");
        let e = TimelineFile::from_toml_str(&raw).expect_err(bad);
        assert!(e.contains("0..60"), "{bad}: {e}");
    }
    assert!(TimelineFile::from_toml_str("seconds = 1.0\n[[cue]]\nat = 0.0\nstate_now = \"a\"\nfade = 2.5\n").is_ok());
}

// ---------------------------------------------------------------------------------------------
// Finding 11: installing a score clears the transition log; stop_music and a level load drop
// quantized stingers that have not started yet.

#[test]
fn installing_a_score_starts_a_new_transition_log() {
    let mut ac = center();
    ac.load_score_toml(TWO_DC_STATES, "first").unwrap();
    render(&mut ac, 1_000);
    ac.set_music_state_now("b", 0.0).unwrap();
    render(&mut ac, 1_000);
    // In the second score `x` sorts first: an old entry for index 0 would be named `x`.
    ac.load_score_toml(
        "[states.x]\ntrack = \"dc\"\n[states.y]\ntrack = \"dc_other\"\n[score]\ninitial_state = \"y\"\n",
        "second",
    )
    .unwrap();
    let log = ac.music_transition_log();
    assert!(!log.iter().any(|(_, s)| s == "x" || s == "a"), "entries of the old score remain: {log:?}");
    assert_eq!(log.last().map(|(_, s)| s.as_str()), Some("y"));
}

const STINGER_SCORE: &str = r#"
[tracks.dc]
bpm = 120
[states.a]
track = "dc"
[stingers.hit]
clip = "blip_a"
sync = "bar"
[score]
initial_state = "a"
"#;

#[test]
fn stop_music_and_a_level_load_drop_waiting_stingers() {
    for how in ["stop_music", "level"] {
        let mut ac = center();
        ac.load_score_toml(STINGER_SCORE, "test").unwrap();
        render(&mut ac, 5_000);
        ac.fire_stinger("hit").unwrap();
        assert_eq!(ac.inspect().active_voices, 0, "the stinger waits for the bar at 16000");
        match how {
            "stop_music" => ac.stop_music(0.0),
            _ => ac.on_level_loaded("next_level"),
        }
        let out = render(&mut ac, 12_000); // frames 5000..17000
        let (before, at) = (out[15_990 - 5_000], out[16_010 - 5_000]);
        assert!((at - before).abs() < 1e-6, "{how}: the old stinger still played on the bar ({before} -> {at})");
    }
}

// ---------------------------------------------------------------------------------------------
// Findings 4 and 5: emitters out of earshot give up their slots; a louder new emitter takes the
// quietest one's slot; re-adding an id with another sound replaces the sound.

use manifold_audio::{EmitterFrame, MAX_EMITTERS};

fn em(id: &str, sound: &str, gain: f32) -> EmitterFrame {
    EmitterFrame { id: id.into(), sound: sound.into(), gain, pan: 0.0, ..EmitterFrame::default() }
}

/// One game frame: update the emitters, then render 1/60 s.
fn frame(ac: &mut AudioCenter, frames: &[EmitterFrame]) -> Vec<f32> {
    ac.update_emitters(frames);
    render(ac, SR as usize / 60)
}

fn heard(ac: &AudioCenter) -> Vec<String> {
    ac.emitter_status().into_iter().map(|(id, _, _)| id).collect()
}

#[test]
fn emitters_out_of_earshot_free_their_slots() {
    let mut ac = center();
    // 20 emitters along a corridor; the player first hears the first 16.
    let walk = |near: &dyn Fn(usize) -> bool| -> Vec<EmitterFrame> {
        (0..20).map(|i| em(&format!("e{i}"), "loop_a", if near(i) { 0.5 } else { 0.0 })).collect()
    };
    for _ in 0..10 {
        frame(&mut ac, &walk(&|i| i < MAX_EMITTERS));
    }
    assert_eq!(heard(&ac).len(), MAX_EMITTERS);
    // Then walks past them and stands next to the 19th.
    for _ in 0..60 {
        frame(&mut ac, &walk(&|i| i == 19));
    }
    let h = heard(&ac);
    assert!(h.contains(&"e19".to_string()), "the emitter next to the player is not heard: {h:?}");
}

#[test]
fn a_louder_new_emitter_takes_the_quietest_slot() {
    let mut ac = center();
    let all = |with_new: bool| -> Vec<EmitterFrame> {
        let mut v: Vec<EmitterFrame> =
            (0..MAX_EMITTERS).map(|i| em(&format!("e{i}"), "loop_a", 0.05 + 0.01 * i as f32)).collect();
        if with_new {
            v.push(em("quiet_new", "loop_a", 0.01));
            v.push(em("loud_new", "loop_a", 0.9));
        }
        v
    };
    for _ in 0..10 {
        frame(&mut ac, &all(false));
    }
    for _ in 0..60 {
        frame(&mut ac, &all(true));
    }
    let h = heard(&ac);
    assert_eq!(h.len(), MAX_EMITTERS);
    assert!(h.contains(&"loud_new".to_string()), "{h:?}");
    assert!(!h.contains(&"e0".to_string()), "the quietest emitter yields its slot: {h:?}");
    assert!(!h.contains(&"quiet_new".to_string()), "a quieter newcomer does not: {h:?}");
}

#[test]
fn an_emitter_back_in_earshot_continues_its_loop() {
    let mut ac = center();
    let r = |g: f32| vec![em("r", "ramp_up", g)];
    // 1 s audible, 1 s out of earshot (its slot is freed), then back.
    for _ in 0..60 {
        frame(&mut ac, &r(1.0));
    }
    for _ in 0..60 {
        frame(&mut ac, &r(0.0));
    }
    assert!(heard(&ac).is_empty(), "silent and out of earshot: slot freed");
    let mut out = Vec::new();
    for _ in 0..30 {
        out = frame(&mut ac, &r(1.0));
    }
    // 150 game frames of 133 output frames: the loop is at 19950 frames (of 32000), as if it
    // had played all along, not at 30 * 133 = 3990.
    let pos = 150.0 * (SR as f32 / 60.0).floor();
    let want = 0.5 * (pos - 1.0) / 32_000.0 * 0.5f32.sqrt();
    let got = out[out.len() - 1].atanh();
    assert!((got - want).abs() < 2e-3, "level {got}, loop position level {want}");
}

#[test]
fn re_adding_an_emitter_id_with_another_sound_replaces_the_sound() {
    let mut ac = center();
    for _ in 0..10 {
        frame(&mut ac, &[em("radio", "loop_a", 1.0)]);
    }
    let mut out = Vec::new();
    for _ in 0..30 {
        out = frame(&mut ac, &[em("radio", "loop_b", 1.0)]);
    }
    let status = ac.emitter_status();
    assert_eq!(status.len(), 1, "the old sound has faded out and gone: {status:?}");
    assert_eq!(status[0].1, "loop_b");
    let want = (-0.2 * 0.5f32.sqrt()).tanh();
    assert!((out[out.len() - 1] - want).abs() < 1e-3, "heard {} want {want}", out[out.len() - 1]);
}

// ---------------------------------------------------------------------------------------------
// Finding 7: palette `min_gap` is timed in game time, and random choices do not depend on how
// much audio was rendered between triggers or on which triggers were dropped.

const ZAP: &str = "seed = 11\n[sounds.zap]\nclips = [\"blip_a\", \"blip_b\", \"blip_c\"]\nchoose = \"random\"\n";

/// Fire `zap` at game times `k * step` and report which clip each trigger played (`None` =
/// dropped), rendering `render_frames` between triggers.
fn zap_picks(min_gap: f32, step: f64, render_frames: usize) -> Vec<Option<usize>> {
    let mut ac = center();
    ac.load_palette_toml(&format!("{ZAP}min_gap = {min_gap}\n"), "test").unwrap();
    (0..30)
        .map(|k| {
            ac.set_game_time(k as f64 * step);
            ac.play_event("zap", 1.0);
            let out = render(&mut ac, render_frames);
            let level = out[20].atanh() / 0.5f32.sqrt();
            (level > 0.05).then(|| ((level / 0.1).round() as usize).clamp(1, 3) - 1)
        })
        .collect()
}

#[test]
fn min_gap_is_timed_in_game_time_and_choices_do_not_depend_on_rendering() {
    // The callback rendered 100 or 900 frames (12.5 / 112.5 ms) between footsteps 60 ms of
    // game time apart: the same triggers are dropped and the same clips chosen.
    let a = zap_picks(0.1, 0.06, 100);
    let b = zap_picks(0.1, 0.06, 900);
    assert_eq!(a, b);
    assert!(a.iter().any(Option::is_none) && a.iter().any(Option::is_some), "{a:?}");
    // Dropping a trigger does not shift the later random choices.
    let all = zap_picks(0.0, 0.06, 100);
    for (k, p) in a.iter().enumerate() {
        if let Some(p) = p {
            assert_eq!(Some(*p), all[k], "trigger {k}: {a:?} vs {all:?}");
        }
    }
}

#[test]
fn min_gap_retriggers_play_on_a_center_that_never_renders() {
    // A silent engine never advances the render clock; game time still moves.
    let mut ac = center();
    ac.load_palette_toml(&format!("{ZAP}min_gap = 0.1\n"), "test").unwrap();
    for (t, voices) in [(0.0, 1), (0.05, 1), (0.2, 2), (0.25, 2), (0.4, 3)] {
        ac.set_game_time(t);
        ac.play_event("zap", 1.0);
        assert_eq!(ac.inspect().active_voices, voices, "at {t} s");
    }
}

// ---------------------------------------------------------------------------------------------
// Finding 10: binding targets that can never match are errors at install.

#[test]
fn binding_targets_that_can_never_match_are_rejected() {
    let bind =
        |cond: &str| format!("[stingers.s]\nclip = \"blip_a\"\n[[bindings]]\n{cond}\nradius = 3.0\nstinger = \"s\"\n");
    let mut ac = center();
    let e = ac.load_score_toml(&bind("near_npc_role = \"hostle\""), "test").unwrap_err().join("\n");
    assert!(e.contains("unknown NPC role 'hostle'") && e.contains("did you mean 'hostile'"), "{e}");
    assert!(e.contains("quest_giver") && e.contains("patrol"), "the valid roles are listed: {e}");
    for key in ["near_npc", "near_npc_role", "near_npc_faction", "near_actor", "near_actor_tag"] {
        let e = ac.load_score_toml(&bind(&format!("{key} = \"\"")), "test").unwrap_err().join("\n");
        assert!(e.contains(&format!("`{key}` is empty")), "{key}: {e}");
    }
    let e = ac
        .load_score_toml(
            "[stingers.s]\nclip = \"blip_a\"\n[[bindings]]\nevent = \"quest_started\"\nid = \"\"\nstinger = \"s\"\n",
            "test",
        )
        .unwrap_err()
        .join("\n");
    assert!(e.contains("`id` is empty"), "{e}");
    ac.load_score_toml(&bind("near_npc_role = \"quest_giver\""), "test").unwrap();
}

// ---------------------------------------------------------------------------------------------
// Finding 13: the metre is printed as beats per bar (the score has no beat unit; 6 beats were
// shown as "6/4" even for a 6/8 piece).

#[test]
fn the_score_printout_and_validation_state_beats_per_bar() {
    let mut ac = center();
    ac.load_score_toml("[tracks.dc]\nbpm = 120\nbeats_per_bar = 6\n[states.a]\ntrack = \"dc\"\n", "test").unwrap();
    let text = ac.describe_score();
    assert!(text.contains("6 beats per bar") && !text.contains("6/4"), "{text}");
    let v = ac.validate_content();
    let w = v.warnings.join("\n");
    assert!(w.contains("bars of 6 beats") && !w.contains("6/4"), "{w}");
}
