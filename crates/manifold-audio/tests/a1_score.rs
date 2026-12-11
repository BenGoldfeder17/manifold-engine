//! Parts 2-5: score states, quantized transitions, vertical layers, parameters, mix routes,
//! stingers and bindings, verified on the rendered audio itself.

use manifold_audio::{AudioAssetEntry, AudioBus, AudioCenter, AudioClip, BindingSignal};

const SR: u32 = 8_000;

fn entry(clip_id: u16, slug: &str) -> AudioAssetEntry {
    AudioAssetEntry {
        clip_id,
        id: slug.into(),
        bus: AudioBus::Music,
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

/// An Audio Center at 8 kHz with unit bus volumes, no hum and these test clips:
/// `dc_pos` / `dc_neg` / `dc_third` (4 s of +0.25 / -0.25 / +0.125: two 4/4 bars at 120 bpm),
/// `sine_a` / `sine_b` (220 / 330 Hz, 4 s, 0.2), `stem_lo` / `stem_hi` (identical 110 Hz
/// sines, 4 s, 0.1), `tone_4k` (4 kHz, 4 s, 0.3), `blip` (0.1 s of 0.5) and `bridge` (0.5 s of 0.1).
fn center() -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.0;
    for b in [AudioBus::Master, AudioBus::Music, AudioBus::Sfx, AudioBus::Ui] {
        ac.set_bus_volume(b, 1.0);
    }
    let n = 4 * SR as usize;
    let sine = |hz: f32, amp: f32| -> Vec<f32> {
        (0..n).map(|i| (i as f32 / SR as f32 * hz * std::f32::consts::TAU).sin() * amp).collect()
    };
    let clips: Vec<(&str, Vec<f32>)> = vec![
        ("dc_pos", vec![0.25; n]),
        ("dc_neg", vec![-0.25; n]),
        ("dc_third", vec![0.125; n]),
        ("sine_a", sine(220.0, 0.2)),
        ("sine_b", sine(330.0, 0.2)),
        ("stem_lo", sine(110.0, 0.1)),
        ("stem_hi", sine(110.0, 0.1)),
        ("tone_4k", sine(3_000.0, 0.3)),
        ("blip", vec![0.5; SR as usize / 10]),
        ("bridge", vec![0.1; SR as usize / 2]),
    ];
    for (i, (slug, pcm)) in clips.into_iter().enumerate() {
        let id = 900 + i as u16;
        ac.register_clip(id, AudioClip::from_mono(pcm, SR));
        ac.register_entry(entry(id, slug));
    }
    ac
}

fn render(ac: &mut AudioCenter, frames: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * 2];
    ac.render_stereo(&mut out);
    out.as_chunks::<2>().0.iter().map(|f| f[0]).collect()
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

fn max_step(x: &[f32]) -> f32 {
    x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max)
}

const DC_SCORE: &str = r#"
[tracks.dc_pos]
bpm = 120
beats_per_bar = 4
[tracks.dc_neg]
bpm = 120
[tracks.dc_third]
bpm = 120

[states.a]
track = "dc_pos"
[states.b]
track = "dc_neg"
[states.c]
track = "dc_third"

[score]
initial_state = "a"
default_sync = "bar"
default_fade = 0.0
"#;

#[test]
fn a_bar_quantized_switch_lands_on_the_bar_to_the_sample() {
    let mut ac = center();
    ac.load_score_toml(DC_SCORE, "test").unwrap();
    assert_eq!(ac.music_state(), Some("a"), "the initial state starts on install");
    let before = render(&mut ac, 5_000);
    assert!(before.iter().all(|&s| (s - 0.25f32.tanh()).abs() < 1e-6));
    ac.request_music_state("b").unwrap();
    // 120 bpm, 4/4: one bar = 2 s = 16000 frames; the request at frame 5000 waits for 16000.
    assert_eq!(ac.pending_music_transition(), Some((16_000, "b".to_string())));
    assert_eq!(ac.music_state(), Some("a"), "nothing changes before the bar line");
    let out = render(&mut ac, 15_000); // frames 5000..20000
    let at = |f: usize| out[f - 5_000];
    assert!((at(15_999) - 0.25f32.tanh()).abs() < 1e-6, "last frame of the old bar: {}", at(15_999));
    assert!((at(16_000) + 0.25f32.tanh()).abs() < 1e-6, "first frame of the new bar: {}", at(16_000));
    assert_eq!(ac.music_state(), Some("b"));
    assert_eq!(ac.music_transition_log().last(), Some(&(16_000u64, "b".to_string())));
}

#[test]
fn a_request_exactly_on_a_bar_line_switches_on_that_line() {
    // 1/8000 s is not exact in binary: after `a` has played for N bars uninterrupted the cursor
    // is the bar line plus or minus accumulated rounding noise (and the 2-bar loop has wrapped).
    // A request landing exactly on the bar line must switch there, never a bar later.
    for bars in 1..=24usize {
        let mut ac = center();
        ac.load_score_toml(DC_SCORE, "test").unwrap();
        for _ in 0..bars {
            render(&mut ac, 16_000);
        }
        ac.request_music_state("b").unwrap();
        assert_eq!(ac.music_state(), Some("b"), "after {bars} bars: on the bar line, not a bar later");
        assert_eq!(ac.pending_music_transition(), None);
    }
}

#[test]
fn beat_and_loop_end_sync_points() {
    let mut ac = center();
    ac.load_score_toml(DC_SCORE, "test").unwrap();
    render(&mut ac, 5_000);
    // `c` uses the same file defaults; a beat-synced rule from a to c:
    let score = format!(
        "{DC_SCORE}\n[[transitions]]\nfrom = \"a\"\nto = \"c\"\nsync = \"beat\"\n[[transitions]]\nfrom = \"a\"\nto = \"b\"\nsync = \"loop_end\"\n"
    );
    let mut ac = center();
    ac.load_score_toml(&score, "test").unwrap();
    render(&mut ac, 5_000);
    ac.request_music_state("c").unwrap();
    assert_eq!(ac.pending_music_transition(), Some((8_000, "c".into())), "next beat (0.5 s = 4000 frames)");
    ac.request_music_state("b").unwrap();
    assert_eq!(ac.pending_music_transition(), Some((32_000, "b".into())), "end of the 4 s loop");
    let out = render(&mut ac, 30_000); // 5000..35000
    assert!(out[31_999 - 5_000] > 0.0 && out[32_000 - 5_000] < 0.0);
}

#[test]
fn the_latest_request_wins_and_asking_for_the_playing_state_cancels() {
    let mut ac = center();
    ac.load_score_toml(DC_SCORE, "test").unwrap();
    render(&mut ac, 1_000);
    ac.request_music_state("b").unwrap();
    render(&mut ac, 1_000);
    ac.request_music_state("c").unwrap();
    assert_eq!(ac.pending_music_transition(), Some((16_000, "c".into())));
    let out = render(&mut ac, 16_000); // 2000..18000
    assert!((out[16_500 - 2_000] - 0.125f32.tanh()).abs() < 1e-6, "c plays after the bar, b never did");
    assert!(!ac.music_transition_log().iter().any(|(_, s)| s == "b"));
    // Asking for the playing state while a switch waits cancels the switch.
    ac.request_music_state("a").unwrap();
    assert!(ac.pending_music_transition().is_some());
    ac.request_music_state("c").unwrap();
    assert_eq!(ac.pending_music_transition(), None);
    render(&mut ac, 40_000);
    assert_eq!(ac.music_state(), Some("c"));
}

#[test]
fn a_bar_synced_crossfade_has_no_discontinuity() {
    let mut ac = center();
    ac.load_score_toml(
        r#"
[states.a]
track = "sine_a"
bpm = 120
[states.b]
track = "sine_b"
[[transitions]]
sync = "bar"
fade = 0.5
"#,
        "test",
    )
    .unwrap();
    // `explore` is not declared, so nothing plays until asked.
    assert_eq!(ac.music_state(), None);
    ac.set_music_state_now("a", 0.0).unwrap();
    render(&mut ac, 3_000);
    ac.request_music_state("b").unwrap();
    let out = render(&mut ac, 30_000);
    assert_eq!(ac.music_state(), Some("b"));
    // Steepest natural slope per sample of each sine: 0.2 * 2 pi f / 8000 (0.035 and 0.052).
    // During an equal-power crossfade (g1^2 + g2^2 = 1) the sum can be as steep as
    // sqrt(s1^2 + s2^2) = 0.062; a cut would jump by up to 0.4.
    let s = |hz: f32| 0.2 * std::f32::consts::TAU * hz / SR as f32;
    let bound = (s(220.0).powi(2) + s(330.0).powi(2)).sqrt() * 1.05;
    let step = max_step(&out);
    assert!(step < bound, "max sample step {step} across the transition (bound {bound})");
    // The crossfade starts on the bar (16000) and lasts 0.5 s: outside it each sine is alone.
    let window = |a: usize, b: usize| rms(&out[a - 3_000..b - 3_000]);
    assert!((window(10_000, 15_000) - 0.2f32 / 2f32.sqrt()).abs() < 0.01);
    assert!((window(21_000, 30_000) - 0.2f32 / 2f32.sqrt()).abs() < 0.01);
}

#[test]
fn stems_stay_in_phase_and_follow_their_parameter_curve() {
    let mut ac = center();
    ac.load_score_toml(
        r#"
[parameters.intensity]
default = 0.0

[states.combat]
layers = [
  { clip = "stem_lo" },
  { clip = "stem_hi", param = "intensity", curve = [[0.3, 0.0], [0.6, 1.0]] },
]
[score]
initial_state = "combat"
"#,
        "test",
    )
    .unwrap();
    let base = rms(&render(&mut ac, 8_000));
    assert!((base - 0.1 / 2f32.sqrt()).abs() < 0.002, "base layer alone: {base}");
    ac.set_param("intensity", 0.8).unwrap();
    let jump = render(&mut ac, 8_000);
    // Identical stems in phase add up to twice the amplitude (out of phase they would cancel).
    let full = rms(&jump[400..]);
    assert!((full / base - 2.0).abs() < 0.03, "both layers: ratio {}", full / base);
    // The parameter jumped, but the layer gain glides (20 ms): no click.
    let bound = 0.2 * std::f32::consts::TAU * 110.0 / SR as f32 * 1.1;
    assert!(max_step(&jump) < bound, "step {} bound {bound}", max_step(&jump));
    ac.set_param("intensity", 0.45).unwrap();
    let half = rms(&render(&mut ac, 8_000)[400..]);
    assert!((half / base - 1.5).abs() < 0.03, "half-way up the curve: ratio {}", half / base);
    let gains = ac.inspect().layer_gains;
    assert_eq!(gains.len(), 2);
    assert_eq!(gains[1].0, "stem_hi");
    assert!((gains[1].1 - 0.5).abs() < 1e-4, "{gains:?}");
}

#[test]
fn parameters_are_smoothed_in_the_audio_and_clamped() {
    let mut ac = center();
    ac.load_score_toml("[parameters.tension]\nsmoothing = 0.25\nmax = 2.0\n", "test").unwrap();
    ac.set_param("tension", 1.0).unwrap();
    assert_eq!(ac.param("tension"), Some(0.0));
    assert_eq!(ac.param_target("tension"), Some(1.0));
    render(&mut ac, 2_000); // one time constant
    let v = ac.param("tension").unwrap();
    assert!((v - 0.632).abs() < 0.01, "after 0.25 s: {v}");
    ac.set_param("tension", 9.0).unwrap();
    assert_eq!(ac.param_target("tension"), Some(2.0));
    // Built-ins exist in every score.
    for p in ["threat", "health", "speed", "in_water", "combat", "level_time"] {
        assert!(ac.param(p).is_some(), "{p}");
    }
    let err = ac.set_param("tensoin", 1.0).unwrap_err();
    assert!(err.contains("did you mean 'tension'"), "{err}");
}

#[test]
fn mix_routes_drive_a_lowpass_and_bus_gains() {
    let mut ac = center();
    ac.load_score_toml(
        r#"
[states.drone]
track = "tone_4k"
[score]
initial_state = "drone"
[[mix]]
param = "in_water"
target = "master_lowpass"
curve = [[0.0, 20000.0], [1.0, 300.0]]
[[mix]]
param = "health"
target = "music_gain"
curve = [[0.0, 0.25], [1.0, 1.0]]
"#,
        "test",
    )
    .unwrap();
    let dry = rms(&render(&mut ac, 8_000)[800..]);
    ac.set_builtin_parameters(1.0, 0.0, 1.0, 0.0, 0.0);
    let wet = rms(&render(&mut ac, 8_000)[800..]);
    assert!(wet < dry * 0.05, "underwater low-pass at 300 Hz removes a 3 kHz tone: {dry} -> {wet}");
    ac.set_builtin_parameters(0.0, 0.0, 0.0, 0.0, 0.0);
    let quiet = rms(&render(&mut ac, 8_000)[800..]);
    assert!((quiet / dry - 0.25).abs() < 0.02, "health 0 -> music gain 0.25: ratio {}", quiet / dry);
}

#[test]
fn stingers_wait_for_their_beat_and_duck_the_music() {
    let mut ac = center();
    ac.load_score_toml(
        &format!("{DC_SCORE}\n[stingers.spotted]\nclip = \"blip\"\nsync = \"beat\"\nduck = 0.5\n[stingers.now]\nclip = \"blip\"\n"),
        "test",
    )
    .unwrap();
    render(&mut ac, 5_000);
    ac.fire_stinger("spotted").unwrap();
    let out = render(&mut ac, 4_000); // 5000..9000
    let music = 0.25f32.tanh();
    assert!(out[..3_000].iter().all(|&s| (s - music).abs() < 1e-6), "nothing before the beat");
    // At frame 8000 the blip (0.5) starts and the music ducks by 0.5: 0.25 * 0.5 + 0.5.
    let expect = (0.25f32 * 0.5 + 0.5).tanh();
    assert!((out[3_000] - expect).abs() < 1e-3, "frame 8000: {} (expected {expect})", out[3_000]);
    assert!((out[2_999] - music).abs() < 1e-6);
    let err = ac.fire_stinger("spoted").unwrap_err();
    assert!(err.contains("did you mean 'spotted'"), "{err}");
}

#[test]
fn a_bridge_plays_between_the_states() {
    let mut ac = center();
    ac.load_score_toml(
        &format!(
            "{DC_SCORE}\n[[transitions]]\nfrom = \"a\"\nto = \"b\"\nsync = \"bar\"\nfade = 0.0\nbridge = \"bridge\"\n"
        ),
        "test",
    )
    .unwrap();
    render(&mut ac, 100);
    ac.request_music_state("b").unwrap();
    let out = render(&mut ac, 24_000); // 100..24100
    let at = |f: usize| out[f - 100];
    assert!((at(15_999) - 0.25f32.tanh()).abs() < 1e-6);
    assert!((at(17_000) - 0.1f32.tanh()).abs() < 1e-6, "the bridge alone: {}", at(17_000));
    // The bridge is 0.5 s (4000 frames): b starts at 20000.
    assert_eq!(ac.music_transition_log().last(), Some(&(20_000u64, "b".to_string())));
    assert!((at(21_000) + 0.25f32.tanh()).abs() < 1e-3, "b after the bridge: {}", at(21_000));
}

#[test]
fn auto_rules_bindings_and_events_choose_states() {
    let mut ac = center();
    ac.load_score_toml(
        r#"
[parameters.danger]
[parameters.boss_near]
[states.explore]
track = "dc_pos"
[states.combat]
track = "dc_neg"
[states.crypt]
track = "dc_third"
[stingers.motif]
clip = "blip"
[stingers.done]
clip = "blip"

[[auto]]
param = "danger"
above = 0.7
below = 0.3
state = "combat"

[[bindings]]
zone = 3
state = "crypt"
stinger = "motif"

[[bindings]]
near_npc = "warden"
radius = 5.0
proximity_param = "boss_near"

[[bindings]]
event = "quest_completed"
id = "relic"
stinger = "done"
state = "explore"

[levels.tomb]
state = "crypt"
"#,
        "test",
    )
    .unwrap();
    assert_eq!(ac.music_state(), Some("explore"));
    ac.set_param("danger", 0.9).unwrap();
    assert_eq!(ac.music_state(), Some("combat"), "auto rule enters combat (immediate by default)");
    ac.set_param("danger", 0.5).unwrap();
    assert_eq!(ac.music_state(), Some("combat"), "hysteresis: still above `below`");
    ac.set_param("danger", 0.1).unwrap();
    assert_eq!(ac.music_state(), Some("explore"));

    let conds = ac.binding_conditions();
    assert_eq!(conds.len(), 3);
    let voices = ac.inspect().active_voices;
    ac.update_bindings(&[
        BindingSignal { active: true, proximity: 0.0 },
        BindingSignal { active: true, proximity: 0.75 },
        BindingSignal::default(),
    ]);
    assert_eq!(ac.music_state(), Some("crypt"), "zone binding");
    assert_eq!(ac.inspect().active_voices, voices + 1, "entering the zone fired the motif");
    assert_eq!(ac.param("boss_near"), Some(0.75));
    ac.update_bindings(&[BindingSignal::default(), BindingSignal::default(), BindingSignal::default()]);
    assert_eq!(ac.music_state(), Some("explore"), "leaving the zone returns");
    assert_eq!(ac.param("boss_near"), Some(0.0));

    let v = ac.inspect().active_voices;
    ac.notify_game_event("quest_completed", Some("other"));
    assert_eq!(ac.inspect().active_voices, v, "the id filter holds");
    ac.notify_game_event("quest_completed", Some("relic"));
    assert_eq!(ac.inspect().active_voices, v + 1);

    ac.on_level_loaded("tomb");
    assert_eq!(ac.music_state(), Some("crypt"), "per-level state");
    ac.on_level_loaded("anything_else");
    assert_eq!(ac.music_state(), Some("explore"), "other levels: the initial state");
}

#[test]
fn a_score_without_states_keeps_the_stock_music_and_adds_to_it() {
    let mut ac = AudioCenter::builtin_starter(22_050);
    ac.load_score_toml("[stingers.hit]\nclip = \"track_victory_horizon_theme\"\n", "test").unwrap();
    assert!(ac.play_music("track_aether_ambient_synth", 0.0));
    assert_eq!(ac.music_state(), Some("explore"));
    ac.update_threat_mix(0.9);
    assert_eq!(ac.inspect().active_music_track.as_deref(), Some("track_chase_tension_percussion"));
    ac.update_threat_mix(0.1);
    assert_eq!(ac.inspect().active_music_track.as_deref(), Some("track_aether_ambient_synth"));
    ac.fire_stinger("hit").unwrap();
}

#[test]
fn score_errors_are_strict_and_list_the_valid_names() {
    let ac0 = center();
    let errs = |toml: &str| -> String {
        let mut ac = ac0.clone();
        ac.load_score_toml(toml, "test").unwrap_err().join("\n")
    };
    let e = errs("[states.a]\ntrack = \"dc_pos\"\n[[transitions]]\nto = \"a\"\nfdae = 1.0\n");
    assert!(e.contains("unknown field `fdae`") && e.contains("fade"), "{e}");
    let e = errs("[states.combat]\ntrack = \"dc_pos\"\n[[transitions]]\nto = \"combt\"\n");
    assert!(
        e.contains("unknown state 'combt'")
            && e.contains("did you mean 'combat'")
            && e.contains("states: combat, silence"),
        "{e}"
    );
    let e = errs("[states.a]\ntrack = \"dc_poz\"\n");
    assert!(e.contains("unknown clip 'dc_poz'") && e.contains("did you mean 'dc_pos'"), "{e}");
    let e = errs("[states.a]\nlayers = [{ clip = \"dc_pos\", param = \"intensty\" }]\n");
    assert!(e.contains("unknown parameter 'intensty'") && e.contains("threat"), "{e}");
    let e = errs("[states.a]\ntrack = \"dc_pos\"\n[[bindings]]\nzone = 1\nnear_npc = \"x\"\nstate = \"a\"\n");
    assert!(e.contains("exactly one condition"), "{e}");
    let e = errs("[states.a]\ntrack = \"dc_pos\"\n[[bindings]]\nevent = \"quest_complete\"\nstinger = \"nope\"\n");
    assert!(e.contains("unknown game event 'quest_complete'") && e.contains("did you mean 'quest_completed'"), "{e}");
    assert!(e.contains("unknown stinger 'nope'"), "{e}");
    let e = errs("[states.a]\ntrack = \"dc_pos\"\nbpm = 999.0\n");
    assert!(e.contains("bpm must be 20..400"), "{e}");
    let e =
        errs("[states.a]\ntrack = \"dc_pos\"\n[states.b]\ntrack = \"dc_neg\"\n[[transitions]]\nsync = \"downbeat\"\n");
    assert!(e.contains("unknown variant `downbeat`") && e.contains("bar"), "{e}");
    // A failed install changes nothing.
    let mut ac = ac0.clone();
    assert!(ac.load_score_toml("[states.x]\ntrack = \"missing\"\n", "bad").is_err());
    assert_eq!(ac.score_source(), "stock");
}
