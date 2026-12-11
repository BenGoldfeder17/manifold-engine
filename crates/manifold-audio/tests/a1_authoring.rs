//! Parts 8-9: templates, content validation and the deterministic offline timeline render.

use manifold_audio::{
    AudioAssetEntry, AudioBus, AudioCenter, AudioClip, PALETTE_TEMPLATE, RenderStats, SCORE_TEMPLATE, TimelineFile,
};
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn baked(sr: u32) -> AudioCenter {
    let ac = AudioCenter::load_from_dir(&repo().join("assets"), sr);
    assert!(ac.load_errors().is_empty(), "baked starter pack loads cleanly: {:?}", ac.load_errors());
    ac
}

#[test]
fn the_templates_install_and_validate_against_the_starter_pack() {
    let mut ac = baked(22_050);
    ac.load_score_toml(SCORE_TEMPLATE, "template").unwrap();
    ac.load_palette_toml(PALETTE_TEMPLATE, "template").unwrap();
    let v = ac.validate_content();
    assert!(v.errors.is_empty(), "{:?}", v.errors);
    assert!(v.warnings.is_empty(), "{:?}", v.warnings);
    let text = ac.describe_score();
    for needle in [
        "combat:",
        "intensity: 0.3->0, 0.6->1",
        "explore -> combat: sync immediate",
        "threat > 0.48 -> combat",
        "event quest_completed",
    ] {
        assert!(text.contains(needle), "missing '{needle}' in:\n{text}");
    }
}

fn entry(clip_id: u16, slug: &str) -> AudioAssetEntry {
    AudioAssetEntry {
        clip_id,
        id: slug.into(),
        bus: AudioBus::Music,
        category: "test".into(),
        path: format!("music/{slug}.wav"),
        default_gain: 1.0,
        looping: true,
        pitch_variance: 0.0,
        ref_distance: 0.0,
        duration_secs: 1.0,
        description: String::new(),
    }
}

#[test]
fn validation_reports_unequal_stems_missing_audio_and_tempo_problems() {
    let mut ac = AudioCenter::new(8_000);
    ac.register_clip(901, AudioClip::from_mono(vec![0.1; 16_000], 8_000));
    ac.register_clip(902, AudioClip::from_mono(vec![0.1; 15_000], 8_000));
    ac.register_clip(903, AudioClip::from_mono(vec![0.1; 19_200], 8_000)); // 2.4 s
    ac.register_entry(entry(901, "two_secs"));
    ac.register_entry(entry(902, "short_stem"));
    ac.register_entry(entry(903, "odd_loop"));
    ac.register_entry(entry(904, "no_audio"));
    ac.load_score_toml(
        r#"
[states.a]
layers = [{ clip = "two_secs" }, { clip = "short_stem" }]
[states.b]
track = "odd_loop"
bpm = 120
[states.c]
track = "no_audio"
[states.d]
track = "two_secs"
[[transitions]]
to = "b"
sync = "bar"
"#,
        "test",
    )
    .unwrap();
    let v = ac.validate_content();
    let errs = v.errors.join("\n");
    let warns = v.warnings.join("\n");
    assert!(errs.contains("stems must have equal length") && errs.contains("short_stem"), "{errs}");
    assert!(errs.contains("'no_audio' has no decoded audio"), "{errs}");
    assert!(warns.contains("1.20 bars"), "{warns}");
    assert!(warns.contains("no tempo") && warns.contains("a, c, d"), "{warns}");
    assert!(warns.contains("no state plays \"@level\""), "{warns}");
}

const TIMELINE: &str = r#"
seconds = 12.0
sample_rate = 22050

[[cue]]
at = 0.0
music = "track_aether_ambient_synth"
fade = 0.0
state = "explore"

[[cue]]
at = 4.0
state = "combat"

[[cue]]
at = 6.5
params = { intensity = 0.8 }

[[cue]]
at = 9.0
stinger = "quest_done"
"#;

fn render_template_timeline() -> manifold_audio::TimelineRender {
    let mut ac = baked(22_050);
    ac.load_score_toml(SCORE_TEMPLATE, "template").unwrap();
    let tl = TimelineFile::from_toml_str(TIMELINE).unwrap();
    ac.render_timeline(&tl).unwrap()
}

#[test]
fn a_scripted_timeline_renders_deterministically_and_the_music_follows_it() {
    let a = render_template_timeline();
    let b = render_template_timeline();
    assert_eq!(a.samples.len(), 12 * 22_050 * 2);
    assert!(a.samples.iter().zip(&b.samples).all(|(x, y)| x.to_bits() == y.to_bits()), "deterministic");
    // explore at 0, combat exactly at 4 s (immediate rule).
    let names: Vec<&str> = a.transitions.iter().map(|t| t.2.as_str()).collect();
    assert_eq!(names, vec!["explore", "combat"], "{:?}", a.transitions);
    assert_eq!(a.transitions[1].1, 4 * 22_050);
    // The percussion stem (intensity 0.3..0.6) adds energy once intensity rises to 0.8
    // (0.5 s smoothing): compare 5.0-6.5 s with 8.0-9.0 s.
    let stats = |from: f32, to: f32| {
        let f = |t: f32| (t * 22_050.0) as usize * 2;
        RenderStats::of(&a.samples[f(from)..f(to)], 22_050)
    };
    let before = stats(5.0, 6.5).rms;
    let after = stats(8.0, 9.0).rms;
    assert!(after > before * 1.15, "intensity layer audible: rms {before} -> {after}");
    let s = &a.stats;
    let dir = repo().join("out/a1_timeline");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("template_timeline.wav"), a.to_wav()).unwrap();
    eprintln!(
        "template timeline: peak {:.3}, rms {:.3}, rms/s {:?}, max step {:.4} at frame {}, clicks {}",
        s.peak,
        s.rms,
        s.rms_per_second.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
        s.max_step,
        s.max_step_frame,
        s.clicks
    );
    assert!(s.peak < 1.0 && s.peak > 0.05);
    let fin = a.final_state.as_ref().unwrap();
    assert_eq!(fin.music_state.as_deref(), Some("combat"));
    assert!((fin.parameters["intensity"] - 0.8).abs() < 1e-3);
}

#[test]
fn timeline_errors_name_the_problem() {
    let mut ac = baked(22_050);
    ac.load_score_toml(SCORE_TEMPLATE, "template").unwrap();
    let tl = TimelineFile::from_toml_str("seconds = 2.0\n[[cue]]\nat = 1.0\nstate = \"combt\"\n").unwrap();
    let e = ac.render_timeline(&tl).unwrap_err();
    assert!(e.contains("cue 1") && e.contains("did you mean 'combat'"), "{e}");
    assert!(
        TimelineFile::from_toml_str("seconds = 2.0\n[[cue]]\nat = 1.0\nstat = \"x\"\n")
            .unwrap_err()
            .contains("unknown field `stat`")
    );
    assert!(TimelineFile::from_toml_str("seconds = 2.0\n[[cue]]\nat = 3.0\n").unwrap_err().contains("outside"));
    let wrong_rate = TimelineFile::from_toml_str("seconds = 1.0\nsample_rate = 44100\n").unwrap();
    assert!(ac.render_timeline(&wrong_rate).unwrap_err().contains("sample_rate"));
}
