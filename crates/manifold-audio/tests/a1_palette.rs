//! Part 6: the sound palette re-skins engine sounds and adds the game's own, with
//! deterministic variation, retrigger gaps and voice limits.

use manifold_audio::{AudioAssetEntry, AudioBus, AudioCenter, AudioClip};
use manifold_core::consts::mat;
use manifold_core::view::{SoundCue, SoundKind};

const SR: u32 = 8_000;

fn entry(clip_id: u16, slug: &str, bus: AudioBus) -> AudioAssetEntry {
    AudioAssetEntry {
        clip_id,
        id: slug.into(),
        bus,
        category: "test".into(),
        path: String::new(),
        default_gain: 1.0,
        looping: false,
        pitch_variance: 0.0,
        ref_distance: 2.5,
        duration_secs: 0.05,
        description: String::new(),
    }
}

/// Unit bus volumes, no hum, and three 50 ms clips `boom_a/b/c` holding DC 0.1 / 0.2 / 0.3.
fn center() -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.0;
    for b in AudioBus::ALL {
        ac.set_bus_volume(b, 1.0);
    }
    for (i, (slug, v)) in [("boom_a", 0.1f32), ("boom_b", 0.2), ("boom_c", 0.3)].into_iter().enumerate() {
        ac.register_clip(950 + i as u16, AudioClip::from_mono(vec![v; 400], SR));
        ac.register_entry(entry(950 + i as u16, slug, AudioBus::Sfx));
    }
    ac
}

/// Which `boom_*` clip (0, 1, 2) the last trigger played, from the rendered level (a centred
/// voice is at -3 dB: level * sqrt(0.5)).
fn which(ac: &mut AudioCenter) -> usize {
    let mut out = vec![0.0f32; 1_000];
    ac.render_stereo(&mut out);
    let level = out[20].atanh() / 0.5f32.sqrt();
    let k = ((level / 0.1).round() as i64 - 1).clamp(0, 2) as usize;
    assert!((level - 0.1 * (k + 1) as f32).abs() < 0.01, "unexpected level {level}");
    k
}

fn palette(choose: &str, seed: u64) -> String {
    format!(
        "seed = {seed}\n[events.explosion_thud]\nclips = [\"boom_a\", \"boom_b\", \"boom_c\"]\nchoose = \"{choose}\"\n"
    )
}

#[test]
fn an_engine_sound_is_reskinned_with_a_reproducible_random_choice() {
    let picks = |seed: u64| -> Vec<usize> {
        let mut ac = center();
        ac.load_palette_toml(&palette("random", seed), "test").unwrap();
        // The session plays engine sounds through play_ui (queued_sfx).
        (0..24)
            .map(|_| {
                assert!(ac.play_ui("explosion_thud", 1.0));
                which(&mut ac)
            })
            .collect()
    };
    let a = picks(7);
    assert_eq!(a, picks(7), "same seed, same choices");
    assert_ne!(a, picks(8), "another seed, other choices");
    for k in 0..3 {
        assert!(a.contains(&k), "every clip is used: {a:?}");
    }
}

#[test]
fn round_robin_cycles_and_shuffle_never_repeats() {
    let mut ac = center();
    ac.load_palette_toml(&palette("round_robin", 1), "test").unwrap();
    let rr: Vec<usize> = (0..7)
        .map(|_| {
            ac.play_ui("explosion_thud", 1.0);
            which(&mut ac)
        })
        .collect();
    assert_eq!(rr, vec![0, 1, 2, 0, 1, 2, 0]);
    let mut ac = center();
    ac.load_palette_toml(&palette("shuffle", 3), "test").unwrap();
    let sh: Vec<usize> = (0..40)
        .map(|_| {
            ac.play_ui("explosion_thud", 1.0);
            which(&mut ac)
        })
        .collect();
    assert!(sh.windows(2).all(|w| w[0] != w[1]), "no immediate repeat: {sh:?}");
}

#[test]
fn pitch_gain_gap_and_voice_limit() {
    // Pitch 2: the 50 ms clip lasts 25 ms.
    let mut ac = center();
    ac.load_palette_toml("[sounds.zap]\nclips = [\"boom_c\"]\npitch = 2.0\ngain = 0.5\n", "test").unwrap();
    assert!(ac.play_event("zap", 1.0));
    let mut out = vec![0.0f32; 2 * 1_000];
    ac.render_stereo(&mut out);
    let audible = out.as_chunks::<2>().0.iter().filter(|f| f[0].abs() > 1e-4).count();
    assert_eq!(audible, 200, "400 frames at double speed");
    assert!((out[20].atanh() - 0.3 * 0.5 * 0.5f32.sqrt()).abs() < 1e-3, "gain 0.5 applies");

    // min_gap: a retrigger within 0.1 s of rendered audio is dropped.
    let mut ac = center();
    ac.load_palette_toml("[sounds.zap]\nclips = [\"boom_a\"]\nmin_gap = 0.1\n", "test").unwrap();
    ac.play_event("zap", 1.0);
    ac.play_event("zap", 1.0);
    assert_eq!(ac.inspect().active_voices, 1);
    let mut out = vec![0.0f32; 2 * 900];
    ac.render_stereo(&mut out); // 0.1125 s
    ac.play_event("zap", 1.0);
    assert_eq!(ac.inspect().active_voices, 1, "the first voice ended; the new one started");

    // max_voices: the oldest voice of the entry is stolen.
    let mut ac = center();
    ac.load_palette_toml("[sounds.zap]\nclips = [\"boom_a\"]\nmax_voices = 2\n", "test").unwrap();
    for _ in 0..5 {
        ac.play_event("zap", 1.0);
    }
    assert_eq!(ac.inspect().active_voices, 2);
    ac.play_sfx("boom_b", 0.0, 0.0, 1.0);
    assert_eq!(ac.inspect().active_voices, 3, "other sounds are not limited by the entry");
}

#[test]
fn footsteps_by_floor_material_and_cue_names() {
    let mut ac = center();
    ac.load_palette_toml(
        "[events.\"footstep.carpet\"]\nclips = [\"boom_b\"]\n[events.interact_chime]\nclips = [\"boom_c\"]\nbus = \"sfx\"\n",
        "test",
    )
    .unwrap();
    let step = |m: u8| SoundCue { kind: SoundKind::Footstep(m), pan: 0.0, distance: 0.0, gain: 1.0 };
    ac.trigger(step(mat::CARPET));
    assert_eq!(which(&mut ac), 1, "carpet footsteps use the palette");
    // Concrete is not in the palette: the engine's default footstep plays (synthesized here).
    ac.trigger(step(mat::CONCRETE));
    let mut out = vec![0.0f32; 2 * 2_400]; // longer than the 0.18 s synthesized step
    ac.render_stereo(&mut out);
    assert!(out.iter().any(|s| s.abs() > 1e-3), "default footstep still plays");
    assert_eq!(ac.inspect().active_voices, 0);
    // A UI cue moved to the sfx bus: muting the UI bus does not silence it.
    ac.set_bus_muted(AudioBus::Ui, true);
    ac.trigger(SoundCue { kind: SoundKind::InteractChime, pan: 0.0, distance: 0.0, gain: 1.0 });
    assert_eq!(which(&mut ac), 2);
}

#[test]
fn positional_palette_sounds_attenuate_and_cull_by_distance() {
    let mut ac = center();
    ac.load_palette_toml("[sounds.thud]\nclips = [\"boom_c\"]\nrolloff = 1.0\nmax_distance = 5.0\n", "test").unwrap();
    assert!(ac.play_event_at("thud", 0.0, 1.0, 1.0));
    let mut out = vec![0.0f32; 200];
    ac.render_stereo(&mut out);
    // 1 / (1 + 1 * 1^2) = 0.5
    assert!((out[20].atanh() - 0.3 * 0.5 * 0.5f32.sqrt()).abs() < 1e-3, "{}", out[20].atanh());
    let before = ac.inspect().active_voices;
    ac.play_event_at("thud", 0.0, 6.0, 1.0);
    assert_eq!(ac.inspect().active_voices, before, "beyond max_distance");
}

#[test]
fn palette_errors_are_strict() {
    let ac0 = center();
    let errs = |toml: &str| -> String {
        let mut ac = ac0.clone();
        ac.load_palette_toml(toml, "test").unwrap_err().join("\n")
    };
    let e = errs("[events.explosion_thub]\nclips = [\"boom_a\"]\n");
    assert!(e.contains("not a sound the engine makes") && e.contains("did you mean 'explosion_thud'"), "{e}");
    assert!(e.contains("[sounds.explosion_thub]"), "{e}");
    let e = errs("[sounds.roar]\nclips = [\"boom_x\"]\n");
    assert!(e.contains("unknown clip 'boom_x'"), "{e}");
    let e = errs("[sounds.roar]\nclips = [\"boom_a\"]\npitch = 9.0\n");
    assert!(e.contains("out of range"), "{e}");
    let e = errs("[sounds.roar]\nclips = [\"boom_a\"]\nchose = \"random\"\n");
    assert!(e.contains("unknown field `chose`"), "{e}");
    let e = errs("[events.\"footstep.carpit\"]\nclips = [\"boom_a\"]\n");
    assert!(e.contains("did you mean 'footstep.carpet'"), "{e}");
    let e = errs("[events.quest_completed]\nclips = [\"boom_a\"]\n[sounds.quest_completed]\nclips = [\"boom_a\"]\n");
    assert!(e.contains("only one table"), "{e}");
    // Game events and catalog slugs are valid [events] keys.
    let mut ac = ac0.clone();
    ac.load_palette_toml(
        "[events.npc_defeated]\nclips = [\"boom_a\"]\n[events.door_hydraulic_open]\nclips = [\"boom_b\"]\n",
        "test",
    )
    .unwrap();
}
