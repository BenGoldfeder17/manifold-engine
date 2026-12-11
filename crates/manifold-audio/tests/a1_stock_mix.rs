//! Stock behaviour must not change: a scripted stock scenario (level music, ambience, the
//! threat-driven chase blend, footsteps, chimes, UI and positional one-shots, music changes
//! during a chase, stop and restart) is rendered through the public `AudioCenter` API only.
//!
//! The output is written to `out/a1_stock/<scenario>.f32` (raw little-endian `f32` stereo) and
//! `.wav`. When `out/a1_stock_before/<scenario>.f32` exists (rendered by the engine before the
//! score system existed; `out/` is git-ignored, so only on the machine that made it) the test
//! requires the new output to be bit-identical to it; elsewhere it only renders and prints
//! "BIT COMPARISON SKIPPED" (the test names say "if present" for that reason). Float baselines
//! are not committed because maths libraries differ between platforms. The platform-independent
//! proof is the pair of reference-model tests inside `manifold-audio` (`director` module): the
//! old music logic against the stem deck, and against the whole `render_stereo` music path.

use manifold_audio::{AudioBus, AudioCenter};
use manifold_core::consts::mat;
use manifold_core::view::{SoundCue, SoundKind};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Game frame length in output frames (60 fps at 44.1 kHz).
const GAME_FRAME: usize = 735;

fn threat_at(t: f32) -> f32 {
    match t {
        t if t < 3.0 => 0.0,
        t if t < 4.0 => (t - 3.0) * 0.9,
        t if t < 7.0 => 0.9,
        t if t < 8.0 => 0.9 - (t - 7.0) * 0.8,
        t if t < 9.5 => 0.1,
        t if t < 9.8 => 0.6,
        t if t < 10.2 => 0.3,
        t if t < 12.0 => 0.05,
        t if t < 12.4 => 0.95,
        t if t < 13.0 => 0.1,
        t if t < 14.0 => 0.7,
        _ => 0.0,
    }
}

fn run_stock_scenario(ac: &mut AudioCenter, secs: f32) -> Vec<f32> {
    let sr = ac.sample_rate as usize;
    let total_frames = (secs * sr as f32) as usize;
    let mut out = vec![0.0f32; total_frames * 2];
    let mut frame = 0usize;
    let mut game_frame = 0usize;
    let mut done = [false; 16];
    let mut once = |i: usize, t: f32, at: f32| -> bool {
        if !done[i] && t >= at {
            done[i] = true;
            true
        } else {
            false
        }
    };
    ac.play_music("track_aether_ambient_synth", 0.8);
    ac.set_ambience("ambient_wind_courtyard", 0.8);
    while frame < total_frames {
        let t = frame as f32 / sr as f32;
        ac.ambient_hum_gain = if t < 7.5 { 0.012 } else { 0.045 };
        ac.update_threat_mix(threat_at(t));
        if game_frame.is_multiple_of(24) {
            ac.trigger(SoundCue {
                kind: SoundKind::Footstep(if t < 6.0 { mat::CONCRETE } else { mat::CARPET }),
                pan: 0.0,
                distance: 0.0,
                gain: 0.65,
            });
        }
        if once(0, t, 2.0) {
            ac.trigger(SoundCue { kind: SoundKind::InteractChime, pan: -0.3, distance: 1.0, gain: 1.0 });
        }
        if once(1, t, 4.2) {
            ac.trigger(SoundCue { kind: SoundKind::AgentAlert, pan: 0.4, distance: 2.5, gain: 1.0 });
        }
        if once(2, t, 5.0) {
            ac.play_ui("powerup_collect", 1.0);
        }
        if once(3, t, 6.0) {
            ac.play_sfx("explosion_thud", 0.3, 2.0, 1.0);
        }
        if once(4, t, 6.5) {
            ac.play_music("track_helios_cyber_pulse", 1.25);
        }
        if once(5, t, 8.6) {
            ac.trigger(SoundCue { kind: SoundKind::GlitchPulse, pan: 0.0, distance: 0.5, gain: 0.8 });
            ac.trigger(SoundCue { kind: SoundKind::ObjectiveComplete, pan: 0.0, distance: 0.0, gain: 1.0 });
        }
        if once(6, t, 10.5) {
            ac.stop_music(1.0);
        }
        if once(7, t, 11.0) {
            ac.play_music("track_liminal_tape_drone", 1.0);
            ac.set_ambience("ambient_fluorescent_hum", 1.0);
        }
        if once(8, t, 12.5) {
            ac.set_adaptive_chase_track(Some("track_boss_anomaly_overdrive"));
        }
        if once(9, t, 13.5) {
            ac.set_bus_volume(AudioBus::Music, 0.4);
            ac.play_ui("ui_click_confirm", 1.0);
        }
        if once(10, t, 14.5) {
            ac.stop_ambience(0.5);
        }
        let n = GAME_FRAME.min(total_frames - frame);
        ac.render_stereo(&mut out[frame * 2..(frame + n) * 2]);
        frame += n;
        game_frame += 1;
    }
    out
}

fn write_outputs(name: &str, samples: &[f32], sr: u32) {
    let s = manifold_audio::RenderStats::of(samples, sr);
    eprintln!(
        "{name}: peak {:.4}, rms {:.4}, max step {:.4} at frame {}, clicks(>0.25) {}",
        s.peak, s.rms, s.max_step, s.max_step_frame, s.clicks
    );
    let dir = repo_root().join("out/a1_stock");
    std::fs::create_dir_all(&dir).unwrap();
    let raw: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{name}.f32")), raw).unwrap();
    std::fs::write(dir.join(format!("{name}.wav")), wav16(samples, sr)).unwrap();
}

fn wav16(stereo: &[f32], sr: u32) -> Vec<u8> {
    let data_bytes = (stereo.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for s in stereo {
        wav.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    wav
}

/// Compare with the recorded pre-change render when it is present on this machine.
fn compare_with_baseline(name: &str, samples: &[f32]) {
    let path = repo_root().join(format!("out/a1_stock_before/{name}.f32"));
    let Ok(raw) = std::fs::read(&path) else {
        eprintln!(
            "{name}: BIT COMPARISON SKIPPED: no baseline at {} on this machine; only rendering was checked. \
             The portable proof is manifold-audio's director::tests::stock_score_matches_the_old_music_logic_*",
            path.display()
        );
        return;
    };
    let before: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(before.len(), samples.len(), "{name}: length differs from the baseline");
    let mut differing = 0usize;
    let mut max_diff = 0.0f32;
    for (a, b) in before.iter().zip(samples) {
        if a.to_bits() != b.to_bits() {
            differing += 1;
            max_diff = max_diff.max((a - b).abs());
        }
    }
    eprintln!("{name}: {differing} of {} samples differ from the baseline (max |diff| {max_diff})", samples.len());
    assert_eq!(differing, 0, "{name}: stock output changed (max |diff| {max_diff})");
}

#[test]
fn stock_scenario_with_baked_assets_matches_the_local_baseline_if_present() {
    let mut ac = AudioCenter::load_from_dir(&repo_root().join("assets"), 44_100);
    let out = run_stock_scenario(&mut ac, 15.0);
    assert!(out.iter().any(|s| s.abs() > 0.05), "the scenario is audible");
    write_outputs("baked_assets", &out, 44_100);
    compare_with_baseline("baked_assets", &out);
}

#[test]
fn stock_scenario_builtin_starter_matches_the_local_baseline_if_present() {
    let mut ac = AudioCenter::builtin_starter(22_050);
    let out = run_stock_scenario(&mut ac, 15.0);
    write_outputs("builtin_starter", &out, 22_050);
    compare_with_baseline("builtin_starter", &out);
}
