//! Grass floors play a soft footstep (`footstep_grass`), not the gravel crunch; a folder baked
//! before that clip existed falls back to gravel, and with no clips at all the procedural step on
//! grass is softer than the default (concrete) one.

use manifold_audio::{AudioBus, AudioCenter, AudioClip};
use manifold_core::consts::mat;
use manifold_core::view::{SoundCue, SoundKind};

const SR: u32 = 8_000;

/// Unit bus volumes and no hum, so a rendered sample is the voice alone.
fn quiet_center() -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    ac.ambient_hum_gain = 0.0;
    for b in AudioBus::ALL {
        ac.set_bus_volume(b, 1.0);
    }
    ac
}

/// Register a constant-level PCM clip under a built-in catalog slug.
fn register_level(ac: &mut AudioCenter, slug: &str, level: f32) {
    let id = ac.clip_id(slug).unwrap_or_else(|| panic!("no built-in catalog entry '{slug}'"));
    ac.register_clip(id, AudioClip::from_mono(vec![level; 400], SR));
}

fn step(m: u8) -> SoundCue {
    SoundCue { kind: SoundKind::Footstep(m), pan: 0.0, distance: 0.0, gain: 1.0 }
}

/// The level of the clip the last footstep played (a centred voice is at -3 dB, and the mix
/// goes through tanh). Pitch jitter does not change a constant level.
fn played_level(ac: &mut AudioCenter) -> f32 {
    let mut out = vec![0.0f32; 1_000];
    ac.render_stereo(&mut out);
    out[20].atanh() / 0.5f32.sqrt()
}

#[test]
fn grass_plays_footstep_grass() {
    let mut ac = quiet_center();
    register_level(&mut ac, "footstep_grass", 0.2);
    register_level(&mut ac, "footstep_gravel", 0.1);
    ac.trigger(step(mat::GRASS_TURF));
    let grass = played_level(&mut ac);
    assert!((grass - 0.2).abs() < 0.01, "grass played level {grass}, expected footstep_grass (0.2)");

    let mut ac = quiet_center();
    register_level(&mut ac, "footstep_grass", 0.2);
    register_level(&mut ac, "footstep_gravel", 0.1);
    ac.trigger(step(mat::DIRT_GRAVEL));
    let gravel = played_level(&mut ac);
    assert!((gravel - 0.1).abs() < 0.01, "dirt/gravel played level {gravel}, expected footstep_gravel (0.1)");
}

#[test]
fn grass_falls_back_to_gravel() {
    // A folder baked before `footstep_grass` existed has only the gravel clip.
    let mut ac = quiet_center();
    register_level(&mut ac, "footstep_gravel", 0.1);
    ac.trigger(step(mat::GRASS_TURF));
    let level = played_level(&mut ac);
    assert!((level - 0.1).abs() < 0.01, "grass played level {level}, expected the gravel fallback (0.1)");
}

#[test]
fn grass_procedural_step_is_soft() {
    let render = |m: u8| -> Vec<f32> {
        let mut ac = quiet_center();
        ac.trigger(step(m));
        let mut out = vec![0.0f32; 2 * 2_400];
        ac.render_stereo(&mut out);
        out
    };
    let grass = render(mat::GRASS_TURF);
    let concrete = render(mat::CONCRETE);
    assert!(grass.iter().any(|s| s.abs() > 1e-3), "the procedural grass step is silent");
    assert_ne!(grass, concrete, "grass and concrete give the same procedural step");
    // High-frequency energy: sum of squared differences between consecutive left samples.
    let hf = |v: &[f32]| -> f32 {
        let left: Vec<f32> = v.iter().step_by(2).copied().collect();
        left.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0])).sum()
    };
    let (g, c) = (hf(&grass), hf(&concrete));
    assert!(g < c, "grass high-frequency energy {g} is not below concrete's {c}");
}
