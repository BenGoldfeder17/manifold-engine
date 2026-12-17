//! Play-time resampling (#166): clips are read with a 4-point Hermite interpolator and, when a
//! read skips source frames (pitch up, clip rate above the output rate), with a Kaiser-windowed
//! sinc low-pass stretched to the step, in place of 2-point linear interpolation. Every case
//! compares the rendered audio with the ideal signal and with a linear-interpolation reference
//! computed here.

use manifold_audio::{AudioBus, AudioCenter, AudioClip, EmitterFrame, OutputLimiter};
use std::f64::consts::TAU;

/// What a centred voice at gain 1 is multiplied by: the equal-power pan law.
const PAN: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Unit bus volumes and a limiter that leaves levels below 1 alone, so a rendered sample is the
/// resampled clip times [`PAN`].
fn center(sr: u32) -> AudioCenter {
    let mut ac = AudioCenter::new(sr);
    for b in AudioBus::ALL {
        ac.set_bus_volume(b, 1.0);
    }
    ac.set_limiter(OutputLimiter::Clip);
    ac
}

fn sine(hz: f64, amp: f64, rate: u32, frames: usize) -> Vec<f32> {
    (0..frames).map(|i| (amp * (TAU * hz * i as f64 / rate as f64).sin()) as f32).collect()
}

/// Left channel of `frames` rendered frames, with the pan law divided out.
fn render(ac: &mut AudioCenter, frames: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * 2];
    ac.render_stereo(&mut out);
    out.iter().step_by(2).map(|s| s / PAN).collect()
}

/// The old resampler: 2-point linear interpolation of a one-shot clip at `pos` source frames.
fn linear(clip: &[f32], pos: f64) -> f32 {
    let n = clip.len();
    let p = pos.min((n - 1) as f64);
    let i0 = (p as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    clip[i0] + (clip[i1] - clip[i0]) * p.fract() as f32
}

fn rms(x: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for v in x {
        sum += v * v;
        n += 1;
    }
    (sum / n.max(1) as f64).sqrt()
}

/// A 44.1 kHz recording on a 48 kHz device: the error against the ideal tone is several times
/// smaller than linear interpolation's.
#[test]
fn a_44k1_clip_on_a_48k_device_is_closer_to_the_ideal_tone_than_linear_interpolation() {
    let (clip_rate, out_rate, hz, amp) = (44_100u32, 48_000u32, 5_000.0, 0.5);
    let clip = sine(hz, amp, clip_rate, clip_rate as usize / 4);
    let mut ac = center(out_rate);
    ac.register_sound("tone", AudioClip::from_mono(clip.clone(), clip_rate), AudioBus::Sfx, false);
    assert!(ac.play_sfx("tone", 0.0, 0.0, 1.0));
    let got = render(&mut ac, 4_000);
    let ideal = |k: usize| amp * (TAU * hz * k as f64 / out_rate as f64).sin();
    let span = 8..4_000;
    let err = rms(span.clone().map(|k| got[k] as f64 - ideal(k)));
    let err_linear = rms(span.map(|k| linear(&clip, k as f64 * clip_rate as f64 / out_rate as f64) as f64 - ideal(k)));
    println!("44.1k -> 48k, 5 kHz: rms error {err:.6}, linear {err_linear:.6}");
    assert!(err_linear > 0.005, "the linear reference has a measurable error ({err_linear})");
    assert!(err * 4.0 < err_linear, "rms error {err} is not 4x below linear interpolation's {err_linear}");
}

/// Pitching a clip down (reading between its frames) gains the same way.
#[test]
fn pitched_down_playback_is_closer_to_the_ideal_tone_than_linear_interpolation() {
    let (rate, hz, amp, pitch) = (16_000u32, 2_000.0, 0.5, 0.7f32);
    let clip = sine(hz, amp, rate, rate as usize / 2);
    let mut ac = center(rate);
    ac.register_sound("tone", AudioClip::from_mono(clip.clone(), rate), AudioBus::Sfx, false);
    assert!(ac.play_sfx_pitched("tone", 0.0, 0.0, 1.0, pitch));
    let got = render(&mut ac, 4_000);
    let ideal = |k: usize| amp * (TAU * hz * pitch as f64 * k as f64 / rate as f64).sin();
    let span = 8..4_000;
    let err = rms(span.clone().map(|k| got[k] as f64 - ideal(k)));
    let err_linear = rms(span.map(|k| linear(&clip, k as f64 * pitch as f64) as f64 - ideal(k)));
    println!("pitch 0.7, 2 kHz at 16 kHz: rms error {err:.6}, linear {err_linear:.6}");
    assert!(err * 4.0 < err_linear, "rms error {err} is not 4x below linear interpolation's {err_linear}");
}

/// Renders a `hz` tone (amplitude 0.5) from a `clip_rate` clip on an `out_rate` center at
/// `pitch` and returns, over frames 40..4000: the RMS error against the ideal tone at
/// `hz * pitch` (silence when that is above the output's Nyquist frequency), the same error for
/// linear interpolation, and the rendered level relative to the ideal tone's, in dB.
fn tone_at(hz: f64, clip_rate: u32, out_rate: u32, pitch: f32) -> (f64, f64, f64) {
    let amp = 0.5;
    let clip = sine(hz, amp, clip_rate, clip_rate as usize / 2);
    let mut ac = center(out_rate);
    ac.register_sound("tone", AudioClip::from_mono(clip.clone(), clip_rate), AudioBus::Sfx, false);
    assert!(ac.play_sfx_pitched("tone", 0.0, 0.0, 1.0, pitch));
    let got = render(&mut ac, 4_000);
    let step = pitch as f64 * clip_rate as f64 / out_rate as f64;
    let heard = hz * pitch as f64;
    let audible = heard < out_rate as f64 / 2.0;
    let ideal = |k: usize| if audible { amp * (TAU * heard * k as f64 / out_rate as f64).sin() } else { 0.0 };
    let span = 40..4_000;
    let err = rms(span.clone().map(|k| got[k] as f64 - ideal(k)));
    let err_linear = rms(span.clone().map(|k| linear(&clip, k as f64 * step) as f64 - ideal(k)));
    let level = rms(span.map(|k| got[k] as f64)) / (amp / 2f64.sqrt());
    (err, err_linear, 20.0 * level.log10())
}

/// Small and medium pitch-ups (and a 48 kHz clip on a 44.1 kHz device) are read through the
/// low-pass, which must not cost accuracy in the pass band: at every step between 1 and 2.5, a
/// tone the output can carry comes out closer to the ideal tone than linear interpolation gets
/// it, by at least 2x, and by at least 4x for a 5 kHz tone at the pitches the old triangular
/// filter made worse (1.05 to 1.5).
#[test]
fn pitching_up_is_closer_to_the_ideal_tone_than_linear_interpolation() {
    let mut cases: Vec<(f64, u32, u32, f32, f64)> = Vec::new();
    for pitch in [1.01f32, 1.02, 1.05, 1.1, 1.2, 1.3, 1.5, 1.7, 2.5] {
        cases.push((2_000.0, 44_100, 44_100, pitch, 2.0));
        // At most 10 kHz after the pitch-up: half the output's Nyquist frequency, or below.
        cases.push((4_000.0, 44_100, 44_100, pitch, 2.0));
    }
    for pitch in [1.05f32, 1.1, 1.2, 1.3, 1.5] {
        cases.push((5_000.0, 44_100, 44_100, pitch, 4.0));
    }
    // A 48 kHz recording on a 44.1 kHz device (step 1.088), and a 44.1 kHz one on a 48 kHz
    // device at pitch 1.1 (step 1.011, inside the crossfade from the plain read).
    cases.push((5_000.0, 48_000, 44_100, 1.0, 4.0));
    cases.push((5_000.0, 44_100, 48_000, 1.1, 4.0));
    for (hz, clip_rate, out_rate, pitch, factor) in cases {
        let (err, err_linear, _) = tone_at(hz, clip_rate, out_rate, pitch);
        println!("{hz} Hz, {clip_rate} on {out_rate}, pitch {pitch}: rms error {err:.6}, linear {err_linear:.6}");
        assert!(
            err * factor < err_linear,
            "{hz} Hz, {clip_rate} on {out_rate}, pitch {pitch}: rms error {err} is not {factor}x below linear's {err_linear}"
        );
    }
}

/// The pass band is flat at any step, integer or not, up to a step of 4: a tone that lands at or
/// below half the output's Nyquist frequency keeps its level within 0.15 dB.
#[test]
fn pitching_up_keeps_the_pass_band_flat() {
    for pitch in [1.1f32, 1.5, 2.0, 3.0, 4.0] {
        for heard in [1_000.0, 5_000.0, 11_025.0] {
            let (_, _, db) = tone_at(heard / pitch as f64, 44_100, 44_100, pitch);
            println!("pitch {pitch}, heard at {heard} Hz: level {db:.3} dB");
            assert!(db.abs() < 0.15, "pitch {pitch}, heard at {heard} Hz: level changed by {db} dB");
        }
    }
}

/// Tones that would land well above the output's Nyquist frequency (at least 1.36 times it) are
/// at least 45 dB down at any pitch, where linear interpolation folds them back at full level.
#[test]
fn pitching_up_far_past_nyquist_leaves_almost_no_alias() {
    let full = 0.5 / 2f64.sqrt();
    for (pitch, lands_at) in [
        (1.5f32, 30_000.0),
        (2.0, 30_000.0),
        (2.0, 40_000.0),
        (3.0, 34_000.0),
        (4.0, 60_000.0),
    ] {
        let (alias, alias_linear, _) = tone_at(lands_at / pitch as f64, 44_100, 44_100, pitch);
        let (db, db_linear) = (20.0 * (alias / full).log10(), 20.0 * (alias_linear / full).log10());
        println!("pitch {pitch}, would land at {lands_at} Hz: alias {db:.1} dB, linear {db_linear:.1} dB");
        assert!(db < -45.0, "pitch {pitch}, {lands_at} Hz: alias only {db} dB down");
        assert!(db_linear > -10.0, "pitch {pitch}, {lands_at} Hz: the linear reference should alias ({db_linear} dB)");
    }
}

/// Pitch 4 with the most pitch variation (a rate of 1.35) reads a clip at the device's rate at a
/// step of 5.4; a clip rate above the device's gets there at a lower pitch. The low-pass keeps
/// its shape there (it used to be squeezed into 32 clip frames above a step of 4, which let a
/// tone just above the Nyquist frequency through at -2.7 dB): a tone that would land just above
/// the Nyquist frequency comes out within 1 dB of its level at a step of 4 (about -13 dB), and
/// one that would land far above it is still at least 45 dB down.
#[test]
fn a_step_above_4_filters_like_a_step_of_4() {
    // 1.35 x 44.1 kHz: at pitch 4 on a 44.1 kHz device, the step a jittered pitch-4 voice of a
    // 44.1 kHz clip reaches.
    let fast_rate = 59_535u32;
    for lands_at in [23_152.5, 30_000.0, 40_000.0] {
        let (_, _, db_4) = tone_at(lands_at / 4.0, 44_100, 44_100, 4.0);
        let (_, _, db_5_4) = tone_at(lands_at / 4.0, fast_rate, 44_100, 4.0);
        println!("would land at {lands_at} Hz: {db_4:.1} dB at step 4, {db_5_4:.1} dB at step 5.4");
        if lands_at < 30_000.0 {
            assert!((db_5_4 - db_4).abs() < 1.0, "{lands_at} Hz: {db_5_4} dB at step 5.4, {db_4} dB at step 4");
        } else {
            assert!(db_5_4 < -45.0, "{lands_at} Hz: alias only {db_5_4} dB down");
        }
    }
    // A 44.1 kHz clip on an 8 kHz device (step 5.5) too.
    let (_, _, db) = tone_at(4_000.0 * 1.36, 44_100, 8_000, 1.0);
    println!("44.1 kHz clip on 8 kHz, would land at 1.36x Nyquist: {db:.1} dB");
    assert!(db < -45.0, "alias only {db} dB down");
}

/// A pitch sweep through 1 changes the tone smoothly: just above 1 the read is still almost the
/// plain interpolated one, so noise played at pitch 1 - 1e-5 and 1 + 1e-5 renders nearly the same
/// samples (a switch straight to the low-pass would change them by about 16 % of their
/// level, because the two reads treat the top octave differently).
#[test]
fn a_pitch_sweep_through_one_has_no_jump_in_tone() {
    let rate = 44_100u32;
    let mut x = 0x9E37_79B9u32;
    let noise: Vec<f32> = (0..rate / 4)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x & 0xFFFF) as f32 / 65_535.0 - 0.5
        })
        .collect();
    let play = |pitch: f32| {
        let mut ac = center(rate);
        ac.register_sound("noise", AudioClip::from_mono(noise.clone(), rate), AudioBus::Sfx, false);
        assert!(ac.play_sfx_pitched("noise", 0.0, 0.0, 1.0, pitch));
        render(&mut ac, 256)
    };
    let (below, above) = (play(1.0 - 1.0e-5), play(1.0 + 1.0e-5));
    let level = rms(below.iter().map(|&s| s as f64));
    let diff = rms(below.iter().zip(&above).map(|(a, b)| (a - b) as f64));
    println!("noise at pitch 1 -+ 1e-5: level {level:.5}, difference {diff:.6}");
    assert!(diff < level * 0.01, "difference {diff} across pitch 1 (level {level})");
}

/// A 15 kHz tone at pitch 2 would be a 30 kHz tone: above what a 44.1 kHz output can carry, so
/// whatever comes out is an alias (at 14.1 kHz). Linear interpolation passes it at full level;
/// the decimating read must cut it to less than a hundredth (-40 dB).
#[test]
fn pitching_up_past_nyquist_does_not_alias_at_full_level() {
    let (rate, hz, amp) = (44_100u32, 15_000.0, 0.5);
    let clip = sine(hz, amp, rate, rate as usize / 2);
    let mut ac = center(rate);
    ac.register_sound("tone", AudioClip::from_mono(clip.clone(), rate), AudioBus::Sfx, false);
    assert!(ac.play_sfx_pitched("tone", 0.0, 0.0, 1.0, 2.0));
    let got = render(&mut ac, 4_000);
    let span = 16..4_000;
    let alias = rms(span.clone().map(|k| got[k] as f64));
    let alias_linear = rms(span.map(|k| linear(&clip, 2.0 * k as f64) as f64));
    println!("pitch 2, 15 kHz at 44.1 kHz: alias rms {alias:.6}, linear {alias_linear:.6}");
    assert!(alias_linear > 0.3, "linear interpolation lets the alias through ({alias_linear})");
    assert!(alias * 100.0 < alias_linear, "alias rms {alias} is not 100x below linear interpolation's {alias_linear}");
}

/// Sounds in the pass band survive a pitch-up: a 1 kHz tone played at pitch 2 is a 2 kHz tone
/// within 0.1 dB of its level.
#[test]
fn pitching_up_keeps_the_level_of_low_tones() {
    let (rate, amp) = (44_100u32, 0.5);
    let clip = sine(1_000.0, amp, rate, rate as usize / 2);
    let mut ac = center(rate);
    ac.register_sound("tone", AudioClip::from_mono(clip, rate), AudioBus::Sfx, false);
    assert!(ac.play_sfx_pitched("tone", 0.0, 0.0, 1.0, 2.0));
    let got = render(&mut ac, 4_410);
    let level = rms(got[441..].iter().map(|&s| s as f64));
    let want = amp / 2f64.sqrt();
    let db = 20.0 * (level / want).log10();
    println!("pitch 2, 1 kHz: level {db:.3} dB");
    assert!(db.abs() < 0.1, "level changed by {db} dB");
    let crossings = got[441..].windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
    let heard_hz = crossings as f64 / 2.0 / ((4_410 - 441) as f64 / rate as f64);
    assert!((heard_hz - 2_000.0).abs() < 20.0, "heard {heard_hz} Hz");
}

/// A clip at the output rate and pitch 1 is passed through sample for sample (noise, so any
/// smoothing would show).
#[test]
fn a_clip_at_the_output_rate_is_passed_through_exactly() {
    let rate = 48_000u32;
    let mut x = 0x2545_F491u32;
    let noise: Vec<f32> = (0..rate / 2)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x & 0xFFFF) as f32 / 65_535.0 - 0.5
        })
        .collect();
    let mut ac = center(rate);
    ac.register_sound("noise", AudioClip::from_mono(noise.clone(), rate), AudioBus::Sfx, false);
    assert!(ac.play_sfx("noise", 0.0, 0.0, 1.0));
    let mut out = vec![0.0f32; 20_000 * 2];
    ac.render_stereo(&mut out);
    for (k, frame) in out.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(frame[0].to_bits(), (noise[k] * PAN).to_bits(), "frame {k}");
        assert_eq!(frame[1].to_bits(), (noise[k] * PAN).to_bits(), "frame {k}");
    }
}

/// A loop made of whole cycles stays smooth across its seam at any rate ratio and pitch: the
/// interpolator wraps from the last frame to the first, and so does the decimating read.
#[test]
fn a_seamless_loop_stays_smooth_across_the_seam() {
    let (clip_rate, hz, amp) = (8_000u32, 100.0, 0.5);
    // 0.05 s = 5 whole cycles, so the loop passes its seam 20 times a second.
    let clip = sine(hz, amp, clip_rate, 400);
    for (out_rate, pitch) in [(11_025u32, 1.0f32), (11_025, 0.63), (8_000, 2.5), (8_000, 4.0), (48_000, 1.0)] {
        let mut ac = center(out_rate);
        ac.register_sound("loop", AudioClip::from_mono(clip.clone(), clip_rate), AudioBus::Sfx, true);
        ac.update_emitters(&[EmitterFrame { id: "e".into(), sound: "loop".into(), gain: 1.0, pan: 0.0, pitch }]);
        // Let the emitter's gain glide settle, then look at one second (20+ seams).
        render(&mut ac, out_rate as usize);
        let got = render(&mut ac, out_rate as usize);
        let level = rms(got.iter().map(|&s| s as f64));
        assert!(level > 0.3 && level < 0.36, "rate {out_rate} pitch {pitch}: level {level}");
        // A sine of this frequency never moves faster than `amp * omega` per output frame.
        let omega = TAU * hz * pitch as f64 / out_rate as f64;
        let max_step = got.windows(2).map(|w| (w[1] - w[0]).abs() as f64).fold(0.0, f64::max);
        assert!(
            max_step < amp * omega * 1.05 + 1.0e-4,
            "rate {out_rate} pitch {pitch}: a step of {max_step} at the seam"
        );
    }
}

/// Clips shorter than the interpolator's four points, and a one-shot's last frames, read inside
/// the clip: nothing panics and nothing leaves the clip's range.
#[test]
fn tiny_clips_and_clip_ends_stay_in_range() {
    for frames in [1usize, 2, 3, 5] {
        for looping in [false, true] {
            for pitch in [0.25f32, 0.9, 1.0, 1.7, 4.0] {
                let mut ac = center(8_000);
                ac.register_sound("tiny", AudioClip::from_mono(vec![0.25; frames], 11_025), AudioBus::Sfx, looping);
                if looping {
                    ac.update_emitters(&[EmitterFrame {
                        id: "e".into(),
                        sound: "tiny".into(),
                        gain: 1.0,
                        pan: 0.0,
                        pitch,
                    }]);
                } else {
                    assert!(ac.play_sfx_pitched("tiny", 0.0, 0.0, 1.0, pitch));
                }
                let got = render(&mut ac, 64);
                // A constant clip is reproduced as that constant (times the emitter's fade-in).
                assert!(
                    got.iter().all(|s| s.is_finite() && (-1.0e-6..=0.25 + 1.0e-6).contains(s)),
                    "{frames} frames, looping {looping}, pitch {pitch}: {got:?}"
                );
            }
        }
    }
}
