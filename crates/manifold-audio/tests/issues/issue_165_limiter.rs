//! The output limiter (#165): `tanh` by default (as always), documented, and selectable with
//! `AudioCenter::set_limiter` (`Knee` is transparent up to 0.7, `Clip` up to full scale).

use manifold_audio::{AudioBus, AudioCenter, AudioClip, LIMITER_KNEE, OutputLimiter};

const SR: u32 = 8_000;
/// What a centred voice at gain 1 is multiplied by: the equal-power pan law.
const PAN: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Unit bus volumes and a 1 s clip `dc` holding `level`.
fn center(level: f32) -> AudioCenter {
    let mut ac = AudioCenter::new(SR);
    for b in AudioBus::ALL {
        ac.set_bus_volume(b, 1.0);
    }
    ac.register_sound("dc", AudioClip::from_mono(vec![level; SR as usize], SR), AudioBus::Sfx, false);
    ac
}

/// One rendered frame with `voices` copies of `dc` playing.
fn frame(ac: &mut AudioCenter, voices: usize) -> [f32; 2] {
    for _ in 0..voices {
        assert!(ac.play_sfx("dc", 0.0, 0.0, 1.0));
    }
    let mut out = [0.0f32; 2];
    ac.render_stereo(&mut out);
    out
}

#[test]
fn the_default_limiter_is_tanh_and_squashes_a_minus_3_db_clip_to_0_61() {
    let mut ac = center(1.0);
    assert_eq!(ac.limiter(), OutputLimiter::Tanh);
    assert_eq!(ac.inspect().limiter, OutputLimiter::Tanh);
    // A full-scale clip, centred: the pan law puts 0.707 (-3 dBFS) on each side, and tanh
    // brings that down to 0.61, as the issue reports.
    let out = frame(&mut ac, 1);
    assert_eq!(out[0].to_bits(), (1.0f32 * PAN).tanh().to_bits());
    assert_eq!(out[1].to_bits(), out[0].to_bits());
    assert!((out[0] - 0.6088).abs() < 1.0e-3, "{out:?}");
}

#[test]
fn knee_and_clip_leave_the_same_clip_at_its_level() {
    for mode in [OutputLimiter::Knee, OutputLimiter::Clip] {
        // 0.7 on each side after the pan law: at the knee, so untouched.
        let mut ac = center(LIMITER_KNEE / PAN - 1.0e-4);
        ac.set_limiter(mode);
        assert_eq!(ac.limiter(), mode);
        assert_eq!(ac.inspect().limiter, mode);
        let out = frame(&mut ac, 1);
        let want = (LIMITER_KNEE / PAN - 1.0e-4) * PAN;
        assert_eq!(out[0].to_bits(), want.to_bits(), "{mode:?}");
        assert_eq!(out[1].to_bits(), want.to_bits(), "{mode:?}");
    }
}

#[test]
fn a_dense_mix_stays_inside_full_scale_with_every_limiter() {
    // Eight overlapping voices of 0.4 sum to 2.26 per side.
    let sum = (0..8).fold(0.0f32, |acc, _| acc + 0.4 * PAN);
    let tanh = frame(&mut center(0.4), 8)[0];
    assert!((tanh - sum.tanh()).abs() < 1.0e-6, "{tanh}");

    let mut ac = center(0.4);
    ac.set_limiter(OutputLimiter::Knee);
    let knee = frame(&mut ac, 8)[0];
    assert!(knee > tanh && knee <= 1.0, "knee {knee}, tanh {tanh}");

    let mut ac = center(0.4);
    ac.set_limiter(OutputLimiter::Clip);
    assert_eq!(frame(&mut ac, 8), [1.0, 1.0]);
}

#[test]
fn the_curves_are_monotonic_bounded_odd_and_smooth_at_the_knee() {
    for mode in [OutputLimiter::Tanh, OutputLimiter::Knee, OutputLimiter::Clip] {
        let mut last = -1.0f32;
        for i in 0..=8_000 {
            let x = i as f32 * 0.001;
            let y = mode.apply(x);
            assert!(y >= last, "{mode:?} is not monotonic at {x}");
            assert!((0.0..=1.0).contains(&y), "{mode:?}: {x} -> {y}");
            assert_eq!(mode.apply(-x), -y, "{mode:?} is not odd at {x}");
            last = y;
        }
        assert_eq!(mode.apply(0.0), 0.0);
    }
    // Knee: identity up to the knee, and no corner there (slope 1 on both sides).
    let k = OutputLimiter::Knee;
    for x in [0.0f32, 0.1, 0.35, 0.699, LIMITER_KNEE] {
        assert_eq!(k.apply(x), x);
    }
    let slope = (k.apply(LIMITER_KNEE + 1.0e-3) - k.apply(LIMITER_KNEE)) / 1.0e-3;
    assert!((slope - 1.0).abs() < 1.0e-2, "slope past the knee {slope}");
    // The documented table (docs/AUDIO.md, `OutputLimiter`).
    for (x, tanh, knee) in [
        (0.25f32, 0.245f32, 0.25f32),
        (0.5, 0.462, 0.5),
        (0.707, 0.609, 0.707),
        (1.0, 0.762, 0.928),
        (2.0, 0.964, 1.0),
    ] {
        assert!((OutputLimiter::Tanh.apply(x) - tanh).abs() < 6.0e-4, "tanh({x})");
        assert!((OutputLimiter::Knee.apply(x) - knee).abs() < 6.0e-4, "knee({x})");
        assert_eq!(OutputLimiter::Clip.apply(x), x.min(1.0));
    }
}

#[test]
fn changing_the_limiter_changes_nothing_else() {
    let mut a = center(0.3);
    let mut b = center(0.3);
    assert!(a.play_sfx("dc", 0.0, 0.0, 1.0));
    assert!(b.play_sfx("dc", 0.0, 0.0, 1.0));
    let mut out = vec![0.0f32; 200];
    a.render_stereo(&mut out);
    b.render_stereo(&mut out);
    b.set_limiter(OutputLimiter::Knee);
    let (sa, sb) = (a.inspect(), b.inspect());
    assert_eq!((sa.clock_frames, sa.active_voices), (sb.clock_frames, sb.active_voices));
    assert_eq!(sb.clock_frames, 100);
    // Below the knee the two limiters differ only by tanh's compression.
    let (mut fa, mut fb) = ([0.0f32; 2], [0.0f32; 2]);
    a.render_stereo(&mut fa);
    b.render_stereo(&mut fb);
    assert_eq!(fb[0], 0.3 * PAN);
    assert_eq!(fa[0], (0.3 * PAN).tanh());
}

#[test]
fn the_limiter_is_named_in_snake_case_in_status_files() {
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Doc {
        limiter: OutputLimiter,
    }
    for (mode, name) in [
        (OutputLimiter::Tanh, "tanh"),
        (OutputLimiter::Knee, "knee"),
        (OutputLimiter::Clip, "clip"),
    ] {
        let text = toml::to_string(&Doc { limiter: mode }).unwrap();
        assert_eq!(text.trim(), format!("limiter = \"{name}\""));
        assert_eq!(toml::from_str::<Doc>(&text).unwrap().limiter, mode);
    }
}
