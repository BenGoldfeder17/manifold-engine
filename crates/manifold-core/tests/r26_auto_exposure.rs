use manifold_core::Rng;
use manifold_core::view::{AutoExposure, EXPOSURE_METER_TILES, ExposureMode, PostEffectsState, exposure_meter_tiles};

fn log_normal_image(seed: u64, w: u32, h: u32, median: f32, spread_stops: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    // Generate spatially coherent 4x4-pixel blocks so tile means keep spread instead of
    // collapsing under i.i.d. pixel noise.
    let bw = w.div_ceil(4) as usize;
    let bh = h.div_ceil(4) as usize;
    let mut blocks = Vec::with_capacity(bw * bh);
    for _ in 0..(bw * bh) {
        let u1 = rng.f32().max(1.0e-7);
        let u2 = rng.f32();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        blocks.push(median * (z * spread_stops).exp2());
    }
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(blocks[(y as usize / 4) * bw + (x as usize / 4)]);
        }
    }
    out
}

#[test]
fn auto_exposure_defaults_and_json() {
    let a = AutoExposure::default();
    assert_eq!(a.compensation_ev, 0.0);
    assert_eq!(a.min_ev100, -4.0);
    assert_eq!(a.max_ev100, 16.0);
    assert_eq!(a.speed_up, 3.0);
    assert_eq!(a.speed_down, 1.0);
    assert_eq!(a.low_cut, 0.10);
    assert_eq!(a.high_cut, 0.95);

    let mode = ExposureMode::Auto(a);
    let json = serde_json::to_string(&mode).unwrap();
    let round_trip: ExposureMode = serde_json::from_str(&json).unwrap();
    assert_eq!(round_trip, mode);

    let partial: AutoExposure = serde_json::from_str(r#"{"compensation_ev": 1.0}"#).unwrap();
    assert_eq!(partial, AutoExposure { compensation_ev: 1.0, ..AutoExposure::default() });
}

#[test]
fn sanitized_repairs_bad_parameters() {
    let def = AutoExposure::default();
    let nans = AutoExposure {
        compensation_ev: f32::NAN,
        min_ev100: f32::NAN,
        max_ev100: f32::INFINITY,
        speed_up: f32::NAN,
        speed_down: f32::NEG_INFINITY,
        low_cut: f32::NAN,
        high_cut: f32::NAN,
    };
    assert_eq!(nans.sanitized(), def);

    let swapped = AutoExposure {
        min_ev100: 10.0,
        max_ev100: 2.0,
        low_cut: 0.9,
        high_cut: 0.1,
        speed_up: -1.0,
        speed_down: 500.0,
        ..def
    }
    .sanitized();
    assert_eq!(swapped.min_ev100, 2.0);
    assert_eq!(swapped.max_ev100, 10.0);
    assert_eq!(swapped.low_cut, 0.0);
    assert_eq!(swapped.high_cut, 1.0);
    assert_eq!(swapped.speed_up, 0.0);
    assert_eq!(swapped.speed_down, 100.0);

    let clamped = AutoExposure { min_ev100: -50.0, max_ev100: 99.0, ..def }.sanitized();
    assert_eq!(clamped.min_ev100, -10.0);
    assert_eq!(clamped.max_ev100, 24.0);
}

#[test]
fn uniform_luminance_gives_log2_plus_three() {
    let img = vec![100.0_f32; 64 * 36];
    let tiles = exposure_meter_tiles(&img, 64, 36);
    assert_eq!(tiles.len(), (EXPOSURE_METER_TILES * EXPOSURE_METER_TILES) as usize);
    let ev = AutoExposure::default().target_ev100(&tiles).unwrap();
    let expected = 100.0_f32.log2() + 3.0;
    assert!((ev - expected).abs() <= 1.0e-4, "ev={ev} expected={expected}");
}

#[test]
fn scaling_the_scene_shifts_ev_by_its_log2() {
    let base = log_normal_image(7, 160, 90, 1.0, 1.5);
    let scaled: Vec<f32> = base.iter().map(|&v| v * 333.0).collect();
    let ae = AutoExposure::default();
    let ev1 = ae.target_ev100(&exposure_meter_tiles(&base, 160, 90)).unwrap();
    let ev2 = ae.target_ev100(&exposure_meter_tiles(&scaled, 160, 90)).unwrap();
    let diff = ev2 - ev1;
    let expected = 333.0_f32.log2();
    assert!((diff - expected).abs() <= 0.01, "diff={diff} expected={expected}");
}

#[test]
fn cuts_ignore_a_small_very_bright_region() {
    let base = log_normal_image(7, 160, 90, 1.0, 1.5);
    let mut spiked = base.clone();
    for y in 0..4usize {
        for x in 0..6usize {
            spiked[y * 160 + x] = 1.0e9;
        }
    }
    let ae = AutoExposure::default();
    let ev_clean = ae.target_ev100(&exposure_meter_tiles(&base, 160, 90)).unwrap();
    let ev_spiked = ae.target_ev100(&exposure_meter_tiles(&spiked, 160, 90)).unwrap();
    assert!((ev_spiked - ev_clean).abs() <= 0.02, "clean={ev_clean} spiked={ev_spiked}");
}

#[test]
fn clamp_then_compensation() {
    let img = vec![1.0e-6_f32; 64 * 36];
    let tiles = exposure_meter_tiles(&img, 64, 36);
    let ae0 = AutoExposure::default();
    assert_eq!(ae0.target_ev100(&tiles).unwrap(), ae0.min_ev100);
    let ae1 = AutoExposure { compensation_ev: 1.0, ..ae0 };
    assert_eq!(ae1.target_ev100(&tiles).unwrap(), ae1.min_ev100 - 1.0);
}

#[test]
fn nan_samples_are_skipped() {
    let w = 128u32;
    let h = 128u32;
    let clean = vec![10.0_f32; (w * h) as usize];
    let mut with_nan = clean.clone();
    for ty in 0..16u32 {
        for tx in 0..16u32 {
            let x = tx * 8;
            let y = ty * 8;
            with_nan[(y * w + x) as usize] = f32::NAN;
        }
    }
    let t_clean = exposure_meter_tiles(&clean, w, h);
    let t_nan = exposure_meter_tiles(&with_nan, w, h);
    for (i, (a, b)) in t_clean.iter().zip(t_nan.iter()).enumerate() {
        assert!((a[0] - b[0]).abs() <= 1.0e-5, "tile {i}: clean={a:?} nan={b:?}");
        assert!((a[1] - b[1]).abs() <= 1.0e-6, "tile {i} weight: clean={a:?} nan={b:?}");
    }
}

#[test]
fn adapt_steps() {
    let ae = AutoExposure::default();
    let dt = 1.0_f32 / 60.0;
    let up = ae.adapt(0.0, 4.0, dt);
    let expect_up = 4.0 * (1.0 - (-0.05_f32).exp());
    assert!((up - expect_up).abs() <= 1.0e-5, "up={up} expect={expect_up}");

    let down = ae.adapt(4.0, 0.0, dt);
    let expect_down = 4.0 + (0.0 - 4.0) * (1.0 - (-dt * ae.speed_down).exp());
    assert!((down - expect_down).abs() <= 1.0e-5, "down={down} expect={expect_down}");

    assert_eq!(ae.adapt(3.5, 9.0, 0.0), 3.5);
}

#[test]
fn square_wave_targets_do_not_oscillate() {
    let ae = AutoExposure::default();
    let dt = 1.0_f32 / 60.0;
    let mut ev = 0.0_f32;
    let mut min_after = f32::INFINITY;
    let mut max_after = f32::NEG_INFINITY;
    for frame in 0..600u32 {
        let target = if frame % 2 == 0 { 4.0 } else { -4.0 };
        ev = ae.adapt(ev, target, dt);
        assert!((-4.0..=4.0).contains(&ev), "frame {frame}: ev={ev} out of [-4, 4]");
        if frame >= 120 {
            min_after = min_after.min(ev);
            max_after = max_after.max(ev);
        }
    }
    let swing = max_after - min_after;
    assert!(swing < 0.3, "peak-to-peak swing {swing:.4} EV >= 0.3");
}

#[test]
fn photographic_selects_auto() {
    let p = PostEffectsState::photographic();
    assert_eq!(p.exposure_mode, ExposureMode::Auto(AutoExposure::default()));
}
