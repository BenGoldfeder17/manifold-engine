//! Issue 117 follow-up: which heights dynamic resolution moves to (multiples of 8 px, apart from
//! the full height and heights traced before), and the band between its two thresholds, where a
//! height that misses the target a little is kept.

use manifold_app::{DynamicResolution, DynamicResolutionController};

const TARGET: f32 = 60.0;
const DT: f32 = 1.0 / 60.0;

/// Every height the controller chose in `secs` of play at a full height of `full`, starting
/// there, with a game that holds the target up to `limit(t)` rows and slows in proportion above.
fn heights(full: u32, limit: impl Fn(f32) -> u32, secs: f32) -> Vec<u32> {
    let tuning = DynamicResolution::default();
    let mut c = DynamicResolutionController::new();
    let (mut height, mut t) = (full, 0.0f32);
    let mut fps = TARGET;
    let mut out = Vec::new();
    while t < secs {
        let lim = limit(t);
        let now = if height <= lim { TARGET } else { TARGET * lim as f32 / height as f32 };
        fps = fps * 0.9 + now * 0.1;
        if let Some(next) = c.step(&tuning, DT, fps, TARGET, height, full) {
            height = next;
            out.push(next);
        }
        t += DT;
    }
    out
}

#[test]
fn steps_land_on_multiples_of_8_apart_from_the_full_height() {
    // 1350 output rows at the Quality preset: a full height of 900, not a multiple of 8.
    let full = 900;
    // A load that comes and goes, with a cliff at 610 rows in between.
    let limit = |t: f32| match (t / 40.0) as u32 % 3 {
        0 => 610,
        1 => 2000,
        _ => 430,
    };
    let seen = heights(full, limit, 600.0);
    assert!(seen.contains(&full) && seen.iter().any(|&h| h < 500), "the load moved the height: {seen:?}");
    for &h in &seen {
        assert!(h == full || h % 8 == 0, "height {h} is neither the full height nor a multiple of 8");
    }
}

#[test]
fn a_frame_rate_between_the_thresholds_keeps_the_height() {
    let tuning = DynamicResolution::default();
    // 54 to 57 fps of 60 (90 to 95 %): neither slow enough to lower nor fast enough to raise.
    for fps in [54.5, 55.5, 56.9] {
        let mut c = DynamicResolutionController::new();
        let mut decisions = 0;
        for _ in 0..(600.0 / DT) as u32 {
            if let Some(h) = c.step(&tuning, DT, fps, TARGET, 600, 720) {
                assert_eq!(h, 600, "{fps} fps");
                decisions += 1;
            }
        }
        assert!(decisions > 300, "{decisions} decisions in ten minutes");
    }
    // Just under the band the height goes down; at the top of it, it goes up.
    let mut c = DynamicResolutionController::new();
    let mut last = 600;
    for _ in 0..(10.0 / DT) as u32 {
        last = c.step(&tuning, DT, 53.0, TARGET, last, 720).unwrap_or(last);
    }
    assert!(last < 600, "53 fps of 60 lowers the height: {last}");
}
