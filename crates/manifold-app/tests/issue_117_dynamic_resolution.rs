//! Issue 117: `--target-fps` dynamic resolution settles instead of hunting, and its numbers are
//! tunable ([`AppOptions::dynamic_resolution`]).

use manifold_app::{AppOptions, DynamicResolution, DynamicResolutionController, dynamic_render_height};

const TARGET: f32 = 60.0;
const FULL: u32 = 720;
/// A 60 Hz frame.
const DT: f32 = 1.0 / 60.0;

/// A game that holds 60 fps (vsync) up to `limit` traced rows and slows in proportion above.
fn fps_at(height: u32, limit: u32) -> f32 {
    if height <= limit { TARGET } else { TARGET * limit as f32 / height as f32 }
}

/// Runs `secs` of play and returns `(time, height)` of every change of the traced height.
fn simulate(tuning: DynamicResolution, limit: impl Fn(f32) -> u32, secs: f32) -> Vec<(f32, u32)> {
    let mut c = DynamicResolutionController::new();
    let mut height = FULL;
    let mut fps = fps_at(height, limit(0.0));
    let mut changes = Vec::new();
    let mut t = 0.0f32;
    while t < secs {
        // The app smooths the frame rate the same way (a 10 % blend per frame).
        fps = fps * 0.9 + fps_at(height, limit(t)) * 0.1;
        if let Some(next) = c.step(&tuning, DT, fps, TARGET, height, FULL)
            && next != height
        {
            height = next;
            changes.push((t, next));
        }
        t += DT;
    }
    changes
}

/// What the window did before: one memoryless `dynamic_render_height` step every 0.5 s.
fn simulate_old(limit: impl Fn(f32) -> u32, secs: f32) -> Vec<(f32, u32)> {
    let mut height = FULL;
    let mut fps = fps_at(height, limit(0.0));
    let (mut timer, mut t) = (0.0f32, 0.0f32);
    let mut changes = Vec::new();
    while t < secs {
        fps = fps * 0.9 + fps_at(height, limit(t)) * 0.1;
        timer += DT;
        if timer >= 0.5 {
            timer = 0.0;
            let next = dynamic_render_height(height, 1.0 / fps, TARGET, 360, FULL);
            if next != height {
                height = next;
                changes.push((t, next));
            }
        }
        t += DT;
    }
    changes
}

#[test]
fn the_height_settles_instead_of_hunting() {
    // Steady load: the game holds the target at 500 rows or fewer.
    let old = simulate_old(|_| 500, 120.0);
    // The same with the load swaying by 6 % as the player looks around.
    let sway = |t: f32| (500.0 * (1.0 + 0.06 * (t * 0.9).sin())) as u32;
    let old_sway = simulate_old(sway, 120.0);
    assert!(old_sway.len() > 40, "the old controller hunted: {} changes in two minutes", old_sway.len());
    let new_sway = simulate(DynamicResolution::default(), sway, 120.0);
    eprintln!(
        "issue 117: changes in 120 s, swaying load: old {}, new {}: {new_sway:?}",
        old_sway.len(),
        new_sway.len()
    );
    assert!(new_sway.len() <= 10, "{} changes with a swaying load: {new_sway:?}", new_sway.len());

    let steady = simulate(DynamicResolution::default(), |_| 500, 300.0);
    eprintln!("issue 117: changes, steady load: old {} in 120 s, new {} in 300 s: {steady:?}", old.len(), steady.len());
    assert!(steady.len() <= 3 && steady.len() < old.len(), "{steady:?}");
    // It found a height near what the game holds, not the floor.
    let last = steady.last().expect("the height must come down from 720").1;
    assert!((440..=540).contains(&last), "settled at {last}");
}

/// Runs `secs` of play of a game with a cliff: 60 fps up to `limit` rows, 40 above.
fn simulate_cliff(tuning: DynamicResolution, limit: u32, secs: f32) -> Vec<(f32, u32)> {
    let mut c = DynamicResolutionController::new();
    let mut height = FULL;
    let mut changes = Vec::new();
    let mut t = 0.0f32;
    while t < secs {
        let fps = if height <= limit { TARGET } else { 40.0 };
        if let Some(next) = c.step(&tuning, DT, fps, TARGET, height, FULL)
            && next != height
        {
            height = next;
            changes.push((t, next));
        }
        t += DT;
    }
    changes
}

#[test]
fn a_height_that_failed_is_retried_rarely_and_undone_at_once() {
    let tuning = DynamicResolution::default();
    let changes = simulate_cliff(tuning, 500, 400.0);
    eprintln!("issue 117: cliff at 500 rows: {changes:?}");
    let last = changes.last().unwrap().1;
    assert!((440..=500).contains(&last), "settled at {last}");
    // Every history restart is at least one decision interval after the one before.
    for w in changes.windows(2) {
        assert!(w[1].0 - w[0].0 >= tuning.interval_secs - 0.05, "{w:?}");
    }
    // The height above the settled one is too slow. It is tried again, but no sooner than the
    // retry wait, each failed try is undone at once, and the wait doubles up to its cap.
    let retried = changes[changes.len() - 2].1;
    assert!(retried > 500, "the last try was above the cliff: {retried}");
    let tries: Vec<f32> = changes.iter().filter(|c| c.1 == retried).map(|c| c.0).collect();
    assert!(tries.len() >= 3, "{retried} px tried {} times: {changes:?}", tries.len());
    let gaps: Vec<f32> = tries.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(gaps.iter().all(|&g| g >= tuning.retry_backoff_secs), "retry gaps {gaps:?}");
    assert!(gaps.windows(2).all(|g| g[1] > g[0] * 1.5 || g[1] >= tuning.max_backoff_secs), "retry gaps {gaps:?}");
    for (i, c) in changes.iter().enumerate().filter(|(_, c)| c.1 == retried) {
        let undone = changes.get(i + 1).expect("a failed try is undone");
        assert_eq!(undone.1, last, "back to the height that held");
        assert!(undone.0 - c.0 <= tuning.interval_secs + 0.05, "undone at the next decision");
    }
}

#[test]
fn a_game_that_always_meets_the_target_keeps_full_height() {
    assert!(simulate(DynamicResolution::default(), |_| 4000, 120.0).is_empty());
}

#[test]
fn the_height_comes_back_when_the_load_goes() {
    // A heavy minute (holds 60 only up to 450 rows), then a light scene.
    let limit = |t: f32| if t < 60.0 { 450 } else { 4000 };
    let changes = simulate(DynamicResolution::default(), limit, 240.0);
    let low = changes.iter().filter(|c| c.0 < 60.0).map(|c| c.1).min().unwrap();
    assert!((360..=450).contains(&low), "lowest height in the heavy minute: {low}");
    assert_eq!(changes.last().unwrap().1, FULL, "back at the full height: {changes:?}");
}

#[test]
fn tunables_are_honoured() {
    // The reporting game's own numbers: a floor of 70 % and gentler thresholds.
    let tuning =
        DynamicResolution { interval_secs: 3.0, min_fraction: 0.7, step_down: 0.9, ..DynamicResolution::default() };
    assert_eq!(tuning.floor(FULL), 504);
    assert_eq!(DynamicResolution::default().floor(FULL), 360);
    assert_eq!(DynamicResolution::default().floor(240), 240, "a short view keeps its own height");
    assert_eq!(DynamicResolution { min_height: 0, ..DynamicResolution::default() }.floor(FULL), 1);

    // A game far too slow for any height: it stops at the floor, stepping every 3 s by 10 %.
    let changes = simulate(tuning, |_| 100, 60.0);
    assert_eq!(changes.last().unwrap().1, 504);
    assert_eq!(changes[0].1, 648);
    for w in changes.windows(2) {
        assert!(w[1].0 - w[0].0 >= 3.0 - 0.05, "{w:?}");
    }

    // A decision comes only every interval; a pause starts the interval again.
    let mut c = DynamicResolutionController::new();
    let quick = DynamicResolution { interval_secs: 1.0, ..DynamicResolution::default() };
    assert_eq!(c.step(&quick, 0.5, 20.0, TARGET, FULL, FULL), None);
    c.pause();
    assert_eq!(c.step(&quick, 0.5, 20.0, TARGET, FULL, FULL), None);
    assert_eq!(c.step(&quick, 0.5, 20.0, TARGET, FULL, FULL), Some(616));
    assert_eq!(c.height(), Some(616));
    assert_eq!(c.avoided_height(), Some(FULL));
    // A new full height (the window was resized) forgets the height that failed.
    assert!(c.step(&quick, 1.0, TARGET, TARGET, 0, 1080).is_some());
    assert_eq!(c.avoided_height(), None);
}

#[test]
fn bad_tunables_are_repaired() {
    let bad = DynamicResolution {
        interval_secs: f32::NAN,
        lower_below: 7.0,
        step_down: -1.0,
        step_up: 0.0,
        min_height: 360,
        min_fraction: f32::INFINITY,
        raise_after_secs: -3.0,
        retry_backoff_secs: 50.0,
        max_backoff_secs: 1.0,
    }
    .sanitized();
    let def = DynamicResolution::default();
    assert_eq!(bad.interval_secs, def.interval_secs);
    assert_eq!((bad.lower_below, bad.step_down, bad.step_up), (0.94, 0.5, 1.01));
    assert_eq!((bad.min_fraction, bad.raise_after_secs), (0.0, 0.0));
    assert_eq!((bad.retry_backoff_secs, bad.max_backoff_secs), (50.0, 50.0));
    assert_eq!(def.sanitized(), def);

    // Bad timing never moves the height, and the controller never returns 0.
    let mut c = DynamicResolutionController::new();
    for fps in [f32::NAN, 0.0, -5.0, f32::INFINITY] {
        assert_eq!(c.step(&def, 2.0, fps, TARGET, 500, FULL), Some(500), "{fps}");
    }
    assert_eq!(c.step(&def, 2.0, 30.0, f32::NAN, 500, FULL), Some(500));
    assert_eq!(c.step(&def, f32::NAN, 30.0, TARGET, 500, FULL), None);
    assert_eq!(DynamicResolutionController::new().step(&def, 2.0, 1.0, TARGET, 0, 0), Some(1));
}

#[test]
fn options_carry_the_default_tunables() {
    let o = AppOptions::from_args(&["--target-fps".to_string(), "60".to_string()]);
    assert_eq!(o.target_fps, Some(60.0));
    assert_eq!(o.dynamic_resolution, DynamicResolution::default());
    let d = DynamicResolution::default();
    assert_eq!((d.interval_secs, d.lower_below, d.step_down, d.step_up), (1.5, 0.90, 0.85, 1.10));
    assert_eq!((d.min_height, d.raise_after_secs, d.retry_backoff_secs, d.max_backoff_secs), (360, 4.0, 15.0, 120.0));
}
