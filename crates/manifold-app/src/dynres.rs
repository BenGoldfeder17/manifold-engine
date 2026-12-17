//! Dynamic resolution (`--target-fps`): the tunables ([`DynamicResolution`]) and the controller
//! that picks the traced height ([`DynamicResolutionController`]).
//!
//! Every change of the traced height resizes the render targets and restarts the temporal
//! history (the denoiser and the upscaler start again, which shows as a moment of shimmer), so
//! the controller is built to change it rarely: it decides on a slow clock, lowers the height
//! only when the frame rate is clearly under the target, raises it only after the target has
//! been met for a while, and remembers the height that last proved too slow so it does not climb
//! straight back to it.

use manifold_render::RenderConfig;

/// Tunables of dynamic resolution ([`crate::AppOptions::dynamic_resolution`]; it runs only when
/// [`crate::AppOptions::target_fps`] is set). Build it with `..DynamicResolution::default()`.
/// Out-of-range values are repaired when used ([`DynamicResolution::sanitized`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicResolution {
    /// Seconds of play between two decisions. Default 1.5 (0.1 to 60).
    pub interval_secs: f32,
    /// The height is lowered when the smoothed frame rate is below this fraction of the target.
    /// Default 0.90 (0.5 to 0.94). Between it and 0.95 of the target the height is kept for as
    /// long as the frame rate stays there, so the game can settle a little under the target (54
    /// to 57 fps of 60 by default); raise it toward 0.94 to stay closer to the target at the
    /// cost of more steps.
    pub lower_below: f32,
    /// Factor of one step down. Default 0.85 (0.5 to 0.98).
    pub step_down: f32,
    /// Factor of one step up. Default 1.10 (1.01 to 1.5).
    pub step_up: f32,
    /// Lowest traced height in pixels. Default 360; a view shorter than this keeps its own
    /// height. 0 means no fixed floor.
    pub min_height: u32,
    /// Lowest traced height as a fraction of the full one (the preset's height, or
    /// `--max-render-height` when lower). Default 0 (off); 0.7 never goes below 70 %. The higher
    /// of this and `min_height` is the floor.
    pub min_fraction: f32,
    /// Seconds the frame rate must meet the target (at least 95 % of it) without a break before
    /// the height is raised. Default 4 (0 to 600).
    pub raise_after_secs: f32,
    /// After a step down, seconds before the height may be raised back to the height that was
    /// too slow (or above it). Default 15 (0 to 3600). A step up that proves too slow is undone
    /// and doubles the wait, up to `max_backoff_secs`; one that holds clears it.
    pub retry_backoff_secs: f32,
    /// Longest wait between retries. Default 120 (at least `retry_backoff_secs`).
    pub max_backoff_secs: f32,
}

impl Default for DynamicResolution {
    fn default() -> Self {
        Self {
            interval_secs: 1.5,
            lower_below: 0.90,
            step_down: 0.85,
            step_up: 1.10,
            min_height: 360,
            min_fraction: 0.0,
            raise_after_secs: 4.0,
            retry_backoff_secs: 15.0,
            max_backoff_secs: 120.0,
        }
    }
}

/// The frame rate counts as meeting the target from this fraction of it (vsync holds a game that
/// could go faster a hair under the refresh rate).
const MEETS_TARGET: f32 = 0.95;
/// Heights a step lowers or raises to are multiples of this many pixels, and a step moves at
/// least this far. The full height, the height the controller started from and a height it goes
/// back to after a failed step up are kept as they are (they were traced before, or are the
/// preset's own height).
const HEIGHT_STEP: u32 = 8;

impl DynamicResolution {
    /// The tunables with every value in its range: a value that is not a number takes the
    /// default, the others are clamped to the ranges given on the fields.
    pub fn sanitized(self) -> Self {
        let def = Self::default();
        let fix = |v: f32, d: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        let retry_backoff_secs = fix(self.retry_backoff_secs, def.retry_backoff_secs, 0.0, 3600.0);
        Self {
            interval_secs: fix(self.interval_secs, def.interval_secs, 0.1, 60.0),
            lower_below: fix(self.lower_below, def.lower_below, 0.5, 0.94),
            step_down: fix(self.step_down, def.step_down, 0.5, 0.98),
            step_up: fix(self.step_up, def.step_up, 1.01, 1.5),
            min_height: self.min_height,
            min_fraction: fix(self.min_fraction, def.min_fraction, 0.0, 1.0),
            raise_after_secs: fix(self.raise_after_secs, def.raise_after_secs, 0.0, 600.0),
            retry_backoff_secs,
            max_backoff_secs: fix(self.max_backoff_secs, def.max_backoff_secs, 0.0, 3600.0).max(retry_backoff_secs),
        }
    }

    /// The lowest height the controller goes to when the full height is `max_h`.
    pub fn floor(&self, max_h: u32) -> u32 {
        let s = self.sanitized();
        let frac = (max_h as f32 * s.min_fraction).ceil() as u32;
        s.min_height.max(frac).min(max_h).max(1)
    }
}

/// Dynamic resolution's state: the height it last chose and what it has learned about the load.
/// The window loop owns one; a game that sizes its own frames can run one too, calling
/// [`DynamicResolutionController::step`] once a frame and writing the result to
/// [`RenderConfig::max_render_height`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicResolutionController {
    /// Seconds of play since the last decision.
    pub(crate) timer: f32,
    height: Option<u32>,
    /// Seconds the target has been met without a break.
    ok_secs: f32,
    /// The lowest height known to be too slow, and seconds of play since it failed.
    failed_height: Option<u32>,
    since_fail: f32,
    /// Seconds to wait before retrying `failed_height` (0 until the first failure).
    backoff: f32,
    /// The height the last change stepped up from, while a failure would still be that step's
    /// doing (it is then undone, and the wait before the next try doubles).
    raised_from: Option<u32>,
    /// The full height the memory above was learned at.
    learned_max: u32,
}

impl DynamicResolutionController {
    pub fn new() -> Self {
        Self::default()
    }

    /// The height last chosen (`None` before the first decision).
    pub fn height(&self) -> Option<u32> {
        self.height
    }

    /// The height that last proved too slow, while the controller still avoids it.
    pub fn avoided_height(&self) -> Option<u32> {
        self.failed_height
    }

    /// Call on a frame that must not count (a menu, a pause, a view the cap cannot change): the
    /// next decision comes a full interval after play resumes, and the time the target had been
    /// met starts again.
    pub fn pause(&mut self) {
        self.timer = 0.0;
        self.ok_secs = 0.0;
    }

    /// One frame of play lasting `dt` seconds at the smoothed frame rate `fps`, aiming at
    /// `target_fps`. `traced_h` is the height traced now (the start when nothing was chosen
    /// yet) and `max_h` the full height. Returns the height to trace at when a decision was due
    /// (every [`DynamicResolution::interval_secs`]; it may equal the current one), else `None`.
    /// The result lies between [`DynamicResolution::floor`] and `max_h`.
    pub fn step(
        &mut self,
        tuning: &DynamicResolution,
        dt: f32,
        fps: f32,
        target_fps: f32,
        traced_h: u32,
        max_h: u32,
    ) -> Option<u32> {
        let t = tuning.sanitized();
        if dt.is_finite() && dt > 0.0 {
            self.timer += dt;
        }
        if self.timer < t.interval_secs {
            return None;
        }
        let elapsed = self.timer;
        self.timer = 0.0;

        let max_h = max_h.max(1);
        let floor = t.floor(max_h);
        // A new full height (window resized, preset or cap changed): what was learned is void.
        if self.learned_max != max_h {
            self.learned_max = max_h;
            self.failed_height = None;
            self.backoff = 0.0;
            self.raised_from = None;
            self.ok_secs = 0.0;
        }
        let current = self.height.unwrap_or(traced_h).clamp(floor, max_h);
        self.since_fail += elapsed;

        let timing_ok = fps.is_finite() && fps > 0.0 && target_fps.is_finite() && target_fps > 0.0;
        let mut next = current;
        if !timing_ok {
            self.ok_secs = 0.0;
        } else if fps < t.lower_below * target_fps {
            self.ok_secs = 0.0;
            // A failure right after a step up is that step's doing: go back to the height that
            // held, and wait twice as long before the next try.
            let undo = self.raised_from.take().filter(|&from| from < current);
            let lowered = snap((current as f32 * t.step_down).round() as u32).min(current.saturating_sub(HEIGHT_STEP));
            next = undo.unwrap_or(lowered).max(floor);
            if next < current {
                self.backoff = if undo.is_some() && self.backoff > 0.0 {
                    (self.backoff * 2.0).min(t.max_backoff_secs)
                } else {
                    t.retry_backoff_secs
                };
                self.failed_height = Some(current);
                self.since_fail = 0.0;
            }
        } else if fps >= MEETS_TARGET * target_fps {
            self.ok_secs += elapsed;
            if self.ok_secs >= t.raise_after_secs {
                // A retry of the failed height that has held this long: forget the failure.
                if self.failed_height.is_some_and(|f| current >= f) {
                    self.failed_height = None;
                    self.backoff = 0.0;
                }
                self.raised_from = None;
                if current < max_h {
                    let raised = snap((current as f32 * t.step_up).round() as u32)
                        .max(current.saturating_add(HEIGHT_STEP))
                        .min(max_h);
                    let blocked = self.failed_height.is_some_and(|f| raised >= f) && self.since_fail < self.backoff;
                    if !blocked {
                        next = raised;
                        self.raised_from = Some(current);
                        self.ok_secs = 0.0;
                    }
                }
            }
        } else {
            // Between the two thresholds: keep the height, and do not count it as met.
            self.ok_secs = 0.0;
        }
        self.height = Some(next);
        Some(next)
    }
}

/// `h` rounded to the nearest multiple of [`HEIGHT_STEP`], so small moves reuse the targets.
fn snap(h: u32) -> u32 {
    (h.saturating_add(HEIGHT_STEP / 2) / HEIGHT_STEP) * HEIGHT_STEP
}

/// One frame of dynamic resolution ([`crate::AppOptions::target_fps`]) in a window. The target
/// is lowered to `refresh_hz`, the monitor's refresh rate, when that is known (vsync). When
/// `target_fps` is `None` or `can_step` is false (a menu is open, the game is not playing, or
/// the cap cannot change the traced size) the controller pauses, so the first decision comes a
/// full interval after play resumes. Otherwise it is [`DynamicResolutionController::step`] with
/// the full height of player 0's view (`view.output_size.1 * view.quality_preset.render_scale()`,
/// lowered to `configured_cap`, the options' own `--max-render-height`, when that is above 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dynamic_resolution_step(
    state: &mut DynamicResolutionController,
    tuning: &DynamicResolution,
    dt: f32,
    target_fps: Option<f32>,
    refresh_hz: Option<f32>,
    can_step: bool,
    fps_smoothed: f32,
    traced_h: u32,
    view: &RenderConfig,
    configured_cap: u32,
) -> Option<u32> {
    let Some(mut target) = target_fps.filter(|_| can_step) else {
        state.pause();
        return None;
    };
    // Vsync: frames never come faster than the display refreshes, so a higher target could only
    // ever read as slow and walk the height down to the floor.
    if let Some(hz) = refresh_hz.filter(|hz| hz.is_finite() && *hz > 0.0) {
        target = target.min(hz);
    }
    let mut max_h = (view.output_size.1.max(1) as f32 * view.quality_preset.render_scale()).round() as u32;
    if configured_cap > 0 {
        max_h = max_h.min(configured_cap);
    }
    state.step(tuning, dt, fps_smoothed, target, traced_h, max_h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_render::QualityPreset;

    /// A 1920x1080 view at the Quality preset traces 720 rows.
    fn view() -> RenderConfig {
        RenderConfig { output_size: (1920, 1080), quality_preset: QualityPreset::Quality, ..RenderConfig::default() }
    }

    /// Issue 72 (rewritten for issue 117's controller): the window's controller decides only
    /// every interval of play, waits a full interval after a pause, starts from the traced
    /// height, and stays between the floor and the preset's (or the configured) height.
    #[test]
    fn issue_72_dynamic_resolution_controller() {
        let view = view();
        let tuning = DynamicResolution::default();
        let dt = 0.375; // exact in binary: four frames are exactly one 1.5 s interval
        let (slow, fast) = (30.0, 120.0);
        let step =
            |s: &mut DynamicResolutionController,
             target: Option<f32>,
             can: bool,
             fps: f32,
             traced: u32,
             v: &RenderConfig,
             cap: u32| { dynamic_resolution_step(s, &tuning, dt, target, None, can, fps, traced, v, cap) };

        // Off without a target: no steps, ever.
        let mut s = DynamicResolutionController::new();
        for _ in 0..40 {
            assert_eq!(step(&mut s, None, true, slow, 720, &view, 0), None);
        }
        assert_eq!(s, DynamicResolutionController::new());

        // Slow frames: nothing for three frames, then 15 % less than the traced height (in 8 px steps).
        for _ in 0..3 {
            assert_eq!(step(&mut s, Some(60.0), true, slow, 700, &view, 0), None);
        }
        assert_eq!(step(&mut s, Some(60.0), true, slow, 700, &view, 0), Some(592));
        // Later steps start from the controller's own height, not the traced one.
        for _ in 0..3 {
            assert_eq!(step(&mut s, Some(60.0), true, slow, 999, &view, 0), None);
        }
        assert_eq!(step(&mut s, Some(60.0), true, slow, 999, &view, 0), Some(504));

        // A menu (or a pause, or a view the cap cannot change) restarts the interval: after it,
        // a full interval of play passes before the next step.
        for _ in 0..3 {
            assert_eq!(step(&mut s, Some(60.0), true, slow, 504, &view, 0), None);
        }
        assert_eq!(step(&mut s, Some(60.0), false, slow, 504, &view, 0), None);
        assert_eq!(s.timer, 0.0);
        for _ in 0..3 {
            assert_eq!(step(&mut s, Some(60.0), true, slow, 504, &view, 0), None);
        }
        assert_eq!(step(&mut s, Some(60.0), true, slow, 504, &view, 0), Some(432));

        // The options' own --max-render-height is the top when it is lower.
        let mut s = DynamicResolutionController::new();
        let mut got = None;
        for _ in 0..40 {
            got = step(&mut s, Some(60.0), true, fast, 590, &view, 600).or(got);
        }
        assert_eq!(got, Some(600));

        // Slow frames stop at the 360 px floor.
        let mut s = DynamicResolutionController::new();
        for _ in 0..40 {
            got = step(&mut s, Some(60.0), true, slow, 380, &view, 0).or(got);
        }
        assert_eq!(got, Some(360));

        // A split-screen view shorter than the floor: the view's preset height wins, no panic.
        let short = RenderConfig { output_size: (640, 240), ..view };
        let mut s = DynamicResolutionController::new();
        for _ in 0..4 {
            got = step(&mut s, Some(60.0), true, slow, 160, &short, 0);
        }
        assert_eq!(got, Some(160));
    }

    /// Issue 72: `--target-fps` above the display's refresh rate. The window presents with vsync,
    /// so on a 60 Hz display frames never come faster than 60 a second: the controller aims at
    /// the refresh rate instead, and a game held there by vsync keeps (or regains) its height
    /// rather than being walked down to the floor.
    #[test]
    fn issue_72_target_above_the_refresh_rate() {
        let view = view();
        let tuning = DynamicResolution::default();
        let run = |target: f32, refresh: Option<f32>, fps: f32, start: u32| {
            let mut s = DynamicResolutionController::new();
            let mut h = start;
            // Five minutes of play.
            for _ in 0..800 {
                if let Some(n) =
                    dynamic_resolution_step(&mut s, &tuning, 0.375, Some(target), refresh, true, fps, h, &view, 0)
                {
                    h = n;
                }
            }
            h
        };

        // 120 or 144 fps asked on a 60 Hz display, vsync holding the game at 60: the height
        // stays, and a lowered one grows back to the preset's height.
        assert_eq!(run(120.0, Some(60.0), 60.0, 720), 720);
        assert_eq!(run(144.0, Some(59.94), 59.94, 720), 720);
        assert_eq!(run(120.0, Some(60.0), 60.0, 400), 720);
        // Really slower than the refresh rate: the height still goes down.
        assert_eq!(run(120.0, Some(60.0), 30.0, 720), 360);
        // A display fast enough for the target: the target is kept as asked.
        assert_eq!(run(120.0, Some(144.0), 60.0, 720), 360);
        // An unknown refresh rate (None, 0 or not a number) leaves the target as asked.
        for refresh in [None, Some(0.0), Some(f32::NAN)] {
            assert_eq!(run(60.0, refresh, 60.0, 400), 720, "{refresh:?}");
            assert_eq!(run(120.0, refresh, 60.0, 720), 360, "{refresh:?}");
        }
    }
}
