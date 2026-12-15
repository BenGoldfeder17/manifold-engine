//! Helpers shared by the denoiser GPU test suite.

/// EV100 at which the median luminance of the non-black pixels of a frame is 0.18 after
/// pre-exposure. `render_reset_frame(ev100)` renders one frame of the test's world and camera
/// with `reset_history: true` and `post = manual_exposure(ev100)` on the test's own renderer,
/// and returns `test_support::read_resolved_linear`. It probes at EV100 9, where both stage-0
/// and physical units sit inside f16's normal range. The test's next frame must again be a reset
/// frame, so the probe leaves no history behind.
pub fn calibrated_ev100(render_reset_frame: impl FnOnce(f32) -> Vec<[f32; 4]>) -> f32 {
    const PROBE_EV100: f32 = 9.0;
    const TARGET: f32 = 0.18;
    let px = render_reset_frame(PROBE_EV100);
    let mut lum: Vec<f32> = px
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .filter(|l| l.is_finite() && *l > 0.0)
        .collect();
    assert!(lum.len() * 100 >= px.len(), "calibration frame is black: {} of {} pixels lit", lum.len(), px.len());
    lum.sort_by(f32::total_cmp);
    let m = lum[lum.len() / 2];
    assert!(m < 60_000.0, "calibration frame saturates f16: median {m}");
    let ev = (PROBE_EV100 + (m / TARGET).log2()).clamp(-6.0, 24.0);
    eprintln!("denoise tests: calibrated EV100 {ev:.2} (median {m:.3e} at EV100 {PROBE_EV100})");
    ev
}
