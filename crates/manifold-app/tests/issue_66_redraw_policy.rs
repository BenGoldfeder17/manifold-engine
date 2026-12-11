//! Issue 66: a window that is not focused redraws a few times a second, and a minimized or
//! occluded one not at all, instead of ray tracing at full speed in the background.

use manifold_app::{RedrawPolicy, THROTTLED_REDRAW_INTERVAL, redraw_policy};
use std::time::Duration;

#[test]
fn redraw_policy_table() {
    // (focused, occluded, minimized) -> policy, all eight combinations.
    let table = [
        ((true, false, false), RedrawPolicy::Continuous),
        ((false, false, false), RedrawPolicy::Throttled),
        ((true, true, false), RedrawPolicy::Paused),
        ((false, true, false), RedrawPolicy::Paused),
        ((true, false, true), RedrawPolicy::Paused),
        ((false, false, true), RedrawPolicy::Paused),
        ((true, true, true), RedrawPolicy::Paused),
        ((false, true, true), RedrawPolicy::Paused),
    ];
    for ((focused, occluded, minimized), want) in table {
        assert_eq!(
            redraw_policy(focused, occluded, minimized),
            want,
            "focused {focused}, occluded {occluded}, minimized {minimized}"
        );
    }
}

#[test]
fn throttled_interval_is_a_few_hertz() {
    assert!(
        THROTTLED_REDRAW_INTERVAL >= Duration::from_millis(100)
            && THROTTLED_REDRAW_INTERVAL <= Duration::from_millis(500),
        "{THROTTLED_REDRAW_INTERVAL:?}"
    );
}
