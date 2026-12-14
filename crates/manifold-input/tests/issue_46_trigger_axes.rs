//! Issue 46: gamepad frames carry the analog trigger axes (`GamepadFrame::triggers`), so a game
//! can drive throttle and brake from the triggers.

use manifold_input::{
    DEFAULT_TRIGGER_THRESHOLD, GAMEPAD_BUTTONS, GamepadFrame, RawPadSample, merge_pad_frames, pad_frame,
};

fn bit(name: &str) -> u32 {
    let i = GAMEPAD_BUTTONS.iter().position(|(n, _)| *n == name).expect("known pad button");
    1 << i
}

fn frame(raw: &RawPadSample) -> GamepadFrame {
    pad_frame(raw, 0, 0.16, DEFAULT_TRIGGER_THRESHOLD)
}

#[test]
fn analog_triggers_are_reported() {
    // Left trigger analog at 0.3 (below the held threshold), right trigger only a button: held.
    let held = RawPadSample {
        triggers: [Some(0.3), None],
        buttons_down: bit("GamepadRightTrigger"),
        ..RawPadSample::default()
    };
    assert_eq!(frame(&held).triggers, [0.3, 1.0]);

    // The button-only trigger released reads 0.
    let released = RawPadSample { triggers: [Some(0.3), None], ..RawPadSample::default() };
    assert_eq!(frame(&released).triggers, [0.3, 0.0]);

    // Out-of-range and non-finite values are clamped or dropped.
    let odd = RawPadSample { triggers: [Some(f32::NAN), Some(1.7)], ..RawPadSample::default() };
    assert_eq!(frame(&odd).triggers, [0.0, 1.0]);
    let negative = RawPadSample { triggers: [Some(-0.4), Some(f32::INFINITY)], ..RawPadSample::default() };
    assert_eq!(frame(&negative).triggers, [0.0, 0.0]);

    // No pad: both axes rest at 0.
    assert_eq!(GamepadFrame::default().triggers, [0.0, 0.0]);
}

#[test]
fn merged_triggers_take_the_max() {
    let a = GamepadFrame { triggers: [0.2, 0.9], ..GamepadFrame::default() };
    let b = GamepadFrame { triggers: [0.7, 0.1], ..GamepadFrame::default() };
    let merged = merge_pad_frames(&[(0, a), (1, b)]);
    assert_eq!(merged.triggers, [0.7, 0.9]);
    assert_eq!(merge_pad_frames(&[]).triggers, [0.0, 0.0]);
}
